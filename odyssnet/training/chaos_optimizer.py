"""
ChaosGrad — Zero-Config Optimizer for OdyssNet

The "learning teacher" rebuilt on provable ground. ChaosGrad combines:

1. **Per-synapse preconditioning** (Adam-style second moment): every synapse
   in the NxN chaos core gets its own effective step size, because temporal
   weight reuse across thinking steps makes gradient scales wildly
   heterogeneous across the matrix.

2. **Online distance adaptation** (D-adaptation / Prodigy-class estimator):
   the step scale is estimated at runtime from the observed distance
   traveled toward the solution. No learning rate is required — the
   optimizer discovers the natural step size of the loss landscape.

3. **Architecture-aware policy**: parameters are classified into families
   (chaos core, memory feedback, projections, plasticity logits,
   modulation). Weight decay is applied only to connective structure
   (core, projections), never to Hebbian plasticity logits, gates, biases,
   or norm weights — their zero is not a neutral point. The chaos core's
   zero-diagonal constraint (self-connections live in ``memory_feedback``,
   not ``W``) is enforced inside the step, with a sparse core's mask.

Zero mandatory hyperparameters: ``ChaosGrad.from_model(model)`` is all a
user needs. Every knob remains available for experts.

Design notes
------------
- Distance-adaptation accumulators are kept as on-device tensors and
  resolved with a single host sync per step.
- The estimator reference point ``p0`` and accumulator ``s`` are stored in
  the parameter's own shape (not flattened) so neurogenesis expansion can
  pad optimizer state with the same top-left-corner rule it applies to the
  parameters themselves.
- ``d_mode='global'`` (default) shares one step-scale estimate across all
  families — empirically the most stable on OdyssNet's coupled recurrent
  dynamics, because every family feeds the same echo chamber.
  ``d_mode='per_group'`` gives each family an independent estimate for
  research into decoupled family dynamics.
"""

import math

import torch


class ChaosGrad(torch.optim.Optimizer):
    """
    Zero-config OdyssNet optimizer: Adam-style per-synapse preconditioning
    with online distance adaptation (D-adaptation / Prodigy-class math).

    Args:
        params: Iterable of parameters or param-group dicts. Use
            :meth:`from_model` for architecture-aware grouping.
        lr (float, optional): If ``None`` (default), the step scale is
            estimated automatically. If a float is given, automatic
            estimation is disabled and the value is used as a fixed
            AdamW-style learning rate — an escape hatch for exact
            reproducibility studies.
        betas (Tuple[float, float]): Adam EMA coefficients. Default (0.9, 0.999).
        beta3 (float, optional): EMA coefficient for the distance
            estimator. Default ``sqrt(betas[1])``.
        eps (float): Numerical stability term. Default 1e-8.
        weight_decay (float): Decoupled weight decay. Default 0.0.
            :meth:`from_model` overrides this per family.
        d0 (float): Initial step-scale estimate. Default 1e-6.
        d_coef (float): Multiplier on the estimated scale. The preferred
            expert tuning knob (0.5 = cautious, 2.0 = bold). Default 1.0.
        growth_rate (float): Max multiplicative growth of the estimate per
            step. ``inf`` (default) lets the estimator settle immediately;
            finite values (e.g. 1.02) act as implicit warmup.
        d_mode (str): ``'global'`` (default) shares one step-scale estimate
            across all parameter groups; ``'per_group'`` estimates
            independently per group.
        trust_ratio (float, optional): Traction limit — the applied step
            scale is capped at ``trust_ratio × RMS(initial weights)``,
            where the RMS anchor blends the per-group initialization scales,
            fading out groups initialized at/near zero or near exactly one
            (see :meth:`_anchor_weight` — a smooth ramp, not a hard cutoff).
            If literally every group is fully excluded (e.g. a single
            all-zero-initialized parameter with no other family to anchor
            against), the cap is left disabled rather than pinned to an
            arbitrary value — there being nothing informative to anchor to
            is different from being partially trusted. On small chaotic
            networks the distance estimator can overshoot by orders of
            magnitude during the turbulent early phase; the anchored cap
            keeps every step proportional to the network's design scale.
            Set ``None`` to disable. Default 0.25.
        brake_factor (float, optional): Loss-spike brake. When
            :meth:`report_loss` observes a statistical spike in the loss
            stream, a transient ``brake_ceiling`` multiplier (independent of
            the D-adaptation estimate ``d``) is cut by this factor, throttling
            the *applied* step without touching the estimator's bookkeeping.
            The ceiling relaxes back toward 1.0 only once the loss EWMA has
            recovered to the pre-spike reference band; while the loss remains
            elevated it barely moves (a slow escape crawl, so a permanent
            regime shift cannot pin training forever). An isolated spike thus
            heals in tens of steps after the loss settles, a fast cascade of
            spikes (real divergence) keeps compounding, and a slow divergence
            that never re-triggers the spike test stays braked instead of
            being handed its step size back mid-climb. Set ``None`` to
            disable. Default 0.5.
        brake_sigma (float): Spike threshold in standard deviations of the
            loss EWMA. Dimensionless and, like AdamW's betas, insensitive to
            its exact value across a wide range — the defaults were validated
            against OdyssNet's bundled examples but are exposed for problems
            with a very different loss-noise shape. Default 3.0.
        brake_ratio (float): Spike also requires the loss to exceed
            ``brake_ratio × |EWMA|``, guarding the sigma test against a
            near-zero variance estimate. Default 1.2.
        brake_ema_alpha (float): Smoothing factor for the loss EWMA/variance
            (effective memory ≈ ``1/brake_ema_alpha`` steps). Calibrated at
            OdyssNet's typical example batch sizes (~16-32); a user reporting
            loss at a very different batch size sees a differently-scaled
            noise floor and may want to retune it — exposed rather than
            silently fixed. Default 0.05.
        use_bias_correction (bool): Adam bias correction on the step
            magnitude. Default True.
        safeguard_warmup (bool): Use the warmup-robust variant of the
            estimator denominator. Default False.
    """

    def __init__(self, params, lr=None, betas=(0.9, 0.999), beta3=None,
                 eps=1e-8, weight_decay=0.0, d0=1e-6, d_coef=1.0,
                 growth_rate=float('inf'), d_mode='global', trust_ratio=0.25,
                 brake_factor=0.5, brake_sigma=3.0, brake_ratio=1.2,
                 brake_ema_alpha=0.05, use_bias_correction=True,
                 safeguard_warmup=False):
        if lr is not None and lr <= 0.0:
            raise ValueError(f"lr must be positive or None, got {lr}")
        if not 0.0 < d0:
            raise ValueError(f"d0 must be positive, got {d0}")
        if not 0.0 < eps:
            raise ValueError(f"eps must be positive, got {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if beta3 is not None and not 0.0 <= beta3 < 1.0:
            raise ValueError(f"Invalid beta3: {beta3}")
        if growth_rate <= 1.0:
            raise ValueError(f"growth_rate must be > 1.0, got {growth_rate}")
        if d_mode not in ('global', 'per_group'):
            raise ValueError(f"d_mode must be 'global' or 'per_group', got {d_mode!r}")
        if trust_ratio is not None and trust_ratio <= 0.0:
            raise ValueError(f"trust_ratio must be positive or None, got {trust_ratio}")
        if brake_factor is not None and not 0.0 < brake_factor < 1.0:
            raise ValueError(f"brake_factor must be in (0, 1) or None, got {brake_factor}")
        if brake_sigma <= 0.0:
            raise ValueError(f"brake_sigma must be positive, got {brake_sigma}")
        if brake_ratio <= 0.0:
            raise ValueError(f"brake_ratio must be positive, got {brake_ratio}")
        if not 0.0 < brake_ema_alpha <= 1.0:
            raise ValueError(f"brake_ema_alpha must be in (0, 1], got {brake_ema_alpha}")

        defaults = dict(
            lr=lr, betas=betas, beta3=beta3, eps=eps,
            weight_decay=weight_decay,
            d=d0, d0=d0, d_max=d0, d_numerator=0.0, brake_ceiling=1.0,
            brake_ref=None,
            d_coef=d_coef, growth_rate=growth_rate, d_mode=d_mode,
            trust_ratio=trust_ratio, brake_factor=brake_factor,
            brake_sigma=brake_sigma, brake_ratio=brake_ratio,
            brake_ema_alpha=brake_ema_alpha,
            use_bias_correction=use_bias_correction,
            safeguard_warmup=safeguard_warmup,
            zero_diag=False,
            mask=None,
            group_name='default',
            k=0,
        )
        super().__init__(params, defaults)

        # Loss-stream statistics for the spike brake. Transient by design:
        # after a checkpoint reload the EWMA re-seeds from the first
        # reported loss, which is harmless (the braked d/d_max persist via
        # the param groups). brake_sigma/ratio/ema_alpha live in `defaults`
        # (per-group, like brake_factor) so they round-trip through
        # state_dict; only the live stream state below is instance-local.
        self._loss_ema = None
        self._loss_var = 0.0
        self._brake_step = 0

        # Anchor the traction limit to the *initial* weight scale. A cap
        # referencing live weights would be self-defeating: runaway steps
        # inflate the weights, which would inflate the cap in turn.
        if trust_ratio is not None:
            for group in self.param_groups:
                group['rms0'] = self._group_rms(group['params'])

    @staticmethod
    @torch.no_grad()
    def _group_rms(params):
        """RMS magnitude of a parameter collection (0.0 when empty)."""
        total_sq = 0.0
        total_n = 0
        for p in params:
            total_sq += p.detach().float().pow(2).sum().item()
            total_n += p.numel()
        return math.sqrt(total_sq / total_n) if total_n else 0.0

    # ------------------------------------------------------------------ #
    # Architecture-aware construction                                     #
    # ------------------------------------------------------------------ #

    #: Default decoupled weight decay per parameter family. Only connective
    #: structure decays; plasticity logits, gates, biases and norms must
    #: never be pulled toward zero (their zero is not a neutral point).
    FAMILY_WEIGHT_DECAY = {
        'chaos_core':      0.01,
        'projections':     0.01,
        'attention':       0.01,
        'memory_feedback': 0.0,
        'plasticity':      0.0,
        'modulation':      0.0,
    }

    @classmethod
    def classify_params(cls, model):
        """
        Classifies OdyssNet parameters into semantically distinct families.

        Families:
            chaos_core      — the NxN recurrent matrix ``W`` (zero-diagonal);
                              a masked core is a group of its own.
            memory_feedback — per-neuron self-connections.
            projections     — embed / proj / output_decoder matrices.
            attention       — temporal attention q/k/v/o projections.
            plasticity      — Hebbian factor/decay logits.
            modulation      — gates, scales, bias, norm weights (everything else).

        Returns a list of param-group dicts suitable for ``ChaosGrad(...)``.
        """
        families = {name: [] for name in cls.FAMILY_WEIGHT_DECAY}
        masks = {}

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            leaf = name.split('.')[-1]
            if leaf == 'W':
                families['chaos_core'].append(param)
                owner = model.get_submodule(name.rpartition('.')[0])
                masks[param] = getattr(owner, 'W_mask', None)
            elif leaf == 'memory_feedback':
                families['memory_feedback'].append(param)
            elif 'attn' in name:
                # Checked before 'projections' because q_proj/k_proj/v_proj/
                # o_proj would otherwise match it on the substring alone. The
                # QK-norm gains inside the same module are *not* connective
                # structure and go to modulation, where nothing decays them.
                if '_proj' in name:
                    families['attention'].append(param)
                else:
                    families['modulation'].append(param)
            elif any(k in name for k in ('embed', 'proj', 'output_decoder')):
                families['projections'].append(param)
            elif 'hebb' in leaf:
                # Factor/decay logits only. `hebb_norm.weight` is a norm gain
                # and falls through to modulation with the QK-norm gains,
                # where nothing decays it — it starts at zero and has to grow.
                families['plasticity'].append(param)
            else:
                families['modulation'].append(param)

        groups = []
        for family, params in families.items():
            if not params:
                continue
            policy = {
                'group_name': family,
                'weight_decay': cls.FAMILY_WEIGHT_DECAY[family],
                'zero_diag': family == 'chaos_core',
            }
            # A group holds one mask, so a masked core gets a group of its own.
            dense = [p for p in params if masks.get(p) is None]
            if dense:
                groups.append({'params': dense, **policy})
            groups.extend({'params': [p], **policy, 'mask': masks[p]}
                          for p in params if masks.get(p) is not None)
        return groups

    @classmethod
    def from_model(cls, model, lr=None, **kwargs):
        """
        Builds a ChaosGrad instance with architecture-aware parameter
        grouping and per-family policy. This is the zero-config entry point:

            optimizer = ChaosGrad.from_model(model)

        Args:
            model (OdyssNet): The model to optimize.
            lr (float, optional): Fixed learning rate (disables automatic
                step-scale estimation). Default None (fully automatic).
            **kwargs: Forwarded to the constructor for expert overrides.
        """
        return cls(cls.classify_params(model), lr=lr, **kwargs)

    # ------------------------------------------------------------------ #
    # Persistence                                                         #
    # ------------------------------------------------------------------ #

    def load_state_dict(self, state_dict):
        """
        Restores optimizer state, backfilling per-group keys a checkpoint
        from an older ChaosGrad doesn't carry.

        ``torch.optim.Optimizer.load_state_dict`` replaces the group dicts
        wholesale with the saved ones, so any key added to ``defaults``
        after a checkpoint was written would silently vanish and resurface
        as a ``KeyError`` mid-training. Missing keys are filled from
        ``defaults``; ``rms0`` (computed at
        construction, not part of ``defaults``) is preserved from the
        pre-load groups by position — the traction anchor must keep
        pointing at the *initial* weight scale, and torch already requires
        the group count to match. A core's ``mask`` is kept the same way: it
        is the model's buffer, saved with the model, not optimizer state.
        """
        pre = [(g.get('rms0'), g.get('mask')) for g in self.param_groups]
        super().load_state_dict(state_dict)
        for group, (rms0, mask) in zip(self.param_groups, pre):
            for key, value in self.defaults.items():
                group.setdefault(key, value)
            if 'rms0' not in group and rms0 is not None:
                group['rms0'] = rms0
            group['mask'] = mask

    def state_dict(self):
        state = super().state_dict()
        for group in state['param_groups']:
            group.pop('mask', None)
        return state

    # ------------------------------------------------------------------ #
    # Step                                                                #
    # ------------------------------------------------------------------ #

    def _beta3(self, group):
        beta3 = group['beta3']
        return beta3 if beta3 is not None else math.sqrt(group['betas'][1])

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Every elementwise update runs as one multi-tensor (`_foreach_*`)
        # kernel per batch of tensors that share its scalars, across groups,
        # instead of one kernel per tensor and op: the step is launch-bound on
        # small cores, where the per-tensor loop was ~17 launches per tensor.
        # Each tensor sees the same ops in the same order as a per-tensor
        # loop, so the result is the same bit for bit. Only the reductions
        # stay per tensor, and their accumulation stays in group order.
        groups = []      # (group, params, grads, adaptive)
        ema = {}         # (beta1, beta2, d_scale) -> (exp_avgs, exp_avg_sqs, grads)
        adapt = {}       # (beta3, s_alpha, num_scale) -> (ss, p0s, params, grads, slots)
        sums = []        # per adaptive group: [numerator parts, denominator parts]

        # ---- Pass 1: EMA updates + distance-estimator accumulation ----
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            beta3 = self._beta3(group)
            d = group['d']
            d0 = group['d0']
            k = group['k']
            fixed_lr = group['lr']
            adaptive = fixed_lr is None

            if group['use_bias_correction']:
                bias_correction = ((1 - beta2 ** (k + 1)) ** 0.5) / (1 - beta1 ** (k + 1))
            else:
                bias_correction = 1.0

            # Effective step magnitude for this group.
            dlr = (d if adaptive else fixed_lr) * bias_correction
            group['_dlr'] = dlr

            params, grads = [], []
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("ChaosGrad does not support sparse gradients.")

                if group['zero_diag'] and grad.dim() == 2 and grad.shape[0] == grad.shape[1]:
                    # Defensive: the model registers a grad hook for this, but
                    # the optimizer must not rely on model-side wiring.
                    grad = grad.clone()
                    grad.fill_diagonal_(0.0)
                    if group['mask'] is not None:
                        grad.mul_(group['mask'])

                state = self.state[p]
                if 'step' not in state:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)
                if adaptive and 's' not in state:
                    # Covers fresh state and a fixed-lr history switched to
                    # adaptive afterwards: fixed-rate mode never creates
                    # `s`/`p0`. The reference point is wherever the weights
                    # are now, the correct distance origin for a warm start.
                    state['s'] = torch.zeros_like(p)
                    state['p0'] = p.detach().clone()

                state['step'] += 1
                params.append(p)
                grads.append(grad)

            groups.append((group, params, grads, adaptive))
            if not params:
                continue

            # Adam EMAs. Gradients are scaled by d (Prodigy convention) so
            # the ratio exp_avg / sqrt(exp_avg_sq) stays scale-consistent
            # while d evolves.
            d_scale = d if adaptive else 1.0
            batch = ema.setdefault((beta1, beta2, d_scale), ([], [], []))
            batch[0].extend(self.state[p]['exp_avg'] for p in params)
            batch[1].extend(self.state[p]['exp_avg_sq'] for p in params)
            batch[2].extend(grads)

            if adaptive:
                parts = ([], [])
                sums.append((group, parts))
                s_alpha = (d / d0) * (d if group['safeguard_warmup'] else dlr)
                batch = adapt.setdefault((beta3, s_alpha, (d / d0) * dlr), ([], [], [], [], []))
                batch[0].extend(self.state[p]['s'] for p in params)
                batch[1].extend(self.state[p]['p0'] for p in params)
                batch[2].extend(params)
                batch[3].extend(grads)
                batch[4].extend([parts] * len(params))

        for (beta1, beta2, d_scale), (exp_avgs, exp_avg_sqs, grads) in ema.items():
            torch._foreach_mul_(exp_avgs, beta1)
            torch._foreach_add_(exp_avgs, grads, alpha=d_scale * (1 - beta1))
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=d_scale * d_scale * (1 - beta2))

        for (beta3, s_alpha, num_scale), (ss, p0s, params, grads, slots) in adapt.items():
            # grad . (p0 - p), before pass 2 moves p. One tensor at a time
            # would hold one temporary; the batch holds one per tensor, which
            # for OdyssNet is W's size again, the same peak.
            moved = torch._foreach_sub(p0s, params)
            torch._foreach_mul_(moved, grads)
            numer = torch._foreach_mul([t.sum() for t in moved], num_scale)
            del moved
            torch._foreach_mul_(ss, beta3)
            torch._foreach_add_(ss, grads, alpha=s_alpha)
            denom = [t.sum() for t in torch._foreach_abs(ss)]
            for parts, n, m in zip(slots, numer, denom):
                parts[0].append(n)
                parts[1].append(m)

        adaptive_groups = []
        numerator_deltas = []
        denominators = []
        for group, (numer, denom) in sums:
            numerator_acc, denominator_acc = numer[0], denom[0]
            for n, m in zip(numer[1:], denom[1:]):
                numerator_acc = numerator_acc + n
                denominator_acc = denominator_acc + m
            adaptive_groups.append(group)
            numerator_deltas.append(numerator_acc)
            denominators.append(denominator_acc)

        # ---- Single host sync: resolve step-scale estimates ----
        if adaptive_groups:
            n = len(adaptive_groups)
            stacked = torch.stack(
                [t.float() for t in numerator_deltas] + [t.float() for t in denominators]
            ).cpu().tolist()

            if adaptive_groups[0]['d_mode'] == 'global':
                self._update_d(adaptive_groups, sum(stacked[:n]), sum(stacked[n:]))
            else:
                for i, group in enumerate(adaptive_groups):
                    self._update_d([group], stacked[i], stacked[n + i])

        # ---- Pass 2: parameter updates ----
        decays = {}      # alpha -> params
        moves = {}       # (d_eps, value, from_ema) -> (params, numerators, exp_avg_sqs)
        diagonals = []
        for group, params, grads, adaptive in groups:
            decay = group['weight_decay']
            eps = group['eps']
            beta1 = group['betas'][0]
            d = group['d']
            dlr = group.pop('_dlr')
            group['k'] += 1
            if not params:
                continue
            # The brake throttles what's actually applied to the weights; it
            # never touches `d`/`d_numerator` bookkeeping (Pass 1), so the
            # estimator keeps learning the true scale even while suppressed.
            applied_dlr = dlr * group['brake_ceiling'] if adaptive else dlr
            d_eps = (d if adaptive else 1.0) * eps

            if decay != 0.0:
                decays.setdefault(-decay * applied_dlr, []).extend(params)

            if beta1 > 0:
                key, numerators = (d_eps, -applied_dlr), [self.state[p]['exp_avg'] for p in params]
            else:
                scale = d if adaptive else 1.0
                key, numerators = (d_eps, -applied_dlr * scale), grads
            batch = moves.setdefault(key, ([], [], []))
            batch[0].extend(params)
            batch[1].extend(numerators)
            batch[2].extend(self.state[p]['exp_avg_sq'] for p in params)

            if group['zero_diag']:
                diagonals.extend((p, group['mask']) for p in params
                                 if p.dim() == 2 and p.shape[0] == p.shape[1])

        for alpha, params in decays.items():
            torch._foreach_add_(params, params, alpha=alpha)
        for (d_eps, value), (params, numerators, exp_avg_sqs) in moves.items():
            denom = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_add_(denom, d_eps)
            torch._foreach_addcdiv_(params, numerators, denom, value=value)
        for p, mask in diagonals:
            p.fill_diagonal_(0.0)
            if mask is not None:
                p.mul_(mask)

        return loss

    #: Groups whose initial RMS sits below this are deliberately silent inits
    #: (zeros / micro-quiet) and fade out of the traction anchor; groups
    #: whose RMS lands within `_TRUST_RMS_NEUTRAL_BAND` of exactly 1.0 are
    #: neutral multiplier inits (scales, norms) and fade out for the same
    #: reason. Both boundaries are ramps rather than cutoffs: a hard edge makes
    #: the cap discontinuous in rms0, and this floor sits exactly on the init
    #: std of `micro_quiet_warm` (network.py, std=1e-3), so groups using that
    #: bundled strategy land on it by construction. With a cutoff, the same
    #: seed produced a 16.8x different cap on CPU vs CUDA purely from which
    #: side of 1e-3 RNG noise put rms0 on. `_anchor_weight` ramps over the
    #: same numbers instead of adding new ones.
    _TRUST_RMS_FLOOR = 1e-3
    #: One decade above the floor: full confidence is reached, not at the
    #: floor itself. RMS naturally spans decades, so "one decade" is the
    #: scale-natural ramp width — not a fitted number. Does double duty as
    #: `_trust_cap`'s last-resort reference when no group is fully trusted
    #: yet (see there) — a second, unrelated role that happens to reuse this
    #: constant rather than invent another one.
    _TRUST_RMS_FLOOR_HIGH = _TRUST_RMS_FLOOR * 10
    #: Half-width of the neutral band around rms0 = 1.0, where an init is a
    #: multiplier rather than connective structure and should not anchor.
    _TRUST_RMS_NEUTRAL_BAND = 0.1

    @staticmethod
    def _smoothstep(x, edge0, edge1):
        """0 at/below edge0, 1 at/above edge1, cubic ease between — turns a
        hard threshold into a continuous ramp without moving where it lands."""
        if edge1 <= edge0:
            return 0.0 if x < edge0 else 1.0
        t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)

    @classmethod
    def _anchor_weight(cls, rms0):
        """How much a group's rms0 should count toward the traction anchor,
        in [0, 1]. Smoothly fades to 0 for near-zero (silent) and near-1.0
        (neutral multiplier) inits instead of hard-excluding them."""
        if rms0 <= 0.0:
            return 0.0
        w_floor = cls._smoothstep(rms0, cls._TRUST_RMS_FLOOR, cls._TRUST_RMS_FLOOR_HIGH)
        w_neutral = cls._smoothstep(abs(rms0 - 1.0), 0.0, cls._TRUST_RMS_NEUTRAL_BAND)
        return w_floor * w_neutral

    def _trust_cap(self, groups):
        """Traction limit for a set of groups sharing a d estimate.

        Each group contributes ``max(rms0, blend)``, where ``blend`` slides
        rms0 toward a non-binding reference as `_anchor_weight` fades toward
        0. The ``max`` guarantees the one invariant that actually matters
        here — a partially-trusted group can never bind *tighter* than its
        own rms0 (``contribution >= rms0`` always, with equality at full
        trust). It is *not* globally monotone in rms0 (a first version used
        ``rms0 / weight``; monotonicity across the whole ramp is provably
        impossible for any continuous relaxation of a threshold where the
        trust signal and the value being anchored are the same quantity —
        the transition must run from "non-binding" down toward a small true
        value, and any such path dips somewhere in between).

        The reference itself is the smallest rms0 among groups already at
        full trust, not a fixed constant. A fixed reference
        (`_TRUST_RMS_FLOOR_HIGH`) is "non-binding" only relative to itself:
        if some other, genuinely-trusted group's own rms0 is smaller than
        that constant (a perfectly normal "quiet" init), an excluded group's
        fallback would undercut it and tighten the cap for a reason that has
        nothing to do with the excluded group's own scale. On
        `convergence_mnist_record.py` a fixed reference let
        `chaos_core`/`projections` fall back to 0.01, undercutting
        `memory_feedback`'s real 0.024 and moving the cap from 0.006 to
        0.0025. Anchoring to the trusted set's own minimum instead
        reproduces the unclamped value exactly whenever nothing
        sits mid-ramp (every bundled example), and degrades gracefully
        (falls back to `_TRUST_RMS_FLOOR_HIGH`) only when no group is fully
        trusted yet.
        """
        trust_ratio = groups[0]['trust_ratio']
        if trust_ratio is None:
            return None
        weights = [self._anchor_weight(g.get('rms0', 0.0)) for g in groups]
        if max(weights, default=0.0) <= 1e-9:
            # No group has any real trust in its rms0 as a design-scale
            # signal (e.g. a lone all-zero-initialized parameter passed
            # straight to ChaosGrad, outside from_model's multi-family
            # grouping) -- there's nothing informative to anchor a cap to,
            # so disable rather than impose an arbitrary one. This is a
            # deliberate hard fallback, not a threshold to smooth: it only
            # fires when literally every group is fully excluded, and in
            # any real multi-family model at least one family (chaos_core,
            # memory_feedback, ...) is robustly trusted, so this can't
            # reproduce the CPU/CUDA cap-value nondeterminism the smoothing
            # below exists to fix.
            return None

        trusted = [g['rms0'] for g, w in zip(groups, weights) if w >= 1.0 - 1e-9]
        reference = min(trusted) if trusted else self._TRUST_RMS_FLOOR_HIGH

        contributions = []
        for g, w in zip(groups, weights):
            rms0 = g.get('rms0', 0.0)
            blend = reference + w * (rms0 - reference)
            contributions.append(max(rms0, blend))
        return trust_ratio * min(contributions)

    def _update_d(self, groups, numerator_delta, denominator):
        """
        Applies one D-adaptation update to a set of groups sharing an
        estimate. All groups in the set are kept in sync so the estimate
        survives ``state_dict`` round-trips regardless of group count.
        """
        lead = groups[0]
        beta3 = self._beta3(lead)
        numerator = lead['d_numerator'] * beta3 + numerator_delta

        d = lead['d']
        d_max = lead['d_max']
        if denominator > 0.0:
            d_hat = lead['d_coef'] * numerator / denominator
            if d == lead['d0']:
                d = max(d, d_hat)
            d_max = max(d_max, d_hat)
            d = min(d_max, d * lead['growth_rate'])

        # Traction limit: the applied step scale never exceeds a fixed
        # fraction of the network's initial weight scale. Shields tiny
        # chaotic networks from early estimator overshoot; transparent
        # whenever the estimate is already proportionate.
        cap = self._trust_cap(groups)
        if cap is not None:
            d = min(d, cap)

        for group in groups:
            group['d_numerator'] = numerator
            group['d'] = d
            group['d_max'] = d_max

    # ------------------------------------------------------------------ #
    # Loss-spike brake                                                    #
    # ------------------------------------------------------------------ #

    #: Per-call relaxation of `brake_ceiling` back toward 1.0 once the loss
    #: EWMA is back inside the pre-spike reference band. Geometric, not a
    #: fixed window: an isolated spike heals in tens of calls; a fast cascade
    #: of spikes (genuine divergence) doesn't get time to recover between
    #: hits and keeps compounding down.
    _BRAKE_RELEASE = 0.99
    #: Relaxation while the loss is still elevated above the pre-spike
    #: reference. Deliberately glacial (~1400 calls to undo one brake hit):
    #: an unconditional release hands a diverging run its full step size back
    #: within 200 steps of the brake firing, while the loss is still climbing.
    #: The brake must not let go just because time passed. Nonzero rather than
    #: a hard hold so a permanent regime shift
    #: (loss legitimately settling at a higher level, e.g. a task change)
    #: eventually frees the step size instead of pinning it forever.
    _BRAKE_RELEASE_HELD = 0.9995

    def report_loss(self, loss_value):
        """
        Feed the training loss to the spike brake. Called automatically by
        ``OdyssNetTrainer`` after every optimization step; call it manually
        in custom loops to enable the brake.

        A statistical spike (loss above the running EWMA by ``brake_sigma``
        and by ``brake_ratio``) cuts a transient ``brake_ceiling`` multiplier
        by ``brake_factor``, throttling the applied step without touching the
        distance estimator's own bookkeeping (see :meth:`_apply_brake`). The
        pre-spike EWMA is kept as a recovery reference: the ceiling relaxes
        back toward 1.0 only while the loss EWMA sits inside the reference
        band again, and merely crawls while the loss remains elevated.
        """
        if isinstance(loss_value, torch.Tensor):
            loss_value = loss_value.item()
        if not math.isfinite(loss_value):
            return

        if self._loss_ema is None:
            self._loss_ema = loss_value
            self._loss_var = 0.0
            return

        # One shared loss stream per optimizer instance, but sigma/ratio/
        # ema_alpha live per-group (like brake_factor) so they round-trip
        # through state_dict. All groups get the same values from the
        # constructor; the lead group is the canonical read, same pattern
        # `_trust_cap`/`_update_d` already use for `trust_ratio`.
        lead = self.param_groups[0]
        diff = loss_value - self._loss_ema
        std = math.sqrt(self._loss_var) + 1e-12
        is_spike = (
            diff > lead['brake_sigma'] * std
            and loss_value > lead['brake_ratio'] * abs(self._loss_ema)
        )

        pre_ema = self._loss_ema
        pre_var = self._loss_var
        self._brake_step += 1
        # Bias-correction-style warmup: the first ~1/alpha calls average over
        # everything seen so far rather than committing to the steady-state
        # window, so the variance estimate is not built from a handful of noisy
        # early samples. Not reset on a spike reseed, which would fight the
        # pre-spike variance retention just below.
        alpha = max(lead['brake_ema_alpha'], 1.0 / (self._brake_step + 1))
        self._loss_ema += alpha * diff
        self._loss_var = (1 - alpha) * (self._loss_var + alpha * diff * diff)

        # Conditional recovery. Fast release only once the loss EWMA is back
        # inside the reference band the spike departed from; while it is
        # still elevated, crawl (`_BRAKE_RELEASE_HELD`). The band reuses
        # `brake_ratio` — recovered means "back within the same relative
        # margin the spike test itself uses" — and is floored at the loss
        # stream's own noise scale (σ) so a near-zero or asymptotically
        # approached reference can't hold the brake hostage forever: an EWMA
        # decaying toward the reference gets within one noise-width of it in
        # finitely many calls even though it never crosses it exactly. The
        # σ floor cuts the other way too: a very noisy divergence on a task
        # whose healthy loss sits near zero (σ > |ref|) can be declared
        # recovered early. Accepted — |ref| dominates σ in every workload
        # measured so far.
        std = math.sqrt(self._loss_var)
        for group in self.param_groups:
            if group['brake_factor'] is None:
                continue
            ref = group['brake_ref']
            # max(0, ...): brake_ratio is validated as > 0, not > 1; a
            # sub-1.0 ratio must degrade to a zero-width band, not invert it.
            recovered = ref is None or self._loss_ema <= ref + (
                max(0.0, lead['brake_ratio'] - 1.0) * max(abs(ref), std)
            )
            release = self._BRAKE_RELEASE if recovered else self._BRAKE_RELEASE_HELD
            group['brake_ceiling'] = min(1.0, group['brake_ceiling'] / release)
            if group['brake_ceiling'] >= 1.0:
                # Fully healed: drop the reference so the next spike measures
                # from its own fresh pre-spike level.
                group['brake_ref'] = None

        if is_spike:
            self._apply_brake(pre_ema)
            # Re-seed the mean at the spike level so a single plateau shift
            # doesn't itself look like a spike next call, but keep the
            # pre-spike variance estimate — collapsing it to 0 made the sigma
            # test degenerate (trivially satisfied) for ~20 calls afterward.
            self._loss_ema = loss_value
            self._loss_var = pre_var

    def _apply_brake(self, reference):
        """
        Cuts `brake_ceiling` by `brake_factor` — a transient multiplier on
        the applied step, separate from `d`/`d_numerator`/`d_max`. Earlier
        this scaled the estimator's own numerator and ratchet ceiling
        directly, which was a permanent mutation: on tasks where ordinary
        minibatch noise crosses the spike threshold every few hundred steps
        (observed on MNIST-record probes, unrelated to Hebbian plasticity),
        repeated harmless triggers ratcheted the step scale to near-zero
        with no way back, silently freezing training. The ceiling design
        keeps the same protection for genuine fast-onset divergence (the
        delayed-adder case this brake was built for) while letting isolated
        noise wash out.

        ``reference`` is the pre-spike loss EWMA — the last known healthy
        level. It is kept (per group, so it round-trips through state_dict)
        as the recovery target that gates the fast release in
        :meth:`report_loss`. Repeated spikes keep the *lowest* reference
        seen: a staircase divergence must come all the way back down to the
        original healthy level, not merely to the previous stair.
        """
        for group in self.param_groups:
            brake = group['brake_factor']
            if brake is None or group['lr'] is not None:
                continue
            group['brake_ceiling'] *= brake
            ref = group['brake_ref']
            group['brake_ref'] = reference if ref is None else min(ref, reference)

    # ------------------------------------------------------------------ #
    # Diagnostics                                                         #
    # ------------------------------------------------------------------ #

    def get_diagnostics(self, debug=False):
        """
        Returns optimizer health metrics.

        Args:
            debug (bool): Include per-group detail. Default False.

        Returns:
            dict with:
                - global_step: steps taken
                - effective_lr: mean effective step scale across groups
                - groups (debug): per-family stats
        """
        d_values = []
        group_stats = []
        steps = 0
        for group in self.param_groups:
            adaptive = group['lr'] is None
            # Reflects what's actually applied to the weights (the D-adaptation
            # estimate times the brake's transient ceiling), not just the raw
            # estimate, so a user watching this number sees the true step size.
            d_eff = group['d'] * group['brake_ceiling'] if adaptive else group['lr']
            d_values.append(d_eff)
            steps = max(steps, group['k'])
            if debug:
                group_stats.append({
                    'group_name': group.get('group_name', 'default'),
                    'param_count': sum(p.numel() for p in group['params']),
                    'adaptive': adaptive,
                    'effective_lr': d_eff,
                    'd_max': group['d_max'],
                    'brake_ceiling': group['brake_ceiling'],
                    'brake_ref': group['brake_ref'],
                    'weight_decay': group['weight_decay'],
                })

        diag = {
            'global_step': steps,
            'effective_lr': sum(d_values) / max(len(d_values), 1),
        }
        if debug:
            diag['groups'] = group_stats
        return diag
