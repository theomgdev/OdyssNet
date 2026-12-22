import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from typing import cast

from .attention import TemporalAttention
from .plasticity import PlasticTrace

class OdyssNet(nn.Module):
    def __init__(self, num_neurons, input_ids, output_ids, pulse_mode=True, dropout_rate=0.0, device='cpu', weight_init=None, activation=None, gradient_checkpointing=False, vocab_size=None, vocab_mode='hybrid', tie_embeddings=False, gate=None, hebb_type=None, hebb_res='neuron', attn_heads=None, attn_head_dim=None, attn_kv_heads=1, attn_window=256, attn_rope=True, attn_qk_norm=True, attn_dropout=0.0, attn_write='token', attn_read='step', density=None, debug=False):
        super(OdyssNet, self).__init__()
        
        # Auto-size to unique input+output IDs
        if num_neurons == -1:
            unique_ids = set(input_ids) | set(output_ids)
            if len(unique_ids) > 0:
                max_id = max(unique_ids)
                num_neurons = max_id + 1

                difference = num_neurons - len(unique_ids)
                if difference > 0:
                    print(f"OdyssNet Auto-Sizing: Sparse IDs detected. Created {num_neurons} neurons (covering Max ID {max_id}). Unconnected neurons: {difference}")
            else:
                num_neurons = 0
        
        for name, ids in (("input_ids", input_ids), ("output_ids", output_ids)):
            if any(not 0 <= i < num_neurons for i in ids):
                raise ValueError(f"{name} must lie in [0, {num_neurons}), got {list(ids)}")
        if vocab_mode not in ('hybrid', 'discrete', 'continuous'):
            raise ValueError(f"vocab_mode must be 'hybrid', 'discrete' or 'continuous', got {vocab_mode!r}")

        self.num_neurons = num_neurons
        self.debug = debug
        if debug:
            torch.autograd.set_detect_anomaly(True)

        self.input_ids = input_ids
        self.output_ids = output_ids
        
        # Vocab / Projection Mode
        self.vocab_size = vocab_size
        self.embed = None
        self.proj = None
        self.output_decoder = None

        if vocab_size is not None:
            # Parse Asymmetric Vocab Size
            if isinstance(vocab_size, (list, tuple)):
                v_in, v_out = vocab_size
            else:
                v_in = vocab_size
                v_out = vocab_size

            # Output Decoder (Neurons -> Vocab)
            # Enabled if v_out > 0
            if v_out > 0:
                self.output_decoder = nn.Linear(len(output_ids), v_out, bias=False).to(device)
            
            # Input Projection (Vocab -> Neurons)
            # Enabled if v_in > 0
            if v_in > 0:
                target_dim = len(input_ids)
                
                if vocab_mode in ['hybrid', 'discrete']:
                    self.embed = nn.Embedding(v_in, target_dim).to(device)
                    
                if vocab_mode in ['hybrid', 'continuous']:
                    self.proj = nn.Linear(v_in, target_dim, bias=False).to(device)

            # Weight Tying (Embeddings -> Decoder)
            if tie_embeddings and (v_in == v_out) and (len(input_ids) == len(output_ids)):
                if self.embed is not None and self.output_decoder is not None:
                    self.output_decoder.weight = self.embed.weight
                elif self.proj is not None and self.embed is None:
                    print("WARNING: Weight tying is not supported for 'continuous' (Linear) vocab_mode due to transposed dimensions.")

        # Buffers for fast indexing
        self.register_buffer('input_pos', torch.tensor(input_ids, dtype=torch.long, device=device))
        self.register_buffer('output_pos', torch.tensor(output_ids, dtype=torch.long, device=device))
        
        # Scaling Parameters (Input/Output)
        self.input_scale = nn.Parameter(torch.full((len(input_ids),), 1.0, device=device))
        self.output_scale = nn.Parameter(torch.full((len(output_ids),), 1.0, device=device))
        
        self.pulse_mode = pulse_mode
        self.gradient_checkpointing = gradient_checkpointing
        
        # Parse configurable component settings
        weight_init = self._normalize_weight_init(weight_init)
        activation = self._normalize_activation(activation)
        gate = self._normalize_gate(gate)

        (self.enc_dec_weight_init, self.core_weight_init, self.mem_weight_init,
         self.gate_weight_init, self.attn_weight_init) = weight_init
        self.weight_init_strategy = self.core_weight_init

        self.enc_dec_act = self._build_activation(activation[0])
        self.act = self._build_activation(activation[1])
        self.mem_act = self._build_activation(activation[2])

        self.enc_dec_gate_act = self._build_gate_activation(gate[0])
        self.core_gate_act = self._build_gate_activation(gate[1])
        self.mem_gate_act = self._build_gate_activation(gate[2])
        
        # Weight Matrix (N x N)
        self.W = nn.Parameter(torch.empty(num_neurons, num_neurons, device=device))

        # Learnable gate parameters (enabled only for non-'none' gate entries)
        self.input_gate = self._create_gate_parameter(len(input_ids), self.enc_dec_gate_act, device)
        self.output_gate = self._create_gate_parameter(len(output_ids), self.enc_dec_gate_act, device)
        self.core_gate = self._create_gate_parameter(num_neurons, self.core_gate_act, device)
        self.memory_gate = self._create_gate_parameter(num_neurons, self.mem_gate_act, device)

        if attn_write not in ("token", "step"):
            raise ValueError(f"attn_write must be 'token' or 'step', got {attn_write!r}")
        if attn_read not in ("token", "step"):
            raise ValueError(f"attn_read must be 'token' or 'step', got {attn_read!r}")
        self.attn_write = attn_write
        self.attn_read = attn_read
        self.attn = None

        self._init_weights()
        
        # Memory Feedback (Neuron self-connections). The memory gate starts
        # closed, so a neuron earns the right to hold its own state only once
        # the core has learned something worth holding — W already carries
        # memory across steps, and an open latch before then is a shortcut
        # around learning.
        self.memory_feedback = nn.Parameter(torch.empty(num_neurons, device=device))
        with torch.no_grad():
            self._apply_init(self.memory_feedback, self.mem_weight_init)
            self.W.fill_diagonal_(0.0)

        # Connectivity (optional): `density` is the expected share of the
        # N(N-1) synapses that exist. An absent synapse is held at zero the
        # way the diagonal is: by the grad hook, ChaosGrad and the trainer.
        if density is not None and not 0.0 < density <= 1.0:
            raise ValueError(f"density must be in (0, 1], got {density}")
        sparse = density is not None and density < 1.0
        if sparse and hebb_type is not None:
            raise ValueError("a sparse core cannot be plastic: the Hebbian trace is dense")
        self.register_buffer('W_mask', self._draw_mask(num_neurons, density) if sparse else None)
        if self.W_mask is not None:
            with torch.no_grad():
                self._sparsify(self.W)
        self._hook_core()

        # Temporal attention (optional); `attn_heads=None` builds nothing.
        # Must stay after the core's init: constructing it earlier consumes RNG
        # the core would have drawn, and the same seed stops giving the same W.
        if attn_heads:
            self.attn = TemporalAttention(
                num_neurons,
                heads=attn_heads,
                head_dim=attn_head_dim,
                kv_heads=attn_kv_heads,
                window=attn_window,
                rope=attn_rope,
                rope_theta=10000.0,
                qk_norm=attn_qk_norm,
                dropout=attn_dropout,
                device=device,
            )
            with torch.no_grad():
                # Query/key/value only; `o_proj` keeps its zeros.
                self._apply_init(self.attn.q_proj.weight, self.attn_weight_init)
                self._apply_init(self.attn.k_proj.weight, self.attn_weight_init)
                self._apply_init(self.attn.v_proj.weight, self.attn_weight_init)

        # Hebbian plasticity (optional). Factors and decays are raw logits:
        # sigmoid(-3.0) ~ 0.047 influence, sigmoid(2.2) ~ 0.900 retention.
        if hebb_type not in (None, "temporal", "spatial", "both"):
            raise ValueError(f"hebb_type must be None, 'temporal', 'spatial', or 'both', got {hebb_type!r}")
        if hebb_res not in ("global", "neuron"):
            raise ValueError(f"hebb_res must be 'global' or 'neuron', got {hebb_res!r}")

        self.hebb_type = hebb_type
        self.hebb_res = hebb_res

        # The plastic contribution is normalized and passed through a
        # zero-initialized gain before it reaches W: the factor selects which
        # synapses are plastic, the gain sets how much. The zero start keeps
        # plasticity inert until training moves it.
        self.hebb_norm = None

        self.t_hebb_factor = None
        self.t_hebb_decay  = None
        self.s_hebb_factor = None
        self.s_hebb_decay  = None

        if hebb_type is not None:
            def _create_hebb_params():
                if hebb_res == "global":
                    factor = nn.Parameter(torch.full((), -3.0, device=device))
                    decay  = nn.Parameter(torch.full((),  2.2, device=device))
                else:
                    factor = nn.Parameter(torch.full((num_neurons,), -3.0, device=device))
                    decay  = nn.Parameter(torch.full((num_neurons,),  2.2, device=device))
                return factor, decay

            if hebb_type in ("temporal", "both"):
                self.t_hebb_factor, self.t_hebb_decay = _create_hebb_params()
                self.register_buffer('t_hebb_state_W',   torch.zeros(num_neurons, num_neurons, device=device))
                self.register_buffer('t_hebb_state_mem', torch.zeros(num_neurons, device=device))

            if hebb_type in ("spatial", "both"):
                self.s_hebb_factor, self.s_hebb_decay = _create_hebb_params()
                self.register_buffer('s_hebb_state_W',   torch.zeros(num_neurons, num_neurons, device=device))
                self.register_buffer('s_hebb_state_mem', torch.zeros(num_neurons, device=device))

            self.hebb_norm = nn.RMSNorm(num_neurons).to(device)
            nn.init.zeros_(self.hebb_norm.weight)

        # Bias Vector
        self.B = nn.Parameter(torch.zeros(num_neurons, device=device))

        # Norm
        self.norm = nn.RMSNorm(num_neurons).to(device)
        
        self.drop = nn.Dropout(p=dropout_rate)

        # Internal State (hidden state h_t)
        self.state = torch.zeros(1, num_neurons, device=device)
        
    def _dbg(self, tensor, label):
        # Callers must guard with `if self.debug:` as well. Python builds the
        # f-string label before the call, so an internal check alone would still
        # pay for every label on every step when debug=False.
        if self.debug and not torch.isfinite(tensor).all():
            n_nan = tensor.isnan().sum().item()
            n_inf = tensor.isinf().sum().item()
            raise RuntimeError(
                f"NaN/Inf — {label} | "
                f"nan={n_nan} inf={n_inf} shape={list(tensor.shape)} dtype={tensor.dtype}"
            )

    def _build_activation(self, name):
        if name is None:
            return nn.Identity()

        key = name.lower() if isinstance(name, str) else name
        if key == 'none' or key == 'identity':
            return nn.Identity()
        elif key == 'tanh':
            return nn.Tanh()
        elif key == 'relu':
            return nn.ReLU()
        elif key == 'leaky_relu':
            return nn.LeakyReLU()
        elif key == 'sigmoid':
            return nn.Sigmoid()
        elif key == 'gelu':
            return nn.GELU()
        elif key == 'gelu_tanh':
            return nn.GELU(approximate='tanh')
        elif key == 'silu':
             return nn.SiLU()
        else:
             raise ValueError(f"Unknown activation function: {name}")

    def _normalize_component_list(self, value, defaults, name):
        if value is None:
            return defaults.copy()

        if isinstance(value, (list, tuple)):
            values = list(value)
            if len(values) == 0:
                raise ValueError(f"{name} list cannot be empty")
            if len(values) > len(defaults):
                raise ValueError(f"{name} list supports at most {len(defaults)} items, got {len(values)}")

            normalized = defaults.copy()
            normalized[:len(values)] = values
            return normalized

        raise TypeError(f"{name} must be None, str, list, or tuple")

    def _normalize_weight_init(self, weight_init):
        # [encoder/decoder, core, memory, gates, attention]. Attention is last
        # so shorter lists keep their meaning.
        defaults = ['quiet', 'resonant', 'quiet', 'zero', 'quiet']
        if weight_init is None:
            return defaults.copy()

        if isinstance(weight_init, str):
            enc_dec = 'quiet' if weight_init == 'resonant' else weight_init
            return [enc_dec, weight_init, 'quiet', 'zero', enc_dec]

        return self._normalize_component_list(weight_init, defaults, 'weight_init')

    def _normalize_activation(self, activation):
        defaults = ['none', 'tanh', 'tanh', 'none']
        if activation is None:
            return defaults.copy()

        if isinstance(activation, str):
            normalized = defaults.copy()
            normalized[1] = activation
            return normalized

        return self._normalize_component_list(activation, defaults, 'activation')

    def _normalize_gate(self, gate):
        defaults = ['none', 'none', 'identity']
        if gate is None:
            return defaults.copy()

        if isinstance(gate, str):
            return [gate, gate, gate]

        return self._normalize_component_list(gate, defaults, 'gate')

    def _build_gate_activation(self, gate_name):
        if gate_name is None:
            return None
        if not isinstance(gate_name, str):
            raise TypeError(f"gate entries must be strings or None, got {type(gate_name).__name__}")

        if gate_name.lower() == 'none':
            return None

        return self._build_activation(gate_name)

    def _create_gate_parameter(self, dim, gate_act, device):
        if gate_act is None:
            return None
        return nn.Parameter(torch.empty(dim, device=device))

    def _get_input_scale(self, dtype):
        input_scale = self.input_scale.to(dtype)
        if self.enc_dec_gate_act is not None and self.input_gate is not None:
            input_scale = input_scale * self.enc_dec_gate_act(self.input_gate.to(dtype))
        return input_scale

    def _index_input(self, tokens, input_pos, dtype):
        """
        Dense `(B, len(input_ids))` injection for one step of index input.

        `-1` is no input. Tokens are local indices into `input_ids` when every
        valid token is one, and explicit neuron IDs otherwise, with IDs outside
        `input_ids` dropped — decided per step on the device, so a step costs
        no host sync where the earlier boolean-mask form paid up to three.
        """
        width = input_pos.numel()
        lut = torch.full((self.num_neurons,), -1, dtype=torch.long,
                         device=tokens.device)
        lut[input_pos] = torch.arange(width, device=tokens.device)
        tokens = tokens.long()
        valid = tokens != -1
        local_mode = (((tokens >= 0) & (tokens < width)) | ~valid).all()
        is_id = (tokens >= 0) & (tokens < self.num_neurons)
        by_id = torch.where(is_id, lut[tokens.clamp(0, self.num_neurons - 1)], -1)
        local = torch.where(local_mode, tokens, by_id)
        keep = valid & (local >= 0) & (local < width)
        hot = F.one_hot(local.clamp(0, width - 1), width).to(dtype)
        return hot * keep.unsqueeze(1).to(dtype) * self._get_input_scale(dtype)

    def _get_output_scale(self, dtype):
        output_scale = self.output_scale.to(dtype)
        if self.enc_dec_gate_act is not None and self.output_gate is not None:
            output_scale = output_scale * self.enc_dec_gate_act(self.output_gate.to(dtype))
        return output_scale

    def _init_weights(self):
        self._apply_init(self.W, self.core_weight_init)
        
        if self.embed is not None:
            self._apply_init(self.embed.weight, self.enc_dec_weight_init)
        if self.proj is not None:
            self._apply_init(self.proj.weight, self.enc_dec_weight_init)
        if self.output_decoder is not None:
            self._apply_init(self.output_decoder.weight, self.enc_dec_weight_init)
        if self.input_gate is not None:
            self._apply_init(self.input_gate, self.gate_weight_init)
        if self.output_gate is not None:
            self._apply_init(self.output_gate, self.gate_weight_init)
        if self.core_gate is not None:
            self._apply_init(self.core_gate, self.gate_weight_init)
        if self.memory_gate is not None:
            self._apply_init(self.memory_gate, self.gate_weight_init)

    def _apply_init(self, tensor, strategy):
        """
        Applies requested weight initialization strategy to a specific tensor.
        """
        with torch.no_grad():
            if strategy == 'quiet':
                nn.init.normal_(tensor, mean=0.0, std=0.02)
            elif strategy == 'micro_quiet':
                nn.init.normal_(tensor, mean=0.0, std=1e-6)
            elif strategy == 'micro_quiet_warm':
                nn.init.normal_(tensor, mean=0.0, std=1e-3)
            elif strategy == 'classic':
                nn.init.normal_(tensor)
            elif strategy == 'xavier_uniform':
                nn.init.xavier_uniform_(tensor)
            elif strategy == 'xavier_normal':
                nn.init.xavier_normal_(tensor)
            elif strategy == 'kaiming_uniform':
                nn.init.kaiming_uniform_(tensor, mode='fan_in', nonlinearity='relu')
            elif strategy == 'kaiming_normal':
                nn.init.kaiming_normal_(tensor, mode='fan_in', nonlinearity='relu')
            elif strategy == 'orthogonal':
                nn.init.orthogonal_(tensor)
            elif strategy == 'sparse':
                nn.init.sparse_(tensor, sparsity=0.9, std=0.02)
            elif strategy == 'zero':
                nn.init.zeros_(tensor)
            elif strategy == 'one':
                nn.init.ones_(tensor)
            elif strategy == 'resonant':
                shape = tensor.shape
                
                signs = torch.randint(0, 2, shape, device=tensor.device).float() * 2.0 - 1.0
                noise = torch.randn(shape, device=tensor.device) * 0.02
                tensor.copy_(signs + noise)
                
                if hasattr(self, 'W') and tensor is self.W and tensor.ndim == 2:
                    tensor.fill_diagonal_(0.0)
                
                if tensor.ndim >= 2:
                    mat = tensor.view(tensor.shape[0], -1)
                    try:
                        sigma_max = torch.linalg.matrix_norm(mat, ord=2)
                        if sigma_max > 1e-8:
                            tensor.div_(sigma_max)
                    except (RuntimeError, ValueError) as e:
                        # Fallback to Marchenko-Pastur spectral norm estimate if SVD fails
                        import warnings
                        warnings.warn(f"Spectral norm computation failed: {e}. Falling back to Frobenius-based spectral estimate.")
                        frob = tensor.norm()
                        if frob > 1e-8:
                            m, n = mat.shape
                            est_sigma = (frob / (m * n) ** 0.5) * (m ** 0.5 + n ** 0.5)
                            est_sigma = torch.minimum(frob, est_sigma)
                            tensor.div_(est_sigma)
            elif strategy == 'uniform':
                nn.init.uniform_(tensor, -0.1, 0.1)
            else:
                raise ValueError(f"Unknown weight init strategy: {strategy!r}")

    @property
    def density(self):
        """Share of the N(N-1) possible synapses that exist; `None` if dense."""
        if self.W_mask is None:
            return None
        n = self.W_mask.shape[0]
        return float(self.W_mask.sum()) / max(n * (n - 1), 1)

    def _draw_mask(self, n, density):
        """`(n, n)` connectivity at `density`, without self-connections.

        Drawn on the CPU under a forked RNG, so it takes nothing from the
        stream the weights come from: a sparse core at a seed is the dense
        one, masked, and whatever is built after it is unchanged.
        """
        with torch.random.fork_rng(devices=[]):
            mask = torch.rand(n, n) < density
        return mask.fill_diagonal_(False).to(self.device)

    def _sparsify(self, tensor):
        # Survivors scaled by 1/sqrt(density) keep a neuron's summed input at
        # the variance a dense core gives it; unscaled, a sparse core starts
        # quieter and a comparison measures the init, not the connectivity.
        tensor.mul_(self.W_mask).div_(self.density ** 0.5)

    def _hook_core(self):
        # Read through the module, so the mask follows `.to()` and growth.
        def _mask_grad(grad):
            if self.W_mask is None:
                return grad.clone().fill_diagonal_(0.0)
            return grad * self.W_mask
        self.W.register_hook(_mask_grad)

    def regenerate_weak_weights(self, threshold=0.01, percentage=None):
        with torch.no_grad():
            current_threshold = threshold
            if percentage is not None:
                live = self.W if self.W_mask is None else self.W[self.W_mask]
                current_threshold = torch.quantile(torch.abs(live), percentage).item()

            fresh_W = torch.empty_like(self.W)
            self._apply_init(fresh_W, self.weight_init_strategy)
            
            weak_mask = torch.abs(self.W) < current_threshold
            weak_mask.fill_diagonal_(False)
            if self.W_mask is not None:
                # Only existing synapses are revived, at the sparse scale.
                weak_mask &= self.W_mask
                self._sparsify(fresh_W)
            
            count = weak_mask.sum().item()
            if count > 0:
                self.W.data[weak_mask] = fresh_W[weak_mask]
                # Revived synapses must start with a clean Hebbian state —
                # stale correlations from dead pathways would corrupt plasticity.
                if self.hebb_type is not None:
                    if self.hebb_type in ("temporal", "both"):
                        self.t_hebb_state_W[weak_mask] = 0.0
                    if self.hebb_type in ("spatial", "both"):
                        self.s_hebb_state_W[weak_mask] = 0.0

            total_revived = count
            total_params = self.get_num_params()
            
            return total_revived, total_params
            
    def get_num_params(self):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        # Absent synapses (the diagonal, and whatever a mask removes) are not
        # parameters, but they only count against the total while W itself
        # is being trained.
        if hasattr(self, 'W') and self.W.requires_grad:
            total -= self.W.shape[0] if self.W_mask is None else int((~self.W_mask).sum())
        return total

    def compile(self):
        """
        Compiles the model using PyTorch 2.0 torch.compile for faster execution.
        Returns the compiled model (in-place modification where possible).
        """
        if hasattr(torch, 'compile'):
            try:
                # Use 'inductor' backend
                compiled_model = torch.compile(self)
                
                # FORCE DRY RUN to catch lazy errors now
                print("OdyssNet: Performing dry run to verify compilation...")
                if self.vocab_size is not None:
                    if self.embed is not None:
                        dummy_input = torch.zeros(1, 1, dtype=torch.long, device=self.device)
                    elif self.proj is not None:
                        dummy_input = torch.zeros(1, 1, self.proj.in_features, dtype=self.W.dtype, device=self.device)
                    else:
                        dummy_input = torch.zeros(1, self.num_neurons, device=self.device)
                else:
                    dummy_input = torch.zeros(1, self.num_neurons, device=self.device)
                with torch.no_grad():
                    compiled_model(dummy_input, steps=1)
                print("OdyssNet: Compilation successful!")
                return compiled_model
            except Exception as e:
                print(f"OdyssNet: Compilation failed ({e}). Fallback to eager execution.")
                return self
        else:
            print("OdyssNet: torch.compile not found. Skipping compilation.")
            return self

    @torch._dynamo.disable
    def _forward_eager(self, x_input, steps, current_state, return_sequence,
                       x_extra=None):
        return type(self).forward(self, x_input, steps, current_state,
                                  return_sequence, x_extra)

    def forward(self, x_input, steps=1, current_state=None, return_sequence=True,
                x_extra=None):
        """
        Runs the dynamic system for `steps` timesteps.

        `x_extra` (vocab mode only), shaped `(B, Seq, len(input_ids))`, is
        added to each token's embedded vector before the encoder activation
        and input scaling: the channel a knowledge table reads through.
        """
        if (self.attn is not None and torch.compiler.is_compiling()
                and not torch.is_grad_enabled()):
            # Without grad, attention keeps its cache in a ring indexed by
            # integers that move on every write, which a traced graph can
            # only follow by breaking inside the step loop; Dynamo then gives
            # up on this whole function, training graphs included. Leaving
            # here, before the loop, keeps the training graph intact.
            return self._forward_eager(x_input, steps, current_state,
                                       return_sequence, x_extra)
        if current_state is None:
            batch_sz = x_input.shape[0] if x_input is not None else 1
            if self.state.shape[0] != batch_sz:
                self.reset_state(batch_size=batch_sz)
            current_state = self.state
        else:
            batch_sz = current_state.shape[0]
        
        if current_state.device != self.device:
            current_state = current_state.to(self.device)

        h_t = current_state
        outputs = [] if return_sequence else None
        input_pos = cast(torch.Tensor, self.input_pos)
        output_pos = cast(torch.Tensor, self.output_pos)

        def _single_step(h_t_in, t_idx, x_input_info, attn_segments=(), attn_pos=0,
                         hebb_signal=None, hebb_mem_contrib=None):
            # hebb_signal:      (B, N) or None — `h @ trace`, handed over by the
            #                   trace rather than added to W as a matrix.
            # hebb_mem_contrib: (B, N) or None — added to memory_feedback.
            # attn_segments:    KV cache view, passed in rather than read from
            #                   self.attn so gradient checkpointing recomputes
            #                   this step against the cache it originally saw.
            signal = h_t_in @ self.W + self.B
            if hebb_signal is not None:
                signal = signal + hebb_signal.to(signal.dtype)
            if self.debug: self._dbg(signal, f"signal/linear (step {t_idx})")

            if self.core_gate_act is not None and self.core_gate is not None:
                core_gate = self.core_gate_act(self.core_gate.to(signal.dtype))
                signal = signal * core_gate.unsqueeze(0)

            mem_weights = self.memory_feedback if hebb_mem_contrib is None else self.memory_feedback + hebb_mem_contrib
            feedback = h_t_in * mem_weights
            feedback = self.mem_act(feedback)
            if self.debug: self._dbg(feedback, f"memory_feedback (step {t_idx})")

            if self.mem_gate_act is not None and self.memory_gate is not None:
                memory_gate = self.mem_gate_act(self.memory_gate.to(feedback.dtype))
                feedback = feedback * memory_gate.unsqueeze(0)

            signal = signal + feedback
            if self.debug: self._dbg(signal, f"signal+feedback (step {t_idx})")

            # Added to the pre-activation signal like any other input, so the
            # step's activation and RMSNorm still bound what leaves it.
            if self.attn is not None and attn_segments:
                attn_out = self.attn.attend(h_t_in, attn_segments, attn_pos)
                if attn_out is not None:
                    signal = signal + attn_out.to(signal.dtype)
                    if self.debug: self._dbg(signal, f"signal+attention (step {t_idx})")

            if x_input_info is not None:
                if isinstance(x_input_info, tuple):
                    if len(x_input_info) == 2 and x_input_info[0] is True:
                        # Out-of-place sparse injection for graph compiler compatibility
                        sparse_vec = cast(torch.Tensor, x_input_info[1])
                        signal = signal.index_add(1, input_pos, sparse_vec.to(signal.dtype))
                else:
                    # Legacy Dense Injection
                    signal = signal + x_input_info

            if self.debug: self._dbg(signal, f"signal/pre-activation (step {t_idx})")
            activated = self.act(signal)
            if self.debug: self._dbg(activated, f"activated/{self.act.__class__.__name__} (step {t_idx})")

            # Dropout & StepNorm
            out = self.norm(self.drop(activated))
            if self.debug: self._dbg(out, f"step_norm output (step {t_idx})")
            return out

        def _plastic_step(h_t_in, local_mem, t_idx, x_input_info,
                          attn_segments=(), attn_pos=0):
            # The step, with the plastic trace read before it and written after.
            # The trace lives in `PlasticTrace`; the memory path is (B, N) and
            # stays here.
            gain = self.hebb_norm.weight
            cur_mem_raw = (hebb_lr_m * local_mem).sum(0)
            cur_hebb_mem = F.rms_norm(cur_mem_raw, (self.num_neurons,), gain,
                                      self.hebb_norm.eps)
            with torch.amp.autocast(device_type=h_t_in.device.type, enabled=False):
                hebb_signal = trace.read(h_t_in.float())

            # The step is replayable; the trace around it is not, and needs no
            # checkpoint of its own -- its read is already recomputed.
            if self.gradient_checkpointing and self.training:
                h_out = checkpoint.checkpoint(
                    _single_step, h_t_in, t_idx, x_input_info, attn_segments,
                    attn_pos, hebb_signal, cur_hebb_mem, use_reentrant=False)
            else:
                h_out = _single_step(h_t_in, t_idx, x_input_info, attn_segments,
                                     attn_pos, hebb_signal, cur_hebb_mem)

            with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
                h_t_f, h_prev_f = h_out.float(), h_t_in.float()
                if self.hebb_type == "temporal":
                    src = h_prev_f.unsqueeze(0)
                elif self.hebb_type == "spatial":
                    src = h_t_f.unsqueeze(0)
                else:
                    src = torch.stack((h_prev_f, h_t_f))
                trace.write(src, h_t_f)

                mem_eff = self.memory_feedback + cur_hebb_mem
                gate_mem = 1.0 / (1.0 + mem_eff.detach().float().abs())
                corr_mem = gate_mem * (src * h_t_f)
                new_mem = hebb_ret_m * local_mem.detach() + hebb_lr_m * corr_mem
            return h_out, new_mem

        # Thinking Ratio (Temporal Stretching)
        ratio = 1
        max_outputs = steps

        # Determine ratio for sequential inputs
        if x_input is not None:
            is_index_seq = x_input.dtype in [torch.long, torch.int64, torch.int32] and x_input.ndim == 2
            is_dense_seq = x_input.ndim == 3 and not self.pulse_mode

            if (is_index_seq or is_dense_seq) and x_input.shape[1] > 0:
                ratio = max(1, steps // x_input.shape[1])
                max_outputs = x_input.shape[1]

        if self.hebb_type is not None:
            # The live trace is per-example; the persistent buffer holds the
            # batch mean and stays (N, N) for checkpoints and neurogenesis.
            # Memory is steps x B x N^2 per path: one trace crosses every step
            # boundary, and `gradient_checkpointing` recomputes the rest.
            # Temporal and spatial are stacked on a leading path axis so 'both'
            # costs one set of kernels, not two.
            paths = []
            if self.hebb_type in ("temporal", "both"):
                paths.append((self.t_hebb_factor, self.t_hebb_decay,
                              self.t_hebb_state_W, self.t_hebb_state_mem))
            if self.hebb_type in ("spatial", "both"):
                paths.append((self.s_hebb_factor, self.s_hebb_decay,
                              self.s_hebb_state_W, self.s_hebb_state_mem))
            n_paths = len(paths)

            hebb_lr  = torch.sigmoid(torch.stack([p[0] for p in paths]))
            hebb_ret = torch.sigmoid(torch.stack([p[1] for p in paths]))
            local_hebb_mem = (torch.stack([p[3] for p in paths]).detach()
                              .unsqueeze(1).expand(-1, batch_sz, -1).clone())

            # Broadcast shape resolved once rather than per step: the factors
            # index W's presynaptic row, and 'global' is that row broadcast.
            m_view = (n_paths, 1, self.num_neurons if self.hebb_res == "neuron" else 1)
            hebb_lr_m, hebb_ret_m = hebb_lr.reshape(m_view), hebb_ret.reshape(m_view)

            as_rows = lambda v: v.reshape(n_paths, -1).expand(n_paths, self.num_neurons)
            # The trace's constants are contractions, and AMP would put those in
            # half whatever their inputs are. `read` and `write` are covered
            # where they are called.
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                trace = PlasticTrace(
                    lr=as_rows(hebb_lr).float(), ret=as_rows(hebb_ret).float(),
                    carry=torch.stack([p[2] for p in paths]).detach().float(),
                    gain=self.hebb_norm.weight, core=self.W.detach().float(),
                    steps=steps, batch=batch_sz, dtype=torch.float32)

        # Precompute Dense Input/Output Scale Vectors
        input_scale_vec = torch.ones(self.num_neurons, dtype=h_t.dtype, device=self.device)
        if len(input_pos) > 0:
            input_scale_vec[input_pos] = self._get_input_scale(h_t.dtype)
        
        output_scale_vec = torch.ones(self.num_neurons, dtype=h_t.dtype, device=self.device)
        if len(output_pos) > 0:
            output_scale_vec[output_pos] = self._get_output_scale(h_t.dtype)

        # Held across steps for continuous (non-pulse) injection; a local, so
        # the previous call's graph is not kept alive and the model stays
        # deep-copyable.
        cached_input = None

        for t in range(steps):
            # Prepare input for this step
            x_step_info = None

            if x_input is not None:
                # --- VOCAB MODE ---
                if self.vocab_size is not None:
                    # Determine current step index in the input sequence
                    seq_idx = t // ratio
                    is_active_step = (t % ratio == 0) and (seq_idx < x_input.shape[1])

                    if is_active_step:
                        # 1. Component Extraction
                        if x_input.ndim == 2:    # (Batch, Seq) — likely token indices
                            step_in = x_input[:, seq_idx]
                        elif x_input.ndim == 3:  # (Batch, Seq, Feat) — continuous features
                            step_in = x_input[:, seq_idx]
                        else:
                            # Fallback for pulse / single-step input
                            step_in = x_input

                        # 2. Projection (Embed or Linear)
                        vector = None

                        # Discrete (Int/Long) -> Embedding
                        if step_in.dtype in [torch.long, torch.int64, torch.int32]:
                            if self.embed is not None:
                                vector = self.embed(step_in.long())
                            elif self.proj is not None:
                                # Fallback: integer input in continuous mode — cast and project
                                vector = self.proj(step_in.float())

                        # Continuous (Float) -> Linear Projection
                        else:
                            if self.proj is not None:
                                vector = self.proj(step_in)
                            elif self.embed is not None:
                                # Fallback: float input in discrete mode — cast to long
                                vector = self.embed(step_in.long())

                        # 3. Map to Network State
                        if vector is not None:
                            if x_extra is not None:
                                vector = vector + x_extra[:, seq_idx].to(vector.dtype)
                            vector = self.enc_dec_act(vector)
                            vector = vector * self._get_input_scale(vector.dtype)
                            # Sparse tuple payload: (Flag, Data)
                            x_step_info = (True, vector)

                        # Cache input for continuous (non-pulse) persistence across steps
                        if not self.pulse_mode:
                            cached_input = x_step_info

                    # Re-use cached input for non-active steps in continuous mode
                    if not self.pulse_mode and x_step_info is None:
                        x_step_info = cached_input

                # --- LEGACY DIRECT MODE ---
                else:
                    # Handle Index-Based Input (VRAM Efficient)
                    if x_input.dtype in [torch.long, torch.int64, torch.int32]:
                        if x_input.ndim == 2:
                            if t % ratio == 0 and (t // ratio) < x_input.shape[1]:
                                x_step_info = (True, self._index_input(
                                    x_input[:, t // ratio], input_pos, h_t.dtype))

                    elif x_input.ndim == 3:
                        # Sequential Input: (Batch, MultiSteps, Neurons)
                        if t % ratio == 0 and (t // ratio) < x_input.shape[1]:
                            x_step_info = x_input[:, t // ratio, :] * input_scale_vec

                    elif self.pulse_mode:
                        if t == 0:
                            x_step_info = x_input * input_scale_vec
                    else:
                        # Continuous mode: cache on first step, reuse for all subsequent steps
                        if t == 0:
                            cached_input = x_input * input_scale_vec
                        x_step_info = cached_input


            if self.attn is not None and (self.attn_read == 'step' or t % ratio == 0):
                attn_segments, attn_pos = self.attn.cache_view()
            else:
                attn_segments, attn_pos = (), 0

            if self.hebb_type is not None:
                h_t, local_hebb_mem = _plastic_step(
                    h_t, local_hebb_mem, t, x_step_info, attn_segments, attn_pos)
            elif self.gradient_checkpointing and self.training:
                # `t` stays a plain int: use_reentrant=False accepts non-tensor
                # arguments, and torch.tensor(t) would allocate once per step.
                h_t = checkpoint.checkpoint(
                    _single_step, h_t, t, x_step_info, attn_segments, attn_pos,
                    use_reentrant=False,
                )
            else:
                h_t = _single_step(h_t, t, x_step_info, attn_segments, attn_pos)

            # Written after the step, so an entry summarizes everything up to
            # and including it. Outside `_single_step` so gradient
            # checkpointing's recompute cannot append twice.
            if self.attn is not None and (self.attn_write == 'step'
                                          or (t + 1) % ratio == 0):
                self.attn.write(h_t)

            # Smart Output Collection
            if return_sequence and (t + 1) % ratio == 0 and len(outputs) < max_outputs:
                outputs.append(h_t)

        with torch.no_grad():
            self.state = h_t.detach()
            if self.attn is not None:
                # Same contract as the hidden state: this call's writes stay
                # differentiable, the carry is a constant. Truncation to
                # `attn_window` happens here.
                self.attn.detach_cache()
            if self.hebb_type is not None:
                # Back out of the stacked path axis into the per-mechanism
                # buffers; the batch mean is what survives the call.
                with torch.amp.autocast(device_type=h_t.device.type, enabled=False):
                    carry_W = trace.finish()
                carry_mem = local_hebb_mem.detach().mean(dim=1)
                path = 0
                if self.hebb_type in ("temporal", "both"):
                    self.t_hebb_state_W.copy_(carry_W[path])
                    self.t_hebb_state_mem.copy_(carry_mem[path])
                    path += 1
                if self.hebb_type in ("spatial", "both"):
                    self.s_hebb_state_W.copy_(carry_W[path])
                    self.s_hebb_state_mem.copy_(carry_mem[path])

        # Apply Output Scaling
        if return_sequence:
            if not outputs:
                stacked_outputs = h_t.unsqueeze(1)[:, :0, :]
            else:
                stacked_outputs = torch.stack(outputs, dim=1)
        else:
            # Avoid allocating (B, T, N) when only the final state is needed.
            stacked_outputs = h_t.unsqueeze(1)
            
        # Vocab Decoding
        if self.output_decoder is not None:
            # Slice output neurons before scaling: identical result
            # (output_scale_vec is 1.0 elsewhere) without a multiply over the
            # full (B, T, N) tensor, the largest allocation on long sequences.
            out_activity = stacked_outputs[:, :, output_pos] * self._get_output_scale(stacked_outputs.dtype)
            # Project to Vocab
            # Shape: (Batch, Steps, OutNeurons) -> (Batch, Steps, Vocab)
            decoded = self.output_decoder(out_activity)
            decoded = self.enc_dec_act(decoded)
            return decoded, h_t

        return stacked_outputs * output_scale_vec.unsqueeze(0).unsqueeze(0), h_t

    def reset_state(self, batch_size=1):
        self.state = torch.zeros(batch_size, self.num_neurons, device=self.device)
        if self.attn is not None:
            self.attn.reset()
        if self.hebb_type is not None:
            if self.hebb_type in ("temporal", "both"):
                self.t_hebb_state_W.zero_()
                self.t_hebb_state_mem.zero_()
            if self.hebb_type in ("spatial", "both"):
                self.s_hebb_state_W.zero_()
                self.s_hebb_state_mem.zero_()

    def reset_rows(self, mask):
        """
        Zero the hidden state — and the attention history — of selected batch
        rows, leaving the rest of the batch running.

        `mask` is a boolean `(B,)` tensor. Staggered cold starts need this: a
        stream carried indefinitely never shows the network a zero state.
        State and cache are dropped together — resetting one without the other
        leaves the row neither warm nor cold.
        """
        mask = torch.as_tensor(mask, device=self.state.device).reshape(-1).bool()
        if mask.shape[0] != self.state.shape[0]:
            raise ValueError(
                f"reset_rows expects a mask of {self.state.shape[0]} rows, "
                f"got {mask.shape[0]}"
            )
        if not bool(mask.any()):
            return
        self.state = self.state.masked_fill(mask.unsqueeze(1), 0.0)
        if self.attn is not None:
            self.attn.drop_rows(mask)

    def detach_state(self):
        """
        Detaches the internal state from the computational graph.
        Useful for Truncated BPTT.
        """
        self.state = self.state.detach()
        if self.attn is not None:
            self.attn.detach_cache()

    @property
    def device(self):
        return self.W.device
