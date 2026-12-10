"""
The vault attached to a core: `recall()` before a call, `commit()` after.

Nothing in `odyssnet/core/` changes. The pieces this needs are already
exposed — `forward(current_state=...)` takes a state and returns the final
one, detaching what it keeps, which is exactly how chunked `keep_state=True`
training already crosses call boundaries.

Granularity is therefore **per call**, not per step. That is a judgment worth
naming: a per-step hook would need a Python callback inside `_single_step`, and
that loop is kernel-launch-bound at every size measured on this architecture,
so paying a callback per step to buy finer addressing is a trade with evidence
on one side only. `stride` splits a call into sub-chunks for a caller who wants
to measure the other side; the core is untouched either way.
"""

import numpy as np
import torch
import torch.nn as nn

from .bridge import AttentionSegmentBridge, build_bridge
from .index import StateIndex, StateRouter
from .telemetry import VaultTelemetry
from .tiers import TierBudget, TieredStateStore


class StateVault(nn.Module):
    """
    Tiered store + content-addressable index + bridge, as one module.

    Args:
        dim (int): State width — the core's neuron count.
        root (str, optional): Directory for the L3 shards. `None` keeps the
            vault entirely in memory.
        key_dim (int, optional): Routing signature width. Defaults to
            `max(8, dim // 8)`.
        budget (TierBudget, optional): Byte ceilings for L1 and L2.
        top_k (int): States recalled per query.
        write_threshold (float): Novelty a state must clear to be stored as a
            new entry. Below it the resonant entry is merged into instead.
        merge_alpha (float): EMA weight of the live state in a merge.
        bridge (str): `'auto'`, `'attention'` or `'gated'`.
        attention: The core's `TemporalAttention`, for the attention bridge.
        codec (str): On-disk payload codec.
        device: Compute device.
    """

    def __init__(self, dim, root=None, key_dim=None, budget=None, top_k=8,
                 write_threshold=0.25, merge_alpha=0.1, bridge='auto',
                 attention=None, codec='fp32', shard_capacity=4096,
                 bridge_rank=None, temperature=1.0, seed=1337, device='cpu',
                 io_workers=1, verify_reads=False):
        super().__init__()
        if not 0.0 <= write_threshold <= 2.0:
            raise ValueError(
                f"write_threshold is a cosine distance in [0, 2], got {write_threshold}")
        if not 0.0 < merge_alpha <= 1.0:
            raise ValueError(f"merge_alpha must be in (0, 1], got {merge_alpha}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        self.dim = int(dim)
        self.top_k = int(top_k)
        self.write_threshold = float(write_threshold)
        self.merge_alpha = float(merge_alpha)

        router = StateRouter(self.dim, key_dim, seed=seed, device=device)
        self.store = TieredStateStore(
            self.dim, router.key_dim, root=root,
            budget=budget or TierBudget(dim=self.dim, key_dim=router.key_dim),
            device=device, codec=codec, shard_capacity=shard_capacity,
            io_workers=io_workers, verify_reads=verify_reads)
        self.index = StateIndex(self.store, router=router)
        # Registered so the frozen projection travels with a checkpoint: a
        # store read back by a differently-projected router is unaddressable.
        self.router = router

        self.bridge = build_bridge(bridge, self.dim, attention=attention,
                                   rank=bridge_rank, temperature=temperature,
                                   device=device)
        self.bridge_kind = ('attention' if isinstance(self.bridge, AttentionSegmentBridge)
                            else 'gated')
        if self.bridge_kind == 'gated':
            # A module, so its parameters are the vault's and reach the
            # optimizer through the model that holds it.
            self.add_module('fusion', self.bridge)

        self.telemetry = VaultTelemetry()
        self._prefetch = None

    # -- recall ------------------------------------------------------------- #

    def query_keys(self, states):
        return self.index.key_of(states)

    def recall(self, states, tag=None, k=None):
        """
        Resonant states for each row of `(B, N)`.

        Returns `(recalled, scores)` shaped `(B, k, N)` and `(B, k)`. A row
        with nothing to recall comes back zero-valued with `-inf` scores, which
        both bridges read as a miss.

        L1 is searched off its own slab and L3 through the index; the two are
        merged by score, so the caller never learns which tier answered.
        """
        k = self.top_k if k is None else int(k)
        keys = self.query_keys(states)
        rows = states.shape[0]
        device = self.store.device

        values = torch.zeros(rows, 0, self.dim, device=device)
        scores = torch.zeros(rows, 0, device=device)
        hot = cold_n = 0

        hot_scores, hot_slots = self.index.search_l1(keys, k, tag=tag)
        if hot_slots.numel():
            values = self.store.l1.values[hot_slots]
            scores = hot_scores
            self.store.l1.touch(hot_slots.reshape(-1), self.store.tick())
            hot = int(hot_slots.numel())
            self.store.stats['l1_hits'] += hot

        if self.store.l3 is not None and self.store.l3.count:
            cold = self._recall_cold(keys, k, tag)
            if cold is not None:
                cold_values, cold_scores = cold
                values = torch.cat((values, cold_values), dim=1)
                scores = torch.cat((scores, cold_scores), dim=1)
                cold_n = int(torch.isfinite(cold_scores).sum())

        # Recorded once per recall, whatever it found, so the hit rates are
        # over every query rather than only over the ones that came back empty.
        self.telemetry.record_recall(rows, hot, 0, cold_n)

        if values.shape[1] == 0:
            return (torch.zeros(rows, k, self.dim, device=device),
                    torch.full((rows, k), float('-inf'), device=device))

        # One ranking over both tiers: the caller asked for the k most
        # resonant states, not for k per tier.
        take = min(k, values.shape[1])
        scores, order = torch.topk(scores, take, dim=-1)
        values = torch.gather(values, 1,
                              order.unsqueeze(-1).expand(-1, -1, self.dim))
        if take < k:
            pad = k - take
            values = torch.cat(
                (values, torch.zeros(rows, pad, self.dim, device=device)), 1)
            scores = torch.cat(
                (scores, torch.full((rows, pad), float('-inf'), device=device)), 1)
        return values, scores

    def _recall_cold(self, keys, k, tag):
        """L3 rows for a query, through a pending prefetch when one matches."""
        pending = self._prefetch
        if pending is not None and pending['k'] >= k and pending['tag'] == tag:
            self._prefetch = None
            values = pending['handle'].wait()
            self.telemetry.record_prefetch_hit()
            return self._shape_cold(values, pending['scores'], pending['filled'],
                                    keys.shape[0], k)

        scores, _rows, locations, filled = self.index.search_cold(keys, k, tag=tag)
        if locations.shape[0] == 0:
            return None
        handle = self.store.promote(locations, async_=False)
        values = handle.wait()
        self.store.stats['l3_hits'] += int(locations.shape[0])
        return self._shape_cold(values, scores, filled, keys.shape[0], k)

    def _shape_cold(self, values, scores, filled, rows, k):
        """Scatter a flat promoted block back into `(B, k, N)` by query row."""
        device = self.store.device
        out = torch.zeros(rows, k, self.dim, device=device)
        out_scores = torch.full((rows, k), float('-inf'), device=device)
        slots = torch.from_numpy(np.flatnonzero(filled)).to(device)
        if slots.numel():
            out.view(rows * k, self.dim)[slots] = values.to(device)
            flat_scores = scores.reshape(-1).to(device)
            out_scores.view(rows * k)[slots] = flat_scores[slots]
        return out, out_scores

    def prefetch_async(self, states, tag=None, k=None):
        """
        Start an L3 -> L2 -> L1 recall for `states` and return at once.

        The search runs now (it is one matmul) and the disk read goes to the
        I/O pool, so the next `recall()` with a matching `k` and `tag` picks up
        a transfer that has been flying while the core kept stepping. A
        prefetch the caller never consumes is simply dropped.
        """
        if self.store.l3 is None or self.store.l3.count == 0:
            return None
        k = self.top_k if k is None else int(k)
        keys = self.query_keys(states)
        scores, _rows, locations, filled = self.index.search_cold(keys, k, tag=tag)
        if locations.shape[0] == 0:
            return None
        handle = self.store.promote(locations, async_=True)
        self._prefetch = {'handle': handle, 'scores': scores, 'filled': filled,
                          'k': k, 'tag': tag}
        self.telemetry.record_prefetch_issued()
        return handle

    # -- commit ------------------------------------------------------------- #

    @torch.no_grad()
    def commit(self, states, tag=None):
        """
        Store `(B, N)` states, gated by novelty.

        A state whose nearest stored neighbour is closer than
        `write_threshold` merges into that neighbour instead of being
        appended, so revisiting a familiar region sharpens one entry rather
        than accumulating near-duplicates. Returns how many rows were written
        and how many merged.
        """
        states = states.detach()
        if states.shape[0] == 0:
            return 0, 0
        keys = self.query_keys(states)

        novelty = torch.ones(states.shape[0], device=self.store.device)
        hot_scores, hot_slots = self.index.search_l1(keys, 1, tag=tag)
        if hot_slots.numel():
            novelty = 1.0 - hot_scores[:, 0]

        fresh = novelty >= self.write_threshold
        merged = 0
        if hot_slots.numel():
            stale = torch.nonzero(~fresh, as_tuple=False).flatten()
            for row in stale.tolist():
                slot = int(hot_slots[row, 0])
                a = self.merge_alpha
                self.store.l1.values[slot] = (
                    (1.0 - a) * self.store.l1.values[slot] + a * states[row])
                self.store.l1.keys[slot] = (
                    (1.0 - a) * self.store.l1.keys[slot] + a * keys[row])
                self.store.l1.hits[slot] += 1
            merged = int(stale.numel())
            self.store.stats['merges'] += merged

        written = int(fresh.sum())
        if written:
            rows = torch.nonzero(fresh, as_tuple=False).flatten()
            tags = (None if tag is None else
                    torch.full((written,), int(tag), dtype=torch.int32))
            self.store.insert(states[rows], keys[rows], tags=tags)
            self.index.mark_dirty()
        self.telemetry.record_commit(written, merged, novelty.mean().item())
        return written, merged

    # -- maintenance -------------------------------------------------------- #

    def flush(self):
        """Push every resident state to disk and mark the index stale."""
        moved = self.store.flush()
        self.index.mark_dirty()
        return moved

    def compact(self, min_hits=1, keep_recent=None):
        """
        Prune L3 of entries nothing ever recalled.

        `min_hits` is the bar; `keep_recent` spares the newest N records
        whatever their hit count, since a state written moments ago has not
        had the chance to be recalled yet.
        """
        if self.store.l3 is None or self.store.l3.count == 0:
            return 0
        meta = self.store.l3.meta_matrix()
        keep = meta['hits'] >= int(min_hits)
        if keep_recent:
            keep[-int(keep_recent):] = True
        dropped = self.store.l3.compact(keep)
        if dropped:
            self.index.mark_dirty()
            self.index.refresh(force=True)
        return dropped

    def stats(self):
        """Store counters, tier footprints and telemetry, in one dict."""
        return {
            **self.store.stats,
            'resident': self.store.resident,
            'distinct': self.store.distinct,
            'footprint': self.store.footprint(),
            **self.telemetry.summary(),
        }

    def close(self):
        self.store.close()

    def extra_repr(self):
        r = self.store.resident
        return (f"dim={self.dim}, key_dim={self.router.key_dim}, top_k={self.top_k}, "
                f"bridge={self.bridge_kind}, threshold={self.write_threshold}, "
                f"l1={r['l1']}, l2={r['l2']}, l3={r['l3']}")


class StatefulOdyssWrapper(nn.Module):
    """
    An OdyssNet with a vault attached. Opt-in, and the core is unmodified.

    The reasoning core never learns which tier a state came from — it sees a
    recall through the bridge and nothing else:

        model = OdyssNet(...)
        vault = StateVault(dim=model.num_neurons, root='vault/',
                           attention=model.attn, device=device)
        stateful = StatefulOdyssWrapper(model, vault)
        out, h = stateful(x, steps=32)        # recall, step, commit

    Args:
        model (OdyssNet): The core.
        vault (StateVault): The memory.
        recall_on (bool): Read before each call.
        commit_on (bool): Write after each call.
        prefetch (bool): Issue a speculative prefetch from the state a call
            ends on, so the next call's recall finds the transfer already in
            flight. **Off by default, and measured as a loss on this
            architecture** — not a miss-rate problem: 99% of issued prefetches
            were consumed and it still cost 899 ms against 779 over 20 rounds
            of a 32-step forward. Scanned across regimes it never wins:
            0.83x at 512 rows/32 steps, 0.86x at 4,096, 0.78x at 16,384,
            0.70x at 16,384 rows/8 steps, 0.86x at 65,536/8. The mechanism is
            that a side-stream recall interleaves with a step issuing `T`
            kernels from Python, and that cost scales with the recall rather
            than being hidden by it. The machinery is correct and the flag is
            kept for a core whose step is not a Python kernel loop; on this
            one, leave it off.
        commit_tag (int, optional): Domain label stamped on writes.
    """

    def __init__(self, model, vault, recall_on=True, commit_on=True,
                 prefetch=False, commit_tag=None):
        super().__init__()
        if vault.dim != model.num_neurons:
            raise ValueError(
                f"vault holds {vault.dim}-wide states, core has "
                f"{model.num_neurons} neurons")
        self.model = model
        self.vault = vault
        self.recall_on = bool(recall_on)
        self.commit_on = bool(commit_on)
        self.prefetch = bool(prefetch)
        self.commit_tag = commit_tag

    def forward(self, x_input, steps=1, current_state=None, return_sequence=True,
                tag=None):
        tag = self.commit_tag if tag is None else tag
        state = current_state if current_state is not None else self.model.state
        if state.shape[0] != (x_input.shape[0] if x_input is not None else 1):
            self.model.reset_state(x_input.shape[0] if x_input is not None else 1)
            state = self.model.state

        recalled = scores = None
        if self.recall_on:
            recalled, scores = self.vault.recall(state, tag=tag)

        if self.vault.bridge_kind == 'attention' and recalled is not None:
            # Seeded into the attention cache, so every step of the call reads
            # the recall through the same softmax as the recent history,
            # instead of it being added once in front of the call.
            segment = self.vault.bridge.segment(recalled)
            if segment is not None:
                self.model.attn.seed_segment(segment)
        elif recalled is not None:
            state = self.vault.bridge.inject(state, recalled, scores)

        outputs, h_t = self.model(x_input, steps=steps, current_state=state,
                                  return_sequence=return_sequence)

        if self.commit_on:
            self.vault.commit(h_t, tag=tag)
        if self.prefetch:
            self.vault.prefetch_async(h_t.detach(), tag=tag)
        return outputs, h_t

    def reset_state(self, batch_size=1):
        self.model.reset_state(batch_size)

    def detach_state(self):
        self.model.detach_state()

    @property
    def device(self):
        return self.model.device
