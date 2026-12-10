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
        merge_threshold (float): Novelty floor for a merge. Below this a state
            is near-identical to one already stored, so it only touches the
            hit counters — merging it would blur the stored value and buy a
            disk write-back for no information.
        merge_alpha (float): EMA weight of the live state in a merge.
        bridge (str): `'auto'`, `'attention'` or `'gated'`.
        attention: The core's `TemporalAttention`, for the attention bridge.
        codec (str): On-disk payload codec.
        index_device (str): Where the cold key matrix lives. `'cpu'` by
            default — on CUDA it would sit in VRAM outside `TierBudget`.
        l1_dtype: Element type of the L1 slab.
        device: Compute device.
    """

    def __init__(self, dim, root=None, key_dim=None, budget=None, top_k=8,
                 write_threshold=0.25, merge_threshold=0.05, merge_alpha=0.1,
                 bridge='auto', attention=None, codec='fp32',
                 shard_capacity=4096, bridge_rank=None, temperature=1.0,
                 seed=1337, device='cpu', io_workers=1, verify_reads=False,
                 index_device='cpu', l1_dtype=torch.float32):
        super().__init__()
        if not 0.0 <= write_threshold <= 2.0:
            raise ValueError(
                f"write_threshold is a cosine distance in [0, 2], got {write_threshold}")
        if not 0.0 <= merge_threshold <= write_threshold:
            raise ValueError(
                f"merge_threshold must lie in [0, write_threshold="
                f"{write_threshold}], got {merge_threshold}")
        if not 0.0 < merge_alpha <= 1.0:
            raise ValueError(f"merge_alpha must be in (0, 1], got {merge_alpha}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        self.dim = int(dim)
        self.top_k = int(top_k)
        self.write_threshold = float(write_threshold)
        self.merge_threshold = float(merge_threshold)
        self.merge_alpha = float(merge_alpha)

        router = StateRouter(self.dim, key_dim, seed=seed, device=device)
        self.store = TieredStateStore(
            self.dim, router.key_dim, root=root,
            budget=budget or TierBudget(dim=self.dim, key_dim=router.key_dim,
                                        l1_dtype=l1_dtype),
            device=device, codec=codec, shard_capacity=shard_capacity,
            io_workers=io_workers, verify_reads=verify_reads,
            l1_dtype=l1_dtype)
        self.index = StateIndex(self.store, router=router,
                                index_device=index_device)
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

        self.telemetry = VaultTelemetry(device)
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

        All three tiers are searched and merged under one ranking, so the caller
        never learns which answered. L2 is included deliberately: without it
        every state evicted from L1 is unreachable until it reaches disk, which
        makes a 256 MiB tier a hole rather than a cache.

        A zero state is skipped. After `reset_state()` the core's `h` is all
        zeros, its key is zero, and a zero key scores 0 against every stored
        key — so the recall would hand back arbitrary entries ranked by nothing.
        """
        k = self.top_k if k is None else int(k)
        keys = self.query_keys(states)
        rows = states.shape[0]
        device = self.store.device
        # Cold-start guard, applied to the scores rather than by dropping rows:
        # the shapes stay fixed and the mask costs one comparison. Cast to
        # bool explicitly — a comparison on a half-precision state returns the
        # same dtype, which `~` refuses.
        warm = (states.detach().reshape(rows, -1).abs().amax(dim=1) > 0).bool()

        parts, score_parts = [], []
        # Hit counts stay as device tensors: each is a reduction over a score
        # matrix, and telemetry accumulates them without reading, so a recall
        # pays neither the sync nor a second host-side copy of the figure.
        hot = warm_l2 = cold_n = 0

        hot_scores, hot_slots = self.index.search_l1(keys, k, tag=tag)
        if hot_slots.numel():
            parts.append(self.store.l1.values[hot_slots].to(torch.float32))
            score_parts.append(hot_scores)
            self.store.l1.touch(hot_slots.reshape(-1), self.store.tick())
            hot = torch.isfinite(hot_scores).sum()

        if self.store.l2.fill:
            l2_scores, l2_slots = self.index.search_l2(keys, k, tag=tag)
            if l2_slots.numel():
                picked = self.store.l2.values.index_select(
                    0, l2_slots.reshape(-1).cpu()).to(device)
                parts.append(picked.view(rows, -1, self.dim))
                score_parts.append(l2_scores.to(device))
                self.store.l2.touch(l2_slots.reshape(-1).cpu(), self.store.tick())
                # L2's scores are already on the host, where reading a
                # reduction costs nothing — deferring would only add a
                # host-to-device copy for a number we can have for free.
                warm_l2 = int(torch.isfinite(l2_scores).sum())

        if self.store.l3 is not None and self.store.l3.count:
            cold = self._recall_cold(keys, k, tag, rows)
            if cold is not None:
                cold_values, cold_scores = cold
                parts.append(cold_values)
                score_parts.append(cold_scores)
                cold_n = torch.isfinite(cold_scores).sum()

        self.telemetry.record_recall(rows, hot, warm_l2, cold_n)

        if not parts:
            return (torch.zeros(rows, k, self.dim, device=device),
                    torch.full((rows, k), float('-inf'), device=device))

        values = torch.cat(parts, dim=1)
        scores = torch.cat(score_parts, dim=1)
        # A cold-start row recalls nothing, whatever the index returned. The
        # values are zeroed with the scores: the attention bridge reads the
        # mask, but the gated bridge reads the vectors, and an -inf score next
        # to a live vector is a contract only half of the callers honour.
        # Applied unconditionally — reading `warm.all()` to skip it would cost
        # a host sync on every recall to save a multiply.
        keep = warm.unsqueeze(1)
        scores = scores.masked_fill(~keep, float('-inf'))
        values = values * keep.unsqueeze(-1).to(values.dtype)

        # One ranking over every tier: the caller asked for the k most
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

    def _recall_cold(self, keys, k, tag, rows):
        """
        L3 rows for a query, through a pending prefetch when one matches.

        A candidate whose record is already resident is skipped: the warm
        search has answered for it in this same recall, so promoting it is a
        disk read and a PCIe copy for a row that is already in hand — which is
        what made an admitted query keep hitting L3 on every repeat.

        The prefetch guard checks batch width as well as `k` and `tag`: a
        prefetch issued at one batch size and consumed at another would
        reshape a flat block against the wrong row count.
        """
        pending = self._prefetch
        if (pending is not None and pending['rows'] == rows
                and pending['k'] >= k and pending['tag'] == tag):
            self._prefetch = None
            found = pending['done']
            if found is None:
                found = pending['future'].result()
            if found is None:
                # The issue searched and found nothing worth promoting, which
                # is an answer: this recall has no cold tier to consult.
                self.telemetry.record_prefetch_hit()
                return None
            values, scores, filled, locations = found
            self.telemetry.record_prefetch_hit()
            self.telemetry.record_cold_rows(values.shape[0])
            vals, scs = self._shape_cold(values, scores, filled, rows,
                                         pending['k'], locations)
            if pending['k'] > k:
                # Issued wider than this query wants; take the best k of it.
                scs, order = torch.topk(scs, k, dim=-1)
                vals = torch.gather(vals, 1,
                                    order.unsqueeze(-1).expand(-1, -1, self.dim))
            return vals, scs

        scores, index_rows, locations, filled = self.index.search_cold(
            keys, k, tag=tag)
        if locations.shape[0] == 0:
            return None
        got = self._drop_resident(scores, index_rows, locations, filled,
                                  self._resident_homes())
        if got is None:
            return None
        scores, index_rows, locations, filled = got
        handle = self.store.promote(locations, async_=False)
        values = handle.wait()
        self.telemetry.record_cold_rows(locations.shape[0])
        return self._shape_cold(values, scores, filled, rows, k, locations)

    def _drop_resident(self, scores, index_rows, locations, filled, resident):
        """
        Remove candidates a warm tier already holds. None if none are left.

        The warm search has answered for a resident record in this same
        recall, so promoting it is a disk read and a PCIe copy for a row
        already in hand — which is what made an admitted query keep hitting L3
        on every repeat. One vectorized membership test, not a per-candidate
        loop: homes are folded to a single integer so `isin` does the work.
        """
        if not resident.size:
            return scores, index_rows, locations, filled
        stride = self.store.l3.shard_capacity
        flat_loc = locations[:, 0] * stride + locations[:, 1]
        wanted = ~np.isin(flat_loc, resident)
        if not wanted.any():
            return None
        if wanted.all():
            return scores, index_rows, locations, filled
        # Marked unfilled at the source so the index re-derives the locations,
        # rather than re-deriving mask-to-location by hand.
        flat = index_rows.reshape(-1).clone()
        live = torch.from_numpy(np.flatnonzero(filled)).to(flat.device)
        flat[live[torch.from_numpy(~wanted).to(flat.device)]] = -1
        index_rows = flat.view_as(index_rows)
        locations, filled = self.index.backend.locations(index_rows)
        if locations.shape[0] == 0:
            return None
        return scores, index_rows, locations, filled

    def _resident_homes(self):
        """
        Flattened `(shard, slot)` of every record a warm tier already holds.

        `shard * capacity + slot` is injective because a slot index is always
        below the shard capacity, so one integer identifies a record.
        """
        stride = self.store.l3.shard_capacity
        parts = []
        for slab in (self.store.l1, self.store.l2):
            if slab.fill == 0:
                continue
            live = slab.home[slab.home[:, 0] >= 0]
            if live.size:
                parts.append(live[:, 0] * stride + live[:, 1])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def _shape_cold(self, values, scores, filled, rows, k, locations):
        """
        Scatter a flat promoted block back into `(B, k, N)` by query row.

        The promoted rows are also admitted into L1, carrying their real
        `uid`, `hits` and `tag`: without that every L3 hit re-reads from disk
        on the next identical query, which is what held `hit_rate_l1` at 0.000
        through a whole benchmark.
        """
        device = self.store.device
        out = torch.zeros(rows, k, self.dim, device=device)
        out_scores = torch.full((rows, k), float('-inf'), device=device)
        slots = torch.from_numpy(np.flatnonzero(filled)).to(device)
        if slots.numel():
            out.view(rows * k, self.dim)[slots] = values.to(device)
            flat_scores = scores.reshape(-1).to(device)
            out_scores.view(rows * k)[slots] = flat_scores[slots]
            self._admit_promoted(values, locations)
        return out, out_scores

    def _admit_promoted(self, values, locations):
        """
        Install a promoted block in L1 so a repeat query stays hot.

        Deduplicated by home first. A top-k recall over a small store returns
        the same record for several query rows, and admitting each copy into
        its own slot means two slots claiming one disk record: merge into one,
        and the other — still holding the pre-merge value — overwrites it on
        write-back. One slot per record, so a merge has one owner.
        """
        locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
        if locations.shape[0] == 0:
            return
        _unique, first = np.unique(locations, axis=0, return_index=True)
        first = np.sort(first)
        locations = locations[first]
        values = values[torch.from_numpy(first).to(values.device)]

        keys = torch.zeros(locations.shape[0], self.router.key_dim)
        meta = {f: torch.zeros(locations.shape[0], dtype=torch.int64)
                for f in ('uid', 'hits', 'tag')}
        for shard_idx in np.unique(locations[:, 0]):
            here = np.flatnonzero(locations[:, 0] == shard_idx)
            shard = self.store.l3.shards[int(shard_idx)]
            keys[here] = shard.read_keys(locations[here, 1])
            got = shard.read_meta(locations[here, 1])
            for field in meta:
                meta[field][here] = got[field]
        self.store.admit(values, keys.to(self.store.device), locations, meta=meta)

    def prefetch_async(self, states, tag=None, k=None):
        """
        Start an L3 -> L2 -> L1 recall for `states` and return at once.

        **The search goes to the worker too**, not just the disk read. The
        issue path used to run the key projection and the cold search on the
        calling thread, which cost 3.2 ms of a 3.4 ms ceiling — a 32-step
        forward is 35.6 ms and a cold recall 3.4, so that is the entire
        saving spent before any of it was hidden. With the search off-thread
        the issue is a submit and everything behind it overlaps the steps.

        The next `recall()` with a matching batch width, `k` and `tag` joins
        the result; a prefetch nobody consumes is dropped.
        """
        if self.store.l3 is None or self.store.l3.count == 0:
            return None
        k = self.top_k if k is None else int(k)
        rows = states.shape[0]
        detached = states.detach()

        def search_and_promote():
            keys = self.query_keys(detached)
            scores, index_rows, locations, filled = self.index.search_cold(
                keys, k, tag=tag)
            if locations.shape[0] == 0:
                return None
            got = self._drop_resident(scores, index_rows, locations, filled,
                                      self._resident_homes())
            if got is None:
                return None
            scores, index_rows, locations, filled = got
            handle = self.store.promote(locations, async_=False)
            return handle.wait(), scores, filled, locations

        io = self.store._io
        if io is None:
            found = search_and_promote()
            if found is None:
                return None
            self._prefetch = {'done': found, 'future': None, 'k': k, 'tag': tag,
                              'rows': rows}
        else:
            # A fresh worker thread has no current CUDA context, and the first
            # cuBLAS call on it warns while it borrows the primary one. Setting
            # the device explicitly is what makes the thread's work land on the
            # same device as the caller's.
            device = self.store.device

            def on_worker():
                if device.type == 'cuda':
                    with torch.cuda.device(device):
                        return search_and_promote()
                return search_and_promote()

            self._prefetch = {'done': None, 'future': io.submit(on_worker),
                              'k': k, 'tag': tag, 'rows': rows}
        self.telemetry.record_prefetch_issued()
        return self._prefetch

    # -- commit ------------------------------------------------------------- #

    @torch.no_grad()
    def commit(self, states, tag=None):
        """
        Store `(B, N)` states, gated by novelty in three bands.

        Novelty is `1 - cos` to the nearest stored state, checked across
        **every** tier — checking L1 alone lets a state that has spilled to
        L2 or L3 be written again each time it is revisited.

            novelty >= write_threshold     a new entry
            merge_threshold <= n < write   EMA merge into the resonant slot
            novelty <  merge_threshold     touch hits/seen only

        The third band matters: a state essentially identical to one already
        stored has nothing to add, and merging it anyway blurs the stored
        value and marks the slot dirty, which buys a disk write-back for no
        information. Returns `(written, merged)`.
        """
        states = states.detach()
        rows = states.shape[0]
        if rows == 0:
            return 0, 0
        keys = self.query_keys(states)
        device = self.store.device

        # Best match per row over all three tiers, with where it lives.
        best = torch.full((rows,), float('-inf'), device=device)
        best_slot = torch.full((rows,), -1, dtype=torch.long, device=device)
        best_tier = torch.zeros(rows, dtype=torch.long, device=device)

        for tier, (scores, slots) in enumerate((
                self.index.search_l1(keys, 1, tag=tag),
                self.index.search_l2(keys, 1, tag=tag) if self.store.l2.fill
                else (None, None))):
            if slots is None or slots.numel() == 0:
                continue
            s = scores[:, 0].to(device)
            better = s > best
            best = torch.where(better, s, best)
            best_slot = torch.where(better, slots[:, 0].to(device), best_slot)
            best_tier = torch.where(better,
                                    torch.full_like(best_tier, tier), best_tier)

        if self.store.l3 is not None and self.store.l3.count:
            cold_scores, _r, _loc, _f = self.index.search_cold(keys, 1, tag=tag)
            s = cold_scores[:, 0].to(device)
            # A cold match blocks a duplicate write but is not merged in place:
            # pulling the record up to merge it would cost a promotion per
            # commit, and the next recall will promote it anyway.
            best = torch.maximum(best, s)

        novelty = 1.0 - best.clamp(min=-1.0, max=1.0)
        novelty = torch.where(torch.isinf(best), torch.ones_like(novelty),
                              novelty)

        fresh = novelty >= self.write_threshold
        resonant = (best_slot >= 0) & ~fresh
        merge = resonant & (novelty >= self.merge_threshold)
        # Band three: a state indistinguishable from one already stored. It is
        # evidence the entry is being used, so the counters move — but the
        # value does not, and the slot stays clean.
        touch_only = resonant & ~merge

        # One `nonzero` per band rather than a `sum` for the count and a
        # `nonzero` for the indices: both are data-dependent, so the second
        # call pays a second sync for a number the first one already knows.
        picked = torch.nonzero(fresh, as_tuple=False).flatten()
        written = picked.numel()
        merged = self._merge_rows(states, keys, merge, best_slot, best_tier)
        self.store.stats['merges'] += merged
        self._touch_rows(touch_only, best_slot, best_tier)

        if written:
            tags = (None if tag is None else
                    torch.full((written,), int(tag), dtype=torch.int32))
            self.store.insert(states[picked], keys[picked], tags=tags)
        self.telemetry.record_commit(written, merged, novelty)
        return written, merged

    def _touch_rows(self, mask, slots, tiers):
        """Bump hit counters for rows that matched without adding anything."""
        clock = self.store.tick()
        for tier, slab in ((0, self.store.l1), (1, self.store.l2)):
            here = mask & (tiers == tier)
            # No `here.any()` guard: `nonzero` is data-dependent and syncs
            # whatever we do, so the guard only buys a second sync to decide
            # whether to pay the first. An empty index set scatters nothing.
            rows = torch.nonzero(here, as_tuple=False).flatten()
            if not rows.numel():
                continue
            slab.touch(slots[rows].to(slab.values.device), clock)

    def _merge_rows(self, states, keys, mask, slots, tiers):
        """
        EMA-merge the masked rows into the slots they resonated with.

        Returns how many rows were merged, so the caller does not reduce the
        mask a second time for a count this walk already has.

        Scattered per tier rather than looped per row, and the merged key is
        re-normalized so the slab's unit-norm invariant holds — a search is one
        matmul precisely because it can assume that. The slot is marked dirty,
        which is what carries the merge to disk on eviction.
        """
        alpha = self.merge_alpha
        merged = 0
        for tier, slab in ((0, self.store.l1), (1, self.store.l2)):
            here = mask & (tiers == tier)
            rows = torch.nonzero(here, as_tuple=False).flatten()
            if not rows.numel():
                continue
            target = slots[rows].to(slab.values.device)
            src_v = states[rows].to(slab.values.device, slab.dtype)
            src_k = keys[rows].to(slab.keys.device, slab.dtype)
            slab.values[target] = (1.0 - alpha) * slab.values[target] + alpha * src_v
            blended = (1.0 - alpha) * slab.keys[target] + alpha * src_k
            slab.keys[target] = torch.nn.functional.normalize(
                blended, dim=-1, eps=1e-12)
            slab.hits[target] += 1
            slab.dirty[target] = True
            merged += rows.numel()
        return merged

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
        prefetch (bool): Issue a speculative prefetch for the next recall, so
            it joins a transfer already in flight. **On by default**, after
            the issue path moved entirely onto the I/O worker: measured over
            20 rounds of a 32-step forward at 96k states, 1016 ms off against
            924 on (1.10x), 928 against 826 for an explicit issue-step-join
            window (1.12x), and 1865 against 1407 with `stride=8` (1.33x).
            Pays most with a `stride`, which puts a chunk's compute between
            the issue and the join rather than leaving them adjacent.
        stride (int, optional): Split a call's steps into chunks of this many,
            recalling before each and prefetching for the next during it. This
            is the compute window a prefetch hides behind, and it also gives
            the recall finer addressing than one key per call; `None` runs the
            call whole.
        commit_tag (int, optional): Domain label stamped on writes.
    """

    #: Core attributes proxied so `OdyssNetTrainer` and `ChaosGrad.from_model`
    #: work on a wrapped model without knowing the wrapper exists.
    _PROXIED = ('num_neurons', 'input_ids', 'output_ids', 'vocab_size',
                'pulse_mode', 'attn', 'hebb_type', 'get_num_params',
                'regenerate_weak_weights', 'reset_rows', 'W')

    def __init__(self, model, vault, recall_on=True, commit_on=True,
                 prefetch=True, stride=None, commit_tag=None):
        super().__init__()
        if vault.dim != model.num_neurons:
            raise ValueError(
                f"vault holds {vault.dim}-wide states, core has "
                f"{model.num_neurons} neurons")
        if stride is not None and stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.model = model
        self.vault = vault
        self.recall_on = bool(recall_on)
        self.commit_on = bool(commit_on)
        self.prefetch = bool(prefetch)
        self.stride = stride
        self.commit_tag = commit_tag

    def __getattr__(self, name):
        # This overrides `nn.Module.__getattr__`, so parameters and submodules
        # — including `self.model` itself — have to go through it first; a bare
        # fallback here makes `self.model` unresolvable and every attribute
        # lookup an AttributeError.
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in type(self)._PROXIED:
                return getattr(super().__getattr__('model'), name)
            raise

    @property
    def state(self):
        return self.model.state

    def forward(self, x_input, steps=1, current_state=None, return_sequence=True,
                tag=None):
        tag = self.commit_tag if tag is None else tag
        batch = x_input.shape[0] if x_input is not None else 1
        if current_state is None and self.model.state.shape[0] != batch:
            self.model.reset_state(batch)
        state = self.model.state if current_state is None else current_state

        if self.stride is None or steps <= self.stride:
            return self._run(x_input, steps, state, return_sequence, tag,
                             prefetch=self.prefetch)

        # Strided: one recall per chunk, and the next chunk's prefetch is
        # issued before this chunk's steps run — which is the compute window
        # the whole mechanism needs.
        outputs = []
        h_t = state
        for start in range(0, steps, self.stride):
            take = min(self.stride, steps - start)
            chunk_in = x_input
            if x_input is not None and x_input.ndim == 3:
                chunk_in = x_input[:, start:start + take]
            out, h_t = self._run(chunk_in, take, h_t, return_sequence, tag,
                                 prefetch=self.prefetch,
                                 commit=self.commit_on and
                                 (start + take >= steps))
            if return_sequence:
                outputs.append(out)
        if not return_sequence:
            return out, h_t
        return torch.cat(outputs, dim=1), h_t

    def _run(self, x_input, steps, state, return_sequence, tag, prefetch,
             commit=None):
        commit = self.commit_on if commit is None else commit
        recalled = scores = None
        if self.recall_on:
            recalled, scores = self.vault.recall(state, tag=tag)

        seeded = False
        if self.vault.bridge_kind == 'attention' and recalled is not None:
            # Seeded into the attention cache, so every step of the call reads
            # the recall through the same softmax as the recent history. The
            # scores come along: a padded slot is a zero key, and a zero key's
            # logit of 0 would otherwise steal real softmax mass.
            segment = self.vault.bridge.segment(recalled, scores)
            if segment is not None:
                self.model.attn.seed_segment(segment)
                seeded = True
        elif recalled is not None:
            state = self.vault.bridge.inject(state, recalled, scores)

        try:
            if prefetch:
                # Issued before the steps, so the transfer flies during them.
                self.vault.prefetch_async(state.detach(), tag=tag)
            outputs, h_t = self.model(x_input, steps=steps, current_state=state,
                                      return_sequence=return_sequence)
        finally:
            # A raised exception must not leave a recall attached to the cache,
            # where the next call would silently attend it.
            if seeded:
                self.model.attn.seed_segment(None)

        if commit:
            self.vault.commit(h_t, tag=tag)
        return outputs, h_t

    def reset_state(self, batch_size=1):
        self.model.reset_state(batch_size)

    def detach_state(self):
        self.model.detach_state()

    @property
    def device(self):
        return self.model.device
