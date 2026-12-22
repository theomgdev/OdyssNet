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
        if self._prefetch is not None:
            self._join_prefetch()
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
                picked, l2_on_device = self.store.gather_l2(
                    l2_slots.reshape(-1).cpu(), l2_scores)
                parts.append(picked.view(rows, -1, self.dim))
                score_parts.append(l2_on_device)
                self.store.l2.touch(l2_slots.reshape(-1).cpu(), self.store.tick())
                # L2's scores are already on the host, where reading a
                # reduction costs nothing — deferring would only add a
                # host-to-device copy for a number we can have for free.
                warm_l2 = int(torch.isfinite(l2_scores).sum())

        if self.store.l3 is not None and self.store.l3.count:
            cold = self._recall_cold(keys, k, tag, rows, states)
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

    def _recall_cold(self, keys, k, tag, rows, states=None):
        """
        L3 rows for a query, searched with this query's own key.

        A pending prefetch is joined first and its rows admitted into L1, so
        the warm search has already ranked them and the cold search below skips
        them as resident: a good guess saves the disk read and the upload, a bad
        one costs an L1 slot, and neither changes what this recall returns.

        A candidate whose record is already resident is skipped: the warm
        search has answered for it in this same recall.
        """
        scores, index_rows, locations, filled = self.index.search_cold(
            keys, k, tag=tag, reuse=states)
        if locations.shape[0] == 0:
            return None
        got = self._drop_resident(scores, index_rows, locations, filled,
                                  self.store.resident_homes())
        if got is None:
            return None
        scores, index_rows, locations, filled = got
        values, unique, inverse, handle = self._promote_unique(locations)
        self.telemetry.record_cold_rows(unique.shape[0])
        self._admit_promoted(values, unique, handle)
        return self._shape_cold(values[inverse], scores, filled, rows, k)

    def _promote_unique(self, locations):
        """
        Promote each distinct record once.

        A top-k over a small store hands the same record to several query rows;
        reading it once and scattering by `inverse` saves the repeat disk reads
        and gives the record a single L1 slot — two slots claiming one disk
        record would let the stale twin overwrite a merge on write-back.
        """
        unique, first, inverse = np.unique(locations, axis=0, return_index=True,
                                           return_inverse=True)
        # First-seen order, so the promotion reads in the order it was ranked.
        order = np.argsort(first, kind='stable')
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        unique = unique[order]
        handle = self.store.promote(unique, async_=False)
        values = handle.wait()
        inverse = torch.from_numpy(rank[inverse.reshape(-1)]).to(values.device)
        return values, unique, inverse, handle

    def _join_prefetch(self):
        """Admit a finished or in-flight prefetch into L1; drop it otherwise."""
        pending, self._prefetch = self._prefetch, None
        if pending is None:
            return
        found = pending['done']
        if found is None:
            found = pending['future'].result()
        if found is None:
            return
        values, unique, handle = found
        # Rows that became resident since the issue (this thread recalled or
        # committed them) are skipped, or they would take a second L1 slot.
        resident = self.store.resident_homes()
        stride = self.store.l3.shard_capacity
        keep = ~np.isin(unique[:, 0] * stride + unique[:, 1], resident)
        if not keep.any():
            return
        if not keep.all():
            pick = torch.from_numpy(np.flatnonzero(keep)).to(values.device)
            values = values.index_select(0, pick)
            handle.keys = handle.keys[torch.from_numpy(keep)]
            handle.meta = {f: v[torch.from_numpy(keep)]
                           for f, v in handle.meta.items()}
            unique = unique[keep]
        self.telemetry.record_prefetch_hit()
        self._admit_promoted(values, unique, handle)

    def _drop_resident(self, scores, index_rows, locations, filled, resident):
        """
        Remove candidates a warm tier already holds. None if none are left.

        One vectorized membership test, not a per-candidate loop: homes are
        folded to a single integer so `isin` does the work.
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
        live = np.flatnonzero(filled)
        filled = filled.copy()
        filled[live[~wanted]] = False
        return scores, index_rows, locations[wanted], filled

    def _shape_cold(self, values, scores, filled, rows, k):
        """Scatter a flat block of promoted rows back into `(B, k, N)`."""
        device = self.store.device
        out = torch.zeros(rows, k, self.dim, device=device)
        out_scores = torch.full((rows, k), float('-inf'), device=device)
        slots = torch.from_numpy(np.flatnonzero(filled)).to(device)
        if slots.numel():
            out.view(rows * k, self.dim)[slots] = values.to(device)
            flat_scores = scores.reshape(-1).to(device)
            out_scores.view(rows * k)[slots] = flat_scores[slots]
        return out, out_scores

    def _admit_promoted(self, values, locations, handle):
        """
        Install promoted records in L1 so a repeat query stays hot, carrying
        the `uid`, `hits` and `tag` read with them: without that every L3 hit
        re-reads from disk on the next identical query.
        """
        if locations.shape[0] == 0:
            return
        self.store.admit(values, handle.keys.to(self.store.device), locations,
                         meta=handle.meta)

    def prefetch_async(self, states, tag=None, k=None):
        """
        Start bringing L3 rows resonant with `states` up to the device.

        A prefetch is a guess, so it only warms the cache: the next `recall()`
        admits what arrived into L1 and then ranks every tier with its own key.
        Search, disk read and upload all run on the I/O worker, so the issue is
        a submit and everything behind it overlaps whatever the caller does next.
        """
        if self.store.l3 is None or self.store.l3.count == 0:
            return None
        k = self.top_k if k is None else int(k)
        detached = states.detach()

        def search_and_promote():
            keys = self.query_keys(detached)
            scores, index_rows, locations, filled = self.index.search_cold(
                keys, k, tag=tag)
            if locations.shape[0] == 0:
                return None
            got = self._drop_resident(scores, index_rows, locations, filled,
                                      self.store.resident_homes())
            if got is None:
                return None
            unique = np.unique(got[2], axis=0)
            handle = self.store.promote(unique, async_=False)
            return handle.wait(), unique, handle

        io = self.store._io
        if io is None:
            self._prefetch = {'done': search_and_promote(), 'future': None}
        else:
            # A fresh worker thread has no current CUDA context; setting the
            # device makes its work land where the caller's does.
            device = self.store.device

            def on_worker():
                if device.type == 'cuda':
                    with torch.cuda.device(device):
                        return search_and_promote()
                return search_and_promote()

            self._prefetch = {'done': None, 'future': io.submit(on_worker)}
        self.telemetry.record_prefetch_issued()
        return self._prefetch

    # -- commit ------------------------------------------------------------- #

    @torch.no_grad()
    def commit(self, states, tag=None, key_states=None):
        """
        Store `(B, N)` states, gated by novelty in three bands.

        Each state is filed under its own key unless `key_states` is given:
        then row `i` is stored as `states[i]` but filed under the key of
        `key_states[i]`, so a later `recall(key_states)` answers with
        `states`. Filing a call's end state under the state it started from
        turns the vault from "where have I been like this" into "what came
        next from here", which a recall can act on. Novelty, merging and the
        cold-start guard all go by the filing key; a row whose key or value
        is the zero state is skipped.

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
        if key_states is None:
            route = states
        else:
            route = key_states.detach()
            if route.shape != states.shape:
                raise ValueError(
                    f"key_states {tuple(route.shape)} must match states "
                    f"{tuple(states.shape)}")
        if rows == 0:
            return 0, 0
        keys = self.query_keys(route)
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
            # Searched at the recall width and remembered: the next recall is
            # usually of this very state, and can reuse the ranking.
            cold_scores, _r, _loc, _f = self.index.search_cold(
                keys, max(1, self.top_k), tag=tag, remember=route)
            s = cold_scores[:, 0].to(device)
            # A cold match blocks a duplicate write but is not merged in place:
            # pulling the record up to merge it would cost a promotion per
            # commit, and the next recall will promote it anyway.
            best = torch.maximum(best, s)

        novelty = 1.0 - best.clamp(min=-1.0, max=1.0)
        novelty = torch.where(torch.isinf(best), torch.ones_like(novelty),
                              novelty)

        # A zero state is the core's cold start, not an experience: its key is
        # zero, so it scores 0 against everything and would always pass as
        # novel, filling slots with zero vectors that later recalls rank and
        # return. Excluded from all three bands, as recall excludes it.
        warm = (states.reshape(rows, -1).abs().amax(dim=1) > 0).to(device)
        if route is not states:
            # A zero key is the same cold start seen from the filing side: it
            # scores 0 against everything, so it would always pass as novel
            # and could never be found again.
            warm = warm & (route.reshape(rows, -1).abs().amax(dim=1) > 0).to(device)
        fresh = (novelty >= self.write_threshold) & warm
        resonant = (best_slot >= 0) & ~fresh & warm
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

    @property
    def budget(self):
        """The store's `TierBudget`: slot counts and bytes per slot."""
        return self.store.budget

    def resize(self, l1_bytes=None, l2_bytes=None):
        """
        Move the L1/L2 ceilings, keeping the most useful states that fit.

        What no longer fits is demoted a tier, as an eviction would be. A
        shared memory plan uses this to hand bytes between the vault and a
        knowledge table; call it between steps.
        """
        b = self.store.budget
        l1 = None if l1_bytes is None else max(1, int(l1_bytes) // b.row_bytes)
        l2 = None if l2_bytes is None else max(1, int(l2_bytes) // b.l2_row_bytes)
        return self.store.resize(l1_slots=l1, l2_slots=l2)

    def read_counts(self):
        """Recall hits per stored state, one entry per distinct state."""
        return self.store.read_counts()

    def flush(self):
        """Push every resident state to disk and mark the index stale."""
        moved = self.store.flush()
        self.index.mark_dirty()
        return moved

    def states(self, chunk=1 << 16):
        """
        Every distinct state the vault holds, once, as `(values, tags)`
        chunks on the host. A resident copy is newer than its disk record
        (merges land in the warm tiers first), so it is the one given.
        """
        store, seen = self.store, []
        for slab in (store.l1, store.l2):
            live = slab.live()
            if live.numel():
                seen.append(slab.uid[live].cpu().numpy())
                yield slab.values[live].float().cpu(), slab.tag[live].cpu()
        if store.l3 is None:
            return
        seen = np.concatenate(seen) if seen else np.zeros(0, dtype=np.int64)
        for shard in store.l3.shards:
            if not shard.count:
                continue
            meta = shard.meta()
            slots = np.flatnonzero(~np.isin(meta['uid'].astype(np.int64), seen))
            for s in range(0, len(slots), chunk):
                part = slots[s:s + chunk]
                yield (torch.as_tensor(shard.read(part, verify=store.l3.verify_reads)).float(),
                       torch.from_numpy(meta['tag'][part].astype(np.int32)))

    def absorb(self, other, translator=None, chunk=4096):
        """
        Commit every state `other` — another vault, or a `MemoryPack` — holds
        into this vault, through the same novelty gate as any commit, so
        states both already hold merge instead of duplicating. Two runs'
        memories become one this way.

        `other` may belong to another core: `translator` (a
        `StateTranslator` fitted on the two cores' states for the same
        inputs) carries each state into this core's space first. States are
        re-filed under their own keys and start with no hits, since a key
        is a projection of the state it was filed under and cannot be carried
        across. Returns `(written, merged)`.
        """
        written = merged = 0
        device = self.store.device
        for values, tags in other.states():
            if translator is not None:
                values = translator(values)
            if values.shape[1] != self.dim:
                raise ValueError(f"states are {values.shape[1]} wide, this vault holds "
                                 f"{self.dim}; give a translator")
            for t in torch.unique(tags).tolist():
                rows = values[tags == t]
                for s in range(0, len(rows), chunk):
                    w, m = self.commit(rows[s:s + chunk].to(device), tag=int(t))
                    written, merged = written + w, merged + m
        return written, merged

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
        dropped = self.store.compact(keep)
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
        stride (int, optional): Split a call's steps into chunks of this many,
            each recalled with the state it starts from and committed with the
            state it reaches, on one graph: memory is read and written at the
            stride while the gradient spans the call. Token ids are cut with
            their steps, so with `think_gap` extra steps per token a stride of
            `think_gap + 1` is one token. `None` runs the call whole.
        commit_tag (int, optional): Domain label stamped on writes.
        commit_key (str): What a write is filed under. `'end'` (the default)
            files the call's end state under itself, so a recall returns
            states like the one it is asked from. `'start'` files it under
            the state the call (or, with a stride, the chunk) started from,
            so a recall from a state seen before returns where the core went
            next. `'next'` files it under the state the chunk before it
            started from: a recall is made before a chunk reads its input, so
            at a stride of one token this returns where the core was after
            the token that followed, which a next-token prediction can use.
            It treats consecutive calls as one stream until `reset_state`.
            Nothing is filed under the zero state, so a cold start writes
            nothing in either mode.

    A knowledge wrapper goes inside, `StatefulOdyssWrapper(KnowledgeOdyssWrapper(
    core, ...), vault)`, or — with a stride — outside, so the table still
    gathers a whole call's rows at once and the vault cuts them with the
    tokens: `KnowledgeOdyssWrapper(StatefulOdyssWrapper(core, vault, stride=1),
    table, hasher)`.
    """

    #: Core attributes proxied so `OdyssNetTrainer` and `ChaosGrad.from_model`
    #: work on a wrapped model without knowing the wrapper exists.
    _PROXIED = ('num_neurons', 'input_ids', 'output_ids', 'vocab_size',
                'pulse_mode', 'attn', 'hebb_type', 'get_num_params',
                'regenerate_weak_weights', 'reset_rows', 'W', 'W_mask',
                # A knowledge wrapper inside: the trainer steps its rows and
                # a distiller queues its prefetched rows through these.
                'knowledge_step', 'queue', 'table', 'hasher', 'token_map',
                'embed', 'output_decoder')

    def __init__(self, model, vault, recall_on=True, commit_on=True,
                 stride=None, commit_tag=None, commit_key='end'):
        super().__init__()
        if commit_key not in ('end', 'start', 'next'):
            raise ValueError(
                f"commit_key must be 'end', 'start' or 'next', got {commit_key!r}")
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
        self.stride = stride
        self.commit_tag = commit_tag
        self.commit_key = commit_key
        self._before = None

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
                tag=None, x_extra=None):
        tag = self.commit_tag if tag is None else tag
        batch = x_input.shape[0] if x_input is not None else 1
        if current_state is None and self.model.state.shape[0] != batch:
            self.reset_state(batch)
        state = self.model.state if current_state is None else current_state

        if self.stride is None or steps <= self.stride:
            return self._run(x_input, steps, state, return_sequence, tag, x_extra)

        # A sequence is cut where its chunk's steps fall: a token id takes
        # `steps // tokens` steps, a row of a dense sequence one.
        tokens = (x_input is not None and x_input.ndim == 2
                  and not x_input.is_floating_point())
        per = steps // x_input.shape[1] if tokens else 1
        if tokens and (per * x_input.shape[1] != steps or self.stride % per):
            raise ValueError(f"a stride of {self.stride} steps cuts {steps} steps "
                             f"of {x_input.shape[1]} tokens between tokens")
        outputs = []
        h_t = state
        for start in range(0, steps, self.stride):
            take = min(self.stride, steps - start)
            cut = slice(start // per, (start + take) // per)
            chunk_in = x_input
            if tokens or (x_input is not None and x_input.ndim == 3):
                chunk_in = x_input[:, cut]
            out, h_t = self._run(chunk_in, take, h_t, return_sequence, tag,
                                 None if x_extra is None else x_extra[:, cut])
            if return_sequence:
                outputs.append(out)
        if not return_sequence:
            return out, h_t
        return torch.cat(outputs, dim=1), h_t

    def _run(self, x_input, steps, state, return_sequence, tag, x_extra=None):
        # Taken before the bridge touches it: the key a transition is filed
        # under has to be the one a later recall from this point will use.
        start = state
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

        # Only a core takes `x_extra`; a knowledge wrapper inside makes its own.
        extra = {} if x_extra is None else {'x_extra': x_extra}
        try:
            outputs, h_t = self.model(x_input, steps=steps, current_state=state,
                                      return_sequence=return_sequence, **extra)
        finally:
            # A raised exception must not leave a recall attached to the cache,
            # where the next call would silently attend it.
            if seeded:
                self.model.attn.seed_segment(None)

        if self.commit_key == 'end':
            key = None
        elif self.commit_key == 'start':
            key = start
        else:
            # The zero key files nothing: a row with no chunk before this one,
            # the first after a reset or one that starts cold, writes nothing.
            before, self._before = self._before, start.detach()
            if before is None or before.shape != start.shape:
                key = torch.zeros_like(start)
            else:
                key = before.masked_fill(
                    start.detach().abs().amax(1, keepdim=True) == 0, 0.0)
        if self.commit_on:
            self.vault.commit(h_t, tag=tag, key_states=key)
        return outputs, h_t

    def reset_state(self, batch_size=1):
        self.model.reset_state(batch_size)
        self._before = None

    def detach_state(self):
        self.model.detach_state()

    @property
    def device(self):
        return self.model.device


def stateful_of(model):
    """
    The `StatefulOdyssWrapper` in `model`, found through any wrapper that
    holds its inner model as `.model`, or `None`.
    """
    for _ in range(8):
        if model is None or isinstance(model, StatefulOdyssWrapper):
            return model
        model = model.__dict__.get('_modules', {}).get('model')
    return None
