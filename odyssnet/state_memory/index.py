"""
Content-addressable routing over stored states.

A state is addressed by what it looks like, not by where it was written. The
router projects `(B, N)` down to a `(B, K)` signature and the index answers
top-k resonance queries over every key it holds, in one matmul.

The projection is **frozen**. A learned key would invalidate every key already
on disk at every optimizer step, and Johnson-Lindenstrauss already puts the rms
inner product between unrelated signatures at `K^-1/2` — separation enough for
routing without ever rebuilding the store.
"""

import threading
from typing import Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn


_BLOCK = 256
# Scores materialised per chunk, in elements: big enough to amortise the
# matmul, small enough that a million-key search never holds a (Q, M) matrix.
_CHUNK_ELEMS = 1 << 22


def _blocked_topk(scores, k):
    """
    Exact row-wise top-k of `(Q, M)` scores through a block-max prefilter.

    Every one of a row's k best entries lies in a block whose max ranks among
    the row's k best block maxima, so ranking `M / 256` maxima and then the
    `k * 256` entries of the winning blocks gives the same answer as ranking
    all `M` — at a fraction of the cost, since CPU `topk` over a long row is
    the slow part of a search.
    """
    q, m = scores.shape
    blocks = m // _BLOCK
    body = blocks * _BLOCK
    scores = scores.contiguous()
    # A strided view over the whole-block prefix: slicing then reshaping would
    # copy the score matrix whenever a ragged tail makes the slice
    # non-contiguous.
    grid = scores.as_strided((q, blocks, _BLOCK), (m, _BLOCK, 1))
    winners = torch.topk(grid.amax(-1), min(k, blocks), dim=-1).indices
    cols = (winners.unsqueeze(-1) * _BLOCK
            + torch.arange(_BLOCK, device=scores.device)).reshape(q, -1)
    if body < m:
        # A ragged tail joins the candidates whole instead of being padded:
        # padding copies the entire score matrix to add a few columns.
        tail = torch.arange(body, m, device=scores.device).expand(q, -1)
        cols = torch.cat((cols, tail), 1)
    top, at = torch.topk(torch.gather(scores, 1, cols), min(k, cols.shape[1]),
                         dim=-1)
    return top, torch.gather(cols, 1, at)


def topk_cosine(queries, keys, k, mask=None):
    """
    Top-k of `queries @ keys.T` per row, with `~mask` columns at -inf.

    On a GPU one matmul and one `topk` is the fast form. On the host the
    search walks the keys in chunks and prefilters each by block maxima, so
    memory stays bounded and the long-row `topk` that dominates a CPU search
    runs over a few thousand candidates instead of every key.
    """
    k = min(k, keys.shape[0])
    if keys.device.type != 'cpu' or keys.shape[0] <= 4 * _BLOCK:
        scores = queries @ keys.T
        if mask is not None:
            # In place: the matmul's output is ours, and the out-of-place form
            # allocates and faults in a second score matrix.
            scores.masked_fill_(~mask.unsqueeze(0), float('-inf'))
        return torch.topk(scores, k, dim=-1)
    chunk = max(4 * _BLOCK, _CHUNK_ELEMS // max(1, queries.shape[0]))
    tops, cols = [], []
    for start in range(0, keys.shape[0], chunk):
        scores = queries @ keys[start:start + chunk].T
        if mask is not None:
            # A full slab masks nothing, and asking is a host read of chunk/8
            # bytes against a pass over the whole (Q, chunk) score block.
            part = mask[start:start + chunk]
            if not bool(part.all()):
                scores.masked_fill_(~part.unsqueeze(0), float('-inf'))
        top, col = _blocked_topk(scores, k)
        tops.append(top)
        cols.append(col + start)
    if len(tops) == 1:
        return tops[0], cols[0]
    top, at = torch.topk(torch.cat(tops, 1), k, dim=-1)
    return top, torch.gather(torch.cat(cols, 1), 1, at)


class StateRouter(nn.Module):
    """
    `(B, N)` state -> `(B, K)` unit-norm routing key.

    Args:
        dim (int): State width.
        key_dim (int): Signature width. Defaults to `max(8, dim // 8)`.
        seed (int): Draws the projection. Two stores built with the same seed
            and widths address each other's keys, which is what makes a shard
            portable between runs.
        device: Where the projection lives.
    """

    def __init__(self, dim, key_dim=None, seed=1337, device=None):
        super().__init__()
        self.dim = int(dim)
        self.key_dim = int(key_dim) if key_dim is not None else max(8, self.dim // 8)
        self.seed = int(seed)
        # Drawn from its own generator so building a router consumes none of
        # the model's RNG: a vault-on and a vault-off model at the same seed
        # must share a core, or the ablation has two variables.
        gen = torch.Generator(device='cpu').manual_seed(self.seed)
        projection = torch.randn(self.dim, self.key_dim, generator=gen) \
            / (self.key_dim ** 0.5)
        self.register_buffer('projection', projection.to(device))

    def forward(self, states):
        keys = states.detach().to(self.projection.dtype) @ self.projection
        # Unit norm, so a dot product is a cosine and the index needs no
        # per-query normalization.
        return torch.nn.functional.normalize(keys, dim=-1, eps=1e-12)

    def extra_repr(self):
        return f"dim={self.dim}, key_dim={self.key_dim}, seed={self.seed} (frozen)"


@runtime_checkable
class IndexBackend(Protocol):
    """A nearest-neighbour backend over unit-norm keys."""

    def search(self, queries: torch.Tensor, k: int): ...


class ExactCosineIndex:
    """
    Vectorized exact cosine search: one matmul against the key matrix.

    Exact rather than approximate, because at the scale a single consumer rig
    holds this *is* the fast option — a `(Q, K) @ (K, M)` matmul over a million
    keys is one kernel, and an ANN structure only starts winning once the key
    matrix no longer fits. `hnswlib`/`faiss` plug in behind the same `search`
    signature when it does.

    Capacity grows by doubling, so appending a spilled batch is `O(batch)`
    amortized rather than a full reallocation — and the cold index therefore
    never has to be rebuilt from disk during a run.
    """

    def __init__(self, key_dim, device='cpu'):
        self.key_dim = int(key_dim)
        self.device = torch.device(device)
        self._keys = torch.zeros(0, self.key_dim, device=self.device)
        self._payload = torch.zeros(0, 2, dtype=torch.int64, device=self.device)
        self._tags = torch.zeros(0, dtype=torch.int64, device=self.device)
        self._count = 0

    def __len__(self):
        return self._count

    # Views over the filled prefix: the backing tensors are overallocated.
    @property
    def keys(self):
        return self._keys[:self._count]

    @property
    def payload(self):
        return self._payload[:self._count]

    @property
    def tags(self):
        return self._tags[:self._count]

    def _reserve(self, rows):
        want = self._count + rows
        if want <= self._keys.shape[0]:
            return
        capacity = max(1024, self._keys.shape[0])
        while capacity < want:
            capacity *= 2
        opts = dict(device=self.device)
        keys = torch.zeros(capacity, self.key_dim, **opts)
        payload = torch.zeros(capacity, 2, dtype=torch.int64, **opts)
        tags = torch.zeros(capacity, dtype=torch.int64, **opts)
        keys[:self._count] = self._keys[:self._count]
        payload[:self._count] = self._payload[:self._count]
        tags[:self._count] = self._tags[:self._count]
        self._keys, self._payload, self._tags = keys, payload, tags

    def rebuild(self, keys, payload, tags=None):
        """Replace the index contents."""
        rows = keys.shape[0]
        self._count = 0
        self._keys = torch.zeros(0, self.key_dim, device=self.device)
        self._payload = torch.zeros(0, 2, dtype=torch.int64, device=self.device)
        self._tags = torch.zeros(0, dtype=torch.int64, device=self.device)
        if rows:
            self.add(keys, payload, tags)

    def add(self, keys, payload, tags=None):
        """
        Append rows. Amortized `O(batch)`.

        This is what makes an L2 -> L3 spill cheap: the alternative — marking
        the index dirty and re-reading every key on disk at the next query —
        is `O(N_L3)` on a path that runs whenever a commit displaces a row.
        """
        rows = keys.shape[0]
        if rows == 0:
            return
        self._reserve(rows)
        at = self._count
        self._keys[at:at + rows] = keys.detach().to(self.device, torch.float32)
        self._payload[at:at + rows] = torch.as_tensor(
            np.asarray(payload, dtype=np.int64).reshape(rows, 2),
            device=self.device)
        if tags is not None:
            self._tags[at:at + rows] = torch.as_tensor(
                np.asarray(tags, dtype=np.int64).reshape(rows), device=self.device)
        else:
            self._tags[at:at + rows] = 0
        self._count = at + rows

    def replace(self, rows, keys, payload, tags=None):
        """
        Give `rows` the keys and tags of the records that replaced theirs in
        place. Returns False, changing nothing, if a row is not at `payload`.
        """
        at = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=self.device)
        where = torch.as_tensor(np.asarray(payload, dtype=np.int64).reshape(-1, 2),
                                device=self.device)
        if not torch.equal(self._payload[at], where):
            return False
        self._keys[at] = keys.detach().to(self.device, torch.float32)
        self._tags[at] = (0 if tags is None else
                          torch.as_tensor(np.asarray(tags, dtype=np.int64), device=self.device))
        return True

    def search(self, queries, k, tag=None):
        return self.search_from(queries, k, 0, tag=tag)

    def search_from(self, queries, k, start, tag=None):
        """
        Top-k by cosine over rows `start:`. Returns `(scores, rows)`, both `(Q, k)`.

        `rows` indexes the index's own key order; -1 marks a slot the index
        could not fill. `tag` restricts the search to one label by scoring the
        rest at -inf, which keeps the filter inside the same single matmul —
        and compares against a resident tag tensor rather than rebuilding a
        mask from numpy on every query.
        """
        q = queries.detach().to(self.device, torch.float32)
        if self._count <= start:
            empty = torch.full((q.shape[0], k), -1, dtype=torch.long,
                               device=self.device)
            return torch.zeros(q.shape[0], k, device=self.device), empty

        allowed = None if tag is None else self.tags[start:] == int(tag)
        top, rows = topk_cosine(q, self.keys[start:], k, allowed)
        rows = rows + start
        take = top.shape[1]
        if take < k:
            pad = k - take
            top = torch.cat((top, torch.zeros(q.shape[0], pad, device=self.device)), -1)
            rows = torch.cat((rows, torch.full((q.shape[0], pad), -1,
                                               dtype=torch.long, device=self.device)), -1)
        # A masked-out row scores -inf; report it as unfilled rather than as a
        # match the caller would then try to read.
        rows = rows.masked_fill(torch.isinf(top), -1)
        top = top.masked_fill(torch.isinf(top), 0.0)
        return top, rows

    def locations(self, rows):
        """The `(shard, slot)` payload for index rows, dropping unfilled ones."""
        flat = rows.reshape(-1).detach().cpu().numpy()
        keep = flat >= 0
        if not keep.any():
            return np.zeros((0, 2), dtype=np.int64), keep
        picked = torch.from_numpy(flat[keep]).to(self.device)
        return self.payload.index_select(0, picked).cpu().numpy(), keep


class StateIndex:
    """
    The router plus a backend, kept in sync with a `TieredStateStore`.

    The index covers the cold tier; the resident slabs are searched directly,
    since they are a fixed-size matrix already where the compute is.

    The cold key matrix lives in **host RAM** by default. On CUDA it would sit
    in VRAM outside `TierBudget` entirely — 13.2 MiB at 100k states, 488 MiB
    at 4M, and linear in the store, so it is an OOM waiting on an 8 GB GPU.

    `index_device='cuda'` is the other side of that trade and it is a large
    one: measured at `key_dim=32`, batch 64, top-k 8, an exact search takes
    6.6 ms on the host against 0.58 ms on the device at 100k states (11x), and
    95.6 against 4.6 ms at 1M (21x). Worth taking when the vault is small
    enough that the matrix fits beside the model with room left.

    Either way an exact search is `O(N)` — one matmul plus one top-k over
    every key. That is the fast option while the matrix fits in cache-friendly
    memory, and it is why `ExactCosineIndex` is swappable: an ANN backend
    behind the same `search` signature is what breaks the linear term.
    """

    def __init__(self, store, router=None, backend=None, seed=1337,
                 index_device='cpu'):
        # A prefetch runs the cold search on the I/O worker while the caller
        # may be searching or spilling, so every mutation of the backend is
        # serialized. Without it a `rebuild` zeroes the buffers under an `add`
        # that is mid-write, which surfaces as a shape error from a resize
        # that looked correct in isolation.
        self._lock = threading.RLock()
        self.store = store
        self.router = router or StateRouter(store.dim, store.key_dim, seed=seed,
                                           device=store.device)
        if self.router.key_dim != store.key_dim:
            raise ValueError(
                f"router emits {self.router.key_dim}-wide keys, store holds "
                f"{store.key_dim}")
        self.backend = backend or ExactCosineIndex(store.key_dim, index_device)
        self._dirty = True
        # Bumped by every rebuild and every record replaced in place: rows
        # below a remembered count still address the same keys only while the
        # generation holds.
        self._generation = 0
        self._memo = None
        # Grown incrementally as rows spill, so a commit never makes the next
        # recall pay a full rebuild from disk.
        store._spill_hooks.append(self._on_spill)

    def _on_spill(self, keys, locations, tags):
        with self._lock:
            if self._dirty:
                # Nothing to add onto yet; the next refresh reads the store.
                return
            locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
            # Every shard but the last is full, so a record's row in key
            # order is `shard * capacity + slot`: rows below the count were
            # overwritten in place, the rest appended.
            rows = locations[:, 0] * self.store.l3.shard_capacity + locations[:, 1]
            old = rows < len(self.backend)
            if not old.any():
                self.backend.add(keys, locations, tags)
                return
            replace = getattr(self.backend, 'replace', None)
            if replace is None or not old.all() or not replace(rows, keys, locations, tags):
                self._dirty = True
                return
            # A remembered ranking may hold a row whose key just changed.
            self._generation += 1

    def key_of(self, states):
        return self.router(states)

    def mark_dirty(self):
        self._dirty = True

    def refresh(self, force=False):
        """Rebuild the cold index from the shards. Cheap when nothing changed."""
        with self._lock:
            if not (self._dirty or force) or self.store.l3 is None:
                return len(self.backend)
            keys, locations = self.store.l3.keys_matrix()
            meta = self.store.l3.meta_matrix()
            tags = meta['tag'].astype(np.int64) if meta.size else None
            self.backend.rebuild(keys, locations, tags)
            self._generation += 1
            self._memo = None
            self._dirty = False
            return len(self.backend)

    # -- queries ------------------------------------------------------------ #

    def search_slab(self, slab, queries, k, tag=None):
        """
        Top-k among a resident slab's valid rows. Returns `(scores, slots)`.

        Scored in one matmul with invalid and tag-mismatched slots masked to
        -inf, rather than gathering the live rows first: `torch.nonzero` is a
        GPU->CPU sync, and this runs on every recall. Keys are stored
        unit-norm, so no per-query normalize either.

        The matmul covers the slab's occupied prefix rather than all of it.
        Slots are handed out lowest-first, so everything ever written lies
        below `slab.high` — and scoring a 256 MiB L2's 228k slots
        when a few hundred are live cost 20 ms of a 24 ms recall to rank rows
        that were all invalid anyway.
        """
        width = min(slab.slots, slab.high)
        if width == 0:
            empty_s = torch.zeros(queries.shape[0], 0, device=queries.device)
            return empty_s, empty_s.to(torch.long)
        keys = slab.keys[:width].to(queries.dtype)
        mask = slab.valid[:width]
        if tag is not None:
            mask = mask & (slab.tag[:width] == int(tag))
        return topk_cosine(queries.to(keys.device), keys, k, mask)

    def search_l1(self, queries, k, tag=None):
        return self.search_slab(self.store.l1, queries, k, tag=tag)

    def search_l2(self, queries, k, tag=None):
        """
        Top-k among L2. Without this every state evicted from L1 is
        unreachable until it reaches disk — a 256 MiB tier answering nothing.
        """
        return self.search_slab(self.store.l2, queries, k, tag=tag)

    def search_cold(self, queries, k, tag=None, remember=None, reuse=None):
        """
        Top-k over L3. Returns `(scores, rows, locations, filled_mask)`.

        Held under the index lock for the whole read, not just the refresh: a
        concurrent spill appends rows and can reallocate the key matrix, and
        the row indices this returns have to address the matrix they were
        ranked against.

        `remember` and `reuse` let a commit's search serve the next recall of
        the same state, which is the wrapper's loop: it commits `h_t` and the
        next call recalls with `model.state`, a detached view of the same
        storage. `remember=states` keeps this result; `reuse=states` takes it
        when `states` is that storage at the same version, under the same tag
        and generation, and searches only the rows appended since — within a
        generation the index is append-only, so the merge is exact.
        """
        with self._lock:
            self.refresh()
            hit = self._recall_memo(reuse, k, tag)
            if hit is not None:
                scores, rows = hit
            else:
                scores, rows = self.backend.search(queries, k, tag=tag)
            if remember is not None and hasattr(self.backend, 'search_from'):
                self._memo = dict(ref=remember, ptr=remember.data_ptr(),
                                  shape=remember.shape,
                                  stride=remember.stride(),
                                  version=remember._version, tag=tag, k=k,
                                  generation=self._generation,
                                  count=len(self.backend),
                                  queries=queries.detach(),
                                  scores=scores, rows=rows)
            locations, filled = self.backend.locations(rows)
            return scores, rows, locations, filled

    def _recall_memo(self, states, k, tag):
        memo = self._memo
        if (states is None or memo is None or memo['tag'] != tag
                or memo['k'] < k or memo['generation'] != self._generation
                or states.data_ptr() != memo['ptr']
                or states.shape != memo['shape']
                or states.stride() != memo['stride']
                or states._version != memo['version']):
            return None
        # One use: the next recall is of a different state.
        self._memo = None
        scores, rows = memo['scores'][:, :k], memo['rows'][:, :k]
        if len(self.backend) > memo['count']:
            new_s, new_r = self.backend.search_from(memo['queries'], k,
                                                    memo['count'], tag=tag)
            # Unfilled slots carry score 0 and row -1; rank them last.
            both_s = torch.cat((scores.masked_fill(rows < 0, float('-inf')),
                                new_s.masked_fill(new_r < 0, float('-inf'))), 1)
            both_r = torch.cat((rows, new_r), 1)
            scores, at = torch.topk(both_s, k, dim=-1)
            rows = torch.gather(both_r, 1, at)
            rows = rows.masked_fill(torch.isinf(scores), -1)
            scores = scores.masked_fill(torch.isinf(scores), 0.0)
        return scores, rows
