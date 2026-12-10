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

from typing import Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn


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
    matrix no longer fits beside the model. `hnswlib`/`faiss` plug in behind
    the same `search` signature when it does.
    """

    def __init__(self, key_dim, device='cpu'):
        self.key_dim = int(key_dim)
        self.device = torch.device(device)
        self.keys = torch.zeros(0, self.key_dim, device=self.device)
        self.payload = np.zeros((0, 2), dtype=np.int64)
        self.tags = np.zeros(0, dtype=np.int64)

    def __len__(self):
        return self.keys.shape[0]

    def rebuild(self, keys, payload, tags=None):
        """Replace the index contents. `payload` is one row per key."""
        self.keys = keys.detach().to(self.device, torch.float32)
        rows = self.keys.shape[0]
        # An emptied store is a valid state (compaction can drop everything),
        # and reshape(0, -1) cannot infer a width from no elements.
        self.payload = (np.zeros((0, 2), dtype=np.int64) if rows == 0
                        else np.asarray(payload, dtype=np.int64).reshape(rows, -1))
        self.tags = (np.zeros(rows, dtype=np.int64) if tags is None
                     else np.asarray(tags, dtype=np.int64).reshape(-1))

    def search(self, queries, k, tag=None):
        """
        Top-k by cosine. Returns `(scores, rows)`, both `(Q, k)`.

        `rows` indexes the index's own key order; -1 marks a slot the index
        could not fill, which happens when it holds fewer than `k` keys.
        `tag` restricts the search to one label by scoring the rest at -inf,
        which keeps the filter inside the same single matmul.
        """
        q = queries.detach().to(self.device, torch.float32)
        if self.keys.shape[0] == 0:
            empty = torch.full((q.shape[0], k), -1, dtype=torch.long,
                               device=self.device)
            return torch.zeros(q.shape[0], k, device=self.device), empty

        scores = q @ self.keys.T
        if tag is not None:
            allowed = torch.from_numpy(self.tags == int(tag)).to(self.device)
            scores = scores.masked_fill(~allowed.unsqueeze(0), float('-inf'))
        take = min(k, scores.shape[1])
        top, rows = torch.topk(scores, take, dim=-1)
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
        return self.payload[flat[keep]], keep


class StateIndex:
    """
    The router plus a backend, kept in sync with a `TieredStateStore`.

    The index covers the cold tier: L1 is searched directly off its own slab
    (it is a few thousand rows and already in VRAM), so only L3 needs a
    structure. `refresh()` is what rebuilds it after writes.
    """

    def __init__(self, store, router=None, backend=None, seed=1337):
        self.store = store
        self.router = router or StateRouter(store.dim, store.key_dim, seed=seed,
                                           device=store.device)
        if self.router.key_dim != store.key_dim:
            raise ValueError(
                f"router emits {self.router.key_dim}-wide keys, store holds "
                f"{store.key_dim}")
        self.backend = backend or ExactCosineIndex(store.key_dim, store.device)
        self._dirty = True

    def key_of(self, states):
        return self.router(states)

    def mark_dirty(self):
        self._dirty = True

    def refresh(self, force=False):
        """Rebuild the cold index from the shards. Cheap when nothing changed."""
        if not (self._dirty or force) or self.store.l3 is None:
            return len(self.backend)
        keys, locations = self.store.l3.keys_matrix()
        meta = self.store.l3.meta_matrix()
        tags = meta['tag'].astype(np.int64) if meta.size else None
        self.backend.rebuild(keys, locations, tags)
        self._dirty = False
        return len(self.backend)

    # -- queries ------------------------------------------------------------ #

    def search_l1(self, queries, k, tag=None):
        """Top-k among resident L1 rows. Returns `(scores, slots)`."""
        slab = self.store.l1
        live = slab.live()
        if live.numel() == 0:
            return (torch.zeros(queries.shape[0], 0, device=self.store.device),
                    torch.zeros(queries.shape[0], 0, dtype=torch.long,
                                device=self.store.device))
        if tag is not None:
            live = live[slab.tag[live] == int(tag)]
            if live.numel() == 0:
                return (torch.zeros(queries.shape[0], 0, device=self.store.device),
                        torch.zeros(queries.shape[0], 0, dtype=torch.long,
                                    device=self.store.device))
        keys = torch.nn.functional.normalize(slab.keys[live], dim=-1, eps=1e-12)
        scores = queries.to(keys.dtype) @ keys.T
        take = min(k, live.numel())
        top, cols = torch.topk(scores, take, dim=-1)
        return top, live[cols]

    def search_cold(self, queries, k, tag=None):
        """Top-k over L3. Returns `(scores, rows, locations, filled_mask)`."""
        self.refresh()
        scores, rows = self.backend.search(queries, k, tag=tag)
        locations, filled = self.backend.locations(rows)
        return scores, rows, locations, filled
