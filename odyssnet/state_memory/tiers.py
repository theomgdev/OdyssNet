"""
The tiered store: a VRAM slab over a pinned host arena over the disk vault.

Both in-memory tiers are preallocated contiguous slabs, so a recall gathers
rows out of one tensor and a promotion writes rows into one tensor — no
allocation on the hot path, and the configured byte ceiling is the allocation
itself rather than something checked after the fact.

L2 exists for the transfer, not for the capacity: a page-locked arena is what
lets `copy_(non_blocking=True)` run on a side stream at full PCIe width while
the compute stream keeps stepping. `prefetch` returns a handle the caller can
hold across intervening work; `handle.wait()` is where the overlap is spent.
"""

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .shard import ShardedStateStore

_EMPTY_LOC = np.zeros((0, 2), dtype=np.int64)


def pinned(shape, dtype=torch.float32, zero=False):
    """
    Page-locked host memory of exactly the bytes asked for.

    `torch.empty(pin_memory=True)` goes through a caching allocator that rounds
    a block up to the next power of two and keeps a freed block for reuse, so a
    10 GiB tier pins 16 and a resize pins the old size and the new one. A tier
    lives for the whole run, so it registers a plain allocation instead, which
    pins what it holds and is unpinned before it is freed.
    """
    nbytes = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
    if not nbytes:
        return torch.empty(shape, dtype=dtype)
    base = (np.zeros if zero else np.empty)(nbytes, dtype=np.uint8)
    rt = torch.cuda.cudart()
    err = rt.cudaHostRegister(base.ctypes.data, nbytes, 0)
    if err != rt.cudaError.success:
        raise MemoryError(f"could not pin {nbytes:,} bytes of host memory: {err}")
    # The array frees its buffer after its weak references are cleared, so the
    # pages are unregistered before they are returned.
    weakref.finalize(base, rt.cudaHostUnregister, base.ctypes.data)
    return torch.from_numpy(base).view(dtype).view(*shape)


class TierBudget:
    """
    Byte ceilings per tier, with slot counts derived from what a slot costs.

    A budget is given in bytes because that is how the hardware is described.
    The per-slot cost counts everything a tier allocates — the value row, its
    routing key and the metadata columns — so the derived slot count is one
    the allocation actually fits inside rather than one that only accounts for
    the payload.

    `l3_bytes` caps the disk tier by the size of its shard files. Once they
    are full, a spill overwrites the least useful records that no warm tier
    holds instead of growing; a store reopened under a smaller cap keeps what
    it holds. `None` leaves the disk tier uncapped.
    """

    #: uid (8) + hits (4) + seen (4) + tag (4) + valid (1) + dirty (1).
    META_BYTES_PER_SLOT = 22

    def __init__(self, dim=None, key_dim=None, l1_bytes=64 << 20,
                 l2_bytes=512 << 20, l1_slots=None, l2_slots=None,
                 l1_dtype=torch.float32, l3_bytes=None):
        if dim is None:
            raise ValueError("TierBudget needs the state width `dim`")
        self.dim = int(dim)
        # Defaults to the projection the vault uses, so a budget built from
        # `dim` alone is still a real ceiling rather than an optimistic one.
        self.key_dim = int(key_dim) if key_dim is not None else max(8, self.dim // 8)
        self.l1_dtype = l1_dtype
        self.l1_bytes = int(l1_bytes)
        self.l2_bytes = int(l2_bytes)
        self.l3_bytes = None if l3_bytes is None else int(l3_bytes)
        # L1's element width decides its own row cost: a bf16 slab buys twice
        # the slots from the same VRAM, and assuming fp32 would throw that
        # away. L2 is always fp32, since a pinned staging arena has no reason
        # to lose precision.
        elem = torch.empty(0, dtype=l1_dtype).element_size()
        self.row_bytes = ((self.dim + self.key_dim) * elem
                          + self.META_BYTES_PER_SLOT)
        self.l2_row_bytes = (self.dim + self.key_dim) * 4 + self.META_BYTES_PER_SLOT
        self._explicit = (l1_slots is not None, l2_slots is not None)
        self.l1_slots = int(l1_slots) if l1_slots is not None else max(
            1, self.l1_bytes // self.row_bytes)
        self.l2_slots = int(l2_slots) if l2_slots is not None else max(
            1, self.l2_bytes // self.l2_row_bytes)
        # An explicit slot count defines the ceiling rather than violating it,
        # so "allocation fits the budget" holds however a budget was expressed.
        if self._explicit[0]:
            self.l1_bytes = self.l1_slots * self.row_bytes
        if self._explicit[1]:
            self.l2_bytes = self.l2_slots * self.l2_row_bytes

    def __repr__(self):
        l3 = '' if self.l3_bytes is None else f", l3={self.l3_bytes >> 20} MiB"
        return (f"TierBudget(dim={self.dim}, key_dim={self.key_dim}, "
                f"l1_dtype={self.l1_dtype}, row={self.row_bytes} B, "
                f"l1={self.l1_slots} slots/{self.l1_bytes >> 20} MiB, "
                f"l2={self.l2_slots} slots/{self.l2_bytes >> 20} MiB{l3})")

    def for_key_dim(self, key_dim, l1_dtype=None):
        """
        The same ceilings re-derived for the store's real key width and dtype.

        A budget is usually written from `dim` alone, before the caller knows
        what the router projects to, so a byte ceiling is re-derived to stay a
        real ceiling. A slot count given explicitly *is* the ceiling and
        survives unchanged — a caller who asked for 8 slots gets 8.
        """
        l1_dtype = self.l1_dtype if l1_dtype is None else l1_dtype
        if int(key_dim) == self.key_dim and l1_dtype == self.l1_dtype:
            return self
        return TierBudget(
            dim=self.dim, key_dim=key_dim, l1_dtype=l1_dtype,
            l1_bytes=self.l1_bytes, l2_bytes=self.l2_bytes,
            l1_slots=self.l1_slots if self._explicit[0] else None,
            l2_slots=self.l2_slots if self._explicit[1] else None,
            l3_bytes=self.l3_bytes,
        )


class _Slab:
    """A fixed-slot value/key table with hybrid LRU + utility eviction."""

    def __init__(self, slots, dim, key_dim, device, dtype, pin=False):
        self.slots, self.dim, self.key_dim = slots, dim, key_dim
        self.device, self.dtype = device, dtype
        if pin:
            self.values = pinned((slots, dim), dtype, zero=True)
            self.keys = pinned((slots, key_dim), dtype, zero=True)
        else:
            self.values = torch.zeros(slots, dim, device=device, dtype=dtype)
            self.keys = torch.zeros(slots, key_dim, device=device, dtype=dtype)
        self.uid = torch.zeros(slots, dtype=torch.int64, device=device)
        self.hits = torch.zeros(slots, dtype=torch.int32, device=device)
        self.seen = torch.zeros(slots, dtype=torch.int32, device=device)
        self.tag = torch.zeros(slots, dtype=torch.int32, device=device)
        self.valid = torch.zeros(slots, dtype=torch.bool, device=device)
        # A slot whose stored value has moved on from what L3 holds. Persisted
        # on eviction rather than dropped, or an EMA merge against a record
        # that already has a home is silently lost.
        self.dirty = torch.zeros(slots, dtype=torch.bool, device=device)
        # `(shard, slot)` for every resident row, so an eviction knows whether
        # the row is already on disk or still has to be written there.
        self.home = np.full((slots, 2), -1, dtype=np.int64)
        # Free slots tracked on the host as a mask: the device-side
        # alternative (`torch.nonzero(~valid)`) costs a GPU->CPU sync on every
        # write and drop. Allocation takes the lowest free slots, so the
        # occupied region is a prefix and `_high` (one past the highest slot
        # in use) bounds both the allocator's scan and a search's width.
        self._is_free = np.ones(slots, dtype=bool)
        self._n_free = slots
        self._high = 0

    @property
    def high(self):
        """One past the highest slot ever written — the search's width."""
        return self._high

    @property
    def fill(self):
        return self.slots - self._n_free

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size()
                   for t in (self.values, self.keys, self.uid, self.hits,
                             self.seen, self.tag, self.valid, self.dirty))

    def free_slots(self, want, clock):
        """
        `want` writable slot indices, evicting the least useful if needed.

        Returns `(slots, victims)`; `victims` are the slots whose current
        contents have to be demoted before being overwritten.
        """
        if want > self.slots:
            raise ValueError(f"{want} rows into a {self.slots}-slot tier")
        # Holes below the high-water mark first, then fresh slots above it:
        # O(high) and deterministic, never a sort over the whole arena.
        chosen = np.flatnonzero(self._is_free[:self._high])[:want]
        above = min(want - chosen.size, self.slots - self._high)
        if above:
            chosen = np.concatenate(
                (chosen, np.arange(self._high, self._high + above)))
        short = want - chosen.size
        chosen = torch.from_numpy(chosen.astype(np.int64)).to(self.device)
        if short == 0:
            return chosen, torch.zeros(0, dtype=torch.long, device=self.device)
        # Hit rate since last use: one expression, no tunable mixing weight.
        # A never-hit stale row sinks on its own, a hot row survives age.
        age = (clock - self.seen).clamp(min=0).to(torch.float32)
        utility = (self.hits.to(torch.float32) + 1.0) / (age + 1.0)
        utility = utility.masked_fill(~self.valid, float('inf'))
        victims = torch.topk(utility, short, largest=False).indices
        return torch.cat((chosen, victims)), victims

    def write(self, slots, values, keys, uid, clock, hits=None, tag=None,
              dirty=False, home=None):
        self.values[slots] = values.to(self.device, self.dtype)
        # Stored unit-norm, so a search is one matmul with no per-query
        # normalize: the router already emits unit keys and a merge
        # re-normalizes, so this only matters for a hand-supplied key.
        key = keys.to(self.device, self.dtype)
        self.keys[slots] = torch.nn.functional.normalize(key, dim=-1, eps=1e-12)
        self.uid[slots] = uid.to(self.device)
        self.hits[slots] = (torch.zeros_like(slots, dtype=torch.int32)
                            if hits is None else hits.to(self.device, torch.int32))
        self.tag[slots] = (torch.zeros_like(slots, dtype=torch.int32)
                           if tag is None else tag.to(self.device, torch.int32))
        self.seen[slots] = clock
        self.valid[slots] = True
        self.dirty[slots] = (dirty.to(self.device) if torch.is_tensor(dirty)
                             else bool(dirty))
        # A fresh write has no home on disk unless one is handed over; a slot
        # reused from an evicted row would otherwise inherit its home and be
        # treated as already persisted.
        rows = slots.detach().cpu().numpy()
        self.home[rows] = -1 if home is None else home
        if rows.size:
            rows = np.unique(rows)
            self._n_free -= int(self._is_free[rows].sum())
            self._is_free[rows] = False
            self._high = max(self._high, int(rows.max()) + 1)

    def touch(self, slots, clock):
        self.hits[slots] += 1
        self.seen[slots] = clock

    def drop(self, slots):
        self.valid[slots] = False
        self.dirty[slots] = False
        rows = slots.detach().cpu().numpy()
        self.home[rows] = -1
        if not rows.size:
            return
        rows = np.unique(rows)
        self._n_free += int((~self._is_free[rows]).sum())
        self._is_free[rows] = True
        # The mark retreats when the top of the occupied region empties, or a
        # slab that once cycled rows through a wide arena searches every slot
        # it ever touched.
        if self._high and self._is_free[self._high - 1]:
            used = np.flatnonzero(~self._is_free[:self._high])
            self._high = int(used[-1]) + 1 if used.size else 0

    def live(self):
        return torch.nonzero(self.valid, as_tuple=False).flatten()

    def utility(self, slots, clock):
        """The eviction utility `(hits+1)/(age+1)` of `slots`."""
        age = (clock - self.seen[slots]).clamp(min=0).to(torch.float32)
        return (self.hits[slots].to(torch.float32) + 1.0) / (age + 1.0)

    def compacted(self, slots, keep):
        """
        A new `slots`-slot slab holding the rows `keep`, packed from slot 0.

        Packing keeps the occupied region a prefix, which is what bounds the
        allocator's scan and a search's width.
        """
        pin = self.values.device.type == 'cpu' and self.values.is_pinned()
        new = _Slab(slots, self.dim, self.key_dim, self.device, self.dtype, pin=pin)
        n = int(keep.numel())
        if n:
            dst = torch.arange(n, device=self.device)
            for name in ('values', 'keys', 'uid', 'hits', 'seen', 'tag', 'valid', 'dirty'):
                getattr(new, name)[dst] = getattr(self, name)[keep]
            new.home[:n] = self.home[keep.detach().cpu().numpy()]
            new._is_free[:n] = False
            new._n_free = slots - n
            new._high = n
        return new


class TransferHandle:
    """
    An in-flight recall. `wait()` is where the caller joins it.

    With a worker the whole chain — disk read, pinned staging, side-stream
    H2D with its event recorded — runs off-thread, so `wait()` collects a
    result that is already on its way rather than starting the transfer.

    Holding the staging tensor alive is not optional: the H2D copy reads
    pinned host memory asynchronously, so a source freed before the event
    fires is a read of released memory rather than an error.
    """

    __slots__ = ('tensor', 'event', '_src', 'rows', 'locations', '_future',
                 'keys', 'meta')

    def __init__(self, tensor, event, src, rows, locations, future=None,
                 keys=None, meta=None):
        self.tensor, self.event, self._src = tensor, event, src
        self.rows, self.locations = rows, locations
        self._future = future
        # Host-side keys and `uid`/`hits`/`tag` of the promoted rows, read in
        # the same pass as the payload, so admitting them costs no second read.
        self.keys, self.meta = keys, meta

    def wait(self):
        if self._future is not None:
            (self.tensor, self.event, self._src,
             self.keys, self.meta) = self._future.result()
            self._future = None
        if self.event is not None:
            here = torch.cuda.current_stream()
            here.wait_event(self.event)
            self.event = None
            # Allocated on the side stream: without this, freeing it lets the
            # next transfer overwrite it while this stream still reads it.
            self.tensor.record_stream(here)
        return self.tensor

    @property
    def ready(self):
        if self._future is not None:
            return self._future.done()
        return self.event is None or self.event.query()


class TieredStateStore:
    """
    L1 (VRAM) over L2 (pinned host) over L3 (sharded mmap).

    Args:
        dim (int): State width.
        key_dim (int): Routing key width.
        root (str): Directory for the L3 shards. `None` runs without a cold
            tier — L2 then becomes the floor and eviction from it discards.
        budget (TierBudget, optional): Byte ceilings. Defaults to 64 MiB VRAM
            and 512 MiB host, which is deliberately modest: an 8 GB GPU is the
            target and the slab competes with the model.
        device: Compute device for L1.
        codec (str): On-disk payload codec.
        shard_capacity (int): Records per `.ostate` shard.
        stream (bool): Use a dedicated CUDA stream for L2 transfers.
        io_workers (int): Background threads for disk reads. 1 by default.
            The read is a `Tensor.index_select` over file-backed storage
            rather than a `numpy` fancy index, which matters here: `numpy`'s
            gather holds the GIL for its whole duration and an OdyssNet step
            is a Python loop issuing `T` kernels, so a worker using `numpy`
            starved the very launcher it was meant to run behind (measured
            32.1 ms inline against 36.8 ms with a worker over 20 rounds of a
            32-step forward). The torch gather releases the GIL and is ~4x
            faster besides (16.21 → 3.76 ms at 65,536 x 256 floats, with the
            main thread's tick gap flat at ~0.35 ms instead of tracking the
            read), which turns that regression into a small win. 0 keeps every
            read on the calling thread.
        async_max_rows (int): Above this row count an `async_=True` promotion
            runs inline even when a worker exists — a cap on how much work a
            single handoff may carry.
        l1_dtype: Element type of the L1 slab. Defaults to fp32; bf16 or fp16
            doubles the slots a VRAM budget buys, and `TierBudget.row_bytes`
            is computed from it rather than assuming four bytes.
        staging_rows (int, optional): Rows in the preallocated pinned staging
            buffer, which bounds one promotion. Defaults to L2's slot count,
            capped so the buffer cannot dwarf the arena it stages for.
    """

    def __init__(self, dim, key_dim, root=None, budget=None, device='cpu',
                 codec='fp32', shard_capacity=4096, stream=True,
                 verify_reads=False, io_workers=1, async_max_rows=131072,
                 l1_dtype=torch.float32, staging_rows=None):
        self.dim, self.key_dim = int(dim), int(key_dim)
        self.device = torch.device(device)
        self.l1_dtype = l1_dtype
        self.budget = (budget or TierBudget(dim=self.dim, key_dim=self.key_dim,
                                            l1_dtype=l1_dtype))
        if self.budget.dim != self.dim:
            raise ValueError(
                f"budget was sized for dim {self.budget.dim}, store is dim {self.dim}")
        # The byte ceiling is the authority, so a budget written against a
        # different key width or element type is re-derived rather than
        # silently exceeded.
        self.budget = self.budget.for_key_dim(self.key_dim, l1_dtype=l1_dtype)

        self.l1 = _Slab(self.budget.l1_slots, self.dim, self.key_dim,
                        self.device, l1_dtype)
        # Pinning is a CUDA allocation; on a CPU-only host the arena is plain.
        pin = self.device.type == 'cuda'
        self.l2 = _Slab(self.budget.l2_slots, self.dim, self.key_dim,
                        torch.device('cpu'), torch.float32, pin=pin)

        self.l3 = None
        if root is not None:
            self.l3 = ShardedStateStore(root, dim=self.dim, key_dim=self.key_dim,
                                        shard_capacity=shard_capacity,
                                        codec=codec, verify_reads=verify_reads)

        # A dedicated pinned buffer one promotion is gathered into. Indexing
        # the arena directly returns pageable memory, which makes
        # `copy_(non_blocking=True)` synchronous without saying so.
        rows = int(staging_rows) if staging_rows else min(self.l2.slots, 65536)
        self._staging = (pinned((max(1, rows), self.dim), zero=True) if pin else
                         torch.zeros(max(1, rows), self.dim))
        self._staging_event = None
        # The foreground L2 read has its own pinned pair, so a recall never
        # waits on, or overwrites, a promotion's buffer in flight.
        self._l2_out = None
        self._l2_event = None

        self._stream = (torch.cuda.Stream(device=self.device)
                        if stream and self.device.type == 'cuda' else None)
        # One lock over the shared L2 arena and L3 metadata, so a worker
        # promotion and a foreground insert cannot interleave on them.
        self._lock = threading.RLock()
        self._io = (ThreadPoolExecutor(max_workers=io_workers,
                                       thread_name_prefix='statevault-io')
                    if self.l3 is not None and io_workers > 0 else None)
        self._owns_io = self._io is not None
        self.async_max_rows = int(async_max_rows)
        # Run on from the disk: against a restarted clock every record on it
        # would read as used in the future, its age clamped to zero.
        self.clock = 0 if self.l3 is None else self.l3._clock
        # Tier hit counts are not here: they are reductions over a score
        # matrix, so `VaultTelemetry` owns them and accumulates them on device.
        # A second copy kept here would be either a stale zero or the sync it
        # exists to avoid.
        self.stats = {
            'misses': 0,
            'promotions': 0, 'evictions_l1': 0, 'evictions_l2': 0,
            'writes': 0, 'merges': 0, 'transfer_rows': 0,
            'spilled': 0, 'write_backs': 0, 'dropped': 0,
        }
        # Called with the rows a spill just wrote to L3, appended or over
        # dropped records, so the cold index follows by `O(batch)` instead of
        # re-reading every key on disk.
        self._spill_hooks = []
        self._next_uid = 1 if self.l3 is None else self.l3._next_uid
        # Records L3 may hold: whole shard files within `l3_bytes`.
        self._l3_cap = (None if self.l3 is None or self.budget.l3_bytes is None else
                        self.budget.l3_bytes // self.l3.shard_bytes * self.l3.shard_capacity)
        self._victims = None
        # Records being admitted: not yet resident, but no longer to be dropped.
        self._incoming = np.zeros(0, dtype=np.int64)

    # -- bookkeeping -------------------------------------------------------- #

    def tick(self):
        self.clock += 1
        return self.clock

    def _uids(self, rows):
        if self.l3 is not None:
            return torch.from_numpy(self.l3.allocate_uids(rows).astype(np.int64))
        uids = torch.arange(self._next_uid, self._next_uid + rows,
                            dtype=torch.int64)
        self._next_uid += rows
        return uids

    @property
    def resident(self):
        """Rows held per tier. A promoted row is counted in both its tier and
        L3, since it is resident in both — see `distinct` for a state count."""
        return {'l1': self.l1.fill, 'l2': self.l2.fill,
                'l3': 0 if self.l3 is None else self.l3.count}

    @property
    def distinct(self):
        """
        How many distinct states the store holds.

        A promoted row is a *copy* of an L3 record, so summing `resident`
        double-counts it: a read-only workload would appear to grow the store.
        A row whose `home` is set is already on disk and counted there.
        """
        cold = 0 if self.l3 is None else self.l3.count
        uncommitted = 0
        for slab in (self.l1, self.l2):
            if slab.fill == 0:
                continue
            live = slab.live().detach().cpu().numpy()
            uncommitted += int((slab.home[live, 0] < 0).sum())
        return cold + uncommitted

    def resident_homes(self):
        """
        Flattened `(shard, slot)` of every record a warm tier already holds.

        `shard * capacity + slot` is injective because a slot index is always
        below the shard capacity, so one integer identifies a record.
        """
        stride = self.l3.shard_capacity
        parts = []
        for slab in (self.l1, self.l2):
            if slab.fill == 0:
                continue
            home = slab.home[:slab.high]
            live = home[home[:, 0] >= 0]
            if live.size:
                parts.append(live[:, 0] * stride + live[:, 1])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def footprint(self):
        return {'l1_bytes': self.l1.bytes, 'l2_bytes': self.l2.bytes,
                'l3_bytes': 0 if self.l3 is None else self.l3.disk_bytes()}

    # -- sizing ------------------------------------------------------------- #

    def resize(self, l1_slots=None, l2_slots=None):
        """
        Reallocate L1 and/or L2 with new slot counts, keeping what fits.

        A shrinking tier keeps its most useful rows and demotes the rest one
        tier down, as an eviction would: L1 into L2, L2 onto disk. Without a
        disk tier L2 cannot shrink below the rows it holds, since there would
        be nowhere to put them. Call between steps, not inside one: a recall's
        slot indices do not survive the move.
        """
        with self._lock:
            grow2 = l2_slots is not None and int(l2_slots) > self.l2.slots
            if grow2:
                self.l2 = self.l2.compacted(int(l2_slots), self.l2.live())
            if l1_slots is not None and int(l1_slots) != self.l1.slots:
                self.l1 = self._shrink_or_grow(self.l1, int(l1_slots), self._demote_from_l1)
            if l2_slots is not None and not grow2 and int(l2_slots) != self.l2.slots:
                if self.l3 is None and self.l2.fill > int(l2_slots):
                    raise ValueError(
                        f"L2 holds {self.l2.fill} rows and there is no disk tier; "
                        f"it cannot shrink to {int(l2_slots)} slots")
                self.l2 = self._shrink_or_grow(self.l2, int(l2_slots), self._demote_from_l2)
            self.budget = TierBudget(dim=self.dim, key_dim=self.key_dim,
                                     l1_dtype=self.l1_dtype,
                                     l1_slots=self.l1.slots, l2_slots=self.l2.slots,
                                     l3_bytes=self.budget.l3_bytes)
        return self.budget

    def _shrink_or_grow(self, slab, slots, demote):
        if slots < 1:
            raise ValueError(f"a tier needs at least one slot, got {slots}")
        live = slab.live()
        if live.numel() > slots:
            order = torch.argsort(slab.utility(live, self.clock), descending=True,
                                  stable=True)
            demote(live[order[slots:]])
            live = slab.live()
        return slab.compacted(slots, live)

    def read_counts(self):
        """
        Hits per distinct state, over every tier: what a recall has used.

        A promoted row is a copy of an L3 record; its resident hit count is
        the live one, so each `uid` is counted once, at its highest.
        """
        uids, hits = [], []
        for slab in (self.l1, self.l2):
            live = slab.live()
            if live.numel():
                uids.append(slab.uid[live].cpu().numpy().astype(np.int64))
                hits.append(slab.hits[live].cpu().numpy().astype(np.int64))
        if self.l3 is not None and self.l3.count:
            meta = self.l3.meta_matrix()
            uids.append(np.asarray(meta['uid']).astype(np.int64))
            hits.append(np.asarray(meta['hits']).astype(np.int64))
        if not uids:
            return np.zeros(0, dtype=np.int64)
        uids, hits = np.concatenate(uids), np.concatenate(hits)
        order = np.lexsort((-hits, uids))
        first = np.ones(len(order), dtype=bool)
        first[1:] = uids[order][1:] != uids[order][:-1]
        return hits[order][first]

    # -- insertion ---------------------------------------------------------- #

    def insert(self, states, keys, tags=None):
        """
        Admit new states at L1. Returns their uids.

        Rows displaced from L1 fall to L2 and rows displaced from L2 are
        flushed to L3, so a write never silently loses a state while a cold
        tier exists. `tags` is a caller-supplied `(rows,)` int label, carried
        all the way to disk for filtered queries.
        """
        # Under the store lock: an I/O worker reads and touches L3 while a
        # caller's write cascades down into it.
        with self._lock:
            return self._insert(states, keys, tags)

    def _insert(self, states, keys, tags=None):
        states = states.detach()
        keys = keys.detach()
        rows = states.shape[0]
        if rows == 0:
            return torch.zeros(0, dtype=torch.int64)
        if states.shape[1] != self.dim:
            raise ValueError(f"state width {states.shape[1]} != store dim {self.dim}")

        # A batch wider than L1 is admitted in slab-sized runs rather than
        # rejected: each run displaces the previous one down the cascade, which
        # is the same path a long sequence of smaller inserts takes.
        if rows > self.l1.slots:
            parts = []
            for start in range(0, rows, self.l1.slots):
                stop = min(start + self.l1.slots, rows)
                parts.append(self._insert(
                    states[start:stop], keys[start:stop],
                    None if tags is None else tags[start:stop]))
            return torch.cat(parts)

        clock = self.tick()
        uids = self._uids(rows)
        slots, victims = self.l1.free_slots(rows, clock)
        if victims.numel():
            self._demote_from_l1(victims)
        self.l1.write(slots[:rows], states, keys, uids, clock, tag=tags)
        self.stats['writes'] += rows
        return uids

    def _demote_from_l1(self, victims):
        """L1 -> L2, carrying homes and dirty flags so nothing is lost."""
        if victims.numel() > self.l2.slots:
            for start in range(0, victims.numel(), self.l2.slots):
                self._demote_from_l1(victims[start:start + self.l2.slots])
            return
        self.stats['evictions_l1'] += int(victims.numel())
        clock = self.clock
        values = self.l1.values[victims].to('cpu', torch.float32)
        keys = self.l1.keys[victims].to('cpu', torch.float32)
        uid = self.l1.uid[victims].to('cpu')
        hits = self.l1.hits[victims].to('cpu')
        tag = self.l1.tag[victims].to('cpu')
        rows = victims.detach().cpu().numpy()
        homes = self.l1.home[rows]
        # Each row carries its own dirty flag down: its value has moved on
        # from what L3 holds. One flag for the batch would turn every clean
        # neighbour of a merged row into a disk write-back.
        dirty = self.l1.dirty[victims].to('cpu')

        slots, l2_victims = self.l2.free_slots(int(victims.numel()), clock)
        if l2_victims.numel():
            self._demote_from_l2(l2_victims)
        target = slots[:victims.numel()]
        self.l2.write(target, values, keys, uid, clock, hits=hits, tag=tag,
                      dirty=dirty, home=homes)
        self.l1.drop(victims)

    def _demote_from_l2(self, victims):
        """
        L2 -> L3. Fresh rows are appended; dirty rows rewrite their record.

        Without the dirty path a state that already has an L3 home and was
        then EMA-merged in L1 or L2 loses the merge on eviction — the write
        looks like a no-op because the row "is already on disk".
        """
        self.stats['evictions_l2'] += int(victims.numel())
        if self.l3 is None:
            self.l2.drop(victims)
            return
        idx = victims.detach().cpu().numpy()
        homes = self.l2.home[idx]
        fresh = np.flatnonzero(homes[:, 0] < 0)
        if fresh.size:
            self._spill(victims[torch.from_numpy(fresh)])

        dirty = np.flatnonzero((homes[:, 0] >= 0)
                               & self.l2.dirty[victims].cpu().numpy())
        for row in dirty:
            slot = int(idx[row])
            self.l3.overwrite(homes[row], self.l2.values[slot],
                              self.l2.keys[slot])
        self.stats['write_backs'] += int(dirty.size)
        self.l2.drop(victims)

    def _spill(self, take):
        """
        Write the fresh L2 rows `take` to L3: appended while the cap has room,
        then over the least useful records no warm tier holds.
        """
        n = take.numel()
        room = n if self._l3_cap is None else max(0, self._l3_cap - self.l3.count)
        spots = self._l3_victims(n - room) if n > room else _EMPTY_LOC
        if room + len(spots) < n:
            # Every record left on disk is held by a warm tier: the least
            # useful rows of the spill itself are the ones dropped.
            order = torch.argsort(self.l2.utility(take, self.clock), descending=True,
                                  stable=True)
            take = take[order[:room + len(spots)]]
            self.stats['dropped'] += n - take.numel()
        values, keys = self.l2.values[take], self.l2.keys[take]
        tags = self.l2.tag[take].cpu().numpy().astype(np.int64)
        meta = {
            'uid': self.l2.uid[take].cpu().numpy().astype(np.uint64),
            'hits': self.l2.hits[take].cpu().numpy().astype(np.uint32),
            'last_access': np.full(take.numel(), self.clock, dtype=np.uint32),
            'energy': values.pow(2).mean(dim=1).sqrt().cpu().numpy().astype(np.float32),
            'tag': tags.astype(np.uint32),
        }
        cut = min(room, take.numel())
        if cut:
            written = self.l3.append(values[:cut], keys[:cut],
                                     {k: v[:cut] for k, v in meta.items()})
            self._on_spill(keys[:cut], written, tags[:cut])
        if len(spots):
            self.l3.replace(spots, values[cut:], keys[cut:],
                            {k: v[cut:] for k, v in meta.items()})
            self.stats['dropped'] += len(spots)
            self._on_spill(keys[cut:], spots, tags[cut:])
        self.stats['spilled'] += take.numel()

    def _l3_victims(self, n):
        """
        Up to `n` L3 locations to overwrite: the least useful records by the
        eviction utility `(hits+1)/(age+1)`, among those no warm tier holds.

        Ranking every record on each spill would read all of L3's metadata
        per commit, so one ranking serves an eighth of the cap: later spills
        take its candidates in order, skipping any that has been touched,
        replaced or taken up by a warm tier since.
        """
        held = np.union1d(self.resident_homes(), self._incoming)
        stride = self.l3.shard_capacity
        found, ranked = [], False
        while n > 0:
            if self._victims is None or not len(self._victims[0]):
                if ranked:
                    break
                self._victims = self._rank_l3(max(n, self._l3_cap // 8), held)
                ranked = True
            flat, uid, clock = self._victims
            self._victims = (flat[n:], uid[n:], clock)
            flat, uid = flat[:n], uid[:n]
            # A compaction since the ranking may have shortened L3.
            inside = flat < self.l3.count
            flat, uid = flat[inside], uid[inside]
            loc = np.stack((flat // stride, flat % stride), axis=1)
            now = self.l3.meta_at(loc)
            ok = ((now['uid'].astype(np.int64) == uid) & (now['last_access'] <= clock)
                  & ~np.isin(flat, held))
            found.append(loc[ok])
            # Not overwritten until this returns: a second ranking must skip them.
            held = np.union1d(held, flat[ok])
            n -= int(ok.sum())
        return np.concatenate(found) if found else _EMPTY_LOC

    def _rank_l3(self, k, held):
        """The `k` least useful L3 records outside `held`: `(flat, uid, clock)`."""
        meta = self.l3.meta_matrix()
        age = np.maximum(self.clock - meta['last_access'].astype(np.int64), 0)
        utility = (meta['hits'] + 1.0) / (age + 1.0)
        # Every shard but the last is full, so record `i` is at flat `i`.
        utility[held[held < len(utility)]] = np.inf
        k = min(int(k), int(np.isfinite(utility).sum()))
        pick = np.argpartition(utility, k - 1)[:k] if k else np.zeros(0, dtype=np.int64)
        pick = pick[np.argsort(utility[pick], kind='stable')]
        return pick, meta['uid'][pick].astype(np.int64), self.clock

    def _on_spill(self, keys, locations, tags):
        """Hook: rows just written to L3. The index follows them incrementally."""
        for callback in self._spill_hooks:
            callback(keys, locations, tags)

    # -- retrieval ---------------------------------------------------------- #

    def gather_l1(self, slots):
        return self.l1.values[slots]

    def _read_from_disk(self, locations):
        """
        The blocking half of a promotion: payload, keys and metadata.

        Keys and metadata are *gathered* per shard. The naive form calls
        `shard.keys()`, which materialises the whole 8,192-row key matrix of
        every touched shard to pick out a handful of slots.
        """
        values = self.l3.read(locations)
        keys = torch.zeros(locations.shape[0], self.key_dim)
        meta = {k: torch.zeros(locations.shape[0], dtype=torch.int64)
                for k in ('uid', 'hits', 'tag')}
        for shard_idx in np.unique(locations[:, 0]):
            rows_here = np.flatnonzero(locations[:, 0] == shard_idx)
            shard = self.l3.shards[int(shard_idx)]
            slots = locations[rows_here, 1]
            keys[rows_here] = shard.read_keys(slots)
            got = shard.read_meta(slots)
            for field in meta:
                meta[field][rows_here] = got[field]
        return values, keys, meta

    def _stage_and_upload(self, values, locations, async_):
        """
        Pinned staging plus the H2D copy; returns `(tensor, event, staged)`.

        A promotion is exclusive: the rows land in L1 through `admit` and take
        no L2 slot on the way. An L2 copy beside the L1 one gave a record two
        resident owners — a recall returned it twice in one top-k, and a merge
        could land in the copy the next eviction would discard.

        The disk read is pageable memory, and `copy_(non_blocking=True)` from
        pageable memory degrades to a blocking transfer, so the rows go through
        a preallocated pinned buffer. The buffer is shared, so the previous
        upload's event is waited on before it is overwritten.
        """
        rows = values.shape[0]
        self.stats['promotions'] += rows
        self.stats['transfer_rows'] += rows
        self.l3.touch(locations, self.tick())

        if self._staging_event is not None:
            self._staging_event.synchronize()
            self._staging_event = None
        staged = self._staging[:rows]
        staged.copy_(values)

        if self._stream is not None and async_:
            with torch.cuda.stream(self._stream):
                out = torch.empty(rows, self.dim, device=self.device)
                out.copy_(staged, non_blocking=True)
                event = torch.cuda.Event()
                event.record(self._stream)
            self._staging_event = event
            return out, event, staged
        # `.to()` is a no-op when the devices match, so on a CPU store it
        # would hand back a view of the shared staging buffer.
        out = staged.to(self.device)
        return (out.clone() if out.data_ptr() == staged.data_ptr() else out,
                None, staged)

    def gather_l2(self, slots, scores):
        """
        L2 rows `slots` (host long tensor) and their `scores`, on the device.

        On CUDA both go through a pinned buffer and a non-blocking copy on the
        current stream, so the host does not stall on the transfer: the arena
        is pinned, but `index_select` returns a fresh pageable tensor, and a
        copy from pageable memory blocks. The buffer is reused, so the previous
        read's event is waited on before it is overwritten.
        """
        if self.device.type != 'cuda':
            return self.l2.values.index_select(0, slots), scores
        rows = slots.shape[0]
        width = self.dim + 1
        if self._l2_out is None or self._l2_out.shape[0] < rows:
            self._l2_out = torch.empty(max(rows, 64), width,
                                       dtype=torch.float32, pin_memory=True)
            self._l2_event = None
        if self._l2_event is not None:
            self._l2_event.synchronize()
        staged = self._l2_out[:rows]
        torch.index_select(self.l2.values, 0, slots, out=staged[:, :self.dim])
        staged[:, self.dim] = scores.reshape(-1)
        out = staged.to(self.device, non_blocking=True)
        self._l2_event = torch.cuda.Event()
        self._l2_event.record()
        return out[:, :self.dim], out[:, self.dim].view_as(scores)

    def promote(self, locations, async_=False):
        """
        Read L3 rows and bring them up to the compute device.

        Returns a handle whose `wait()` gives the values, in `locations`
        order, with `handle.keys`/`handle.meta` filled from the same read so
        the caller can `admit` them without touching disk again.

        With `async_=True` the *whole* chain runs on the worker — disk read,
        pinned staging, and the side-stream `copy_(non_blocking=True)` with its
        event recorded — so `wait()` joins a transfer already in flight.

        A request wider than the staging buffer runs in pieces rather than
        being refused. L3 metadata is mutated under `self._lock`, which is
        also what `compact()` and `close()` drain against.
        """
        locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
        if locations.shape[0] == 0 or self.l3 is None:
            empty = torch.zeros(0, self.dim, device=self.device)
            return TransferHandle(empty, None, None, 0, _EMPTY_LOC,
                                  keys=torch.zeros(0, self.key_dim), meta={})

        run = self._staging.shape[0]

        def whole_chain():
            with self._lock:
                return self._promote_runs(locations, run, True)

        if async_ and self._io is not None and \
                0 < locations.shape[0] <= self.async_max_rows:
            future = self._io.submit(whole_chain)
            return TransferHandle(None, None, None, locations.shape[0],
                                  locations, future=future)

        with self._lock:
            out, event, staged, keys, meta = self._promote_runs(
                locations, run, async_)
        return TransferHandle(out, event, staged, out.shape[0], locations,
                              keys=keys, meta=meta)

    def _promote_runs(self, locations, run, async_):
        """One promotion, in staging-buffer-sized runs."""
        values, keys, meta = self._read_from_disk(locations)
        rows = locations.shape[0]
        if rows <= run:
            out, event, staged = self._stage_and_upload(values, locations,
                                                        async_)
            return out, event, staged, keys, meta
        parts, event = [], None
        for start in range(0, rows, run):
            out, event, _staged = self._stage_and_upload(
                values[start:start + run], locations[start:start + run],
                async_)
            parts.append(out)
        if event is not None:
            # The join runs here, so it waits for the last upload itself.
            here = torch.cuda.current_stream()
            here.wait_event(event)
            for p in parts:
                p.record_stream(here)
        # Ordered as `locations` is, so the caller sees one block.
        return torch.cat(parts, dim=0), None, None, keys, meta

    def admit(self, values, keys, locations, meta=None):
        """
        Install promoted rows in L1 so the next recall finds them hot.

        Real `uid`, `hits` and `tag` come along: hardcoding zeros destroys the
        eviction utility `(hits+1)/(age+1)` a promoted row has earned, and
        makes it invisible to a tag-filtered query. A row whose record was
        overwritten since it was read, to keep a capped L3 inside its bytes,
        is not admitted: its home now holds another state.
        """
        # Under the store lock: an I/O worker reads and touches L3 while a
        # caller's write cascades down into it.
        with self._lock:
            return self._admit(values, keys, locations, meta)

    def _admit(self, values, keys, locations, meta=None):
        locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
        if meta is not None and self.l3 is not None and len(locations):
            same = (self.l3.meta_at(locations)['uid'].astype(np.int64)
                    == meta['uid'].cpu().numpy())
            if not same.all():
                pick = torch.from_numpy(np.flatnonzero(same))
                values, keys = values[pick.to(values.device)], keys[pick.to(keys.device)]
                meta = {k: v[pick.to(v.device)] for k, v in meta.items()}
                locations = locations[same]
        rows = values.shape[0]
        if rows == 0:
            return
        # Only the newest rows can stay: admitting more than L1 holds would
        # evict the earlier half of the same call.
        if rows > self.l1.slots:
            keep = slice(rows - self.l1.slots, rows)
            values, keys = values[keep], keys[keep]
            locations = locations[keep]
            if meta is not None:
                meta = {k: v[keep] for k, v in meta.items()}
            rows = values.shape[0]
        clock = self.tick()
        if self.l3 is not None:
            # Not resident until written below, so the cascade must not drop them.
            self._incoming = locations[:, 0] * self.l3.shard_capacity + locations[:, 1]
        slots, victims = self.l1.free_slots(rows, clock)
        if victims.numel():
            self._demote_from_l1(victims)
        self._incoming = np.zeros(0, dtype=np.int64)
        target = slots[:rows]
        if meta is None:
            uid = torch.zeros(rows, dtype=torch.int64, device=self.device)
            hits = tag = None
        else:
            uid, hits, tag = meta['uid'], meta['hits'], meta['tag']
        self.l1.write(target, values, keys, uid, clock, hits=hits, tag=tag,
                      home=locations)

    def compact(self, keep):
        """
        Rewrite L3 keeping the records `keep` marks, and point the rows a warm
        tier holds at where their records moved. A row whose record was pruned
        becomes fresh again, so it spills instead of writing back to a home
        that now holds another state.
        """
        with self._lock:
            dropped = self.l3.compact(keep)
            if dropped:
                stride = self.l3.shard_capacity
                moved = np.full(len(keep), -1, dtype=np.int64)
                moved[keep] = np.arange(int(np.count_nonzero(keep)))
                for slab in (self.l1, self.l2):
                    home = slab.home[:slab.high]
                    live = np.flatnonzero(home[:, 0] >= 0)
                    flat = moved[home[live, 0] * stride + home[live, 1]]
                    home[live] = np.where((flat >= 0)[:, None],
                                          np.stack((flat // stride, flat % stride), 1), -1)
                self._victims = None
            return dropped

    def flush(self):
        """Push every resident row down to disk, so a restart finds them."""
        # Under the store lock: an I/O worker reads and touches L3 while a
        # caller's write cascades down into it.
        with self._lock:
            return self._flush()

    def _flush(self):
        if self.l3 is None:
            return 0
        moved = 0
        live1 = self.l1.live()
        if live1.numel():
            self._demote_from_l1(live1)
            moved += int(live1.numel())
        live2 = self.l2.live()
        if live2.numel():
            self._demote_from_l2(live2)
            moved += int(live2.numel())
        self.l3.flush()
        return moved

    def close(self):
        """Release the I/O pool and the shard handles. Idempotent."""
        if self._owns_io and self._io is not None:
            # Drain: a worker mid-promotion holds the lock and a mapping, and
            # dropping the shards under it is how a Windows unlink fails.
            self._io.shutdown(wait=True)
            self._io = None
            self._owns_io = False
        with self._lock:
            if self.l3 is not None:
                self.l3.close()

    def __repr__(self):
        r = self.resident
        return (f"TieredStateStore(dim={self.dim}, l1={r['l1']}/{self.l1.slots}, "
                f"l2={r['l2']}/{self.l2.slots}, l3={r['l3']})")
