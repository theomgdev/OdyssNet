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

import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

from .shard import ShardedStateStore

_EMPTY_LOC = np.zeros((0, 2), dtype=np.int64)


class TierBudget:
    """
    Byte ceilings per tier, with slot counts derived from what a slot costs.

    A budget is given in bytes because that is how the hardware is described.
    The per-slot cost counts everything a tier allocates — the value row, its
    routing key and the metadata columns — so the derived slot count is one
    the allocation actually fits inside rather than one that only accounts for
    the payload.
    """

    #: uid (8) + hits (4) + seen (4) + tag (4) + valid (1), per slot.
    META_BYTES_PER_SLOT = 21

    def __init__(self, dim=None, key_dim=None, l1_bytes=64 << 20,
                 l2_bytes=512 << 20, l1_slots=None, l2_slots=None):
        if dim is None:
            raise ValueError("TierBudget needs the state width `dim`")
        self.dim = int(dim)
        # Defaults to the projection the vault uses, so a budget built from
        # `dim` alone is still a real ceiling rather than an optimistic one.
        self.key_dim = int(key_dim) if key_dim is not None else max(8, self.dim // 8)
        self.l1_bytes = int(l1_bytes)
        self.l2_bytes = int(l2_bytes)
        self.row_bytes = (self.dim + self.key_dim) * 4 + self.META_BYTES_PER_SLOT
        self._explicit = (l1_slots is not None, l2_slots is not None)
        self.l1_slots = int(l1_slots) if l1_slots is not None else max(
            1, self.l1_bytes // self.row_bytes)
        self.l2_slots = int(l2_slots) if l2_slots is not None else max(
            1, self.l2_bytes // self.row_bytes)
        # An explicit slot count defines the ceiling rather than violating it,
        # so "allocation fits the budget" holds however a budget was expressed.
        if self._explicit[0]:
            self.l1_bytes = self.l1_slots * self.row_bytes
        if self._explicit[1]:
            self.l2_bytes = self.l2_slots * self.row_bytes

    def __repr__(self):
        return (f"TierBudget(dim={self.dim}, key_dim={self.key_dim}, "
                f"row={self.row_bytes} B, l1={self.l1_slots} slots/"
                f"{self.l1_bytes >> 20} MiB, l2={self.l2_slots} slots/"
                f"{self.l2_bytes >> 20} MiB)")

    def for_key_dim(self, key_dim):
        """
        The same ceilings re-derived for the store's real key width.

        A budget is usually written from `dim` alone, before the caller knows
        what the router projects to, so a byte ceiling is re-derived to stay a
        real ceiling. A slot count given explicitly *is* the ceiling and
        survives unchanged — a caller who asked for 8 slots gets 8.
        """
        if int(key_dim) == self.key_dim:
            return self
        return TierBudget(
            dim=self.dim, key_dim=key_dim,
            l1_bytes=self.l1_bytes, l2_bytes=self.l2_bytes,
            l1_slots=self.l1_slots if self._explicit[0] else None,
            l2_slots=self.l2_slots if self._explicit[1] else None,
        )


class _Slab:
    """A fixed-slot value/key table with hybrid LRU + utility eviction."""

    def __init__(self, slots, dim, key_dim, device, dtype, pin=False):
        self.slots, self.dim, self.key_dim = slots, dim, key_dim
        self.device, self.dtype = device, dtype
        opts = dict(device=device, dtype=dtype)
        self.values = torch.zeros(slots, dim, pin_memory=pin, **opts)
        self.keys = torch.zeros(slots, key_dim, pin_memory=pin, **opts)
        self.uid = torch.zeros(slots, dtype=torch.int64, device=device)
        self.hits = torch.zeros(slots, dtype=torch.int32, device=device)
        self.seen = torch.zeros(slots, dtype=torch.int32, device=device)
        self.tag = torch.zeros(slots, dtype=torch.int32, device=device)
        self.valid = torch.zeros(slots, dtype=torch.bool, device=device)
        # `(shard, slot)` for every resident row, so an eviction knows whether
        # the row is already on disk or still has to be written there.
        self.home = np.full((slots, 2), -1, dtype=np.int64)
        self.fill = 0

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size()
                   for t in (self.values, self.keys, self.uid, self.hits,
                             self.seen, self.valid))

    def free_slots(self, want, clock):
        """`want` writable slot indices, evicting the least useful if needed."""
        if want > self.slots:
            raise ValueError(f"{want} rows into a {self.slots}-slot tier")
        empty = torch.nonzero(~self.valid, as_tuple=False).flatten()
        if empty.numel() >= want:
            return empty[:want], torch.zeros(0, dtype=torch.long, device=self.device)
        take = want - empty.numel()
        # Hit rate since last use: one expression, no tunable mixing weight.
        # A never-hit stale row sinks on its own, a hot row survives age.
        age = (clock - self.seen).clamp(min=0).to(torch.float32)
        utility = (self.hits.to(torch.float32) + 1.0) / (age + 1.0)
        utility = utility.masked_fill(~self.valid, float('inf'))
        victims = torch.topk(utility, take, largest=False).indices
        return torch.cat((empty, victims)), victims

    def write(self, slots, values, keys, uid, clock, hits=None, tag=None):
        self.values[slots] = values.to(self.device, self.dtype)
        self.keys[slots] = keys.to(self.device, self.dtype)
        self.uid[slots] = uid.to(self.device)
        self.hits[slots] = (torch.zeros_like(slots, dtype=torch.int32)
                            if hits is None else hits.to(self.device, torch.int32))
        self.tag[slots] = (torch.zeros_like(slots, dtype=torch.int32)
                           if tag is None else tag.to(self.device, torch.int32))
        self.seen[slots] = clock
        self.valid[slots] = True
        # A fresh write has no home on disk until something says otherwise;
        # a slot reused from an evicted row would otherwise inherit its home
        # and be treated as already persisted.
        self.home[slots.detach().cpu().numpy()] = -1
        self.fill = int(self.valid.sum())

    def touch(self, slots, clock):
        self.hits[slots] += 1
        self.seen[slots] = clock

    def drop(self, slots):
        self.valid[slots] = False
        self.home[slots.detach().cpu().numpy()] = -1
        self.fill = int(self.valid.sum())

    def live(self):
        return torch.nonzero(self.valid, as_tuple=False).flatten()


class TransferHandle:
    """
    An in-flight recall. `wait()` is where the caller joins it.

    Three stages can be outstanding: the disk read (a worker thread), the
    staging copy into the pinned arena, and the H2D copy on the side stream.
    `wait()` resolves whichever of them are still pending, in that order.

    Holding the staging tensor alive is not optional: the H2D copy reads
    pinned host memory asynchronously, so a source freed before the event
    fires is a read of released memory rather than an error.
    """

    __slots__ = ('tensor', 'event', '_src', 'rows', 'locations', '_future',
                 '_finish')

    def __init__(self, tensor, event, src, rows, locations, future=None,
                 finish=None):
        self.tensor, self.event, self._src = tensor, event, src
        self.rows, self.locations = rows, locations
        self._future, self._finish = future, finish

    def wait(self):
        if self._future is not None:
            # The disk read was still running; its result finishes the staging
            # and the H2D copy, both of which the issuing call deferred.
            values, keys = self._future.result()
            self._future = None
            self.tensor, self.event, self._src = self._finish(values, keys)
            self._finish = None
        if self.event is not None:
            torch.cuda.current_stream().wait_event(self.event)
            self.event = None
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
    """

    def __init__(self, dim, key_dim, root=None, budget=None, device='cpu',
                 codec='fp32', shard_capacity=4096, stream=True,
                 verify_reads=False, io_workers=1, async_max_rows=131072):
        self.dim, self.key_dim = int(dim), int(key_dim)
        self.device = torch.device(device)
        self.budget = (budget or TierBudget(dim=self.dim, key_dim=self.key_dim))
        if self.budget.dim != self.dim:
            raise ValueError(
                f"budget was sized for dim {self.budget.dim}, store is dim {self.dim}")
        # The byte ceiling is the authority, so a budget written against a
        # different key width is re-derived rather than silently exceeded.
        self.budget = self.budget.for_key_dim(self.key_dim)

        self.l1 = _Slab(self.budget.l1_slots, self.dim, self.key_dim,
                        self.device, torch.float32)
        # Pinning is a CUDA allocation; on a CPU-only host the arena is plain.
        pin = self.device.type == 'cuda'
        self.l2 = _Slab(self.budget.l2_slots, self.dim, self.key_dim,
                        torch.device('cpu'), torch.float32, pin=pin)

        self.l3 = None
        if root is not None:
            self.l3 = ShardedStateStore(root, dim=self.dim, key_dim=self.key_dim,
                                        shard_capacity=shard_capacity,
                                        codec=codec, verify_reads=verify_reads)

        self._stream = (torch.cuda.Stream(device=self.device)
                        if stream and self.device.type == 'cuda' else None)
        # A single I/O worker, because the shards are mmap'd and the reads are
        # ordered against writes on the same files; mmap reads release the GIL,
        # so one thread is enough to take the latency off the main thread.
        self._io = (ThreadPoolExecutor(max_workers=io_workers,
                                       thread_name_prefix='statevault-io')
                    if self.l3 is not None and io_workers > 0 else None)
        self._owns_io = self._io is not None
        self.async_max_rows = int(async_max_rows)
        self.clock = 0
        self.stats = {
            'l1_hits': 0, 'l2_hits': 0, 'l3_hits': 0, 'misses': 0,
            'promotions': 0, 'evictions_l1': 0, 'evictions_l2': 0,
            'writes': 0, 'merges': 0, 'transfer_rows': 0,
        }
        self._next_uid = 1 if self.l3 is None else self.l3._next_uid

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

    def footprint(self):
        return {'l1_bytes': self.l1.bytes, 'l2_bytes': self.l2.bytes,
                'l3_bytes': 0 if self.l3 is None else self.l3.disk_bytes()}

    # -- insertion ---------------------------------------------------------- #

    def insert(self, states, keys, tags=None):
        """
        Admit new states at L1. Returns their uids.

        Rows displaced from L1 fall to L2 and rows displaced from L2 are
        flushed to L3, so a write never silently loses a state while a cold
        tier exists. `tags` is a caller-supplied `(rows,)` int label, carried
        all the way to disk for filtered queries.
        """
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
                parts.append(self.insert(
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
        """L1 -> L2, carrying rows that are not yet on disk."""
        # L2 may be the narrower tier, so a wide demotion goes down in runs;
        # each run displaces the previous one onward to L3.
        if victims.numel() > self.l2.slots:
            for start in range(0, victims.numel(), self.l2.slots):
                self._demote_from_l1(victims[start:start + self.l2.slots])
            return
        self.stats['evictions_l1'] += int(victims.numel())
        clock = self.clock
        values = self.l1.values[victims].to('cpu')
        keys = self.l1.keys[victims].to('cpu')
        uid = self.l1.uid[victims].to('cpu')
        hits = self.l1.hits[victims].to('cpu')
        tag = self.l1.tag[victims].to('cpu')
        homes = self.l1.home[victims.detach().cpu().numpy()]

        slots, l2_victims = self.l2.free_slots(int(victims.numel()), clock)
        if l2_victims.numel():
            self._demote_from_l2(l2_victims)
        target = slots[:victims.numel()]
        self.l2.write(target, values, keys, uid, clock, hits=hits, tag=tag)
        self.l2.home[target.detach().cpu().numpy()] = homes
        self.l1.drop(victims)

    def _demote_from_l2(self, victims):
        """L2 -> L3; without a cold tier the rows are simply dropped."""
        self.stats['evictions_l2'] += int(victims.numel())
        if self.l3 is None:
            self.l2.drop(victims)
            return
        idx = victims.detach().cpu().numpy()
        homes = self.l2.home[idx]
        fresh = np.flatnonzero(homes[:, 0] < 0)
        if fresh.size:
            take = victims[torch.from_numpy(fresh)]
            rows = int(fresh.size)
            meta = {
                'uid': self.l2.uid[take].cpu().numpy().astype(np.uint64),
                'hits': self.l2.hits[take].cpu().numpy().astype(np.uint32),
                'last_access': np.full(rows, self.clock, dtype=np.uint32),
                'energy': self.l2.values[take].pow(2).mean(dim=1).sqrt()
                            .cpu().numpy().astype(np.float32),
                'tag': self.l2.tag[take].cpu().numpy().astype(np.uint32),
            }
            self.l3.append(self.l2.values[take], self.l2.keys[take], meta)
        self.l2.drop(victims)

    # -- retrieval ---------------------------------------------------------- #

    def gather_l1(self, slots):
        return self.l1.values[slots]

    def _read_from_disk(self, locations):
        """The blocking half of a promotion: payload and keys off the shards."""
        values = self.l3.read(locations)
        # Keys, gathered per shard so each one is read once, then put back in
        # the caller's row order.
        keys = torch.zeros(locations.shape[0], self.key_dim)
        for shard_idx in np.unique(locations[:, 0]):
            rows_here = np.flatnonzero(locations[:, 0] == shard_idx)
            shard_keys = self.l3.shards[int(shard_idx)].keys()
            keys[rows_here] = shard_keys[locations[rows_here, 1]]
        return values, keys

    def _stage_and_upload(self, values, keys, locations, async_):
        """Pinned-arena staging plus the H2D copy; returns a handle's parts."""
        rows = values.shape[0]
        clock = self.tick()
        self.stats['promotions'] += rows
        self.stats['transfer_rows'] += rows
        self.l3.touch(locations, clock)

        # Staged through L2 so the bytes the GPU reads are page-locked.
        slots, victims = self.l2.free_slots(rows, clock)
        if victims.numel():
            self._demote_from_l2(victims)
        target = slots[:rows]
        self.l2.write(target, values, keys,
                      torch.zeros(rows, dtype=torch.int64), clock)
        self.l2.home[target.detach().cpu().numpy()] = locations
        staged = self.l2.values[target]

        if self._stream is not None and async_:
            with torch.cuda.stream(self._stream):
                out = torch.empty(rows, self.dim, device=self.device)
                out.copy_(staged, non_blocking=True)
                event = torch.cuda.Event()
                event.record(self._stream)
            return out, event, staged
        return staged.to(self.device), None, staged

    def promote(self, locations, async_=False):
        """
        Bring L3 rows up through L2's pinned arena into VRAM.

        With `async_=True` the disk read is handed to the I/O pool and the
        handle returns at once; `wait()` then stages the rows into the pinned
        arena and joins the side-stream H2D copy. So both halves of the latency
        — NVMe and PCIe — sit behind whatever steps the caller runs in between,
        which is the point: the read never stalls the Python or CUDA thread.
        """
        locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
        if locations.shape[0] == 0 or self.l3 is None:
            empty = torch.zeros(0, self.dim, device=self.device)
            return TransferHandle(empty, None, None, 0, _EMPTY_LOC)
        if locations.shape[0] > self.l2.slots:
            raise ValueError(
                f"promote asked for {locations.shape[0]} rows through a "
                f"{self.l2.slots}-slot L2; raise l2_bytes or query fewer rows")

        if async_ and self._io is not None and 0 < locations.shape[0] <= self.async_max_rows:
            # Only the mmap read goes to the worker — staging mutates the
            # shared arena and has to stay on the calling thread. Past
            # `async_max_rows` even the read stays here: a gather that large
            # holds the GIL long enough to starve the kernel launcher, which
            # costs more than the latency it was meant to hide.
            future = self._io.submit(self._read_from_disk, locations)
            finish = lambda v, k: self._stage_and_upload(v, k, locations, True)
            return TransferHandle(None, None, None, locations.shape[0],
                                  locations, future=future, finish=finish)

        # Inline, but still on the side stream when asked: the H2D copy is
        # free to overlap even when the read was not handed off.
        values, keys = self._read_from_disk(locations)
        out, event, staged = self._stage_and_upload(values, keys, locations, async_)
        return TransferHandle(out, event, staged, values.shape[0], locations)

    def admit(self, values, keys, locations):
        """Install promoted rows in L1 so the next recall finds them hot."""
        rows = values.shape[0]
        if rows == 0:
            return
        # Only the newest rows can stay: admitting more than L1 holds would
        # evict the earlier half of the same call.
        if rows > self.l1.slots:
            keep = slice(rows - self.l1.slots, rows)
            values, keys = values[keep], keys[keep]
            locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)[keep]
            rows = values.shape[0]
        clock = self.tick()
        slots, victims = self.l1.free_slots(rows, clock)
        if victims.numel():
            self._demote_from_l1(victims)
        target = slots[:rows]
        self.l1.write(target, values, keys, torch.zeros(rows, dtype=torch.int64,
                                                        device=self.device), clock)
        self.l1.home[target.detach().cpu().numpy()] = \
            np.asarray(locations, dtype=np.int64).reshape(-1, 2)

    def flush(self):
        """Push every resident row down to disk, so a restart finds them."""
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
            self._io.shutdown(wait=True)
            self._io = None
            self._owns_io = False
        if self.l3 is not None:
            self.l3.close()

    def __repr__(self):
        r = self.resident
        return (f"TieredStateStore(dim={self.dim}, l1={r['l1']}/{self.l1.slots}, "
                f"l2={r['l2']}/{self.l2.slots}, l3={r['l3']})")
