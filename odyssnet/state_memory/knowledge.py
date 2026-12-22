"""
A knowledge table: rows addressed by token context, tiered across VRAM, pinned
RAM and disk, trained with sparse row updates.

The vault answers "which stored states resemble where the core is"; this
answers "what is known after reading these tokens". Its addresses come from the
text alone (`ContextHasher`), so a chunk's rows can be gathered and uploaded
while the previous chunk computes, and the table can be far larger than VRAM:
only the rows a chunk touches ever cross the bus.

Placement is by frequency. Context counts are Zipf-shaped, so the hottest rows
— the ones `place()` puts in L1 — serve most lookups, the next tier serves most
of the rest, and the disk serves the tail. Each row lives in exactly one tier;
L3 is the master copy and is stale only for rows resident above it until
`flush()`.

Training is row-wise Adagrad: one accumulator per row, kept as an extra column
of the row itself so a gather brings it along. A step updates L1 rows in place
on the device and writes the rest back through the I/O worker. The worker is a
single FIFO thread, which orders every write-back before any gather submitted
after it; the one gather that can race its predecessor's write-back is patched
on the device from the rows that step produced, so a pipelined lookup returns
what a serial one would.
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from .context import ContextHasher
from .planner import budget_bytes, parse_bytes, probe_hardware, share_of
from .tiers import TransferHandle, pinned

_NP = {torch.float32: np.float32, torch.float16: np.float16,
       torch.bfloat16: np.uint16}
_NAMES = {torch.float32: 'float32', torch.float16: 'float16',
          torch.bfloat16: 'bfloat16'}
_CHUNK = 1 << 18    # rows per host staging copy when a tier is placed or written back


def _empty_host(shape, dtype, pin):
    return torch.empty(shape, dtype=dtype, pin_memory=pin)


class KnowledgeBatch:
    """The rows one chunk needs, gathered and (on CUDA) already on their way."""

    __slots__ = ('shape', 'uniq', 'inverse', 'hot_pos', 'hot_slot', 'stage_pos',
                 'stage_in_l2', 'stage_l2', 'stage_l3', 'handle', 'counts',
                 'after', 'gen', 'addresses')

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class KnowledgeTable:
    """
    `rows x dim` vectors across three tiers.

    Args:
        rows (int): Addressable rows.
        dim (int): Width of a row.
        root (str, optional): Directory for the disk tier. `None` keeps L3 in
            host RAM, which is the same code path with a smaller ceiling.
        l1_bytes: Device budget, for the hottest rows. Bytes (`2 << 30` or
            `'2G'`), or a share of the card (`'max'`, `'80%'`) that this
            process may fill: L1 then starts empty and, once a step has shown
            what the run itself needs, grows into what is left
            (`after_step`), and shrinks if the card fills up.
        l2_bytes: Pinned host budget, for the next hottest. Bytes, or a share
            of the RAM available now (`'max'` keeps a tenth back for the OS).
        dtype: Storage element type. A trainable table stores float32, since
            row-wise Adagrad's accumulator and small updates need it; a frozen
            one can be float16 or bfloat16 for twice the rows per byte.
        trainable (bool): Whether rows take gradient steps.
        lr (float): Row-wise Adagrad step size.
        device: Compute device; L1 lives here.
        io_workers (int): `0` runs every transfer inline.
    """

    def __init__(self, rows, dim, root=None, l1_bytes=0, l2_bytes=0,
                 dtype=torch.float32, trainable=True, lr=0.05, device='cpu',
                 io_workers=1, _mode='w+'):
        if dtype not in _NP:
            raise ValueError(f"dtype must be float32, float16 or bfloat16, got {dtype}")
        if trainable and dtype != torch.float32:
            raise ValueError("a trainable table stores float32")
        self.rows, self.dim = int(rows), int(dim)
        self.dtype, self.trainable, self.lr = dtype, bool(trainable), float(lr)
        self.width = self.dim + (1 if self.trainable else 0)
        self.root = root
        self.device = torch.device(device)
        self._cuda = self.device.type == 'cuda'
        self.row_bytes = self.width * torch.empty(0, dtype=dtype).element_size()

        if root is None:
            self._l3 = torch.zeros(self.rows, self.width, dtype=dtype)
            self.counts = torch.zeros(self.rows, dtype=torch.float32)
            self._maps = ()
        else:
            os.makedirs(root, exist_ok=True)
            # Where the filesystem makes a fresh file sparse, an untouched row
            # costs no disk until it is written; NTFS allocates the file whole.
            vals = np.memmap(os.path.join(root, 'rows.bin'), dtype=_NP[dtype],
                             mode=_mode, shape=(self.rows, self.width))
            cnts = np.memmap(os.path.join(root, 'counts.bin'), dtype=np.float32,
                             mode=_mode, shape=(self.rows,))
            self._maps = (vals, cnts)
            self._l3 = torch.from_numpy(vals).view(dtype)
            self.counts = torch.from_numpy(cnts)

        self._stream = torch.cuda.Stream(device=self.device) if self._cuda else None
        self._io = ThreadPoolExecutor(1) if io_workers else None
        # Steps taken so far, and the rows of the last few: a gather submitted
        # after step `s` was queued sees every write-back up to `s` and is
        # patched with the rows of the steps after it.
        self._seq = 0
        self._recent = []
        self._order = threading.Lock()
        self.lookups = torch.zeros(3, dtype=torch.long)
        # An L1 given as a share of the card follows the device: it starts
        # empty and `after_step` sizes it once a step has been measured.
        self._share = share_of(l1_bytes) if self._cuda else None
        self._need = self._peak = self._steps = 0
        l1 = 0 if share_of(l1_bytes) is not None else parse_bytes(l1_bytes)
        l2 = budget_bytes(l2_bytes, probe_hardware('cpu')['ram'], headroom=0.1) \
            if share_of(l2_bytes) is not None else parse_bytes(l2_bytes)
        self.l1_rows = min(self.rows, l1 // self.row_bytes)
        self.l2_rows = min(self.rows - self.l1_rows, l2 // self.row_bytes)
        self._l2_budget = l2   # what L2 gets back when a following L1 shrinks
        self._l1_ids = torch.zeros(0, dtype=torch.long)
        self._l2_ids = torch.zeros(0, dtype=torch.long)
        self._l1 = torch.zeros(0, self.width, dtype=dtype, device=self.device)
        self._l2 = torch.zeros(0, self.width, dtype=dtype)
        self._l1_dirty = torch.zeros(0, dtype=torch.bool, device=self.device)
        self._l2_dirty = torch.zeros(0, dtype=torch.bool)
        # Bumped by every placement: a batch gathered against an older one
        # is gathered again when it is resolved.
        self.gen = 0
        self.place()

    # -- placement ---------------------------------------------------------- #

    def resize(self, l1_bytes=None, l2_bytes=None):
        """
        Move the L1/L2 ceilings and re-place the rows by count.

        Rows leaving a tier are written back first, so nothing trained is
        lost; a shared memory plan uses this to hand bytes between the table
        and a vault. Batches prefetched before it are gathered again when
        they are resolved.
        """
        l1 = self.l1_rows * self.row_bytes if l1_bytes is None else int(l1_bytes)
        l2 = self._l2_budget if l2_bytes is None else int(l2_bytes)
        self._l2_budget = l2
        self.l1_rows = min(self.rows, max(0, l1) // self.row_bytes)
        self.l2_rows = min(self.rows - self.l1_rows, max(0, l2) // self.row_bytes)
        self.place()
        return self.l1_rows, self.l2_rows

    def read_counts(self):
        """Lookups per row, the table's own count: what placement ranks by."""
        return self.counts.numpy()

    def place(self, counts=None):
        """
        Put the `l1_rows` most counted rows in L1 and the next `l2_rows` in L2.

        `counts` defaults to the table's own, which harvesting and every lookup
        accumulate. Ties, including an all-zero start, go to the lowest row ids.
        """
        # Under the lock no prefetch is queued while the tiers move, also from
        # a loader thread.
        with self._order:
            self._place(counts)

    def _place(self, counts):
        self.drain()
        self._write_resident()
        counts = self.counts if counts is None else torch.as_tensor(counts).float()
        take = self.l1_rows + self.l2_rows
        if take:
            # Stable order: ties by row id, so placement is reproducible.
            order = torch.argsort(-counts, stable=True)[:take]
        else:
            order = torch.zeros(0, dtype=torch.long)
        self._l1_ids = order[:self.l1_rows].sort().values
        self._l2_ids = order[self.l1_rows:take].sort().values
        # The old tiers are written back, so they go before the new ones are
        # allocated, and rows move in chunks: a resize then needs one L1 of
        # VRAM and one chunk of host staging, not two copies of each tier.
        self._l1 = self._l2 = None
        if self._cuda:
            # Return the old L1 to the device, or the cache holds it beside the new one.
            torch.cuda.empty_cache()
        self._l1 = torch.empty(len(self._l1_ids), self.width, dtype=self.dtype,
                               device=self.device)
        shape = (len(self._l2_ids), self.width)
        self._l2 = pinned(shape, self.dtype) if self._cuda else torch.empty(shape, dtype=self.dtype)
        for ids, tier in ((self._l1_ids, self._l1), (self._l2_ids, self._l2)):
            for s in range(0, len(ids), _CHUNK):
                tier[s:s + _CHUNK].copy_(self._l3.index_select(0, ids[s:s + _CHUNK]))
        self._l1_dirty = torch.zeros(len(self._l1_ids), dtype=torch.bool, device=self.device)
        self._l2_dirty = torch.zeros(len(self._l2_ids), dtype=torch.bool)
        self._recent.clear()
        self.gen += 1

    def after_step(self):
        """
        Fit an L1 given as a share of the card to what the device has left.

        `KnowledgeOdyssWrapper` calls this after each table step and before
        each call without gradients, where no gathered batch is waiting on
        the placement. It measures on the first two calls and every hundredth
        after: what the run needs is the most it has reserved beyond L1, and
        L1 takes the share of the card that leaves free, less a margin for
        the steps not seen yet. It moves only when that differs from L1 by
        more than a twentieth, when the whole table now fits, or when the card
        no longer holds it.
        """
        if self._share is None:
            return
        self._steps += 1
        if self._steps > 2 and self._steps % 100:
            return
        held = self.l1_rows * self.row_bytes
        peak = torch.cuda.max_memory_reserved(self.device)
        if peak > self._peak:
            # The peak rose while L1 held `held`, so the rest is the run's.
            self._need = max(self._need, peak - held)
            self._peak = peak
        free, total = torch.cuda.mem_get_info(self.device)
        room = free + torch.cuda.memory_reserved(self.device)
        if self._share < 1:
            room = min(room, int(total * self._share))
        whole = self.rows * self.row_bytes
        want = min(whole, max(0, room - self._need - max(256 << 20, total // 25)))
        if want < held or want - held > max(64 << 20, held // 20) or \
                held < want == whole:
            self.resize(l1_bytes=want)

    def write(self, ids, values):
        """
        Set the values `(n, dim)` of rows `ids` wherever they live, leaving the
        Adagrad column alone. For loading and harvesting, not for training.
        """
        self.drain()
        ids = torch.as_tensor(ids, dtype=torch.long).cpu()
        values = values.detach().to('cpu', self.dtype)
        self._recent.clear()
        for tier_ids, store, dirty in ((self._l1_ids, self._l1, self._l1_dirty),
                                       (self._l2_ids, self._l2, self._l2_dirty),
                                       (None, self._l3, None)):
            if tier_ids is None:
                keep = torch.ones(len(ids), dtype=torch.bool)
                pos = ids
            else:
                keep, pos = self._member(tier_ids, ids)
                pos = pos[keep]
            if keep.any():
                store[pos.to(store.device), :self.dim] = values[keep].to(store.device)
                if dirty is not None:
                    dirty[pos.to(dirty.device)] = True
            ids, values = ids[~keep], values[~keep]
            if not len(ids):
                break

    def accumulate(self, ids, values):
        """
        Fold observations into rows as a running mean weighted by `counts`.

        `ids` `(n,)` may repeat; each occurrence counts once. This is how a
        teacher's states become rows: every context's row ends as the mean of
        what the teacher held after reading it.
        """
        ids = torch.as_tensor(ids, dtype=torch.long).cpu().reshape(-1)
        values = values.detach().float().cpu().reshape(len(ids), self.dim)
        uniq, inv, n = torch.unique(ids, return_inverse=True, return_counts=True)
        sums = torch.zeros(len(uniq), self.dim).index_add_(0, inv, values)
        old = self.read(uniq).float().cpu()
        c = self.counts[uniq].unsqueeze(1)
        mean = (c * old + sums) / (c + n.unsqueeze(1))
        self.write(uniq, mean)
        self.counts.index_add_(0, uniq, n.float())

    def read(self, ids):
        """Current values `(n, dim)` of rows `ids`, from whichever tier holds them."""
        batch = self.resolve(self.prefetch(torch.as_tensor(ids).view(-1, 1),
                                           count=False))
        return self.values(batch, self.assemble(batch))[:, 0]

    def _write_resident(self):
        """Write the resident rows that changed since they were placed to L3."""
        for ids, tier, dirty in ((self._l1_ids, self._l1, self._l1_dirty),
                                 (self._l2_ids, self._l2, self._l2_dirty)):
            # By slices of the tier, so the device holds no gathered copy of it;
            # only the rows that changed reach the memory map.
            for s in range(0, len(ids), _CHUNK):
                m = dirty[s:s + _CHUNK].cpu()
                if m.any():
                    self._l3.index_copy_(0, ids[s:s + _CHUNK][m], tier[s:s + _CHUNK].cpu()[m])
            dirty.zero_()

    # -- lookup ------------------------------------------------------------- #

    def prefetch(self, addresses, count=True):
        """
        Start gathering the rows for `addresses` `(..., M)`; returns a
        `KnowledgeBatch` whose `handle` joins when `assemble` needs it.
        """
        addresses = addresses.detach().to('cpu', torch.long)
        # Under the lock the step count read and the gather's queue position
        # agree, also when a loader thread prefetches while `step` runs.
        with self._order:
            if self._io is None:
                return self._prepare(addresses, self._seq, count)
            return _Pending(self._io.submit(self._prepare, addresses, self._seq, count))

    def lookup(self, addresses):
        """Values `(..., M, dim)` for `addresses`, synchronously."""
        batch = self.resolve(self.prefetch(addresses))
        return self.values(batch, self.assemble(batch))

    def resolve(self, batch):
        batch = batch.result() if isinstance(batch, _Pending) else batch
        if batch.gen != self.gen:
            # Gathered against a placement that has since moved; counted once.
            batch = self.resolve(self.prefetch(batch.addresses, count=False))
        return batch

    def _prepare(self, addresses, after, count=True):
        uniq, inverse, occur = torch.unique(addresses.reshape(-1),
                                            return_inverse=True, return_counts=True)
        if uniq.numel() and (uniq[0] < 0 or uniq[-1] >= self.rows):
            raise IndexError(f"address outside [0, {self.rows})")
        in1, p1 = self._member(self._l1_ids, uniq)
        in2, p2 = self._member(self._l2_ids, uniq)
        stage = ~in1
        stage_pos = stage.nonzero().squeeze(1)
        m2 = in2[stage]
        stage_l2 = p2[stage][m2]
        stage_l3 = uniq[stage][~m2]
        staged = _empty_host((len(stage_pos), self.width), self.dtype, self._cuda)
        if len(stage_l2):
            staged[m2] = self._l2.index_select(0, stage_l2)
        if len(stage_l3):
            staged[~m2] = self._l3.index_select(0, stage_l3)
        if count:
            self.counts.index_add_(0, uniq, occur.float())
            self.lookups += torch.stack((in1.sum(), m2.sum(), (~m2).sum()))

        host = {'uniq': uniq, 'inverse': inverse.view(addresses.shape),
                'hot_pos': in1.nonzero().squeeze(1), 'hot_slot': p1[in1],
                'stage_pos': stage_pos}
        if self._cuda:
            with torch.cuda.stream(self._stream):
                dev = {k: v.pin_memory().to(self.device, non_blocking=True)
                       for k, v in host.items()}
                dev_staged = staged.to(self.device, non_blocking=True)
                event = torch.cuda.Event()
                event.record(self._stream)
            # The pinned sources are held by the handle until the copy lands.
            handle = TransferHandle(dev_staged, event, (staged, host), None, None)
        else:
            dev, handle = host, TransferHandle(staged, None, None, None, None)
        return KnowledgeBatch(shape=tuple(addresses.shape), handle=handle,
                              stage_in_l2=m2, stage_l2=stage_l2,
                              stage_l3=stage_l3, counts=occur, after=after,
                              gen=self.gen, addresses=addresses, **dev)

    @staticmethod
    def _member(ids, query):
        if not len(ids):
            return torch.zeros(len(query), dtype=torch.bool), torch.zeros(
                len(query), dtype=torch.long)
        pos = torch.searchsorted(ids, query).clamp_(max=len(ids) - 1)
        return ids[pos] == query, pos

    def assemble(self, batch):
        """Rows `(U, width)` for a batch's unique addresses, on the device."""
        staged = self._patch(batch, batch.handle.wait())
        if self._cuda:
            here = torch.cuda.current_stream()
            for t in (batch.uniq, batch.inverse, batch.hot_pos, batch.hot_slot,
                      batch.stage_pos):
                t.record_stream(here)
        rows = torch.empty(len(batch.uniq), self.width, dtype=self.dtype,
                           device=self.device)
        rows[batch.hot_pos] = self._l1[batch.hot_slot]
        rows[batch.stage_pos] = staged
        return rows

    def _patch(self, batch, staged):
        """Overwrite staged rows with what steps after the gather produced."""
        pending = [r for r in self._recent if r[0] > batch.after]
        if pending and len(pending) == len(self._recent) and \
                self._recent[0][0] != batch.after + 1:
            raise RuntimeError("a prefetched batch outlived the step history; "
                               "assemble batches within a few steps of prefetch")
        if not pending or not len(batch.stage_pos):
            return staged
        want = batch.uniq[batch.stage_pos]
        for _, ids, rows in pending:
            if not len(ids):
                continue        # a step served from L1 alone wrote nothing back
            pos = torch.searchsorted(ids, want).clamp_(max=len(ids) - 1)
            hit = (ids[pos] == want).unsqueeze(1)
            staged = torch.where(hit, rows[pos], staged)
        return staged

    def values(self, batch, rows):
        """Per-address values `(..., M, dim)` from assembled `rows`."""
        return rows[:, :self.dim].float()[batch.inverse]

    # -- training ----------------------------------------------------------- #

    def step(self, batch, rows, grad, grad_scale=1.0):
        """
        One row-wise Adagrad step from `grad` `(U, dim)` on `rows`.

        `grad_scale` divides out an AMP loss scale. A row whose gradient is not
        finite is left untouched rather than poisoning its accumulator.
        """
        if not self.trainable:
            raise RuntimeError("this table is frozen")
        if batch.gen != self.gen:
            raise RuntimeError("the table was re-placed between this batch's "
                               "forward and its step")
        # Re-read before updating: with gradient accumulation an earlier call's
        # step may have changed rows this call gathered.
        rows = rows.clone()
        rows[batch.hot_pos] = self._l1[batch.hot_slot]
        rows[batch.stage_pos] = self._patch(batch, rows[batch.stage_pos])
        g = grad.float() / grad_scale
        ok = torch.isfinite(g).all(dim=1, keepdim=True)
        g = torch.where(ok, g, torch.zeros_like(g))
        acc = rows[:, self.dim:] + (g * g).mean(dim=1, keepdim=True)
        vals = rows[:, :self.dim] - self.lr * g / (acc.sqrt() + 1e-8)
        new = torch.cat((vals, acc), dim=1).to(self.dtype)

        if len(batch.hot_slot):
            self._l1.index_copy_(0, batch.hot_slot, new[batch.hot_pos])
            self._l1_dirty[batch.hot_slot] = True
        out = new[batch.stage_pos]
        if self._cuda and len(batch.stage_pos):
            host = _empty_host(out.shape, self.dtype, True)
            host.copy_(out, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host, event = out.clone(), None
        job = (host, event, batch.stage_in_l2, batch.stage_l2, batch.stage_l3)
        with self._order:
            self._seq += 1
            self._recent.append((self._seq, batch.uniq[batch.stage_pos], out))
            del self._recent[:-16]
            if not len(batch.stage_pos):
                return
            if self._io is None:
                self._write_back(*job)
            else:
                self._io.submit(self._write_back, *job)

    def _write_back(self, host, event, in_l2, l2_slots, l3_rows):
        if event is not None:
            event.synchronize()
        if len(l2_slots):
            self._l2.index_copy_(0, l2_slots, host[in_l2])
            self._l2_dirty[l2_slots] = True
        if len(l3_rows):
            self._l3.index_copy_(0, l3_rows, host[~in_l2])

    # -- persistence -------------------------------------------------------- #

    def drain(self):
        """Wait for every queued transfer."""
        if self._io is not None:
            self._io.submit(lambda: None).result()

    def flush(self):
        """Write resident rows to L3 and sync the disk files."""
        self.drain()
        self._write_resident()
        for m in self._maps:
            m.flush()

    def save(self, extra=None):
        """
        Flush and write `manifest.json`; `extra` carries the caller's config.
        Without `extra`, the config of the last save or `open` is kept.
        """
        if self.root is None:
            raise ValueError("an in-memory table has no root to save to")
        self.flush()
        if extra is None:
            extra = getattr(self, 'manifest', {}).get('extra', {})
        manifest = {'format': 1, 'rows': self.rows, 'dim': self.dim,
                    'dtype': _NAMES[self.dtype], 'trainable': self.trainable,
                    'lr': self.lr, 'extra': extra}
        tmp = os.path.join(self.root, 'manifest.json.tmp')
        with open(tmp, 'w') as f:
            json.dump(manifest, f, indent=1)
        os.replace(tmp, os.path.join(self.root, 'manifest.json'))
        self.manifest = manifest

    @classmethod
    def open(cls, root, device='cpu', l1_bytes=0, l2_bytes=0, lr=None,
             io_workers=1):
        """Reopen a saved table in place; its rows are not copied."""
        with open(os.path.join(root, 'manifest.json')) as f:
            m = json.load(f)
        dtype = {v: k for k, v in _NAMES.items()}[m['dtype']]
        table = cls(m['rows'], m['dim'], root=root, l1_bytes=l1_bytes,
                    l2_bytes=l2_bytes, dtype=dtype, trainable=m['trainable'],
                    lr=m['lr'] if lr is None else lr, device=device,
                    io_workers=io_workers, _mode='r+')
        table.manifest = m
        return table

    def export(self, root, dtype=torch.float16, chunk=1 << 16):
        """
        A frozen copy at `root` in `dtype`, without the Adagrad column — the
        inference form, half the bytes of a float32 row or less.
        """
        self.flush()
        out = KnowledgeTable(self.rows, self.dim, root=root, dtype=dtype,
                             trainable=False, io_workers=0)
        for s in range(0, self.rows, chunk):
            out._l3[s:s + chunk] = self._l3[s:s + chunk, :self.dim].to(dtype)
        out.counts.copy_(self.counts)
        out.save(getattr(self, 'manifest', {}).get('extra'))
        return out

    def merge(self, other, chunk=1 << 16, translator=None):
        """
        Fold `other` into this table, row by row, weighted by each side's
        counts: two tables harvested or trained on different text become one
        that knows both. Both must share rows and — for the result to mean
        anything — hasher and projection.

        A table harvested from another teacher has another projection;
        `translator` (`StateTranslator.between(other, self)`) carries its
        rows into this one's first. Merged into an empty table, that is a
        translated copy. Rows `other` never filled stay out either way.
        """
        if other.rows != self.rows:
            raise ValueError("tables differ in rows")
        if translator is None and other.dim != self.dim:
            raise ValueError("tables differ in dim; give a translator")
        self.flush()
        other.flush()
        # L3 now holds every row; drop the resident copies so `place` below
        # reloads the merged rows instead of writing the stale ones back.
        self._l1_ids = self._l2_ids = torch.zeros(0, dtype=torch.long)
        for s in range(0, self.rows, chunk):
            ca = self.counts[s:s + chunk].unsqueeze(1)
            cb = other.counts[s:s + chunk].unsqueeze(1)
            va = self._l3[s:s + chunk, :self.dim].float()
            vb = other._l3[s:s + chunk, :other.dim].float()
            if translator is not None:
                vb = torch.where(cb > 0, translator(vb), torch.zeros(()))
            tot = ca + cb
            merged = torch.where(tot > 0, (ca * va + cb * vb) / tot.clamp_min(1e-12), va)
            self._l3[s:s + chunk, :self.dim] = merged.to(self.dtype)
            self.counts[s:s + chunk] = tot.squeeze(1)
        self.place()

    def stats(self):
        n = max(1, self.lookups.sum().item())
        l1, l2, l3 = self.lookups.tolist()
        return {'l1_rows': self.l1_rows, 'l2_rows': self.l2_rows,
                'l3_rows': self.rows - self.l1_rows - self.l2_rows,
                'hit_l1': l1 / n, 'hit_l2': l2 / n, 'hit_l3': l3 / n,
                'row_bytes': self.row_bytes, 'placements': self.gen}

    def close(self):
        if self._io is not None:
            self.drain()
            self._io.shutdown(wait=True)
            self._io = None


class _Pending:
    __slots__ = ('_fut',)

    def __init__(self, fut):
        self._fut = fut

    def result(self):
        return self._fut.result()


class KnowledgeReader(nn.Module):
    """
    The `M` rows of a token, concatenated, projected onto the core's inputs.

    A zero row reads as zero input, so a fresh table changes nothing and the
    core at a given seed is the core without a table; the projection is built
    under a forked RNG for the same reason.
    """

    def __init__(self, heads, dim, out_dim, device='cpu'):
        super().__init__()
        devices = [torch.device(device)] if torch.device(device).type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            self.proj = nn.Linear(heads * dim, out_dim, bias=False, device=device)

    def forward(self, values):
        return self.proj(values.flatten(-2))


def knowledge_of(model):
    """
    The `KnowledgeOdyssWrapper` in `model`, found through any wrapper that
    holds its inner model as `.model` (a `StatefulOdyssWrapper`, say), or
    `None`.
    """
    seen = 0
    while model is not None and seen < 8:
        if isinstance(model, KnowledgeOdyssWrapper):
            return model
        model = model.__dict__.get('_modules', {}).get('model')
        seen += 1
    return None


class KnowledgeOdyssWrapper(nn.Module):
    """
    A vocab-mode OdyssNet that reads a knowledge table at every token.

        table = KnowledgeTable(rows=1 << 22, dim=64, root='know/', device=dev)
        model = KnowledgeOdyssWrapper(core, table, ContextHasher(table.rows))
        logits, h = model(tokens, steps=T)   # lookup, read, step
        trainer.train_batch(...)   # also steps the rows the batch read

    Without `knowledge=`, a call hashes its own tokens against the tail of the
    previous call, so chunked streaming and one-token generation address the
    same rows a whole sequence would. A pipeline that knows its next chunk
    passes `knowledge=table.prefetch(hasher(next_tokens, prefix))` instead and
    the gather overlaps the current step.

    `token_map` turns the core's token ids into the ids the table was
    addressed by — `VocabMap.to_teacher` for a distilled student, whose table
    is keyed on the teacher's vocabulary so that it outlives any one student.

    Table rows are not parameters: the optimizer never sees them.
    `knowledge_step(grad_scale)` applies their gradients; `OdyssNetTrainer.
    train_batch` calls it after each backward with the AMP loss scale it used.
    A custom loop calls it itself, dividing out its own loss scale.
    """

    _PROXIED = ('num_neurons', 'input_ids', 'output_ids', 'vocab_size',
                'pulse_mode', 'attn', 'hebb_type', 'get_num_params',
                'regenerate_weak_weights', 'W', 'W_mask', 'embed', 'output_decoder')

    def __init__(self, model, table, hasher, reader=None, token_map=None):
        super().__init__()
        if model.vocab_size is None:
            raise ValueError("the knowledge channel needs a vocab-mode core")
        if hasher.rows != table.rows:
            raise ValueError(f"hasher addresses {hasher.rows} rows, table has {table.rows}")
        self.model = model
        self.table = table
        self.hasher = hasher
        self.reader = reader if reader is not None else KnowledgeReader(
            hasher.width, table.dim, len(model.input_ids), device=model.device)
        self.token_map = token_map
        self._tail = None
        self._pending = []
        self._queued = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in type(self)._PROXIED:
                return getattr(super().__getattr__('model'), name)
            raise

    @property
    def state(self):
        return self.model.state

    @property
    def device(self):
        return self.model.device

    def forward(self, x_input, steps=1, current_state=None, return_sequence=True,
                knowledge=None):
        learn = self.training and self.table.trainable and torch.is_grad_enabled()
        if not learn and not self._pending:
            # Nothing gathered waits on the placement, so an L1 that follows
            # the device may move here; inference never reaches a table step.
            self.table.after_step()
        if knowledge is None:
            knowledge, self._queued = self._queued, None
        if knowledge is None:
            knowledge = self.table.prefetch(self.addresses(x_input))
        batch = self.table.resolve(knowledge)
        rows = self.table.assemble(batch)
        vals = rows[:, :self.table.dim].float()
        if learn:
            vals.requires_grad_(True)
            self._pending.append((batch, rows, vals))
        extra = self.reader(vals[batch.inverse])
        return self.model(x_input, steps=steps, current_state=current_state,
                          return_sequence=return_sequence, x_extra=extra)

    def queue(self, knowledge):
        """Hand the next call its prefetched rows, for callers that cannot pass
        `knowledge=` (such as `OdyssNetTrainer.train_batch`)."""
        self._queued = knowledge

    def addresses(self, tokens):
        """Hash `tokens` against the previous call's tail and advance it."""
        tokens = tokens.detach().to('cpu', torch.long)
        if self.token_map is not None:
            tokens = self.token_map(tokens)
        c = self.hasher.context
        if self._tail is None or self._tail.shape[0] != tokens.shape[0]:
            self._tail = torch.full((tokens.shape[0], c), -1, dtype=torch.long)
        addr = self.hasher(tokens, prefix=self._tail)
        if c:
            self._tail = torch.cat((self._tail, tokens), dim=1)[:, -c:]
        return addr

    def knowledge_step(self, grad_scale=1.0):
        """Apply the table gradients of every call since the last step."""
        for batch, rows, vals in self._pending:
            if vals.grad is not None:
                self.table.step(batch, rows, vals.grad, grad_scale)
        self._pending.clear()
        self.table.after_step()

    def reset_state(self, batch_size=1):
        self.model.reset_state(batch_size)
        self._tail = None

    def reset_rows(self, mask):
        self.model.reset_rows(mask)
        if self._tail is not None:
            self._tail[torch.as_tensor(mask).cpu().bool()] = -1

    def detach_state(self):
        self.model.detach_state()
