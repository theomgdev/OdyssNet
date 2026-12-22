"""
One memory budget for a knowledge table and a StateVault, from what the
machine has free.

A budget written by hand is a guess about one machine. `plan_memory` reads the
free VRAM, available RAM and free disk, subtracts what the core needs, and
splits the rest between the table and the vault — so the same script fills an
8 GB card and an 80 GB one without an edit. `rebalance` then moves bytes
between the two by what training actually reads.

The two keep their own addressing: a table row is found by a hash of the last
few tokens, so it is known before the step and can be prefetched from RAM or
disk; a vault state is found by similarity to the core's state, which is only
known once the state exists. That is why the vault gets VRAM first, up to its
share, and the table, which hides its lower tiers behind a prefetch, gets the
rest.
"""

import os
import shutil

import numpy as np
import torch

from .tiers import TierBudget

_UNITS = {'': 1, 'B': 1, 'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30, 'T': 1 << 40}


def parse_bytes(spec):
    """Bytes from `12 << 30`, `'12G'`, `'512M'` or `'1.5T'`."""
    if isinstance(spec, str):
        text = spec.strip().upper().removesuffix('IB').removesuffix('B')
        unit = text[-1:] if text[-1:] in _UNITS else ''
        return int(float(text[:len(text) - len(unit)]) * _UNITS[unit])
    return int(spec)


def share_of(spec):
    """
    The share of a device a budget asks for: `'max'` is 1, `'80%'` is 0.8. A
    budget in bytes asks for no share, and gets `None`.
    """
    if isinstance(spec, str):
        text = spec.strip().lower()
        if text == 'max':
            return 1.0
        if text.endswith('%'):
            return float(text[:-1]) / 100
    return None


def budget_bytes(spec, available, headroom=0.0):
    """
    Bytes for a budget against `available`: a share of it, or the bytes
    given. `'max'` keeps `headroom` of `available` back.
    """
    share = share_of(spec)
    if share is None:
        return parse_bytes(spec)
    if share >= 1:
        share -= headroom
    return max(0, int(available * share))


def _ram_available():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    if os.name == 'nt':
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong),
                        ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong),
                        ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong),
                        ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        st = _Status()
        st.dwLength = ctypes.sizeof(_Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return int(st.ullAvailPhys)
    return int(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))


def probe_hardware(device='cpu', root=None):
    """Free bytes per tier: `{'vram', 'ram', 'disk'}`; `vram` is 0 off CUDA."""
    device = torch.device(device)
    vram = 0
    if device.type == 'cuda' and torch.cuda.is_available():
        vram = int(torch.cuda.mem_get_info(device)[0])
    disk = shutil.disk_usage(root if root and os.path.exists(root) else '.').free
    return {'vram': vram, 'ram': _ram_available(), 'disk': int(disk)}


def measure_peak_vram(fn, device='cuda'):
    """Peak bytes `fn()` allocates on `device` — one training step, say."""
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    fn()
    torch.cuda.synchronize(device)
    return int(torch.cuda.max_memory_allocated(device) - before)


class MemoryPlan:
    """
    Byte ceilings per tier for a table, a vault, or both.

    `table_kwargs()` goes to `KnowledgeTable`, `vault_budget()` to
    `StateVault(budget=...)`. A plan without a vault has `vault_l1_bytes == 0`.
    """

    def __init__(self, rows, row_bytes, l1_bytes, l2_bytes, hardware, notes,
                 vault=None, l1_spec=None, disk_bytes=0, table_disk_bytes=0):
        self.rows, self.row_bytes = rows, row_bytes
        self.l1_bytes, self.l2_bytes = l1_bytes, l2_bytes
        self.l1_rows = min(rows, l1_bytes // row_bytes) if row_bytes else 0
        self.l2_rows = min(rows - self.l1_rows, l2_bytes // row_bytes) if row_bytes else 0
        self.l3_rows = rows - self.l1_rows - self.l2_rows
        self.hardware, self.notes = hardware, notes
        self.vault = vault
        self.l1_spec = l1_spec
        self.vault_l1_bytes = vault['l1_bytes'] if vault else 0
        self.vault_l2_bytes = vault['l2_bytes'] if vault else 0
        self.disk_bytes, self.table_disk_bytes = disk_bytes, table_disk_bytes

    def table_kwargs(self):
        """
        Arguments for `KnowledgeTable` (`l1_bytes`, `l2_bytes`). An L1 that
        follows the device is passed as its share, for the table to size.
        """
        return {'l1_bytes': self.l1_spec or self.l1_bytes, 'l2_bytes': self.l2_bytes}

    def vault_budget(self):
        """The vault's `TierBudget`, for `StateVault(budget=...)`."""
        if self.vault is None:
            raise ValueError("this plan has no vault: pass vault_dim to plan_memory")
        v = self.vault
        return TierBudget(dim=v['dim'], key_dim=v['key_dim'], l1_dtype=v['l1_dtype'],
                          l1_bytes=max(v['l1_bytes'], v['row_bytes']),
                          l2_bytes=max(v['l2_bytes'], v['l2_row_bytes']),
                          l3_bytes=v['l3_bytes'])

    def __str__(self):
        g = lambda b: f"{b / (1 << 30):8.2f} GiB"
        hw = self.hardware
        lines = []
        if self.rows:
            lines += [f"table: {self.rows:,} rows x {self.row_bytes} B = "
                      f"{g(self.rows * self.row_bytes)}",
                      f"  L1 VRAM  {self.l1_rows:>14,} rows {g(self.l1_rows * self.row_bytes)}",
                      f"  L2 RAM   {self.l2_rows:>14,} rows {g(self.l2_rows * self.row_bytes)}",
                      f"  L3 disk  {self.l3_rows:>14,} rows {g(self.l3_rows * self.row_bytes)}"]
        if self.vault:
            v = self.vault
            s1 = v['l1_bytes'] // v['row_bytes']
            s2 = v['l2_bytes'] // v['l2_row_bytes']
            lines += [f"vault: {v['dim']}-wide states, {v['row_bytes']} B in VRAM, "
                      f"{v['l2_row_bytes']} B in RAM",
                      f"  L1 VRAM  {s1:>14,} states {g(v['l1_bytes'])}",
                      f"  L2 RAM   {s2:>14,} states {g(v['l2_bytes'])}",
                      f"  L3 disk  {'up to':>21} {g(v['l3_bytes'])}, the least useful "
                      f"overwritten past it"]
        if self.table_disk_bytes or self.vault:
            lines += [f"disk budget {g(self.disk_bytes)}, of it the table's files "
                      f"{g(self.table_disk_bytes)}"]
        lines += [f"machine: VRAM free {g(hw['vram'])}, RAM available {g(hw['ram'])}, "
                  f"disk free {g(hw['disk'])}"]
        return "\n".join(lines + [f"  note: {n}" for n in self.notes])


def plan_memory(rows=0, dim=0, device='cpu', root=None, trainable=True,
                dtype=torch.float32, vram='max', ram='50%', disk='max', reserve_vram=0,
                hardware=None, vault_dim=None, vault_states=None,
                vault_key_dim=None, vault_l1_dtype=torch.float32, vault_share=0.25):
    """
    Split a `rows x dim` table and, optionally, a vault across VRAM, pinned
    RAM and disk, from one budget.

    Args:
        vram: The table's L1. A share of the card (`'max'`, `'80%'`) makes it
            follow the device: the table measures what the run needs once a
            step has run and fills the rest of that share (`KnowledgeTable`),
            so nothing has to be reserved by hand, and the split printed is an
            estimate from the VRAM free now. Bytes (`'2G'`) fix it.
        ram: Pinned RAM for L2, as a share of the RAM available now (`'max'`
            keeps a tenth back) or bytes. Pinned pages cannot be swapped, so
            what is not given is left to the OS and the data pipeline.
        disk: What the table's files and the vault's shards may hold, as
            bytes (`'100G'`) or a share (`'max'` keeps a tenth back) of the
            disk free under `root` plus what the table's files hold there
            already. The table's file is the master copy of every row, so it
            is counted whole, and a table that does not fit is noted with the
            rows that would: `rows` is the hasher's address space, fixed once
            the table is written, so the plan does not change it. The vault's
            disk tier gets the rest (`vault_budget().l3_bytes`).
        reserve_vram (int): Bytes the estimate of a following L1 holds back
            for the core, its optimizer and a step (`measure_peak_vram`).
        hardware (dict, optional): Override `probe_hardware`, to plan for a
            machine other than this one.
        vault_dim (int, optional): State width of a `StateVault` sharing the
            budget — the core's neuron count. `None` plans the table alone.
        vault_states (int, optional): States the vault is expected to hold.
            It gets room for them, ahead of the table, up to `vault_share`
            while the table still wants room and beyond it when the table
            does not. `None` gives it the store's defaults (64 MiB of VRAM,
            512 MiB of RAM), within `vault_share`.
        vault_key_dim (int, optional): The vault's routing key width, if not
            the default `max(8, vault_dim // 8)`.
        vault_share (float): The most of L1 and of L2 the vault takes while
            the table still wants room. A vault recall searches its whole L1
            and L2 on every call, so a vault that sprawls costs the step time
            whatever it saves in transfers.
    """
    hw = hardware or probe_hardware(device, root)
    elem = torch.empty(0, dtype=dtype).element_size()
    row_bytes = (int(dim) + (1 if trainable else 0)) * elem if dim else 0
    total = int(rows) * row_bytes
    notes = []
    follow = torch.device(device).type == 'cuda' and share_of(vram) is not None
    if share_of(vram) is not None:
        l1_all = max(0, budget_bytes(vram, hw['vram']) - int(reserve_vram))
    else:
        l1_all = parse_bytes(vram)
    l2_all = budget_bytes(ram, hw['ram'], headroom=0.1)
    if root is None and total:
        # Without a root the table's master copy lives in host RAM too.
        l2_all = max(0, l2_all - total)
    per_row = row_bytes + 4       # rows.bin, and a count per row in counts.bin
    table_disk = int(rows) * per_row if root is not None and total else 0
    files = [os.path.join(root, f) for f in ('rows.bin', 'counts.bin')] if root else []
    held = sum(os.path.getsize(f) for f in files if os.path.exists(f))
    disk_all = budget_bytes(disk, hw['disk'] + held, headroom=0.1)

    vault = None
    v1 = v2 = 0
    if vault_dim:
        b = TierBudget(dim=int(vault_dim), key_dim=vault_key_dim, l1_dtype=vault_l1_dtype)
        if vault_states is None:
            # A slab is allocated whole, so an open-ended vault gets the store's
            # own modest defaults, within its share; `rebalance` hands it more
            # once its recalls show it reads more per byte than the table.
            defaults = TierBudget(dim=b.dim, key_dim=b.key_dim)
            v1 = min(int(l1_all * vault_share), defaults.l1_bytes)
            v2 = min(int(l2_all * vault_share), defaults.l2_bytes)
        else:
            want = int(vault_states)
            # The vault yields to the table only as far as the table needs room.
            v1 = min(want * b.row_bytes, max(int(l1_all * vault_share), l1_all - total))
            rest = max(0, want - v1 // b.row_bytes) * b.l2_row_bytes
            v2 = min(rest, max(int(l2_all * vault_share),
                               l2_all - max(0, total - (l1_all - v1))))
        vault = {'dim': b.dim, 'key_dim': b.key_dim, 'l1_dtype': vault_l1_dtype,
                 'row_bytes': b.row_bytes, 'l2_row_bytes': b.l2_row_bytes,
                 'l1_bytes': int(v1), 'l2_bytes': int(v2),
                 'l3_bytes': max(0, disk_all - table_disk)}

    l1 = min(max(0, l1_all - v1), total)
    # A following L1 starts empty, so L2 is sized as if it held the hottest rows;
    # the table drops what L1 takes from it once L1 grows.
    l2 = min(max(0, l2_all - v2), total - (0 if follow else l1))
    l3 = total - l1 - l2
    if l3 > 0 and root is None:
        notes.append("table exceeds L1+L2; without a root the rest stays in RAM")
    if table_disk > disk_all:
        notes.append(f"the table's files need {table_disk / (1 << 30):.2f} GiB of disk, "
                     f"more than the {disk_all / (1 << 30):.2f} GiB budget: "
                     f"{disk_all // per_row:,} rows fit")
    if torch.device(device).type == 'cuda' and hw['vram'] and l1 + v1 == 0:
        notes.append("reserve_vram leaves no room for L1")
    if follow and total:
        notes.append(f"L1 follows the device up to {vram} of it, once a step has "
                     f"been measured; the split above is an estimate")
    return MemoryPlan(int(rows), row_bytes, l1, l2, hw, notes, vault=vault,
                      l1_spec=vram if follow else None, disk_bytes=disk_all,
                      table_disk_bytes=table_disk)


def _split(budget, items, floors=(0, 0), caps=(None, None)):
    """
    Hand `budget` bytes to two consumers by reads per byte.

    `items` is `((reads, cost), (reads, cost))`, `reads` an array of read
    counts per entry and `cost` the bytes one entry takes. Entries are ranked
    by `reads / cost` across both, the first that fit win, a floor is kept
    for each consumer, and bytes nothing read ask for are shared in the ratio
    the winners took (half and half if nothing was read), never past what a
    consumer can hold (`caps`).
    """
    floors = [min(int(f), budget) for f in floors]
    room = max(0, budget - sum(floors))
    dens, cost, who = [], [], []
    for k, (reads, c) in enumerate(items):
        reads = np.asarray(reads, dtype=np.float64)
        reads = reads[reads > 0]
        if c <= 0 or not reads.size:
            continue
        dens.append(reads / c)
        cost.append(np.full(reads.size, c, dtype=np.int64))
        who.append(np.full(reads.size, k, dtype=np.int8))
    won = [0, 0]
    if dens:
        dens, cost, who = np.concatenate(dens), np.concatenate(cost), np.concatenate(who)
        order = np.argsort(-dens, kind='stable')
        take = np.cumsum(cost[order]) <= room
        for k in (0, 1):
            won[k] = int(cost[order][take & (who[order] == k)].sum())
    spare = room - sum(won)
    share = won[0] / sum(won) if sum(won) else 0.5
    out = [floors[0] + won[0] + int(spare * share), 0]
    out[1] = budget - out[0]
    for k in (0, 1):
        if caps[k] is not None and out[k] > caps[k]:
            out[1 - k] += out[k] - int(caps[k])
            out[k] = int(caps[k])
    return out


def rebalance(table=None, vault=None, vault_floor=0.1, vault_weight=1.0, apply=True):
    """
    Re-split the bytes a table and a vault hold now, by what each has read.

    The L1 bytes of both together stay the budget, and so do the L2 bytes. A
    byte goes where it serves the most reads: table rows ranked by their
    lookup counts, vault states by their recall hits, each per byte it
    costs. `vault_floor` of each tier stays with the vault whatever it has
    read, because every new state a commit writes lands in its L1 first.
    `vault_weight` scales the vault's hits, for a caller who values a recall
    above a table lookup. With `apply=False` nothing moves.

    Returns `{'l1': (table_bytes, vault_bytes), 'l2': (...)}`.
    """
    if table is None or vault is None:
        raise ValueError("rebalance shares one budget between a table and a vault; "
                         "give both")
    b = vault.budget
    t_l1, t_l2 = table.l1_rows * table.row_bytes, table.l2_rows * table.row_bytes
    v_l1, v_l2 = b.l1_slots * b.row_bytes, b.l2_slots * b.l2_row_bytes
    t_reads = table.read_counts()
    v_reads = vault.read_counts() * float(vault_weight)
    cap1 = table.rows * table.row_bytes
    l1 = _split(t_l1 + v_l1, ((t_reads, table.row_bytes), (v_reads, b.row_bytes)),
                floors=(0, max(b.row_bytes, int(vault_floor * (t_l1 + v_l1)))),
                caps=(cap1, None))
    # What won L1 is not asked for again in L2.
    t_rest = np.sort(np.asarray(t_reads, dtype=np.float64))[::-1][l1[0] // table.row_bytes:]
    v_rest = np.sort(np.asarray(v_reads, dtype=np.float64))[::-1][l1[1] // b.row_bytes:]
    floor2 = max(b.l2_row_bytes, int(vault_floor * (t_l2 + v_l2)))
    if vault.store.l3 is None:
        # With no disk tier, L2 is the vault's floor: it keeps what it holds.
        floor2 = max(floor2, vault.store.l2.fill * b.l2_row_bytes)
    cap2 = cap1 - (l1[0] // table.row_bytes) * table.row_bytes
    l2 = _split(t_l2 + v_l2, ((t_rest, table.row_bytes), (v_rest, b.l2_row_bytes)),
                floors=(0, floor2), caps=(cap2, None))
    if apply:
        table.resize(l1_bytes=l1[0], l2_bytes=l2[0])
        vault.resize(l1_bytes=l1[1], l2_bytes=l2[1])
    return {'l1': tuple(l1), 'l2': tuple(l2)}
