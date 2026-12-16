"""
How much of a knowledge table fits where, from what the machine has free.

A budget written by hand is a guess about one machine. `plan_memory` reads the
free VRAM, available RAM and free disk, subtracts what the core needs, and
hands back the byte ceilings a `KnowledgeTable` takes — so the same script
fills an 8 GB card and an 80 GB one without an edit.
"""

import os
import shutil

import torch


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
    """Byte ceilings for the three tiers and what they hold."""

    def __init__(self, rows, row_bytes, l1_bytes, l2_bytes, hardware, notes):
        self.rows, self.row_bytes = rows, row_bytes
        self.l1_bytes, self.l2_bytes = l1_bytes, l2_bytes
        self.l1_rows = min(rows, l1_bytes // row_bytes)
        self.l2_rows = min(rows - self.l1_rows, l2_bytes // row_bytes)
        self.l3_rows = rows - self.l1_rows - self.l2_rows
        self.hardware, self.notes = hardware, notes

    def table_kwargs(self):
        """Arguments for `KnowledgeTable` (`l1_bytes`, `l2_bytes`)."""
        return {'l1_bytes': self.l1_bytes, 'l2_bytes': self.l2_bytes}

    def __str__(self):
        g = lambda b: f"{b / (1 << 30):8.2f} GiB"
        lines = [f"rows {self.rows:,} x {self.row_bytes} B = {g(self.rows * self.row_bytes)}",
                 f"  L1 VRAM  {self.l1_rows:>14,} rows {g(self.l1_rows * self.row_bytes)}"
                 f"   (free {g(self.hardware['vram'])})",
                 f"  L2 RAM   {self.l2_rows:>14,} rows {g(self.l2_rows * self.row_bytes)}"
                 f"   (available {g(self.hardware['ram'])})",
                 f"  L3 disk  {self.l3_rows:>14,} rows {g(self.l3_rows * self.row_bytes)}"
                 f"   (free {g(self.hardware['disk'])})"]
        return "\n".join(lines + [f"  note: {n}" for n in self.notes])


def plan_memory(rows, dim, device='cpu', root=None, trainable=True,
                dtype=torch.float32, reserve_vram=0, vram_fraction=0.9,
                ram_fraction=0.5, hardware=None):
    """
    Split a `rows x dim` table across VRAM, pinned RAM and disk.

    Args:
        reserve_vram (int): Bytes the core, its optimizer and one step's
            activations need — `measure_peak_vram` of a training step, plus
            the weights. L1 gets what is left of `vram_fraction` of free VRAM.
        ram_fraction (float): Share of available RAM to pin for L2. Pinned
            pages cannot be swapped, so the rest is left to the OS and to the
            data pipeline.
        hardware (dict, optional): Override `probe_hardware`, to plan for a
            machine other than this one.
    """
    elem = torch.empty(0, dtype=dtype).element_size()
    row_bytes = (int(dim) + (1 if trainable else 0)) * elem
    hw = hardware or probe_hardware(device, root)
    total = int(rows) * row_bytes
    notes = []
    l1 = max(0, int(hw['vram'] * vram_fraction) - int(reserve_vram))
    l1 = min(l1, total)
    l2 = min(int(hw['ram'] * ram_fraction), total - l1)
    l3 = total - l1 - l2
    if l3 > 0 and root is None:
        notes.append("table exceeds L1+L2; without a root the rest stays in RAM")
    if l3 > hw['disk']:
        notes.append("disk tier larger than free disk once filled; shrink rows")
    if torch.device(device).type == 'cuda' and hw['vram'] and l1 == 0:
        notes.append("reserve_vram leaves no room for L1")
    return MemoryPlan(int(rows), row_bytes, l1, l2, hw, notes)
