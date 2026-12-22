"""
Knowledge table throughput: tier hit rates under a Zipf workload, and how much
of the gather hides behind compute when the next chunk is prefetched.

Token contexts follow a power law, so a table whose L1 holds a few percent of
its rows serves most lookups from VRAM; the rest come from pinned RAM or disk
and the prefetch exists to keep those reads off the critical path.

    python benchmark_knowledge.py                      # CPU, table on disk
    python benchmark_knowledge.py --device cuda --rows 64M --dim 64

A table larger than RAM, its rows read from the disk rather than the page
cache (`--cold`), with the same L1 and L2 rows as the 4M default:

    python benchmark_knowledge.py --device cpu --rows 300M --root D:/scratch --cold \
        --l1 0.000266666667 --l2 0.00266666667
"""

import argparse
import gc
import os
import shutil
import tempfile
import time

import torch

from odyssnet import set_seed
from odyssnet.state_memory import KnowledgeTable


def zipf_sampler(rows, s, g):
    """
    Addresses whose frequency falls as rank^-s, ranks scattered over rows.
    The ranks drawn depend on `g` alone, so tables of 4M rows or more see the
    same stream.
    """
    n = min(rows, 1 << 22)
    w = torch.arange(1, n + 1, dtype=torch.float64).pow(-s).float()
    perm = torch.randperm(rows, generator=torch.Generator().manual_seed(1))[:n]

    def sample(shape):
        n_draw = int(torch.tensor(shape).prod())
        return perm[torch.multinomial(w, n_draw, replacement=True, generator=g)].view(shape)
    return sample


def run(table, batches, compute, pipelined):
    """Lookup + step per batch, with `compute` seconds of stand-in work."""
    t0 = time.perf_counter()
    nxt = table.prefetch(batches[0])
    for i in range(len(batches)):
        cur = table.resolve(nxt)
        if pipelined and i + 1 < len(batches):
            nxt = table.prefetch(batches[i + 1])
        rows = table.assemble(cur)
        # The host waits while the device computes, as at a sync point.
        time.sleep(compute)
        grad = torch.ones(len(cur.uniq), table.dim, device=rows.device) * 1e-3
        table.step(cur, rows, grad)
        if not pipelined and i + 1 < len(batches):
            nxt = table.prefetch(batches[i + 1])
    table.drain()
    if table.device.type == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / len(batches)


def drop_cache(path):
    """Evict `path` from the OS page cache. Windows keeps a mapped file's pages."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes as w
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.CreateFileW.restype = w.HANDLE
        k32.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD,
                                    w.DWORD, w.HANDLE]
        # Opened unbuffered (GENERIC_READ, shared, OPEN_EXISTING, NO_BUFFERING),
        # a file loses its cached pages.
        handle = k32.CreateFileW(path, 0x80000000, 3, None, 3, 0x20000000, None)
        if handle in (None, w.HANDLE(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        k32.CloseHandle(handle)
    else:
        with open(path, 'rb') as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def size(text):
    text = str(text).upper()
    mult = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30}.get(text[-1:], 1)
    return int(float(text.rstrip('KMG')) * mult)


def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--rows', default='4M')
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--l1', type=float, default=0.02, help='fraction of rows in L1')
    p.add_argument('--l2', type=float, default=0.2, help='fraction of rows in L2')
    p.add_argument('--batch', default='32x64x4', help='B x T x heads per lookup')
    p.add_argument('--zipf', type=float, default=1.0)
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--compute-ms', type=float, default=20.0)
    p.add_argument('--root', default=None, help='where the table is written (removed after)')
    p.add_argument('--cold', action='store_true',
                   help='reopen the table with its files out of the page cache')
    args = p.parse_args()

    rows = size(args.rows)
    shape = tuple(int(x) for x in args.batch.split('x'))
    g = torch.Generator().manual_seed(0)
    root = tempfile.mkdtemp(prefix='odyss_know_bench_', dir=args.root)
    try:
        row_bytes = (args.dim + 1) * 4
        budget = dict(l1_bytes=int(rows * args.l1) * row_bytes,
                      l2_bytes=int(rows * args.l2) * row_bytes)
        table = KnowledgeTable(rows, args.dim, root=root, device=args.device, **budget)
        # Every row holds data: the parts of a file never written read as
        # zero pages without touching the disk.
        t0 = time.perf_counter()
        fill = torch.full((1 << 20, args.dim), 1e-3)
        # Written back every 4 GiB, so a fill larger than RAM never holds more
        # than that in dirty pages.
        every = max(1, (4 << 30) // (len(fill) * row_bytes))
        for i, s in enumerate(range(0, rows, len(fill))):
            ids = torch.arange(s, min(s + len(fill), rows))
            table.write(ids, fill[:len(ids)])
            if i % every == every - 1:
                table.flush()
        table.flush()
        print(f"wrote {rows:,} rows ({rows * (row_bytes + 4) / (1 << 30):.1f} GiB) "
              f"in {time.perf_counter() - t0:.0f} s")
        if args.cold:
            table.save()
            table.close()
            del table
            gc.collect()
            for name in ('rows.bin', 'counts.bin'):
                drop_cache(os.path.join(root, name))
            table = KnowledgeTable.open(root, device=args.device, **budget)
        sample = zipf_sampler(rows, args.zipf, g)
        table.place(torch.bincount(sample((1 << 20,)), minlength=rows).float())
        per_step = shape[0] * shape[1] * shape[2]
        print(f"table {rows:,} x {args.dim} on {args.device}, "
              f"L1 {table.l1_rows:,} / L2 {table.l2_rows:,} / L3 rest; "
              f"{per_step:,} addresses per step, zipf s={args.zipf}")

        # Fresh addresses each pass, so a cold table's tail is not read twice.
        batches = lambda: [sample(shape) for _ in range(args.steps)]
        compute = args.compute_ms / 1000
        bare = run(table, batches(), 0.0, pipelined=False)
        table.lookups.zero_()
        serial = run(table, batches(), compute, pipelined=False)
        stats = table.stats()
        piped = run(table, batches(), compute, pipelined=True)
        hidden = max(0.0, (serial - piped) / max(1e-9, serial - compute))
        rate = lambda t: f"{t * 1e3:7.2f} ms/step {per_step / t / 1e6:6.2f} M lookups/s"
        print(f"hits  L1 {stats['hit_l1']:.1%}  L2 {stats['hit_l2']:.1%}  L3 {stats['hit_l3']:.1%}")
        print(f"lookup+step alone        {rate(bare)}")
        print(f"with {args.compute_ms:.0f} ms compute, serial   {rate(serial)}")
        print(f"with {args.compute_ms:.0f} ms compute, prefetch {rate(piped)}"
              f"   ({hidden:.0%} of the table's time hidden)")
        table.close()
        del table
        gc.collect()      # a file still mapped cannot be deleted on Windows
    finally:
        shutil.rmtree(root, ignore_errors=True)
        if os.path.exists(root):
            print(f"could not remove {root}")


if __name__ == '__main__':
    main()
