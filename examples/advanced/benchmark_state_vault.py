"""
StateVault under load: 100k+ states spilled across VRAM, pinned RAM and NVMe.

What this measures, and what it does not. It measures the machinery — recall
throughput, where the answers came from, how much of the disk latency hid
behind a real OdyssNet step, codec reconstruction drift, and whether the
configured byte ceilings held. It does **not** measure whether a vault makes a
model know more; that is an ablation against `vault=None` at one seed, and a
different experiment.

    python examples/advanced/benchmark_state_vault.py
    python examples/advanced/benchmark_state_vault.py --states 500000 --codec int8
    python examples/advanced/benchmark_state_vault.py --mode smoke
"""

import argparse
import os
import shutil
import sys
import time

import torch

from odyssnet import OdyssNet, set_seed
from odyssnet.state_memory import (StatefulOdyssWrapper, StateVault,
                                   TierBudget)

NUM_NEURONS = 256
STATES = 100_000
BATCH = 64
THINKING_STEPS = 32
TOP_K = 8
L1_MIB = 32
L2_MIB = 256
WRITE_THRESHOLD = 0.25
RECALL_ROUNDS = 50
SEED = 42


def build_model(device, attn_heads=4):
    set_seed(SEED)
    return OdyssNet(
        num_neurons=NUM_NEURONS,
        input_ids=list(range(32)),
        output_ids=list(range(32)),
        attn_heads=attn_heads,
        attn_head_dim=32,
        device=device,
    )


def build_vault(root, model, codec, l1_mib, l2_mib, top_k, device,
                io_workers=1):
    return StateVault(
        dim=model.num_neurons,
        root=root,
        budget=TierBudget(dim=model.num_neurons, l1_bytes=l1_mib << 20,
                          l2_bytes=l2_mib << 20),
        top_k=top_k,
        write_threshold=WRITE_THRESHOLD,
        attention=model.attn,
        codec=codec,
        shard_capacity=8192,
        io_workers=io_workers,
        device=device,
    )


def populate(vault, states, batch, device, dim):
    """Fill the vault with distinct states, timing the write path."""
    generator = torch.Generator(device='cpu').manual_seed(SEED)
    start = time.perf_counter()
    written = 0
    for done in range(0, states, batch):
        rows = min(batch, states - done)
        # Scaled unit vectors spread over the sphere: distinct enough that the
        # novelty gate admits them, which is what fills the tiers.
        block = torch.nn.functional.normalize(
            torch.randn(rows, dim, generator=generator), dim=1).to(device) * 8.0
        written += vault.commit(block)[0]
        if done and done % (batch * 200) == 0:
            print(f"  {done + rows:>8,} states  l3={vault.store.l3.count:>8,}")
    elapsed = time.perf_counter() - start
    return written, elapsed


def measure_recall(vault, rounds, batch, device, dim):
    """Recall throughput and where the answers came from."""
    generator = torch.Generator(device='cpu').manual_seed(SEED + 1)
    vault.telemetry.reset()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(rounds):
        query = torch.nn.functional.normalize(
            torch.randn(batch, dim, generator=generator), dim=1).to(device) * 8.0
        vault.recall(query)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return rounds * batch / elapsed, elapsed


def measure_prefetch(vault, model, rounds, batch, steps, device):
    """
    The prefetch as it is actually wired: issued for call N+1 during call N.

    A promote-then-step-then-wait loop measures a different thing — it holds
    the handle open across one step and joins it immediately, where the real
    pipeline lets a prefetch live until the *next* recall consumes it. Both
    arms run identical work through `StatefulOdyssWrapper`; only the flag
    differs, and the arms are interleaved best-of so clock ramp cannot read as
    a result.
    """
    x = torch.randn(batch, model.num_neurons, device=device)

    def arm(prefetch):
        wrapped = StatefulOdyssWrapper(model, vault, prefetch=prefetch,
                                       commit_on=False)
        with torch.no_grad():
            model.reset_state(batch)
            for _ in range(2):
                wrapped(x, steps=steps)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(rounds):
                wrapped(x, steps=steps)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter() - start

    arm(False), arm(True)
    off = on = float('inf')
    for _ in range(3):
        off = min(off, arm(False))
        on = min(on, arm(True))
    return off, on


def measure_interleaved(vault, model, scales, batch, device, dim, rounds=40):
    """
    Commit and recall alternating, at several L3 sizes.

    This is the shape real usage has and the one a split benchmark cannot
    see: `populate` only commits and `measure_recall` only recalls, so
    neither ever asks what a commit costs the next recall.

    What this arm isolates is the *rebuild*, not the search. An exact index is
    `O(N_L3)` by construction — one matmul plus one top-k over every key — so
    the curve rises with the store however the index is maintained. The bug it
    exists to catch is a full re-read from disk and re-upload on every commit,
    which multiplies that same linear term by a disk round trip; the
    `rebuilds` count is the direct evidence and the per-call figure is the
    scale it happens at.
    """
    out = []
    seen = 0
    rebuilds = {'n': 0}
    original = vault.index.backend.rebuild

    def counting_rebuild(*a, **kw):
        rebuilds['n'] += 1
        return original(*a, **kw)

    for target in scales:
        if target > seen:
            populate(vault, target - seen, batch, device, dim)
            vault.flush()
            seen = target
        vault.index.refresh()
        x = torch.randn(batch, dim, device=device)

        with torch.no_grad():
            for _ in range(3):
                vault.recall(x)
                vault.commit(torch.randn(batch, dim, device=device))
        if device.type == 'cuda':
            torch.cuda.synchronize()
        vault.index.backend.rebuild = counting_rebuild
        at_entry = rebuilds['n']
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(rounds):
                vault.recall(x)
                vault.commit(torch.randn(batch, dim, device=device))
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        vault.index.backend.rebuild = original
        out.append((vault.store.l3.count, elapsed / rounds * 1e3,
                    _vram_mib(device), rebuilds['n'] - at_entry))
    return out


def _vram_mib(device):
    if device.type != 'cuda':
        return 0.0
    return torch.cuda.memory_allocated(device) / (1 << 20)


def measure_windowed_prefetch(vault, model, rounds, batch, steps, device):
    """
    A prefetch with a real compute window: issue, step, then join.

    The wrapper arm measures the pipeline as wired; this one isolates the
    question the wrapper arm cannot answer — whether the transfer hides at all
    when there *is* something to hide behind. Both arms do identical work.
    """
    x = torch.randn(batch, model.num_neurons, device=device)
    query = torch.randn(batch, model.num_neurons, device=device)

    def arm(prefetch):
        with torch.no_grad():
            model.reset_state(batch)
            for _ in range(2):
                if prefetch:
                    vault.prefetch_async(query)
                model(x, steps=steps)
                vault.recall(query)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(rounds):
                if prefetch:
                    vault.prefetch_async(query)
                model(x, steps=steps)
                vault.recall(query)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter() - start

    arm(False), arm(True)
    off = on = float('inf')
    for _ in range(3):
        off = min(off, arm(False))
        on = min(on, arm(True))
    return off, on


def measure_strided(vault, model, rounds, batch, steps, stride, device):
    """
    The wrapper with `stride`: a prefetch issued per chunk, joined the next.

    Unlike the plain wrapper arm, chunk `t`'s steps run between chunk `t+1`'s
    issue and its join, so the transfer has somewhere to hide.
    """
    x = torch.randn(batch, model.num_neurons, device=device)

    def arm(prefetch):
        wrapped = StatefulOdyssWrapper(model, vault, prefetch=prefetch,
                                       stride=stride, commit_on=False)
        with torch.no_grad():
            model.reset_state(batch)
            for _ in range(2):
                wrapped(x, steps=steps)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(rounds):
                wrapped(x, steps=steps)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter() - start

    arm(False), arm(True)
    off = on = float('inf')
    for _ in range(3):
        off = min(off, arm(False))
        on = min(on, arm(True))
    return off, on


def measure_drift(vault, samples, device, dim):
    """Codec reconstruction error over states actually on disk."""
    if vault.store.l3 is None or vault.store.l3.count == 0:
        return None
    _, locations = vault.store.l3.keys_matrix()
    take = min(samples, locations.shape[0])
    stored = vault.store.l3.read(locations[:take])
    # fp32 is exact by construction, so the comparison that means anything is
    # against a re-encode of what came back.
    codec = vault.store.l3.shards[0].codec
    again = codec.decode(codec.encode(stored), dim)
    vault.telemetry.record_drift(stored, again)
    summary = vault.telemetry.summary()
    return summary['drift_cosine'], summary['drift_mse']


def check_ceilings(vault):
    budget = vault.store.budget
    footprint = vault.store.footprint()
    return [
        ('L1', footprint['l1_bytes'], budget.l1_bytes),
        ('L2', footprint['l2_bytes'], budget.l2_bytes),
    ]


def run_smoke(args):
    """Every path, at a size that finishes in seconds."""
    device = torch.device(args.device)
    root = os.path.join(args.root, 'smoke')
    shutil.rmtree(root, ignore_errors=True)
    model = build_model(device)
    vault = build_vault(root, model, args.codec, 1, 4, 4, device,
                        args.io_workers)
    wrapped = StatefulOdyssWrapper(model, vault)

    written, _ = populate(vault, 2048, 64, device, model.num_neurons)
    vault.flush()
    assert vault.store.l3.count > 0, "nothing reached disk"

    x = torch.randn(8, model.num_neurons, device=device)
    out, h = wrapped(x, steps=8)
    assert torch.isfinite(h).all(), "non-finite state out of a vault-backed step"

    model.zero_grad()
    out, _ = wrapped(x, steps=8)
    out.pow(2).mean().backward()
    reached = [n for n, p in model.named_parameters()
               if p.grad is not None and float(p.grad.norm()) > 0]
    assert 'W' in reached, "the core took no gradient through a vault call"
    print(f"smoke: written={written} l3={vault.store.l3.count} "
          f"grad families={len(reached)}")

    distinct = vault.store.distinct
    for _ in range(5):
        vault.recall(x)
    assert vault.store.distinct == distinct, "a read grew the store"

    for tier, used, cap in check_ceilings(vault):
        assert used <= cap, f"{tier} exceeded its ceiling"
    print(f"smoke: ceilings held, reads did not grow the store, "
          f"{vault.telemetry.report()}")
    vault.close()
    return 0


def run_benchmark(args):
    device = torch.device(args.device)
    root = os.path.join(args.root, 'bench')
    shutil.rmtree(root, ignore_errors=True)
    model = build_model(device)
    vault = build_vault(root, model, args.codec, args.l1_mib, args.l2_mib,
                        args.top_k, device, args.io_workers)

    print(f"device={device} neurons={model.num_neurons} codec={args.codec}")
    print(f"{vault.store.budget}")
    print(f"index backend={type(vault.index.backend).__name__} "
          f"key_dim={vault.router.key_dim}\n")

    print(f"populating with {args.states:,} states")
    written, write_seconds = populate(vault, args.states, args.batch, device,
                                      model.num_neurons)
    vault.flush()
    vault.index.refresh(force=True)
    footprint = vault.store.footprint()
    resident = vault.store.resident
    print(f"\nwrite: {written:,} admitted, {vault.store.stats['merges']:,} merged "
          f"in {write_seconds:.1f} s ({args.states / write_seconds:,.0f} states/s)")
    print(f"tiers: l1={resident['l1']:,} l2={resident['l2']:,} "
          f"l3={resident['l3']:,}  distinct={vault.store.distinct:,}")
    print(f"bytes: l1={footprint['l1_bytes'] >> 20} MiB "
          f"l2={footprint['l2_bytes'] >> 20} MiB "
          f"l3={footprint['l3_bytes'] >> 20} MiB "
          f"({footprint['l3_bytes'] / max(1, vault.store.l3.count):.0f} B/state)")

    rate, _ = measure_recall(vault, args.rounds, args.batch, device,
                             model.num_neurons)
    summary = vault.telemetry.summary()
    print(f"\nrecall: {rate:,.0f} queries/s over {len(vault.index.backend):,} "
          f"indexed keys")
    print(f"  hit rates L1={summary['hit_rate_l1']:.3f} "
          f"L2={summary['hit_rate_l2']:.3f} "
          f"L3={summary['hit_rate_l3']:.3f} "
          f"empty={summary['empty_recalls']}/{summary['recalls']}")

    off, on = measure_prefetch(vault, model, args.overlap_rounds, args.batch,
                               args.steps, device)
    hits = vault.telemetry.summary()['prefetch_hit_rate']
    print(f"\nspeculative prefetch over {args.overlap_rounds} rounds of "
          f"{args.steps}-step compute ({args.top_k * args.batch} rows/recall):")
    print(f"  wrapper pipeline   off {off * 1e3:>8.1f} ms   "
          f"on {on * 1e3:>8.1f} ms  ({off / max(1e-9, on):.2f}x, "
          f"hit rate {hits:.2f})")
    w_off, w_on = measure_windowed_prefetch(vault, model, args.overlap_rounds,
                                            args.batch, args.steps, device)
    print(f"  explicit window    off {w_off * 1e3:>8.1f} ms   "
          f"on {w_on * 1e3:>8.1f} ms  ({w_off / max(1e-9, w_on):.2f}x)")

    if args.strided_prefetch:
        s_off, s_on = measure_strided(vault, model, args.overlap_rounds,
                                      args.batch, args.steps,
                                      args.strided_prefetch, device)
        print(f"  stride={args.strided_prefetch:<9} off {s_off * 1e3:>8.1f} ms"
              f"   on {s_on * 1e3:>8.1f} ms  ({s_off / max(1e-9, s_on):.2f}x)")

    drift = measure_drift(vault, 4096, device, model.num_neurons)
    if drift is not None:
        print(f"\ncodec {args.codec}: re-encode cosine {drift[0]:.6f}, "
              f"mse {drift[1]:.3e}")

    print("\nceilings:")
    for tier, used, cap in check_ceilings(vault):
        verdict = 'held' if used <= cap else 'EXCEEDED'
        print(f"  {tier} {used >> 20} MiB of {cap >> 20} MiB — {verdict}")

    before = vault.store.l3.count
    dropped = vault.compact(min_hits=1, keep_recent=1024)
    print(f"\ncompaction: dropped {dropped:,} of {before:,}, "
          f"{vault.store.l3.count:,} remain "
          f"({vault.store.footprint()['l3_bytes'] >> 20} MiB)")

    vault.close()
    if args.interleaved.strip():
        run_interleaved(args, device)
    print("\nThis measured the machinery, not whether a vault helps a model "
          "learn.\nThat needs an ablation against vault=None at one seed.")
    return 0


def run_interleaved(args, device):
    """
    The commit+recall scaling arm, in its own store.

    Separate because the main run has already compacted its store, and a
    scaling curve wants a store that only grows.
    """
    scales = [int(s) for s in args.interleaved.split(',') if s.strip()]
    root = os.path.join(args.root, 'interleaved')
    shutil.rmtree(root, ignore_errors=True)
    model = build_model(device)
    vault = build_vault(root, model, args.codec, args.l1_mib, args.l2_mib,
                        args.top_k, device, args.io_workers)
    print(f"\ninterleaved recall+commit as L3 grows "
          f"({args.batch} rows/call, top_k={args.top_k}):")
    print(f"  {'L3 states':>12}  {'per call':>10}  {'VRAM':>10}  {'rebuilds':>9}")
    rows = measure_interleaved(vault, model, scales, args.batch, device,
                               model.num_neurons)
    for count, ms, vram, rebuilds in rows:
        print(f"  {count:>12,}  {ms:>7.2f} ms  {vram:>7.1f} MiB  {rebuilds:>9}")
    total_rebuilds = sum(r[3] for r in rows)
    print(f"  {total_rebuilds} full index rebuilds across every measured call "
          f"— zero is the claim;\n   a rebuild per commit would re-read the "
          f"whole store from disk each time")
    if len(rows) > 1:
        first, last = rows[0][1], rows[-1][1]
        print(f"  {last / max(1e-9, first):.2f}x latency across "
              f"{rows[-1][0] / max(1, rows[0][0]):.0f}x the states: an exact "
              f"index is O(N) by\n   construction (one matmul, one top-k over "
              f"every key) — the swappable backend\n   is where an ANN breaks "
              f"that term")
        if device.type == 'cuda':
            print(f"  VRAM {rows[0][2]:.1f} -> {rows[-1][2]:.1f} MiB: the cold "
                  f"index lives in host RAM, outside TierBudget")
    vault.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['bench', 'smoke'], default='bench')
    p.add_argument('--states', type=int, default=STATES)
    p.add_argument('--batch', type=int, default=BATCH)
    p.add_argument('--steps', type=int, default=THINKING_STEPS)
    p.add_argument('--top-k', type=int, default=TOP_K)
    p.add_argument('--codec', default='fp32',
                   choices=['fp32', 'fp16', 'bf16', 'int8'])
    p.add_argument('--l1-mib', type=int, default=L1_MIB)
    p.add_argument('--l2-mib', type=int, default=L2_MIB)
    p.add_argument('--rounds', type=int, default=RECALL_ROUNDS)
    p.add_argument('--overlap-rounds', type=int, default=20)
    p.add_argument('--strided-prefetch', type=int, default=0, metavar='STRIDE',
                   help='also measure the wrapper at this stride (0 skips it)')
    p.add_argument('--interleaved', default='1000,10000,100000',
                   help='L3 sizes for the commit+recall scaling arm; '
                        'empty string skips it')
    p.add_argument('--io-workers', type=int, default=1,
                   help='background disk-read threads; 0 keeps reads inline')
    p.add_argument('--root', default=os.path.join('tmp', 'state_vault_bench'))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(argv)
    if args.top_k * args.batch > (args.l2_mib << 20) // (NUM_NEURONS * 4):
        p.error(f"--top-k {args.top_k} x --batch {args.batch} cannot be staged "
                f"through a {args.l2_mib} MiB L2; raise --l2-mib or lower either")
    return args


def main():
    args = parse_args()
    return run_smoke(args) if args.mode == 'smoke' else run_benchmark(args)


if __name__ == '__main__':
    sys.exit(main())
