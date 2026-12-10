# StateVault — hierarchical tiered state memory

OdyssNet's capacity for *reasoning* is its NxN core. Its capacity for *knowledge*
is whatever fits in that same matrix, which is the wrong place for a fact. The
vault separates the two: the core stays compact and an external, addressable,
tiered store holds state vectors across VRAM, pinned host RAM and NVMe.

## What a state is

The only representation OdyssNet has is the hidden state `h`, shaped `(B, N)`.
Attention reads and writes that whole vector; plasticity correlates pairs of it.
So the vault's unit is one `(N,)` vector, and the contract is deliberately that
narrow:

| field | shape / type | meaning |
|---|---|---|
| `value` | `(N,)` fp32 at rest | the state itself, through a codec |
| `key` | `(K,)` fp32 | routing signature, `normalize(h @ P)` |
| `uid` | u64 | stable identity across tiers and restarts |
| `hits` | u32 | times recalled |
| `last_access` | u32 | logical clock, for eviction |
| `energy` | f32 | `rms(h)`, a filterable confidence proxy |
| `tag` | u32 | caller-supplied domain label, for filtered queries |

`N` is the core's neuron count, so nothing in the vault needs to know anything
else about the model.

## Where it attaches

**Nothing in `odyssnet/core/` changes.** The vault is a wrapper, because the
pieces it needs are already exposed: `forward(current_state=...)` accepts a
state, returns the final one, and detaches what it keeps — which is exactly how
chunked `keep_state=True` training already crosses call boundaries.

Granularity is therefore **per call**, not per step: one recall before a chunk of
`T` steps and one commit after. This is a judgment call worth naming. A per-step
hook would need a Python callback inside `_single_step`, and that loop is
kernel-launch-bound at every size measured here — paying a callback per step to
buy finer addressing is a trade with evidence on only one side. `stride` lets a
caller split a call into sub-chunks and measure the other side; the core stays
untouched either way.

## Read path: the vault is another attention segment

`TemporalAttention.attend` takes `segments`, a tuple of `(K, V)` pairs, and joins
them at the *scores* under one exact softmax. Keys are never copied and order
carries no information. So recalled states enter as one more segment and need no
new fusion mathematics at all — this is the `attention` bridge strategy, and it
adds zero parameters.

Two details follow from the geometry rather than from preference. Recalled
entries get **no RoPE**: their absolute positions are meaningless once content
addressing has replaced positional addressing, and rotating them against a
fabricated index would inject a position the entry never had. And they are
written through `k_proj`/`v_proj` like any other entry, so the branch's learned
geometry applies to recalled and recent states alike.

For a core with `attn_heads=None` the `gated` strategy carries the read instead:

    r  = Σ softmax(sim/τ)_i · v_i          resonance-weighted recall
    h' = h + g ⊙ (U(V(r)))                 low-rank, per-neuron gate

`g` is zero-initialized and the branch is built after the core's `_init_weights`,
so a vault-on and a vault-off model at the same seed share a core and the
ablation has one variable. That is the same invariant `o_proj` and `hebb_norm`
already carry, and it is load-bearing for the same reason.

## Write path: surprise, then merge

A commit is not an append. Novelty is `1 - max cos(k_new, k_i)`, and the
nearest neighbour is looked for in **every** tier at once — an L1-only check
re-writes a state that has already spilled to L2 or L3 each time it is
revisited. Three bands:

* `novelty >= write_threshold` — a new entry,
* `merge_threshold <= novelty < write_threshold` — an EMA merge into the
  resonant slot (`v <- (1-a)v + a*h`, the key re-normalised, `hits += 1`, the
  slot marked dirty so the merge reaches disk),
* `novelty < merge_threshold` — touch `hits` and the clock only.

The third band is what keeps the store sharp: a state indistinguishable from
one already stored has nothing to add, and merging it anyway blurs the stored
value and marks the slot dirty, buying a disk write-back for no information.

So a core that revisits a familiar region sharpens one entry instead of
accumulating near-duplicates, and L3 stays bounded without a cap that throws
away the newest thing it learned. Compaction prunes by utility and rewrites
shards without their tombstones.

## Tiers

Budgets are given in bytes and slot counts are derived, so a configuration is
expressed the way the hardware is. Both ceilings are asserted at allocation and
tested.

**L1 — VRAM.** One preallocated contiguous `(slots, dim)` slab plus its key and
metadata tensors; no per-step allocation and no fragmentation. `l1_dtype` is
configurable, and the byte ceiling is computed from it, so a bf16 slab buys
twice the slots from the same VRAM rather than being underfilled. Eviction is
hybrid LRU + utility with **no free weights**: evict `argmin (hits+1)/(age+1)`,
which is hit rate since last use, so a stale never-hit slot sorts to the bottom
on its own.

**L2 — pinned host RAM.** A page-locked arena, so H2D runs at full PCIe width,
on a dedicated non-default `torch.cuda.Stream`. The whole chain — disk read,
pinned staging, side-stream copy with its event recorded — runs on the I/O
worker, so `wait()` joins a transfer already in flight rather than starting one.
L2 is searched alongside L1 and L3: a tier that only staged would be a hole in
the hierarchy, since every state evicted from L1 would be unreachable until it
reached disk.

**L3 — NVMe.** Sharded `.ostate` files, memory-mapped, with a versioned 128-byte
header and a per-record CRC32. Appends go into a preallocated region and the
header's `count` is bumped last, so a torn write leaves `count` pointing at the
last complete record rather than at a half one. The manifest is written
tmp-then-`os.replace`, the same idiom `save_checkpoint` already uses. Payloads go
through a swappable codec: fp32/fp16/bf16 passthrough, or per-state affine int8
at a quarter the bytes.

### `.ostate` shard layout

    header   128 B    magic 'ODYSSTAT', version, dim, capacity, count,
                      codec_id, elem_bytes, key_dim, flags
    keys     capacity × key_dim × 4 B      always fp32 — the index reads these
    payload  capacity × codec.payload_bytes(dim)
    meta     capacity × 32 B               uid, hits, last_access, energy, tag, crc32

## Index

The routing key is `normalize(h @ P)` with `P` a **frozen** seeded random
projection. Frozen is the point: a learned key would invalidate every stored key
on every optimizer step, and Johnson-Lindenstrauss already gives a random
projection an rms inner product of `K^-1/2` between unrelated states — enough
separation for resonance routing without a rebuild. Backends sit behind a
protocol; the default is vectorized exact cosine (one matmul over the key
matrix, which is genuinely fast well past 10⁶ keys), with `hnswlib`/`faiss`
pluggable and neither required.

The cold matrix lives in **host RAM** by default. On CUDA it would sit in VRAM
outside `TierBudget` — 13 MiB at 100k states, 488 MiB at 4M, linear in the
store, an OOM waiting on an 8 GB GPU. `index_device='cuda'` is the other side
of that trade and it is a large one: at `key_dim` 32, batch 64, top-k 8, an
exact search is 6.6 ms on the host against 0.58 on the device at 100k (11x) and
95.6 against 4.6 at 1M (21x). Worth taking while the matrix fits beside the
model with room to spare.

Three properties of the search are load-bearing. **Spills are incremental**: a
row reaching L3 is appended to the index through amortized capacity doubling,
never by a rebuild, because a rebuild-on-commit made interleaved `recall +
commit` re-read every key from disk on every write. **A slab search covers
the occupied prefix, not the arena**: slots are handed out from the sorted free
set, so a high-water mark bounds the width exactly. Scoring a 256 MiB L2's
228k slots when a few hundred are live was 20 ms of a 24 ms recall, and the
mark has to retreat as the top empties or it only ever grows.

And **every mutation of the index is serialized under one `RLock`**, including
the whole of `search_cold` rather than only the refresh inside it. With prefetch
on, the cold search runs on the I/O worker while the caller may be refreshing or
spilling into the same buffers; a concurrent spill can reallocate the key matrix,
and the row indices a search returns have to address the matrix they were ranked
against.

## Prefetching: a negative result, and the fix that reversed it

The first pass measured speculative prefetch as a consistent loss (0.70-0.89x)
and documented it as an architectural limit. That was wrong: it was three
concrete bugs, and the honest record is the whole arc, not just the endpoint.

**Bug one — the GIL.** The disk read gathered rows with a `numpy` fancy index
off a `memmap`, which holds the GIL for the whole gather: at 65,536 x 256
floats the read takes 16.2 ms while the main thread's tick gap stretches to
120 ms. An OdyssNet step is a Python loop issuing `T` kernels, so a worker
reading that way starved the launcher it was meant to run behind.
`torch.from_file` plus `Tensor.index_select` releases the GIL, is ~4x faster,
and is bit-identical.

**Bug two — unpinned staging.** `staged = self.l2.values[target]` used advanced
indexing, which returns a fresh **pageable** tensor; `copy_(non_blocking=True)`
from pageable memory silently degrades to a blocking transfer, so the pinned
arena was defeated and the H2D never overlapped. A dedicated preallocated
`pin_memory=True` staging buffer gathered into with `out=` fixed it (200 copies:
8.36 ms from an indexed slab against 2.42 from the pinned buffer).

**Bug three — the search itself ran on the caller.** This was the one that
mattered. `prefetch_async` ran the key projection and the cold search on the
main thread before handing the disk read to the worker. That cost 3.2 ms on the
caller — against a total recall of 3.4 ms and a ceiling (the one recall it can
save) of 3.4 ms. The saving was spent before any of it was hidden. Moving the
**entire** search-and-promote onto the I/O worker, under the store lock and with
the CUDA device set for the worker thread, dropped the issue cost to 0.01 ms.

With all three fixed, prefetch wins, and the wrapper now defaults it **on**:

| arm (20 rounds, 32-step forward, 96k states) | off | on | ratio |
|---|---|---|---|
| wrapper pipeline | 1016.4 ms | 924.2 ms | 1.10x |
| explicit issue-step-join window | 927.6 ms | 825.7 ms | 1.12x |
| `stride=8` sub-chunked | 1864.7 ms | 1407.3 ms | 1.33x |

`stride` pays most because it puts a chunk's compute between the issue and the
join instead of leaving them adjacent. The general lesson is the one worth
keeping: a side stream hides latency only when the thing you moved off-thread
was the cost. Moving the slow part (disk) while keeping the search on the
caller, and paying for the search twice, hid nothing and cost everything.

## What this is and is not

Built and measured: real three-tier storage, real `mmap` persistence across
processes, real stream overlap, vectorized top-k resonance retrieval,
surprise-gated writes with EMA consolidation, and telemetry for hit rates,
transfer/compute overlap, footprints and quantization drift.

Not claimed: that any of it makes a model *know* more. That is an ablation —
`vault=None` against the same seed — and it is a separate experiment with its own
numbers. The machinery being sound is a precondition for asking the question, not
an answer to it.
