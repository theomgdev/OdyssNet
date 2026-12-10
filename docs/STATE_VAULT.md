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

A commit is not an append. Novelty is `1 - max_i cos(k_new, k_i)` over the
index's top hit:

* above `write_threshold` — a new entry,
* below it — an EMA merge into the resonant slot (`v ← (1-α)v + α·h`, `hits += 1`).

So a core that revisits a familiar region sharpens one entry instead of
accumulating near-duplicates, and L3 stays bounded without a cap that throws
away the newest thing it learned. Compaction prunes by utility and rewrites
shards without their tombstones.

## Tiers

Budgets are given in bytes and slot counts are derived, so a configuration is
expressed the way the hardware is. Both ceilings are asserted at allocation and
tested.

**L1 — VRAM.** One preallocated contiguous `(slots, dim)` slab plus its key and
metadata tensors; no per-step allocation and no fragmentation. Eviction is
hybrid LRU + utility with **no free weights**: evict `argmin (hits+1)/(age+1)`,
which is hit rate since last use, so a stale never-hit slot sorts to the bottom
on its own.

**L2 — pinned host RAM.** A page-locked arena, so H2D runs at full PCIe width,
on a dedicated non-default `torch.cuda.Stream`. `prefetch_async` returns a handle
carrying a `cuda.Event`; the compute stream only waits when `recall` actually
needs the rows, which is what hides the transfer behind the intervening steps.
L2 is both the staging buffer for L3 promotion and the write-back buffer before
a flush.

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

## Prefetching: built, measured, and a negative result

The design intent was that an L3 read flies behind the core's intervening
steps. It does not, on this architecture, and the honest version of that is
worth more than the feature.

Two things were fixed on the way, and both are real. The disk read originally
gathered rows with a `numpy` fancy index off a `memmap`, which **holds the GIL
for the whole gather** — at 65,536 x 256 floats the read takes 16.2 ms while
the main thread's tick gap stretches to 120 ms. An OdyssNet step is a Python
loop issuing `T` kernels, so a worker reading that way starved the very
launcher it was meant to run behind: 32.1 ms inline against 36.8 ms with a
worker. `torch.from_file` plus `Tensor.index_select` releases the GIL, is ~4x
faster (3.76 ms against 16.21), and is bit-identical; that regression is gone.

What remains is the mechanism rather than a bug. A recall at top_k 8 / batch
64 is ~3.4 ms, of which only the H2D copy can live on a side stream:

| stage | cost |
|---|---|
| router projection | 0.075 ms |
| index search (one matmul) | 0.577 ms |
| disk read (`index_select`, GIL-releasing) | ~1.4 ms |
| stage to pinned + H2D | ~0.54 ms |
| **full recall** | **~3.4 ms** |

With the pipeline wired exactly as intended — prefetch for call `N+1` issued
during call `N`, 99% of prefetches consumed — it still loses, and it loses in
every regime scanned:

| rows per recall | steps | prefetch off | on | ratio |
|---|---|---|---|---|
| 512 | 32 | 553.6 ms | 666.9 ms | 0.83x |
| 4,096 | 32 | 588.9 ms | 683.6 ms | 0.86x |
| 16,384 | 32 | 671.6 ms | 860.9 ms | 0.78x |
| 16,384 | 8 | 315.9 ms | 450.8 ms | 0.70x |
| 65,536 | 8 | 740.9 ms | 865.1 ms | 0.86x |

`promote` in isolation is neutral (2.43 ms sync against 2.49 async), so the
cost is not in the transfer: it is the side stream's synchronisation
interleaving with a step that issues kernels from Python, and it scales with
the recall rather than being hidden by it. `prefetch` therefore defaults to
**False** on `StatefulOdyssWrapper`, and the API is kept for a core whose step
is not a Python kernel loop. Hiding this latency properly needs the recall off
the interpreter entirely — a reader process, or a step loop that is one graph.

## What this is and is not

Built and measured: real three-tier storage, real `mmap` persistence across
processes, real stream overlap, vectorized top-k resonance retrieval,
surprise-gated writes with EMA consolidation, and telemetry for hit rates,
transfer/compute overlap, footprints and quantization drift.

Not claimed: that any of it makes a model *know* more. That is an ablation —
`vault=None` against the same seed — and it is a separate experiment with its own
numbers. The machinery being sound is a precondition for asking the question, not
an answer to it.
