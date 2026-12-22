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
buy finer addressing is a trade with evidence on only one side. `stride` splits
a call into sub-chunks on one graph, each recalling with the state it starts
from and committing the state it reaches, with token ids and `x_extra` cut
alongside, so `stride=think_gap + 1` reads and writes at every token. There
`'start'` recalls the state after the token the chunk is about to read;
`'next'` files each state one chunk earlier, so a recall returns where the core
went after the next token. With a stride the table wrapper goes outside,
`KnowledgeOdyssWrapper(StatefulOdyssWrapper(core, vault, stride=1), table,
hasher)`, so the table still gathers a call's rows at once. The core stays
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
accumulating near-duplicates, and L3 grows only with what is new;
`TierBudget(l3_bytes=...)` caps it outright. Compaction prunes by utility,
rewrites shards without their tombstones, and moves the rows a warm tier holds
with their records.

**What a write is filed under.** By default a state is its own key, so a recall
returns states like the one it is asked from — where the core has been, not
where it went next. A recall from a state seen before then hands back that same
state, which tells the core nothing it does not already hold.
`commit(states, key_states=...)` files each value under another state's key, and
`StatefulOdyssWrapper(commit_key='start')` uses it to file a call's end state
under the state the call started from. A later recall from that start returns
the successor: a transition memory rather than a mirror. Keys and values were
already stored separately in every tier and on disk, so nothing else changes;
novelty, merging and the zero-state guard go by the filing key. Both keys are
frozen projections of the live state, so a transition is only found again from a
start state close to the one it was filed under — a core whose trajectory drifts
after training finds its own transitions less often.

## Tiers

Budgets are given in bytes and slot counts are derived, so a configuration is
expressed the way the hardware is. Both ceilings are asserted at allocation and
tested. `StateVault.resize(l1_bytes, l2_bytes)` moves them between steps: a
shrinking tier keeps its most useful states and demotes the rest a tier, and
without a disk tier L2 refuses to shrink below what it holds. With a knowledge
table on the same core, `plan_memory(..., vault_dim=...)` and `rebalance`
size both from one budget (`docs/KNOWLEDGE.md`).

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
reached disk. **Promotion is exclusive**: an L3 hit is read once per distinct
record and uploaded straight into L1 from the pinned staging buffer, so a record
is resident in at most one warm tier. L2 holds what L1 demoted. Two resident
copies of one record let commit's novelty check merge into the twin that eviction
later discards.

**L3 — NVMe.** Sharded `.ostate` files, memory-mapped, with a versioned 128-byte
header and a per-record CRC32. Appends go into a preallocated region and the
header's `count` is bumped last, so a torn write leaves `count` pointing at the
last complete record rather than at a half one. The manifest is written
tmp-then-`os.replace`, the same idiom `save_checkpoint` already uses. Payloads go
through a swappable codec: fp32/fp16/bf16 passthrough, or per-state affine int8
at a quarter the bytes.

`TierBudget(l3_bytes=...)` caps L3 by the size of its shard files, whole files
only, since a shard is created at its full capacity. Until they are full a
spill appends; then it overwrites the least useful records no warm tier holds,
by the same `(hits+1)/(age+1)` the slabs evict by, and if every record left is
held it drops its own least useful rows instead. Both count in
`stats['dropped']`. Overwriting in place keeps the cap a cap, where a compaction
writes its new generation beside the old one. One ranking of L3's metadata
serves an eighth of the cap, skipping any candidate touched, replaced or taken
up by a warm tier since; a promotion whose record was overwritten after it was
read is not admitted; and the cold index follows a replacement in place. The
store's clock continues from the newest access on disk, so ages survive a
restart, and a store reopened under a smaller cap keeps what it holds and stops
growing. `plan_memory(disk=...)` gives a vault the disk the table's files leave.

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

On the host the search does not rank whole rows. `torch.topk` over a long CPU
row is most of a cold search, so the keys are scored in chunks and each chunk is
prefiltered by 256-wide block maxima: a row's k best entries all lie in blocks
whose maxima rank among its k best, so ranking the maxima and then the entries of
the winning blocks is exact and touches a few thousand candidates instead of
every key. Measured at batch 64, `key_dim` 32, k 8 on 4 CPU cores: 4.7 ms to 2.7
at 100k keys, 90 to 25 at 1M, 546 to 87 at 4M, results identical. A GPU keeps
one matmul and one `topk`.

**A commit's cold search serves the next recall.** The wrapper commits `h_t`
and its next call recalls with `model.state`, which is `h_t.detach()`: the same
storage, so the same key. Commit searches at the recall width and remembers the
result; the recall takes it when its state is that storage at the same version,
tag and index generation, and scores only the rows spilled since. Within a
generation the index is append-only, so the merge is exact; a rebuild, or a
record replaced in place under a disk cap, starts a new generation, and that or
any in-place change to the state drops the memo.

Three properties of the search are load-bearing. **Spills are incremental**: a
row reaching L3 is appended to the index through amortized capacity doubling,
never by a rebuild, because a rebuild-on-commit made interleaved `recall +
commit` re-read every key from disk on every write. **A slab search covers
the occupied prefix, not the arena**: slots are handed out lowest-first from a free
mask, so a high-water mark bounds the width exactly. Scoring a 256 MiB L2's
228k slots when a few hundred are live was 20 ms of a 24 ms recall, and the
mark has to retreat as the top empties or it only ever grows.

And **every mutation of the index is serialized under one `RLock`**, including
the whole of `search_cold` rather than only the refresh inside it. A prefetch
runs the cold search on the I/O worker while the caller may be refreshing or
spilling into the same buffers; a concurrent spill can reallocate the key matrix,
and the row indices a search returns have to address the matrix they were ranked
against.

## Prefetching: only for a known query

`prefetch_async(states)` runs the projection, the cold search, the disk read and
the upload on the I/O worker, so the issue is a submit and the transfer overlaps
whatever the caller does next. The read uses `torch.from_file` plus
`index_select`, which releases the GIL — a numpy gather off a `memmap` holds it
and starves the Python loop that launches the core's kernels — and stages into a
preallocated pinned buffer, because advanced indexing returns pageable memory and
`copy_(non_blocking=True)` from pageable memory blocks.

**A prefetch only warms L1; it never answers.** The next `recall()` admits the
rows that arrived and then searches every tier with its own key, so a wrong guess
costs L1 slots and bandwidth and nothing else — the answer is the one a recall
with no prefetch gives, which a test pins for matching, foreign and differently
shaped guesses.

That is why `StatefulOdyssWrapper` does not prefetch. The only guess it has is
the state a call starts with, and the next recall uses the state the call ends
with: after 32 steps the two keys share few neighbours, so the warmed rows go
unused. Prefetch is worth its cost when the caller knows the next query before
the steps run — a replayed trajectory, a fixed probe, a planner that has chosen
its next state. On the 4-core CPU this was measured on, even that loses (0.87x,
20 rounds of a 32-step forward at 96k states), because the worker competes with
the core for the same cores; the overlap it exists for needs a separate copy
engine, and the GPU figure has to be re-measured with this code.

## Moving memory between vaults

`vault.states()` yields every distinct state once, as host `(values, tags)`
chunks; a resident copy wins over its older disk record. `vault.absorb(other)`
commits all of them through the ordinary novelty gate, so states both vaults
hold merge rather than duplicate, and returns `(written, merged)`. Across
cores, `absorb(other, translator=tr)` maps each state first, with a
`StateTranslator` fitted on the two cores' states for the same inputs. States
are re-filed under their own keys with no hits: a key is a projection of the
state, and the other vault's projection means nothing here. A `MemoryPack`
carries them to another machine: `MemoryPack.write(..., vault=vault)` stores
the states as `states()` yields them, with their tags and a checksum, and
`vault.absorb(pack)` commits them like any vault's.

## What this is and is not

Built and measured: real three-tier storage, real `mmap` persistence across
processes, real stream overlap, vectorized top-k resonance retrieval,
surprise-gated writes with EMA consolidation, and telemetry for hit rates,
transfer/compute overlap, footprints and quantization drift.

Not claimed: that any of it makes a model *know* more. That is an ablation —
`vault=None` against the same seed — and it is a separate experiment with its own
numbers. The machinery being sound is a precondition for asking the question, not
an answer to it.
