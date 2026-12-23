# Knowledge Tables and Distillation

A small core reasons; a large table knows. `odyssnet.state_memory` keeps the
table, `odyssnet.distill` fills it from a teacher LLM and trains the core to
read it.

## The split

A `KnowledgeTable` is `rows x dim` values. Each token reads `M` rows, found by
hashing the last few tokens (`ContextHasher`, n-gram orders and `heads`
independent hashes per order). The `M` rows are concatenated, projected by a
`KnowledgeReader` onto the core's input neurons, and added to the token's
embedding through `OdyssNet.forward(..., x_extra=...)`.

What this buys:

- **Rows are known before compute.** An address depends only on tokens, so a
  chunk's rows are gathered from RAM or disk while the previous chunk runs.
  That is what lets the table be far larger than VRAM.
- **A lookup costs the same at any table size.** One row read per head per
  token; the core does the same work whether the table holds a million rows or
  a billion.
- **Rows are not parameters.** The optimizer never sees them. They train by
  row-wise Adagrad on the rows a batch touched only. `OdyssNetTrainer.train_batch`
  applies it after each backward, dividing out the AMP loss scale; a custom
  loop calls `knowledge_step(grad_scale)` itself.
- **The core is unchanged until the table holds something.** A zero row reads
  as zero input and the reader is built under a forked RNG, so a wrapped core
  at a given seed is the bare core.

```python
from odyssnet.state_memory import (ContextHasher, KnowledgeOdyssWrapper,
                                   KnowledgeTable, plan_memory)

plan = plan_memory(rows=1 << 26, dim=64, device='cuda', root='know/',
                   vram='max', ram='50%', disk='max')   # the defaults
print(plan)                                    # what goes to VRAM, RAM, disk
table = KnowledgeTable(1 << 26, 64, root='know/', device='cuda',
                       **plan.table_kwargs())
model = KnowledgeOdyssWrapper(core, table, ContextHasher(table.rows))

logits, h = model(tokens, steps=T)             # hash, gather, read, step
trainer.train_batch(...)                      # also steps the rows it read
```

Streaming works without help: a call with no `knowledge=` hashes its tokens
against the tail of the previous call, so chunked training and one-token
generation address the rows a whole sequence would.

## Tiers

| tier | holds | where |
|---|---|---|
| L1 | the most counted rows | VRAM, read in place |
| L2 | the next most counted | pinned RAM, copied on the side stream |
| L3 | every row, the master copy | `rows.bin` memmap, sparse where the filesystem allows (NTFS allocates it whole) |

Placement is by count (`place(counts)`), each row lives in one tier, and a
trained row is written back to its tier asynchronously. Token contexts follow a
power law, so a few percent of rows in L1 serve most lookups.
`plan_memory()` reads free VRAM, available RAM and free disk
(`probe_hardware`) and splits the table into L1, L2 and L3.

Budgets are given as bytes (`2 << 30`, `'2G'`) or as a share of the device
(`'max'`, `'30%'`). A share of the card for L1 (`vram=`, or `l1_bytes=` on
the table) is the most of the card the process may fill, and L1 follows it:
the table starts with L1 empty, and `after_step` — called by the wrapper after
each table step and before each call without gradients, where no gathered
batch depends on the placement — measures the most the run has reserved
beyond L1 and grows L1 into what is left, less a margin (4% of the card, at
least 256 MiB). It measures on the first two calls and every hundredth after,
and shrinks L1 when the card fills up. Nothing has to be reserved by hand, and
the same script fills an 8 GB card and an 80 GB one. A share of RAM for L2
(`ram=`) is taken from the RAM available when the table is built; `'max'`
keeps a tenth back, since pinned pages cannot be swapped. L2 is pinned at
exactly its size, outside torch's caching allocator, which would round it up
to a power of two.

`disk=` budgets what the table's files and a vault's shards may hold: bytes
(`'100G'`) or a share (`'max'`, the default, keeps a tenth back) of the disk
free under `root` plus what the table's files already hold there. The table's
file is the master copy of every row, so it is counted whole, `rows x
(row_bytes + 4)` with `counts.bin`, and a table that does not fit is noted with
the rows that would. The plan does not shrink `rows`: it is the hasher's address
space, fixed once the table is written, and it should follow the corpus's
distinct contexts rather than the disk.

Moving the tiers between steps is safe and costs what changed: a placement
bumps `table.gen`, a batch prefetched against an older placement is gathered
again when it is resolved, and only rows trained or written since they were
placed are written back to L3.

### One budget with a StateVault

A table and a vault can sit on one core at once, and then they share one
budget. `plan_memory(..., vault_dim=core.num_neurons, vault_states=N)` splits
VRAM and RAM between them, and the disk: the table's files first, the vault's
shards the rest (`plan.vault_budget().l3_bytes`). The vault gets room for its
expected states first,
up to `vault_share` (25%) of each tier while the table still wants room, since
a vault state is found by similarity to the core's state and cannot be
prefetched, while a table row is known before the step and hides its lower
tiers behind the prefetch. Without `vault_states` the vault gets the store's
own defaults (64 MiB, 512 MiB) within its share.

```python
plan = plan_memory(1 << 26, 64, 'cuda', 'know/',
                   vault_dim=core.num_neurons, vault_states=200_000)
table = KnowledgeTable(1 << 26, 64, root='know/', device='cuda', **plan.table_kwargs())
vault = StateVault(core.num_neurons, root='vault/', budget=plan.vault_budget(),
                   attention=core.attn, device='cuda')
model = StatefulOdyssWrapper(KnowledgeOdyssWrapper(core, table, hasher), vault)
rebalance(table, vault)       # later: bytes go where reads per byte are highest
```

`rebalance(table, vault)` keeps the L1 bytes both hold, and the L2 bytes, and
re-splits each by reads per byte: table rows by their lookup counts, vault
states by their recall hits. `vault_floor` (10%) of each tier stays with the
vault for the states its commits write, and `vault_weight` scales its hits.
`KnowledgeTable.resize` and `StateVault.resize` move the ceilings without
losing anything: rows are written back and re-placed by count, states that no
longer fit are demoted a tier. `Distiller.train(rebalance_every=N)` does it
during training and gathers the loader's prefetched batches again.

A prefetch may race the steps before it is consumed. A single FIFO worker
orders write-backs before later gathers, and rows that a step changed after
the gather was queued are patched from that step's output, so a pipelined
table returns exactly what a serial one would (tested on every tier).

## Distillation

```
teacher LLM ──► run_teacher ──► TeacherCache  (tokens, top-k ids, top-k log p)
                     │
                     └──► KnowledgeProjector ──► table.accumulate   (harvest)

TeacherCache ──► Distiller ──► student core + reader + table rows
```

1. **One teacher pass** (`run_teacher`). Per token it records the teacher's
   top-k next-token log probabilities (`4 + 6k` bytes) and, when given a
   table, harvests the teacher's hidden state: PCA with whitening down to the
   table width (`KnowledgeProjector`, fitted on the first 65k states), folded
   into every row the context addresses as a count-weighted running mean.
   Each row ends as what the teacher thought after the contexts that land on
   it, a memory of the text it read: a student trained where every row was
   written at its own position learns to trust rows that new text finds
   written by other contexts. `experiment_distill.py --mode teach` therefore
   harvests only with `--harvest true`, and `harvest_tokens=` keeps the
   evaluation tail unread either way. The pass is resumable and writes token
   counts for `VocabMap`.
2. **A student vocabulary** (`VocabMap.from_counts`). The most frequent teacher
   ids keep their own student id and the rest share one unknown id, so a
   student does not carry a 248k-row embedding to speak one corpus. Tables
   stay keyed on teacher ids, so one table serves students with different
   vocabularies.
3. **Training** (`Distiller`). `B` readers walk their own stretch of the cache
   with state carried across chunks; a loader thread cuts the next batch and
   prefetches its rows. The loss is `SparseKDLoss`: cross-entropy to the
   teacher's renormalised top-k, plus `hard_weight` of the corpus's next token.
   `evaluate()` reports held-out KL, perplexity and top-1 agreement with the
   teacher, and `nll_full`, the NLL over the teacher's whole vocabulary with
   each id the student drops priced at its share of the unknown id; given the
   text's bytes per token, which `--mode teach` stores, also bits per byte.
   Those two compare students of any teacher or vocabulary, and the teachers
   themselves; `generate()` samples (never the unknown id unless
   `allow_unknown=True`) and reads rows without counting them, as `evaluate()`
   does; `save()`/`load()` resume.

`HFTeacher` wraps any Hugging Face causal LM, including image-text-to-text
checkpoints whose text decoder `AutoModelForCausalLM` does not map
(Qwen3.5). `FunctionTeacher` wraps any callable, which is how the tests and the
knowledge probe use oracles. The end-to-end script is
`examples/advanced/experiment_distill.py` (`--mode plan|teach|train|eval|gen|read|chat`,
`--mode auto` for the teacher pass and training in one resumable line,
`--mode sft|dpo|grpo` to align the student afterwards, and `--mode smoke` for
the whole loop on CPU). `--compile` compiles the core: the Dec 19 student then
trains at 62k tokens/s against 16-18k eager, after about six minutes of
compiling, so it pays on runs longer than about ten minutes.

## Managing tables

- `table.save(extra)` / `KnowledgeTable.open(root, ...)` reopen in place; rows
  are not copied. A later `save()` without `extra` keeps the stored one.
- `table.export(root, dtype=torch.float16)` writes a frozen copy without the
  Adagrad column, at half the bytes, for inference.
- `table.merge(other)` folds another table with the same hasher in, row by row,
  weighted by each row's count. Two runs over different corpora, or a harvest
  and a trained table, combine into one.
- A table harvested from another teacher lives in another basis.
  `StateTranslator.between(src, dst)` fits an affine map on the rows both
  tables filled — one hasher gives them the same addresses, so the pairs come
  free — and a residual net on top of it (1,024 GELU units, 3,000 steps, on
  `dst`'s device), scores both on a held-out tenth and keeps the net only if it
  scores better (`.score`: R², cosine); `dst.merge(src, translator=tr)` folds
  the translated rows in. `fit(src, dst)` takes any paired states and
  `.refined(src, dst)` adds the net; `save`/`load` keep either.
- `MemoryPack.write(root, table, hasher, basis=..., vault=..., provenance=...)`
  packs what a run knows into one directory: the table as `export` writes it,
  the vault's states, the hasher's config, the basis the rows live in, any
  JSON provenance and a SHA-256 of every file. `MemoryPack.open(root)` refuses
  a pack whose files do not match. `pack.merge_into(table, hasher, basis=...)`
  refuses another hasher; it merges rows as they are when the pack is in the
  same basis, or when no basis is given and the table is empty, and otherwise
  translates them — with `translator=`, or with one `StateTranslator.between`
  fits on the rows both filled, returned so `.score` says how well it carried.
  Name a harvest's basis after its projector, `MemoryPack.digest('cache/projector.npz')`:
  two machines that harvest halves of a corpus through one projector then
  merge into the table one harvest of both would fill. The Dec 19 harvest
  (8.4M rows) packs to 1.1 GB in 2.1 s and merges into an empty table in 0.9 s
  on CPU.
- `read_tokens(model, tokens)` learns a text into memory at inference time,
  with or without a teacher: next-token NLL on the text, row-wise Adagrad on
  the rows it addresses, the weights frozen, and a wrapping vault committing
  what it sees while its `commit_on` is set. It reads `(L,)` or `(B, L)`
  streams from a cold state and returns their NLL with each chunk scored before
  it is learned from; `learn=False` only scores. `distiller.read(tokens)` is the
  same with teacher ids as the table's addresses, and `experiment_distill.py
  --mode read --text notes.txt` reads a file into a run's table and saves it.
  `--mode chat` reads each message into the run's memory before it replies, so
  what a conversation told the student stays in its table and vault, not in a
  context: told one sentence three times, the Dec 19 student with rows trained
  from zero reads it at NLL 6.10, 3.98 and 2.89.

## Measured

Knowledge transfer (`examples/advanced/convergence_knowledge_transfer.py`,
CPU, 400 steps): 400 subjects x 8 relations, the student trained on sentences
about half the subjects and is asked about the other half, which only the
teacher read.

| arm | params | seen subjects | held-out subjects |
|---|---|---|---|
| core | 43,312 | 1.1% | 0.3% |
| core + table trained from zero | 43,312 | 99.1% | 0.1% |
| core + harvested table | 43,312 | 99.5% | **79.5%** |
| core, 5x wider | 222,400 | 1.8% | 0.3% |

Chance is 0.5%. The harvested arm recalls facts it never trained on because
they are in the rows and the core learned to read rows.

Table throughput (`examples/advanced/benchmark_knowledge.py`, CPU, 4 threads,
64-wide rows, 8,192 addresses per step, Zipf s=1 over the same address stream,
83,886 rows in L1 and 838,860 in L2, every row written first; `--cold` reopens
the table with its files out of the page cache; the passes run left to right, so
the later ones find a warmer cache):

| table | hits L1 / L2 / L3 | lookup + step | + 20 ms compute, serial | + 20 ms compute, prefetch |
|---|---|---|---|---|
| 4M rows, 1.0 GiB, page cache | 55 / 16 / 29% | 4.44 ms, 1.85M lookups/s | 25.08 ms | 22.97 ms (42% hidden) |
| 300M rows, 77.3 GiB, cold, 63 GB RAM | 55 / 10 / 35% | 91.21 ms, 0.09M lookups/s | 88.19 ms | 49.24 ms (57% hidden) |

Read from the disk, a table larger than RAM costs about 20 times the lookup time
of one in the page cache, and the prefetch hides more than half of it behind 20
ms of compute. The L2 share differs because placement from 1M sampled lookups
fills most of L2 by row id, and in the 300M table those rows are never
addressed.

First LLM run (`examples/advanced/experiment_distill.py`, RTX 3060 Ti 8 GB,
teacher Qwen/Qwen3.5-0.8B, 4M wikisent2 tokens, 18M-parameter student, 8M-row
table of 2.03 GB held entirely in L1):

| stage | measure | result |
|---|---|---|
| teach | 4M tokens, VRAM peak | 19.1 min, 7.9 GB |
| distill, 2,000 steps (batch 32 x 64) | KD loss | 9.77 -> 2.63 (4.10 by step 60, no spike after the first table step) |
| distill | KL / perplexity / top-1 on the held-out tail, which the harvest also read | 1.86 / 58.0 / 0.48 |
| distill | throughput, VRAM peak | 12-15k tokens/s, 4.6 GB |
| SFT on ultrachat_200k, 1,000 steps | held-out answer NLL | 6.80 -> 4.64 |
| DPO on ultrafeedback_binarized, 500 steps | preference accuracy | 0.50 -> 0.55 |
| GRPO, teacher as judge, 60 steps | teacher log-prob of answers | -14.4 -> -8.0 |

At 18M parameters the student's text is fluent and carries little meaning.
GRPO's KL to the starting model grows fast at the default `--beta`; raise it
for longer runs. Qwen3.5 needs a `transformers` with the `qwen3_5`
architecture (5.27.1 works, 5.0.0.dev0 does not). With `--chat-template`, a
teacher whose template tokens never occur in the distillation corpus maps them
to the student's UNK, so on a wiki corpus it trains like the plain `role:
text` format (NLL 4.64 against 4.66).

The same distillation with the memory arms (`--table`, `--vault`, `--vram` /
`--ram`), each from the same harvest, which had read the held-out tail, and
scored by a 32,768-token final evaluation:

| arm | held-out KL / ppl / top-1 | tokens/s | peak VRAM |
|---|---|---|---|
| table in L1 | 1.854 / 52.9 / 0.488 | 12,678 | 3.00 GiB |
| no table | 2.687 / 111.6 / 0.412 | 16,147 | 0.96 GiB |
| table + vault, rebalance every 250 steps | 1.855 / 53.3 / 0.486 | 11,893 | 3.07 GiB |
| table 25% L1, 26% L2, 49% L3, placed by hand | 1.854 / 52.9 / 0.488 | 12,563 | 1.49 GiB |
| table, no memory flags (L1 follows the card) | 1.854 / 52.9 / 0.488 | 12,483 | 3.01 GiB |
| table, `--vram 30% --ram 0.52G` (49% L1, 26% L2) | 1.854 / 52.9 / 0.488 | 12,110 | 2.27 GiB |

Every tiered table trains bit-identically to the table in L1. Placed by hand,
84% of lookups hit L1 and 0.001% reach L3. With no flags the table moved
itself into VRAM after the first step; held to 30% of the card (2.4 GiB) it
took 49% of the rows into L1, served 98.5% of lookups from there, and stayed
at 2.27 GiB. Those two ran with 3 GB of the card held by other applications. The L3 file was served from the OS page cache on a
machine with 40 GB of free RAM, so a cold disk is not measured.

A table from a bigger teacher, read by the same student with no retraining:
Qwen3.5-2B harvested over the same 4M tokens on the run's hasher, translated
into the 0.8B harvest's basis by `StateTranslator.between` (R² 0.86, cosine
0.93 on held-out rows, with the residual net), and scored on the whole
262,144-token tail, which both harvests had read
(`research/runs/2026-12-23-residual-translator.md`).

| table the student reads | held-out KL / NLL over the teacher's vocabulary / bits per byte / top-1 |
|---|---|
| its own, trained | 1.863 / 4.665 / 1.583 / 0.478 |
| the 0.8B harvest, untrained | 1.878 / 4.684 / 1.589 / 0.467 |
| the 2B harvest, translated | 2.061 / 4.787 / 1.624 / 0.439 |
| the 2B harvest, untranslated | 8.142 / 10.660 / 3.617 / 0.033 |
| none (a student trained without one) | 2.743 / 5.449 / 1.849 / 0.397 |

Translated, the bigger teacher's memory of the scored text recovers 79% of
what the 0.8B harvest gives over no table; untranslated it is worse than
nothing.

What the table knows: the same student trained from other tables, scored on
the whole 262,144-token tail (`research/runs/2026-12-23-table-knowledge.md`).

| table | held-out KL / NLL / top-1 |
|---|---|
| harvest of the whole corpus, tail included | 1.863 / 4.061 / 0.478 |
| harvest of the training text | 3.652 / 5.718 / 0.309 |
| same, rows written fewer than 4 times emptied | 2.647 / 4.764 / 0.400 |
| harvest of other text | 2.699 / 4.802 / 0.401 |
| rows trained from zero | 2.618 / 4.720 / 0.417 |
| none | 2.743 / 4.845 / 0.397 |

On text it has read, the table is a memory. On text it has not, a harvest of
the training text costs 1.58 nats of NLL at the 59% of positions whose context
the training text never had, and the best table is rows trained from zero, a
small n-gram model.

Reading at inference time (`distiller.read`): a 4,096-token stretch A of
held-out text, read with no teacher and the weights frozen, against another
held-out stretch B it never read, by students whose tables never read either.
NLL on A / B:

| reads of A | rows trained from zero | written at least 4 times | harvest of other text |
|---|---|---|---|
| 0 | 4.948 / 4.824 | 4.941 / 4.857 | 4.977 / 4.885 |
| 1 | 3.080 / 4.774 | 3.764 / 4.820 | 4.277 / 4.842 |
| 2 | 2.391 / 4.792 | 3.258 / 4.820 | 3.925 / 4.831 |
| 3 | 2.012 / 4.806 | 2.926 / 4.825 | 3.674 / 4.827 |

The first read also scores 4.849 on A as it goes, below the cold 4.948, since
later chunks find rows earlier chunks wrote. A student whose harvest had read
both stretches learns A slower, from 4.282 to 3.473 in one read.

## Not claimed

- The probe's facts are exactly addressable by a two-token context. Real text
  spreads knowledge over longer and fuzzier contexts, and on the LLM run a
  harvest helps only the text its teacher read. Whether a harvest the student
  meets out of fold keeps that memory without the harm is not measured.
- A vault beside the table did not change held-out KL on a 2,000-step run
  (two runs: 1.844 and 1.855 against 1.854). Longer runs and tasks that recall
  earlier context are not measured.
- The translated 2B table is scored against the 0.8B teacher the student was
  distilled from, which favours the 0.8B rows. Whether the 2B rows carry
  knowledge the 0.8B ones lack is not separated: merged with the student's own
  table, NLL on the corpus moves from 3.968 to 3.966.
- Reading lets a small student answer about a synthetic world in other words
  (`examples/advanced/convergence_reading_recall.py`: 0.59 in the words read,
  0.17-0.33 in others, chance 0.10). A distilled student asked about real text
  is not measured.
- A pack's hasher check does not cover the tokenizer: two tables keyed by
  different tokenizers' ids under one hasher config address different contexts
  with the same rows. Name the teacher in `provenance`.
- A pack's checksums catch corruption, not tampering: `pack.json` itself is
  not signed.
- Hash collisions share a row; more rows or more heads dilute them, and no
  collision handling beyond that exists.
