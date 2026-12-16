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
                   reserve_vram=6 << 30)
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
| L3 | every row, the master copy | `rows.bin` memmap (sparse until written) |

Placement is by count (`place(counts)`), each row lives in one tier, and a
trained row is written back to its tier asynchronously. Token contexts follow a
power law, so a few percent of rows in L1 serve most lookups.
`plan_memory()` reads free VRAM, available RAM and free disk
(`probe_hardware`) and splits the table: L1 gets what is left of 90% of free
VRAM after `reserve_vram` (measure a training step with `measure_peak_vram`),
L2 half the available RAM, L3 the rest.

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
   it. The pass is resumable and writes token counts for `VocabMap`.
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
   teacher; `generate()` samples (never the unknown id unless
   `allow_unknown=True`); `save()`/`load()` resume.

`HFTeacher` wraps any Hugging Face causal LM, including image-text-to-text
checkpoints whose text decoder `AutoModelForCausalLM` does not map
(Qwen3.5). `FunctionTeacher` wraps any callable, which is how the tests and the
knowledge probe use oracles. The end-to-end script is
`examples/advanced/experiment_distill.py` (`--mode plan|teach|train|eval|gen`,
`--mode sft|dpo|grpo` to align the student afterwards, and `--mode smoke` for
the whole loop on CPU).

## Managing tables

- `table.save(extra)` / `KnowledgeTable.open(root, ...)` reopen in place; rows
  are not copied. A later `save()` without `extra` keeps the stored one.
- `table.export(root, dtype=torch.float16)` writes a frozen copy without the
  Adagrad column, at half the bytes, for inference.
- `table.merge(other)` folds another table with the same hasher in, row by row,
  weighted by each row's count. Two runs over different corpora, or a harvest
  and a trained table, combine into one.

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

Table throughput (`examples/advanced/benchmark_knowledge.py`, CPU, 4M x 64
rows on disk, 8,192 addresses per step, Zipf s=1): 2% of rows in L1 serve 55%
of lookups; lookup and step take 11.6 ms per step on the host.

## Not claimed

- The probe's facts are exactly addressable by a two-token context. Real text
  spreads knowledge over longer and fuzzier contexts; how much of a 0.8B
  teacher a table carries into a small core is what a GPU run decides.
- The GPU paths (side-stream copies, pinned staging, write-back events,
  `plan_memory` on a real card, `HFTeacher` on Qwen3.5-0.8B weights) are
  written and exercised on CPU only.
- Hash collisions share a row; more rows or more heads dilute them, and no
  collision handling beyond that exists.
