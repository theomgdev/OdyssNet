# What the knowledge table knows

**English** | [Türkçe](2026-12-23-table-knowledge_TR.md)

December 23, 2026 · OdyssNet 4.10.0 · [scripts and probe results](2026-12-23-table-knowledge/)

## Why this run

On the first LLM run a knowledge table took held-out KL from 2.74 to 1.86, and the open question was whether that is the teacher's knowledge or its n-gram statistics. Answering it found that the harvest had read the held-out text. `--mode teach` folded the teacher's states over the whole corpus into the table, tail included, so the tail was held out from the student's training but not from its table.

## Setup

The Dec 19 teacher pass: Qwen3.5-0.8B over 4,194,304 wikisent2 tokens, of which the last 262,144 are the held-out tail. Every arm trains the same 18M-parameter student for 2,000 steps (batch 32 × 64) from a different table, each with 8M rows of 64 dims, addressed by orders 2 and 3 with 2 heads, so 4 rows a token. Rows keep training at the run's `table_lr` of 0.05 unless frozen. Every number is the trainer's held-out evaluation over the whole tail. On this measure the Dec 19 table reads 1.863; the 1.854 published on Dec 19 came from a 32,768-token final evaluation.

The tables:

- **whole corpus**: the Dec 19 harvest.
- **training stretch**: the same harvest without the tail. The tail was run through the teacher again exactly as the Dec 19 pass ran it, and its top-1 matches the cached pass at every position. Its 1,048,576 updates to 586,592 rows were then subtracted.
- **written at least 4 times**: the training stretch with every row written fewer than 4 times emptied. That keeps 555,127 of 4,062,575 filled rows, which hold 68% of the updates.
- **shuffled**: the training stretch's filled rows permuted among themselves.
- **next-token counts**: each row the whitened mean of the teacher's output embedding of the token that came next, over the training stretch or over the whole corpus.
- **zero**: every row empty, trained only by the student's gradient.
- **other text**: the teacher over 4,194,304 other wikisent2 tokens, a fixed random sample of the lines after the corpus, through the run's projector. One arm trains these rows and one keeps them frozen.
- **training stretch + other text**: the two harvests merged, weighted by count.

## Results

| table | KL | NLL | top-1 |
| :--- | ---: | ---: | ---: |
| none | 2.743 | 4.845 | 0.397 |
| harvest of the whole corpus (Dec 19) | 1.863 | 4.061 | 0.478 |
| harvest of the training stretch | **3.652** | 5.718 | 0.309 |
| same, written at least 4 times | 2.647 | 4.764 | 0.400 |
| same, shuffled | 2.974 | 5.042 | 0.377 |
| next-token counts, whole corpus | 2.175 | 2.917 | 0.485 |
| next-token counts, training stretch | 3.319 | 5.363 | 0.337 |
| zero | **2.618** | 4.720 | 0.417 |
| harvest of other text | 2.699 | 4.802 | 0.401 |
| same, frozen | 2.708 | 4.806 | 0.395 |
| training stretch + other text | 3.310 | 5.390 | 0.331 |

NLL by how a tail position stands against the training stretch: whether its 4-gram (three tokens of context and the next one) occurs there, and whether its context does.

| table | 4-gram seen (22%) | context seen, 4-gram new (19%) | context new (59%) |
| :--- | ---: | ---: | ---: |
| none | 2.02 | 6.95 | 5.23 |
| whole corpus | 1.49 | 6.47 | 4.26 |
| training stretch | 1.63 | 7.04 | 6.81 |
| same, written at least 4 times | 1.68 | 6.73 | 5.29 |
| zero | 1.74 | 6.85 | 5.15 |
| other text | 1.74 | 6.79 | 5.31 |

`probe.json` has every arm by these buckets and by the next token's frequency rank, for KL as well as NLL.

## What it shows

**The published gain is the harvest reading the tail.** With the tail's contribution taken out, the same harvest takes KL from 2.74 to 3.65, which is worse than no table. Next-token counts do the same: 2.18 over the whole corpus, 3.32 over the training stretch.

**A harvest of the training text teaches the student to trust rows.** During training every context the student meets has a row the teacher wrote at that very place. On the tail, 59% of positions have a context the training stretch never had, and their rows were written by whatever other contexts share the hash. There the harvest costs 1.58 nats against no table (6.81 against 5.23). On the 22% whose 4-gram was seen it gains 0.39 (1.63 against 2.02). Rows that never matched teach less trust, and shuffled they hurt less (2.97). Emptying the rows written fewer than 4 times removes most of the harm (2.65), and so does harvesting other text (2.70). In both, a row is rarely the teacher's state at the very place the student reads it.

**On text it has not read, the table is a small n-gram model.** Rows trained from zero do best, 0.125 below no table, with the gain spread over every bucket. A frozen harvest of other text is worth 0.035.

**On text it has read, the table is a memory.** The whole-corpus harvest takes the tail's KL from 2.74 to 1.86, and 73% of its NLL gain is on contexts the training stretch never had (4.26 against 5.23). The next token's identity alone gets the tail to NLL 2.92, because a row only the tail wrote holds the token that came next there.

## Reading on a table that never read the text

`distiller.read` with no teacher and the weights frozen: a 4,096-token stretch A of the tail read three times, scored after each read, against another stretch B it never read. NLL on A / B:

| reads of A | zero | written at least 4 times | other text | training stretch |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 4.948 / 4.824 | 4.941 / 4.857 | 4.977 / 4.885 | 5.991 / 5.831 |
| 1 | **3.080** / 4.774 | 3.764 / 4.820 | 4.277 / 4.842 | 4.433 / 5.756 |
| 2 | 2.391 / 4.792 | 3.258 / 4.820 | 3.925 / 4.831 | 3.732 / 5.750 |
| 3 | **2.012** / 4.806 | 2.926 / 4.825 | 3.674 / 4.827 | 3.263 / 5.751 |

Rows trained from zero learn a text fastest: one read takes 1.87 nats off it, against 0.81 on the Dec 19 table, which had read both stretches when it was harvested (4.282 to 3.473). Unread text stays where it was in every arm.

## What changes

`run_teacher(harvest_tokens=)` harvests only the first that many tokens while caching the teacher's predictions on all of them, and `--mode teach` keeps the tail that `Distiller` evaluates on out of the table. A harvest of the training text hurts new text, so `--mode teach` now starts the table's rows at zero. `--harvest true` keeps a memory of the corpus the teacher read, which suits a table that will be asked about that corpus.

## Not yet known

- Would a harvest the student meets only out of fold, each position reading rows that other text wrote, keep the memory and lose the harm?
- Would a gate on the core's state learn to discount a row where its context is new? A gate trained on the training stretch's harvest cannot, because there every row matches.
- At what corpus size do rows written at least 4 times cover enough of new text to beat rows trained from zero?

## Reproduce

From the repository root, with the Dec 19 run at `tmp/gpurun/qwen2` and its harvest copied untouched to `tmp/gpurun/qwen2_table_pristine`:

```bash
D=research/runs/2026-12-23-table-knowledge
python $D/tail.py                    # the tail's contribution to the harvest (GPU, 42 s)
python $D/build.py htrain            # training stretch, and shuffled
python $D/build.py ngram             # next-token counts
python $D/build.py zero
python $D/build.py floor             # written at least 4 times
python $D/other.py && python $D/merge.py
cd examples/advanced                 # one arm per table, the Dec 19 settings
python experiment_distill.py --mode train --run ../../tmp/gpurun/qwen2 --steps 2000 \
    --eval-every 500 --table-from ../../tmp/knowledge/tables/Z --out ../../tmp/knowledge/arm_Z
cd ../.. && python $D/probe.py tmp/knowledge/arm_Z && python $D/table.py
python $D/read_probe.py tmp/knowledge/arm_Z   # reading, on a copy of the arm's table
```

The frozen arm is the other-text table with `"lr": 0.0` in its `manifest.json`. The arm without a table is the Dec 19 memory arms' `--table off`.
