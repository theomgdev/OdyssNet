# A residual net on the translator

**English** | [Türkçe](2026-12-23-residual-translator_TR.md)

December 23, 2026 · OdyssNet 4.12.0 and 4.13.0

## Why this run

On Dec 22 a Qwen3.5-2B harvest, carried into the 0.8B student's basis by `StateTranslator.between`'s affine map, gave 60% of the table's gain. How much of the rest is the shape of the map?

## Setup

The two harvests of [2026-12-22-autopilot-translation-reading.md](2026-12-22-autopilot-translation-reading.md) read the Dec 19 tokens on one hasher and fill the same 4,253,738 of 8M rows, 64 values each. A pair is one row as both teachers filled it, weighted by the smaller of its two counts, as `between` weighs it. The net is one GELU layer on the standardized input, its output layer zero at the start so that it begins as the affine map. Adam (one cycle, peak 1e-3) fits it to what the affine map leaves over, in batches of 4,096 pairs.

Fit is held-out R². Read is the Dec 19 arm A student, never retrained, reading each table on the whole 262,144-token tail. Both harvests had read that tail, so as on Dec 22 this measures a memory carried across teachers.

## Fit

Fitted on the first n of 90% of the pairs and scored on the other 425,374, at 3,000 steps (`fit.py`):

| pairs fitted | affine | net, 256 units | net, 1,024 units |
| ---: | ---: | ---: | ---: |
| 65,536 | 0.776 | 0.839 | 0.852 |
| 262,144 | 0.781 | 0.844 | 0.861 |
| 1,048,576 | 0.784 | 0.847 | 0.864 |

On `between`'s own sample of 262,144 pairs, 26,215 of them held out, and on 500,000 shared rows outside the sample. Times are on the RTX 3060 Ti, and on four CPU threads where given (`budget.py`):

| map | steps | held out | outside the sample | GPU s | CPU s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| affine | | 0.777 | 0.776 | | |
| net, 256 units | 3,000 | 0.843 | 0.844 | 3.0 | 17.7 |
| net, 1,024 units | 1,000 | 0.850 | 0.850 | 1.2 | 36.1 |
| net, 1,024 units | 2,000 | 0.856 | 0.857 | 2.4 | |
| **net, 1,024 units** | **3,000** | **0.858** | **0.859** | **3.6** | |
| net, 2,048 units | 3,000 | 0.861 | 0.862 | 3.9 | |

## Read

| table the student reads | KL | NLL, teacher's vocabulary | bits per byte | top-1 |
| :--- | ---: | ---: | ---: | ---: |
| its own, trained | 1.863 | 4.665 | 1.583 | 0.478 |
| the 0.8B harvest | 1.878 | 4.684 | 1.589 | 0.467 |
| the 2B harvest through `between`, with the net | **2.061** | 4.787 | 1.624 | 0.439 |
| the 2B harvest through the affine map alone | 2.148 | 4.857 | 1.648 | 0.423 |
| the 2B harvest, untranslated | 8.142 | 10.660 | 3.617 | 0.033 |
| an empty table | 6.930 | 9.435 | 3.201 | 0.017 |
| none: the no-table student of [2026-12-23-core-table-budget.md](2026-12-23-core-table-budget.md) | 2.743 | 5.449 | 1.849 | 0.397 |

## What it shows

**The map between the two teachers' rows is mostly affine, and the net on top closes a third of what the affine map left.** With 132K parameters the net raises held-out R² from 0.78 to 0.85-0.86 at every number of pairs measured. The student then reads the 2B table at KL 2.06 instead of 2.15, which is 79% of what the 0.8B harvest gives over no table, against 69%. The net fitted 5.5% of the rows it translated, and it scores the same on rows outside its sample as on its holdout, so the gain is not memorized targets.

**Width and steps still pay, less each time:** +0.003 from 1,024 to 2,048 units, +0.002 from 2,000 to 3,000 steps, and +0.003 from four times the pairs. The whole `between` call took 3.1 to 3.6 s on the GPU.

**A harvest in another basis is worse than an empty table** (8.14 against 6.93). The student leans on its rows so much that either one is far behind a student trained without a table.

From 4.13.0, `between` fits the net beside the affine map on the destination table's device, and keeps it only when it scores better on the held-out tenth.

## Not yet known

Whether the 0.18 of KL that still separates the translated 2B table from the 0.8B harvest is the map's, or what the 2B knows that this student cannot use. And whether a net helps between two cores' states too, where `vault.absorb` takes a translator fitted on them.

## Reproduce

From the repository root, with the Dec 19 run at `tmp/gpurun/qwen2`, a copy of its harvested table taken before any training at `tmp/h08`, the 2B harvest of the Dec 22 record at `tmp/h2b`, and the Dec 19 arm A student (`student.pt`, `distill.json`, `vocab.npz`) at `tmp/armA`:

```bash
python research/runs/2026-12-23-residual-translator/fit.py tmp/h2b tmp/h08
python research/runs/2026-12-23-residual-translator/budget.py tmp/h2b tmp/h08
python research/runs/2026-12-23-residual-translator/translate.py tmp/h2b tmp/h08 tmp/armA tmp/rt
cd examples/advanced
python -u experiment_distill.py --mode eval --run ../../tmp/gpurun/qwen2 --out ../../tmp/rt/net --eval-chunks 0
```

`--out ../../tmp/rt/affine` reads the affine map's table. The other rows put that table directory, or an empty table, beside a copy of the student.
