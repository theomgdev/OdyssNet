# Memory that places itself, tables across teachers, and reading at inference time

**English** | [Türkçe](2026-12-22-autopilot-translation-reading_TR.md)

December 22, 2026 · OdyssNet 4.6.0 · `examples/advanced/experiment_distill.py`

## Why this run

Three things were missing after the [memory arms](2026-12-19-memory-arms.md). Tiering a table meant measuring the card and passing byte counts by hand. A table belonged to the one teacher it was harvested from. Text a student met after training was lost once the call ended. This run builds and measures each on the December 19 teacher pass and student: RTX 3060 Ti 8 GB with about 3 GB held by other applications, Qwen3.5-0.8B over 4M wikisent2 tokens, the 18M-parameter student, an 8M-row table.

## 1. Budgets that follow the machine

`--vram` and `--ram` take bytes (`2G`) or a share (`max`, `30%`). A share of the card makes L1 follow the device: after the first steps and then every 100, the table measures the peak the process reserves without its own L1 and grows or shrinks L1 into what is left. Host tiers are pinned at their own size with `cudaHostRegister`, because torch's pinned allocator rounds a block up to the next power of two and keeps freed blocks; a 0.52 GiB L2 cost 1.43 GiB of private memory before and 0.94 GiB after.

Same 2,000 steps as arm A of the memory arms:

| arm | flags | held-out KL | tokens/s | peak VRAM | RAM | placement |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| A (Dec 19, 4.5.0) | none | 1.8536 | 12,678 | 3.00 GiB | 4.26 GB | all rows in L1 |
| E | none | 1.8536 | 12,483 | 3.01 GiB | 4.28 GB | all 8,388,608 rows in L1 after step 2 |
| F2 | `--vram 30% --ram 0.52G` | 1.8536 | 12,110 | 2.27 GiB | 4.81 GB | 4,079,685 L1 / 2,147,483 L2 / 2,161,440 L3 |
| C3 | `--vault on --rebalance-every 250` | 1.8609 | 11,437 | 3.34 GiB | 5.01 GB | vault 10,784 states |

E and F2 are bit-identical to A at every evaluation. F2 served 98.5% of lookups from L1, 1.45% from L2 and 0.03% from L3 with three placements in all. Recall makes a vault arm non-reproducible bit for bit; the three vault runs so far span 1.844–1.861, against 1.854 without one.

The run found two bugs. A step served entirely from L1 left an empty record that crashed the next prefetched batch's patch (F, first attempt). And a plan that follows the card subtracted its L1 estimate from the RAM tier too, so F ran with an empty L2 at 9,112 tokens/s; F2 is the rerun after the fix.

## 2. A table from another teacher

Qwen3.5-2B was harvested over the same tokens on the run's hasher (29 min, 4,253,738 rows filled, 6.85 GiB peak). Its rows live in another basis, so `StateTranslator.between` fits an affine map on rows both tables filled, weighted by the smaller count, and scores a held-out tenth. Each variant is evaluated by the trained student with no retraining.

| table the student reads | held-out KL | NLL | top-1 |
| :--- | ---: | ---: | ---: |
| its own, trained | 1.854 | 3.968 | 0.488 |
| the 0.8B harvest, untrained | 1.870 | 3.993 | 0.477 |
| none (memory arm B) | 2.687 | | 0.412 |
| the 2B harvest, untranslated | 8.504 | 10.346 | 0.031 |
| the 2B harvest, translated onto the trained table (R² 0.753, cos 0.873) | 2.189 | 4.215 | 0.423 |
| the 2B harvest, translated onto the 0.8B harvest (R² 0.777, cos 0.890) | 2.167 | 4.195 | 0.423 |
| its own merged with the translated 2B | 1.886 | 3.966 | 0.478 |

Translated, the bigger teacher's rows recover 60–62% of the table's gain over no table, read by a student that never saw that teacher. Raw, they are three times worse than no table. Merging them into the student's own table costs 0.03 of KL to the 0.8B teacher and changes corpus NLL by 0.002, so this run cannot say whether the 2B rows add anything the 0.8B rows lack: the yardstick is the 0.8B teacher.

## 3. Reading at inference time

`Distiller.read(tokens)` reads a text from a cold state and steps the rows each chunk addressed on that chunk's next-token NLL, weights frozen. Text A and text B are two disjoint 4,096-token stretches of the held-out tail.

| reads of A | NLL on A | NLL on B (never read) |
| :--- | ---: | ---: |
| 0 | 4.282 | 4.252 |
| 1 | 3.473 | 4.206 |
| 2 | 3.053 | 4.203 |
| 3 | 2.755 | 4.207 |

The first read scored 4.217 on A while reading, below a cold 4.282, because later chunks found rows the earlier ones wrote. Unread text did not get worse. The probe, ten passes over 4,096 tokens plus copying the 2 GB table, took 46 s at a 3.1 GB VRAM peak.

On the CPU probe (a 24-neuron student that learned to read harvested rows), wiping the rows a text addresses raises its NLL from 2.06 to 3.57, and one read with no teacher brings it back to 2.12.

## 4. A race the busy card exposed

With the 2B harvest on the card, 3 of 4 full test runs aborted with a device-side index assert. Prefetched rows and their indices were allocated on the side stream that copied them and read on the compute stream, with nothing telling the allocator so; when the compute stream lagged, the next prefetch reused the memory under it. With `record_stream` on the consumer, 7 of 7 runs passed. It predates this release and only shows when another process slows the card.

## Not measured by this run

- Whether reading lets the student answer questions about what it read, phrased differently; lower NLL on the text itself is memory of the text.
- Whether a bigger teacher's translated rows carry knowledge the smaller one's lack, against a yardstick that is not the smaller teacher.
- Translation between two cores' vaults on real runs (tested on CPU only).
- A cold disk tier, and a table larger than RAM.

## Reproduce

```bash
cd examples/advanced
R=runs/qwen     # the December 19 run directory
python experiment_distill.py --mode train --run $R --steps 2000 --eval-every 500 --out runs/arm_E
python experiment_distill.py --mode train --run $R --steps 2000 --eval-every 500 \
    --out runs/arm_F2 --vram 30% --ram 0.52G
python experiment_distill.py --mode read --run $R --out runs/arm_E --text notes.txt
```

The 2B harvest is `run_teacher` with `HFTeacher('Qwen/Qwen3.5-2B')` over the run's `cache/tokens.npy`, into an empty table of the run's size with `hasher_for(config)`; the variants are `KnowledgeTable.merge(..., translator=StateTranslator.between(table_2b, own))` into an empty table beside a copy of the student.
