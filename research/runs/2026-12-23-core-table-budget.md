# Core against table at 4M tokens

**English** | [Türkçe](2026-12-23-core-table-budget_TR.md)

December 23, 2026 · OdyssNet 4.10.0 and 4.11.0, whose training paths are the same

## Why this run

A distilled student can spend memory on its core, where every byte is a parameter trained by every step, or on its table, where a row is trained only when a token addresses it. On the Dec 19 run, which should get more?

## Setup

The Dec 19 teacher pass and student, 2,000 steps of batch 32 × 64 (4,096,000 tokens) per arm, one variable changed from the Dec 19 `config.json` each time (`arm.py`). Tables start at zero, as `--mode teach` builds them. Held-out KL to the teacher and top-1 agreement are over the whole 262,144-token tail. A table row is 260 bytes: 64 values and the Adagrad accumulator in float32.

| core neurons | student parameters | table rows | KL | top-1 |
| :--- | ---: | :--- | ---: | ---: |
| 768 | 17.4M | none | 2.780 | 0.388 |
| **1,024** | 17.8M | none | **2.743** | 0.397 |
| 2,048 | 21.0M | none | 2.859 | 0.381 |
| 4,096 | 33.6M | none | 3.033 | 0.375 |
| 1,024 | 17.8M | 128K (32.5 MiB) | 2.707 | 0.404 |
| 1,024 | 17.8M | 1M (260 MiB) | 2.679 | 0.407 |
| **1,024** | 17.8M | 8M (2.03 GiB) | **2.618** | 0.417 |
| 2,048 | 21.0M | 8M (2.03 GiB) | 2.667 | 0.413 |

The 1,024-neuron rows without a table and with 8M rows are the no-table and zero arms of [2026-12-23-table-knowledge.md](2026-12-23-table-knowledge.md). Every arm ran eager at 12.5k to 16.1k tokens/s, so equal tokens is close to equal time.

## What it shows

**At this many tokens, memory belongs in the table.** Every table helped, and every core larger than 1,024 neurons did worse. The first 32.5 MiB of rows are worth 0.036 nats, and rows have not run out at 8M: from 128K to 1M each doubling gained 0.009, from 1M to 8M 0.020.

**A table helps a larger core more** (0.19 at 2,048 neurons, 0.13 at 1,024), but not enough for it to catch up: 2.667 against 2.618.

## Not yet known

Whether a larger corpus and more steps move the core's best size, and where rows stop paying.

## Reproduce

From the repository root, with the Dec 19 run at `tmp/gpurun/qwen2`, for each arm (`neurons=`, `rows=`, `table=off`):

```bash
python research/runs/2026-12-23-core-table-budget/arm.py tmp/budget/n2048 neurons=2048 table=off
ln -s ../../gpurun/qwen2/cache tmp/budget/n2048/cache
cd examples/advanced && python -u experiment_distill.py --mode train --run ../../tmp/budget/n2048 \
    --steps 2000 --eval-every 500 --log-every 50 --table off
```
