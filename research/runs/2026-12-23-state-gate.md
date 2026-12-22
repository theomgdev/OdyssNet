# A state-gated table read

**English** | [Türkçe](2026-12-23-state-gate_TR.md)

December 23, 2026 · OdyssNet 4.6.0 with [`gate.patch`](2026-12-23-state-gate/gate.patch)

## Why this run

A token reads the same rows whatever the core is thinking when it arrives. If the state scaled each row, a context could turn down a row that does not fit it: a collision, or a row that other contexts wrote. Finding 16 showed a student trained on a harvest of its training text trusting rows that new text finds written by other contexts; a gate might learn not to.

## Setup

`KnowledgeReader(state_dim=N)` scales each head's row by `2 * sigmoid(<query(state), rms(key(row))> / sqrt(dim))`, where the state is the one the token arrives into. The query starts at zero, so the gate starts at exactly one and a gated student starts as the ungated one (tested). Three tables of finding 16, each trained again with the gate (`--gate on`) at the same seed for the same 2,000 steps. Held-out KL is over the whole 262,144-token tail.

| table | KL without gate | KL with gate | top-1 without | top-1 with |
| :--- | ---: | ---: | ---: | ---: |
| rows trained from zero | 2.618 | 2.616 | 0.417 | 0.411 |
| harvest of other text | 2.699 | 2.623 | 0.401 | 0.404 |
| harvest of the training text | 3.652 | 3.575 | 0.309 | 0.309 |
| none | 2.743 | | 0.397 | |

## What it shows

The gate is worth 0.08 nats on a harvested table and nothing on rows trained from zero, which stay the best table with or without it. Through the gate a harvest of other text does as well as rows trained from zero, not better, so on this corpus the teacher's states add nothing the student cannot learn into the rows itself.

The gate does not undo what a harvest of the training text does to new text: 3.58, against 2.74 with no table. While the student trains, every row it reads was written by the teacher at that position, so the gate never sees a row it should turn down.

Computed inside every step, the gate also slows training: the gated arms ran at 8,600-9,600 tokens/s, the same tables ungated at 10,300-12,600.

## What changes

Nothing in the library: the table `--mode teach` builds gains nothing from the gate, so it stays out. The patch, against 4.6.0, is kept beside this record.

## Not yet known

Whether a gate pays where the harvested states carry what the student cannot learn itself: a larger teacher, or a corpus the steps cannot cover.

## Reproduce

On 4.6.0 with the patch applied, from `examples/advanced`, for each table `T` built as in [2026-12-23-table-knowledge.md](2026-12-23-table-knowledge.md):

```bash
python -u experiment_distill.py --mode train --run ../../tmp/gpurun/qwen2 --steps 2000 \
    --eval-every 500 --log-every 50 --gate on --table-from <tables>/T --out <arms>/T_gate
```
