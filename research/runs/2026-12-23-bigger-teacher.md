# A bigger teacher at 4M tokens

**English** | [Türkçe](2026-12-23-bigger-teacher_TR.md)

December 23, 2026 · students trained on OdyssNet 4.5.0 to 4.11.0, evaluated on 4.12.0

## Why this run

The Dec 19 student learned from Qwen3.5-0.8B. Does a teacher 2.5 times larger give a better student? KL cannot say, since each student is measured against its own teacher, so here every model is measured on the held-out text itself.

## Setup

Qwen3.5-2B's pass over the Dec 19 tokens is the one in [2026-12-22-autopilot-translation-reading.md](2026-12-22-autopilot-translation-reading.md) (window 1,024, overlap 256, top 32). The two teachers share a tokenizer. Their students share the Dec 19 vocabulary of 16,384 ids, the 1,024-neuron core and 2,000 steps of batch 32 × 64, without a table and with 8M rows trained from zero, as in [2026-12-23-core-table-budget.md](2026-12-23-core-table-budget.md).

The yardstick is the NLL of the held-out 262,144 tokens over the teacher's whole vocabulary (`nll_full`, 4.12.0): a token the student's vocabulary drops costs the unknown id's probability times its add-one share of the dropped tokens in the training stretch. Divided by ln 2 and by the tail's 4.25 bytes per token, it is bits per byte. The teachers read the tail in windows of 1,024 tokens with a stride of 768, so every token past the first window sees at least 256 before it (`teacher_nll.py`). The students read it as `evaluate()` does, in eight streams from a cold state.

| model | table | KL to its teacher | NLL, student's vocabulary | NLL, teacher's vocabulary | bits per byte |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | | | | 2.751 | 0.933 |
| Qwen3.5-2B | | | | 2.508 | 0.851 |
| student of 0.8B | none | 2.743 | 4.845 | 5.449 | 1.849 |
| student of 2B | none | 2.897 | 4.833 | 5.437 | 1.845 |
| student of 0.8B | 8M rows | 2.618 | 4.720 | 5.325 | **1.806** |
| student of 2B | 8M rows | 2.796 | 4.736 | 5.340 | 1.812 |

## What it shows

**The larger teacher reads the text better and does not teach this student better.** It is 0.08 bits per byte ahead of the 0.8B; their students differ by 0.004 without a table and 0.006 with one, in opposite directions, one seed each. Its students sit 0.15 and 0.18 further from their teacher in KL: the 2B's predictions are harder to match, and matching them is worth no more.

**The gap is the student's.** The best student reads the text at 1.81 bits per byte, about twice either teacher. Of its 5.32 nats, 0.60 are tokens its vocabulary drops (5.4% of the tail), which no teacher can help with.

## Not yet known

Whether a larger teacher pays once the student is larger or has read more, and what a vocabulary larger than 16,384 ids buys.

## Reproduce

From the repository root, with the Dec 19 run at `tmp/gpurun/qwen2` and the 2B pass at `tmp/translate/cache_2b`. A run taught before 4.12.0 has no `bytes_per_token` in its `config.json` and reports no bits per byte; the Dec 19 tail's is 4.2525.

```bash
python research/runs/2026-12-23-core-table-budget/arm.py tmp/t2/T2z teacher=Qwen/Qwen3.5-2B
ln -s ../../translate/cache_2b tmp/t2/T2z/cache
cd examples/advanced
python -u experiment_distill.py --mode train --run ../../tmp/t2/T2z --steps 2000 --eval-every 500
python -u experiment_distill.py --mode eval --run ../../tmp/t2/T2z --eval-chunks 0
cd ../..
python research/runs/2026-12-23-bigger-teacher/teacher_nll.py Qwen/Qwen3.5-2B tmp/gpurun/qwen2/tokens.npy
```

The arm without a table adds `table=off` to `arm.py` and `--table off` to both runs.
