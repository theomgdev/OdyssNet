# Steps per token in distillation

**English** | [Türkçe](2026-12-23-steps-per-token_TR.md)

December 23, 2026 · OdyssNet 4.9.0

## Why this run

Depth in OdyssNet is temporal: `think_gap` extra steps for every token. Before steps are handed out per token by a halting rule, the question is whether a distilled student uses more of them. The `experiment_llm.py` sweep compared gaps at equal wall clock, so deeper gaps saw fewer tokens; this one holds the tokens equal.

## Setup

The Dec 19 teacher pass and student with no table (`--table off`), 2,000 steps of batch 32 × 64, so 4,096,000 tokens at every gap. Each gap is its own run directory with the Dec 19 `config.json` changed only in `think_gap`; gap 1 is the no-table arm of the Dec 19 memory arms. Held-out KL, perplexity and top-1 agreement are over the whole 262,144-token tail.

| think_gap | steps per token | KL | ppl | top-1 | tokens/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 3.778 | 319.4 | 0.240 | 27,582 |
| 1 | 2 | **2.743** | **127.1** | **0.397** | 16,147 |
| 3 | 4 | 3.420 | 239.1 | 0.309 | 8,102 |
| 7 | 8 | 11.842 | 1.2e7 | 0.020 | 4,826 |

## What it shows

At equal tokens, one extra step per token is the best depth here. Without it the student loses 1.04 nats of KL; with three it loses 0.68. The deeper gaps are harder to train, not only slower. Gap 3's distillation loss sits at 6.2 from step 200 to step 900 before it falls, and it is still falling at step 2,000. Gap 7 reaches 7.3 by step 250, climbs back to 10–11 by step 650 and stays there, although the trainer feeds ChaosGrad's loss-spike brake.

A halting rule would hand out steps this student cannot yet use. What deeper unrolls need first is to train.

## Not yet known

Whether gap 3 overtakes gap 1 given more training on a larger corpus, since here 2,000 steps already make one pass over the training text. What makes gap 7 diverge: the step scale, or the gradient through 512 steps per chunk. Whether a table moves the best depth.
