# OdyssNet Research

**English** | [Türkçe](README_TR.md)

This folder is the research record of OdyssNet: what the project is trying to build, why, and what has been measured on the way. The rest of the repository describes the library as it is; this folder keeps the story, with dates and numbers, so a result can be traced back to the run that produced it.

| file | what it holds |
| :--- | :--- |
| [MANIFESTO.md](MANIFESTO.md) | why OdyssNet exists: vision, mission, philosophy, approach and the dream |
| [README.md](README.md) | vision, mission and principles (this page) |
| [FINDINGS.md](FINDINGS.md) | every finding to date, by theme, with its version and date |
| [runs/2026-12-19-qwen3.5-distillation.md](runs/2026-12-19-qwen3.5-distillation.md) | the first GPU run with a real LLM teacher |
| [runs/2026-12-19-memory-arms.md](runs/2026-12-19-memory-arms.md) | the same run with no table, a table + vault, and a table over VRAM, RAM and disk |
| [runs/2026-12-19-samples.md](runs/2026-12-19-samples.md) | what that run's student writes, every stage side by side |
| [runs/2026-12-22-autopilot-translation-reading.md](runs/2026-12-22-autopilot-translation-reading.md) | memory that places itself, a 2B table read through a translator, reading at inference time |
| [runs/2026-12-23-sparse-core.md](runs/2026-12-23-sparse-core.md) | more neurons at the same synapse budget |
| [runs/2026-12-23-table-knowledge.md](runs/2026-12-23-table-knowledge.md) | what the knowledge table knows, and reading on tables that never read the text |
| [runs/2026-12-23-steps-per-token.md](runs/2026-12-23-steps-per-token.md) | `think_gap` at equal tokens |
| [runs/2026-12-23-state-gate.md](runs/2026-12-23-state-gate.md) | a table read gated by the core's state |
| [runs/2026-12-23-generation-prefetch.md](runs/2026-12-23-generation-prefetch.md) | guessing the next token's table rows during generation |
| [runs/2026-12-23-core-table-budget.md](runs/2026-12-23-core-table-budget.md) | memory in the core or in the table, at 4M tokens |
| [runs/2026-12-23-bigger-teacher.md](runs/2026-12-23-bigger-teacher.md) | a teacher 2.5 times larger, in bits per byte |
| [runs/2026-12-23-residual-translator.md](runs/2026-12-23-residual-translator.md) | a residual net on the translator between two teachers' tables |
| [runs/2026-12-23-scale-20m.md](runs/2026-12-23-scale-20m.md) | five times the text: 20M tokens, five arms |

## Vision

**A strong language model on consumer hardware, in which reasoning and knowledge are separate.**

A small OdyssNet core does the thinking. It is one recurrent N x N matrix that gets its depth from time instead of layers, so it can think for more steps instead of growing more parameters. What a model *knows* lives outside the core, in external states: knowledge tables and state memories that are addressed by content, spread across VRAM, RAM and disk, saved, reopened and merged. A core of 10M to 1B parameters can then read far more knowledge than its weights could hold, on a card with about 8 GB of VRAM.

The path there is distillation. A teacher LLM (Qwen3.5-0.8B first) reads a corpus once; its predictions train the core and its hidden states are folded into the table rows that the core learns to read. After that come instruction tuning and preference alignment (SFT, DPO, GRPO), so the result is a usable assistant rather than a next-token predictor. Sharing states between machines (P2P) is a later stage and is not being built now.

The long-range hypothesis is in the main README: a model that thinks for more steps can reach the reasoning depth of much larger models (OdyssNet-1B against models tens of times its size).

## Mission

**A usable open library for building, training and running a brain-like network.** OdyssNet is judged as a library, not as a paper:

- Easy for a beginner: zero-config defaults (ChaosGrad picks its own step size, `OdyssNetTrainer` handles AMP and accumulation), examples that run on a CPU.
- Open for an expert: every mechanism has a switch, a hook or a lower-level API.
- Honest: every claim in the README has an example script that reproduces it, and what was not measured is written down as not measured.
- Open source under the MIT license.

## Principles

- **Time instead of space.** Depth comes from thinking steps over one core, not from stacking layers.
- **Chaos made trainable.** The core runs near chaotic dynamics; StepNorm, gates and ChaosGrad keep it trainable instead of suppressing it.
- **A mechanism starts as a no-op.** Attention, plasticity, the knowledge channel and the vault bridges are zero at initialization, so switching one on changes nothing until training says otherwise, and every one is an exact ablation.
- **Reasoning in the core, knowledge in states.** The parts that know should be able to grow, move to disk, be merged and be shared without retraining the part that reasons.
- **Measure before believing.** Negative results are kept (System One, cadence features that did not survive a second seed) and removed code is recorded in the CHANGELOG.

## Where it stands (December 2026)

| stage | status |
| :--- | :--- |
| Temporal core, ChaosGrad, attention, plasticity | done; MNIST and control tasks reproduced by the examples |
| StateVault (tiered state memory) | done; measured on an RTX 3060 Ti |
| Knowledge tables and distillation | done; 79.5% recall of facts the student never saw (CPU probe) |
| Alignment (SFT, DPO, GRPO) | done; preferences reach unseen prompts (CPU probe) |
| First real LLM run | done on Dec 19, 2026: Qwen3.5-0.8B into an 18M-parameter core on 8 GB |
| Tables streaming from RAM and disk on a GPU | measured: bit-identical, 1% slower, half the VRAM; cold disk measured on CPU only (4.8.0) |
| Larger cores, longer corpora, a table-off comparison at LLM scale | measured at 4M tokens: the best core has 1,024 neurons and every table helps, 8M rows trained from zero most (KL 2.62 against 2.74); at 20M tokens the same holds (1.08 against 1.25) and the 2,048-neuron core trails by 0.02 |
| One memory planner for knowledge tables and StateVault | built in 4.5.0, measured on a GPU in 4.5.1: the vault added nothing in 2,000 steps |
| Memory that places itself; tables across teachers; reading at inference time | done in 4.6.0: no flags fill the card; a translated 2B table gives 79% of the harvest's gain on text both harvests read, with the residual net of 4.13.0 (69% affine); one read of a text cuts its NLL by 0.8, and by 1.9 on a table that had not read it (4.10.0) |
| Portable memory packs (P2P groundwork, no networking) | done in 4.7.0: the 8.4M-row harvest packs to 1.1 GB and merges into an empty table in 0.9 s |
| A disk budget, and a table larger than RAM | done in 4.8.0: a 77.3 GiB table read cold serves 8,192 lookups in 91 ms on CPU, and the prefetch hides 57% of it behind 20 ms of compute |
| A sparse core | done in 4.9.0: at an equal synapse budget, 4 times the neurons at 6.25% density gain 2.0pp on neuron-limited MNIST at every seed |
| What the table knows | done in 4.10.0: the Dec 19 gain was the harvest reading the held-out text; on text it has not read, a harvest of the training text hurts (KL 3.65 against 2.74) and rows trained from zero help (2.62) |
| Reading recall | done in 4.10.0: reading at inference with the weights frozen, a small student answers about a synthetic world at 0.59 in the words read and 0.17-0.33 in others (chance 0.10) |
| Steps per token at LLM scale | measured: at equal tokens one extra step per token is best (KL 2.74; 3.78 with none, 3.42 with three), and seven diverge |
| A table read gated by the state | measured and left out: 0.08 nats on harvested tables, nothing on rows trained from zero |
| Guessing rows during generation | measured and left out: on a CPU and NVMe the guesses cost what they hide; generation reads rows uncounted instead (4.11.0) |
| A bigger teacher, and a yardstick no teacher sets | measured in 4.12.0: Qwen3.5-2B reads the text 0.08 bits per byte better than 0.8B and teaches the 18M student nothing more (1.81 bits per byte from either) |
| P2P state sharing | later |

See [FINDINGS.md](FINDINGS.md) for the numbers behind each line.

## One storage layer for tables and the vault (built in 4.5.0, measured in 4.5.1)

Knowledge tables and StateVault use the same three tiers (VRAM, pinned RAM, disk) but each has its own tier manager, and `plan_memory` sizes only the table. With both attached, the budget has to be split by hand.

Built in 4.5.0 and measured on a GPU in 4.5.1:

- **Keep the two addressing schemes.** A table row is found by a hash of the last few tokens, so it is known before the step and can be prefetched from disk; a vault state is found by similarity to the core's current state, which finds "a moment like this one" that no token hash can. One is an encyclopedia, the other a memory, and both are needed.
- **Share the storage.** `plan_memory(..., vault_dim=...)` hands out VRAM, pinned RAM and disk to both from one budget, and `rebalance(table, vault)` re-splits the bytes both hold by reads per byte, so hot table rows and hot vault states compete inside one budget instead of in two fixed ones.
- **Measure it.** `experiment_distill.py` runs the arms on one teacher pass: table only, `--table off`, `--vault on` with `--rebalance-every`, and a table pushed into RAM and disk with `--reserve-vram` / `--ram-fraction`. On the GPU a table whose harvest had read the held-out text takes its KL from 2.69 to 1.85, a tiered table trains bit for bit like one in VRAM, and a vault beside it added nothing in 2,000 steps ([the run](runs/2026-12-19-memory-arms.md)).
