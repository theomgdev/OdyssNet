# Findings

**English** | [Türkçe](FINDINGS_TR.md)

Everything OdyssNet has measured so far, grouped by theme, newest theme last. Each line names the version and date it arrived in; the example script that reproduces it is named where one exists. Full detail is in [CHANGELOG.md](../CHANGELOG.md) and the main [README](../README.md).

## 1. Temporal depth instead of layers

One N x N core, no hidden layers, depth from thinking steps. All figures are reproduced by the scripts in `examples/`.

| task | result | script |
| :--- | :--- | :--- |
| identity | loss 0.000000 | `convergence_identity.py` |
| XOR, 3 neurons, 5 steps | solved, loss 0.000000 | `convergence_gates.py` |
| MNIST, zero hidden layers | 98.71% | `convergence_mnist.py` |
| MNIST with continuous weight regeneration | 98.70% | `convergence_mnist_revive.py` |
| MNIST embedded, 10-neuron core (8k params) | 93.71% | `convergence_mnist_embed.py` |
| MNIST record, **634 parameters** | **89.89%** (peak 90.91%) | `convergence_mnist_record.py` |
| 7x7 MNIST, 4,669 parameters | 96.05% | `convergence_mnist_tiny.py` |
| digit generator, 728 parameters | all ten digits legible, loss 0.6522 | `convergence_mnist_reverse_record.py` |
| sine wave, delayed adder, latch, stopwatch, thinking detective | solved (memory, timing, decision holding, XOR over time) | `examples/advanced/` |

**What it shows:** time can stand in for spatial depth. The thinking detective solves XOR over time only when it is given silent steps to digest the input, which is the basis for the language-model work.

## 2. ChaosGrad, a zero-config optimizer (2.6.0, Aug 2026)

- Adam-style preconditioning plus online step-size estimation, with parameter families (`chaos_core`, `memory_feedback`, `projections`, `plasticity`, `modulation`, later `attention`), a traction cap anchored to the initial weight scale and a loss-spike brake. It is the default (`lr=None`).
- A chaos core can fall into a degenerate absorbing state that the training loss does not show (2.6.2); the LLM example reports cold-start failure rates for that reason.
- The brake first released itself while the loss was still climbing and scarred the estimator on ordinary noise (2.6.1, 2.6.3); both were fixed.
- In 4.1.0 every elementwise update runs as one multi-tensor kernel, bit-identical to the per-tensor loop on CPU and on an RTX 3060 Ti.

## 3. Temporal attention (3.0.0, Aug 22, 2026)

- Attention attached along time over the core's own state history, with a real KV cache (grouped-query heads, RoPE, sliding window, ring buffer). Off by default; its output projection starts at zero.
- Dividing the branch by the square root of its width decided whether attention helped or destroyed the network.
- It learns more per token and costs more per second: off vs on is about 3.5x in tokens/s at batch 64 and 128, and on TinyStories at equal wall-clock (2 min per arm) the arm without attention wins. The step is kernel-launch-bound, so `torch.compile` is the largest speedup.
- On an RTX 3060 Ti (4.1.0, Dec 2026): compiled attention matches eager to 7e-8, 10.9 ms per batch; `experiment_llm --compile` trains at about 58k tokens/s against 25.7k eager, val loss 2.3486 against 2.3460.
- On synthetic associative recall attention did not help, which is recorded with the result.

## 4. Hebbian plasticity and the hive mind (3.1–3.2, Aug 2026)

- Plasticity was near-inert in its first form; four defects were fixed (3.1.0) and the trace is kept as its writes, never as a matrix (3.2.0).
- **Hive mind** (3.1.1, `convergence_hive_mind.py`): eight bodies share one core only through a pooled plastic trace. Every body recalls ring edges it never saw and composes chains of up to four edges: **1.000 against 0.125 chance**, with no gradient step at run time. Run apart, the same weights fall to chance.
- The Hebbian read built an `(S, S, B, N)` tensor every step (4.1.0); fixing the contraction order took the Hebbian LLM from 127 to 527 tokens/s on one CPU thread.

## 5. Skill transfer by transplantation

- `convergence_skill_transfer.py`: a small core learns delayed addition; its weights are transplanted into a larger core (6.7% of its parameters), which then learns multiplication. Final loss 0.0165 against 0.0283 from scratch; the scratch model never reaches 0.020.
- A seed check found the gain on one of four seeds, so it is a real effect on the shipped seed but not yet a robust one.

## 6. Image diffusion without a UNet or VAE (3.3–3.6, Aug–Sep 2026)

- One OdyssNet as the whole denoiser (`experiment_diffusion.py`, 573k parameters): **91.2% conditioning fidelity** after 15 minutes on an RTX 3060 Ti.
- Carrying the denoising trajectory in the core's state is the mechanism: 83.6% fidelity against 10.4% for a memoryless control of the same size.
- At fixed compute `K x E`, spending it on thinking depth rather than denoising steps takes fidelity from 73.0% to 95.0%.
- The output is a rank-`n_out` view of the image, so predicting the noise is impossible by construction; predicting x0 is the default.
- Several features (`--cadence`, `--echo-cadence`) did not survive a second seed or a second dataset and stay off.

## 7. A negative result: System One (3.8–4.0, Oct 2026)

A decision layer that answered typed questions in one pass memorised its training contexts (up to 100% train accuracy) but stayed at chance on held-out questions in every configuration tried. It was removed in 4.0.0 together with the cache-branching API only it used.

## 8. StateVault: tiered state memory (4.1.0, Dec 10, 2026)

- States live in a VRAM slab (L1), pinned RAM (L2) and memory-mapped shards on disk (L3), addressed by content. Recall searches all three under one ranking; commits merge near-duplicates instead of appending them.
- RTX 3060 Ti, 256 neurons, 96,545 states: 8,228 states/s admitted, 2,434 recall queries/s (batch 64, top-k 8), tier hits 0.35 / 0.35 / 0.31, 1,206 bytes per state on disk, both byte ceilings held.
- The bridge into the core costs no parameters with attention on, and leaves the core bit-identical when no vault is attached.

## 9. Knowledge tables and distillation (4.2.0, Dec 16, 2026)

- Each token reads table rows addressed by a hash of its last few tokens, so a chunk's rows are known before it runs and can stream from RAM or disk. Rows train with row-wise Adagrad and are not parameters.
- `convergence_knowledge_transfer.py` (CPU): a student distilled from sentences about 200 of 400 subjects recalls **79.5%** of the facts about the other 200 when its table was harvested from a teacher that read them, against 0.1–0.3% for the same core without a table, with a table trained from zero, or 5x wider (chance 0.5%). Knowledge and reasoning come apart.
- On CPU the prefetch hides 22% of the table's I/O; most of the rest is the write-back into a fresh memory map.

## 10. Alignment: SFT, DPO, GRPO (4.3.0–4.4.0, Dec 16, 2026)

- `convergence_alignment.py` (CPU): a base model that copies or reverses about equally (46.9% / 46.6%) is told reversing is better. On 200 prompts seen in no stage it reverses **93.4%** after DPO and **94.1%** after GRPO.
- Pure DPO, with no NLL term, produced neither answer 96.2% of the time: when chosen and rejected share tokens it widens the gap by making both unlikely. The trainer keeps the chosen answer's NLL by default.
- Sampling carries the state token to token and matches one-pass scoring exactly, so GRPO is on-policy as written.
- A QA pass (4.4.0) found that the first knowledge-row step under CUDA AMP used the wrong loss scale (65,536x gradients); it was fixed before the first GPU run.

## 11. The first LLM run (4.4.1, Dec 19, 2026)

Qwen/Qwen3.5-0.8B as teacher, an **18M-parameter** student, **4M tokens** of wikisent2 and an **8M-row** knowledge table, on one RTX 3060 Ti (8 GB). Full account: [runs/2026-12-19-qwen3.5-distillation.md](runs/2026-12-19-qwen3.5-distillation.md).

| stage | result |
| :--- | :--- |
| distill, 2,000 steps | KD loss 9.77 -> 2.63; held-out KL **1.85**, perplexity 52.9, top-1 agreement 0.49 |
| SFT on ultrachat_200k | held-out answer NLL 6.80 -> 4.64 |
| DPO on ultrafeedback_binarized | preference accuracy 0.50 -> 0.55 |
| GRPO, teacher as judge | teacher log-prob of answers -14.4 -> -8.0 |

**Corrected on Dec 23** (finding 16): the harvest had read the held-out tail the KL is scored on. On text the table never read, the same student reaches 2.62 with rows trained from zero and 2.74 without a table.

**What it shows:** the whole stateful-LLM pipeline runs end to end on an 8 GB consumer card, and a core 44 times smaller than its teacher follows the teacher's distribution closely from a small corpus. Its text is fluent but carries little meaning at this size.

**What the samples show** ([runs/2026-12-19-samples.md](runs/2026-12-19-samples.md), fixed seeds, 13 prompts): distillation learns the corpus's register and SFT moves it to an assistant's, without facts; DPO's 500 steps barely change the text. GRPO with the teacher's log-probability as reward partly games the judge, with digit runs and repetitions the teacher finds predictable, so it needs a repetition penalty and a larger `--beta`. The student's vocabulary, built from English wikisent2, has no Turkish and not even `assistant`, the word the chat layout ends on.

## 12. One memory budget for the table and the vault (4.5.0, Dec 19, 2026)

- `plan_memory(..., vault_dim=...)` sizes a knowledge table and a StateVault from one VRAM/RAM/disk budget. The vault gets VRAM first, up to its share, because its states are found by similarity and cannot be prefetched; the table hides its lower tiers behind the prefetch.
- `rebalance(table, vault)` keeps the bytes both hold and re-splits them by reads per byte (table lookup counts against vault recall hits), with a floor kept for the vault's new writes. Both sides resize without losing rows or states (tested).
- The two wrappers stack on one core (`StatefulOdyssWrapper(KnowledgeOdyssWrapper(core, ...), vault)`): the trainer steps the table rows through both, and held-out evaluation recalls from the vault without committing to it.
- On the CPU smoke run (a tiny random Qwen3.5 teacher, 60 steps) the arms gave held-out KL 0.31 with the table, 0.92 without it and 0.24 with table and vault. That run only checks the wiring; it is far too small to say what either memory adds.
- **On the GPU** (4.5.1, Dec 19, 2026), the same 2,000-step distillation as the first LLM run, each arm from the harvested table. Full account: [runs/2026-12-19-memory-arms.md](runs/2026-12-19-memory-arms.md).

| arm | held-out KL | ppl | top-1 | tokens/s | peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Dec 19 run (table in L1) | 1.854 | 52.9 | 0.488 | 12,403 | |
| table in L1 | 1.854 | 52.9 | 0.488 | 12,678 | 3.00 GiB |
| no table | **2.687** | 111.6 | 0.412 | 16,147 | 0.96 GiB |
| table + vault, rebalance every 250 | 1.855 (1.844 on 4.5.0) | 53.3 | 0.486 | 11,893 | 3.07 GiB (4.24 on 4.5.0) |
| table 25% VRAM, 26% RAM, 49% disk | 1.854 | 52.9 | 0.488 | 12,563 | **1.49 GiB** |

**What it shows:** on text its harvest had read, the table is most of the result (KL 2.69 without it, 1.85 with it; finding 16 separates the two). A table spread over VRAM, RAM and disk trains bit for bit like one in VRAM, at 1% lower throughput and half the peak VRAM; its disk file was served from the page cache, so a cold disk is not measured. A vault beside the table added nothing measurable in 2,000 steps and cost 6% of the throughput, and rebalance gave it about twelve times the bytes its 10,700 states use. The run found `resize` holding two copies of the table's L1, which put the vault arm's peak VRAM at 4.24 GiB; 4.5.1 fixes it.

## 13. Memory that places itself, tables across teachers, reading at inference time (4.6.0, Dec 22, 2026)

Full account: [runs/2026-12-22-autopilot-translation-reading.md](runs/2026-12-22-autopilot-translation-reading.md). Same teacher pass and student as finding 11.

- **Budgets as shares.** With no memory flags L1 follows the card and took all 8.4M rows after two steps; held to `--vram 30% --ram 0.52G` it took 49% of the rows, served 98.5% of lookups from VRAM and peaked at 2.27 GiB. Both train bit for bit like the table in VRAM (KL 1.8536), at 12,483 and 12,110 tokens/s against 12,678.
- **Tables across teachers.** A Qwen3.5-2B harvest, translated by an affine map fitted on the rows both tables filled (held-out R² 0.75), is read by the 0.8B student with no retraining at KL 2.19 against 2.69 with no table and 1.85 with its own: 60% of the table's gain. Untranslated it gives 8.50. Both harvests had read the scored tail (finding 16), so this measures a memory carried across teachers.
- **Reading at inference time.** One read of 4,096 held-out tokens, weights frozen, takes their NLL from 4.28 to 3.47 and three reads to 2.76, while unread held-out text goes from 4.25 to 4.21. The table had read that text already, when it was harvested; finding 16 measures reading on tables that had not.
- A side-stream race in the prefetch pipeline aborted 3 of 4 test runs while another process loaded the card; fixed.

## 14. A disk budget, and a table larger than RAM (4.8.0, Dec 23, 2026)

`examples/advanced/benchmark_knowledge.py` on the CPU, 4 threads, 8,192 Zipf-distributed addresses a step, every row written before timing.

- A 300M-row, 77.3 GiB table on a 63 GB machine, its files out of the page cache, serves a step's lookups in 91.2 ms, against 4.44 ms for a 1 GiB table in the page cache. Behind 20 ms of compute the prefetch hides 57% of it: 49.2 ms a step, against 22.97 ms.
- `plan_memory(disk=)` makes the disk a budget like VRAM and RAM, and `TierBudget(l3_bytes=)` caps a vault's disk tier by overwriting its least useful records.

## 15. A sparse core (4.9.0, Dec 23, 2026)

Full account: [runs/2026-12-23-sparse-core.md](runs/2026-12-23-sparse-core.md). MNIST on the CPU.

- 794 neurons keep their accuracy down to an eighth of the synapses (−0.46pp, less than the spread between two seeds); at a sixteenth a fixed mask loses 2.9pp.
- At an equal synapse budget a wider, sparser core wins where the task is short of neurons. On 14×14 MNIST with 20k images the ~42k synapses of 206 dense neurons reach 92.64%, spread over 412 neurons 94.24% and over 824 neurons 94.65%, better at all 4 seeds. On 28×28 with 3k images the same trade is neutral.
- The step stays a dense matmul, so 4N neurons at 6.25% cost 16 times its FLOPs.

## 16. What the table knows (4.10.0, Dec 23, 2026)

Full account: [runs/2026-12-23-table-knowledge.md](runs/2026-12-23-table-knowledge.md). The Dec 19 teacher pass and student, one table per arm, scored on the whole held-out tail.

- The harvest behind finding 11's KL of 1.86 had read the held-out tail. Without the tail's contribution it gives 3.65, worse than no table (2.74). A student trained where the teacher wrote every row it reads learns to trust rows, and 59% of the tail's contexts read rows that other contexts wrote: NLL 6.81 there, against 5.23 without a table.
- On text it has not read, the table is a small n-gram model. Rows trained from zero give 2.62, the best arm; rows written at least 4 times give 2.65 and a harvest of other text 2.70.
- On text it has read, the table is a memory: 1.86, with 73% of the NLL gain on contexts the training text never had.
- Reading at inference time works on a table that never read the text: with rows trained from zero, one read of 4,096 held-out tokens takes their NLL from 4.95 to 3.08 and three reads to 2.01, while unread held-out text stays at 4.8. A table whose harvest had read the text learns it slower (finding 13: 4.28 to 3.47).
- `--mode teach` keeps the evaluated tail out of the harvest and starts rows at zero; `--harvest true` keeps a memory of the corpus the teacher read.

## 17. Reading recall (4.10.0, Dec 23, 2026)

`read_tokens` reads a text into whatever memory wraps a core, with no teacher, and a strided vault reads and writes at every token. In [`convergence_reading_recall.py`](../examples/advanced/convergence_reading_recall.py), on the CPU, a 44,672-parameter student reads bios of 64 people its weights never met, with the weights frozen. Each fact is then asked three ways (chance 0.10, seeds 42 / 123):

| memory read into | the sentence read | another template | a question |
| :--- | ---: | ---: | ---: |
| nothing | 0.104 / 0.098 | 0.082 / 0.090 | 0.098 / 0.096 |
| table | 0.594 / 0.592 | 0.275 / 0.166 | 0.330 / 0.225 |
| vault | 0.096 / 0.109 | 0.082 / 0.082 | 0.096 / 0.113 |
| both | 0.674 / 0.650 | 0.307 / 0.188 | 0.340 / 0.223 |

**What it shows:** a fact that a text left in the table can be reached in other words, through the row the person's name addresses; the weights only had to learn to read it. The vault, found by state, stays at chance on its own, since a question's states do not resemble the bio's.

## 18. Steps per token in distillation (Dec 23, 2026)

Full account: [runs/2026-12-23-steps-per-token.md](runs/2026-12-23-steps-per-token.md). The Dec 19 student with no table at four values of `think_gap`, 2,000 steps each, so every depth sees the same 4,096,000 tokens.

- One extra step per token is the best depth: held-out KL 2.74, against 3.78 with none and 3.42 with three.
- Deeper unrolls are harder to train, not only slower: with three extra steps the loss sits still for 700 steps before falling, and with seven it diverges after step 250 although the loss-spike brake is fed.
- A rule that hands out steps per token has to wait for deep unrolls that train.

## 19. A state-gated table read (Dec 23, 2026)

Full account: [runs/2026-12-23-state-gate.md](runs/2026-12-23-state-gate.md). The core's state, through a gate that starts at one, scales each row a token reads.

- The gate is worth 0.08 nats of held-out KL on a harvested table (2.70 to 2.62 on a harvest of other text, 3.65 to 3.58 on one of the training text) and nothing on rows trained from zero (2.62), still the best table.
- It does not undo the harm of a harvest of the training text: the student never meets a row it should turn down while it trains.
- The gate stays out of the library.

## 20. Guessing rows during generation (4.11.0, Dec 23, 2026)

Full account: [runs/2026-12-23-generation-prefetch.md](runs/2026-12-23-generation-prefetch.md). Generation knows a token's rows only once it is sampled; a thread gathers the rows of the four likeliest next tokens during each forward.

- On a CPU with the table on a cold NVMe disk, the guesses hide 16-43% of the wait for rows and cost about as much in hashing and bookkeeping: −0.45 to +0.61 ms per token across three paired runs.
- Counting the rows generation reads cost more than the guesses saved; generation now reads them uncounted, 0.8-1.4 ms per token faster.
- The guessing stays out of the library.

## 21. Core against table (Dec 23, 2026)

Full account: [runs/2026-12-23-core-table-budget.md](runs/2026-12-23-core-table-budget.md). The Dec 19 student at 2,000 steps (4,096,000 tokens), its core from 768 to 4,096 neurons and its table from none to 8M rows trained from zero.

- At this many tokens memory belongs in the table: every core larger than 1,024 neurons did worse (held-out KL 2.86 at 2,048 and 3.03 at 4,096, against 2.74), and every table helped.
- Rows have not run out at 8M: from 128K to 1M each doubling gained 0.009 nats, from 1M to 8M 0.020. The first 32.5 MiB are worth 0.036.
- A table helps a 2,048-neuron core more than a 1,024-neuron one (0.19 against 0.13), not enough for it to catch up (2.67 against 2.62).

## 22. A bigger teacher (Dec 23, 2026)

Full account: [runs/2026-12-23-bigger-teacher.md](runs/2026-12-23-bigger-teacher.md). The Dec 19 student taught by Qwen3.5-2B instead of 0.8B, every model measured on the held-out text in bits per byte over the teacher's whole vocabulary (4.12.0).

- The 2B reads the text at 0.85 bits per byte, the 0.8B at 0.93. Their students read it at 1.845 and 1.849 without a table, and 1.812 and 1.806 with 8M rows trained from zero: at 4M tokens the larger teacher teaches an 18M-parameter student nothing more.
- 0.60 of the best student's 5.32 nats are tokens its 16,384-id vocabulary drops.

## 23. A residual net on the translator (4.13.0, Dec 23, 2026)

Full account: [runs/2026-12-23-residual-translator.md](runs/2026-12-23-residual-translator.md). The Dec 22 2B harvest carried into the 0.8B harvest's basis by `between`, with a net of 1,024 GELU units fitted on top of the affine map to what it leaves over, read by the Dec 19 student on the whole tail.

- The map is mostly affine: held-out R² 0.78, and 0.85-0.86 with the net, from 65K to 1M pairs. The student reads the translated table at KL 2.06 instead of 2.15, 79% of what the 0.8B harvest gives over no table against 69%. `between` keeps the net only when it beats the affine map on the held-out tenth.
- A harvest left in another basis is worse than an empty table (KL 8.14 against 6.93).

## 24. Five times the text (Dec 23, 2026)

Full account: [runs/2026-12-23-scale-20m.md](runs/2026-12-23-scale-20m.md). 20M tokens of a random sample of wikisent2 from Qwen3.5-0.8B, the Dec 19 student shape, one variable per arm, 10,000 compiled steps (about one pass).

- Rows trained from zero still pay the most: held-out KL 1.078 against 1.247 without a table, a lead that held from 0.157 at 2,500 steps to 0.169 at 10,000 (0.06 bits per byte).
- A 2,048-neuron core closes in on the 1,024 one and has not passed it (1.266 against 1.247, from 0.134 behind at 2,500 steps).
- A harvest of the training text still hurts, by 0.13 against 0.91 at 4M tokens; three extra steps per token still lose, by 0.31.

## Open questions

- A harvest of the training text teaches the student to trust rows that new text finds written by other contexts. Does an out-of-fold harvest keep its memory without the harm, and from what corpus size does a harvest beat rows trained from zero on text it has not read?
- On the CPU a table larger than RAM, read cold, costs 20 times the lookups of one in the page cache, and the prefetch hides more than half of it behind 20 ms of compute. What does it cost a GPU run, whose step is shorter, and do parallel disk reads cut it?
- How do quality and speed scale with corpus size? At 20M tokens the 1,024-neuron core still leads the 2,048 one by a shrinking margin, rows trained from zero still pay most, and three extra steps per token still lose. Where does the larger core pass, and what makes deeper unrolls train?
- A teacher 2.5 times larger reads the text 0.08 bits per byte better and teaches an 18M student at 4M tokens nothing more; its translated table did not move corpus NLL either. Does it pay once the student is larger or has read more?
- A wider, sparser core wins at an equal parameter budget where neurons are short. Does it hold on the record configurations, at scale, and with a mask that moves (pruning and regrowing) below 10% density?
- Reading lets a small student answer about a synthetic world in other words. Does it let a distilled student answer about real text?
- A vault beside the table added nothing in 2,000 steps of distillation. Does it over longer runs, or on text whose earlier context recurs? And should its floor in the shared budget follow what it holds rather than a share of each tier?
