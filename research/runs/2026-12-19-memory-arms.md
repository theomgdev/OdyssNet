# Memory arms on the GPU: table, no table, table + vault, tiered table

**English** | [Türkçe](2026-12-19-memory-arms_TR.md)

December 19, 2026 · OdyssNet 4.5.0, fixes in 4.5.1 · `examples/advanced/experiment_distill.py`

## Why this run

The [first LLM run](2026-12-19-qwen3.5-distillation.md) left three things unmeasured: what the table adds on real text, whether the table keeps its value when it streams from RAM and disk on a GPU, and what a StateVault beside the table adds under the shared budget built in 4.5.0. This run answers them on the same teacher pass.

## Setup

Everything as in the first run: RTX 3060 Ti 8 GB, the same Qwen3.5-0.8B teacher cache over 4M wikisent2 tokens, the 18M-parameter student, 2,000 steps of batch 32 x 64, evaluation every 500 steps. Each arm has its own `--out` and starts from a copy of the table as harvested (`--table-from` the pristine copy), so no arm trains another's rows.

| arm | flags | memory placement |
| :--- | :--- | :--- |
| A | (none) | table entirely in L1 (8,388,608 rows, 2.03 GiB) |
| B | `--table off` | no table |
| C | `--vault on --rebalance-every 250` | table in L1; vault 14,494 states in L1 (0.06 GiB), 115,954 in L2 (0.50 GiB) |
| D | `--reserve-vram 5.77G --ram-fraction 0.0122` | table 18% L1, 23% L2, 59% L3 |
| D2 | `--reserve-vram 5.62G --ram-fraction 0.0132` | table 25% L1, 26% L2, 49% L3 |

C ran on 4.5.0 and again on 4.5.1 (C2) after the fix below. D was sized with `--mode plan`, which reads the free VRAM before the core and the CUDA context are up, so its split came out at 18/23/59 instead of a quarter each; D2 is calibrated from the free VRAM the training process sees (6.81 GiB).

## Results

Held-out metrics are the final evaluation (32,768 tokens). Tokens/s is the running average at step 2,000. Peak VRAM is `torch.cuda.max_memory_allocated`; GPU total is nvidia-smi's peak for the whole card, which includes about 490 MiB of other processes. RAM is the peak RSS.

| arm | KL | ppl | top-1 | tokens/s | peak VRAM | GPU total | RAM | disk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dec 19 run | 1.8536 | 52.88 | 0.4876 | 12,403 | | 4,605 MiB | 4.20 GB | 2.1 GB |
| A table | 1.8536 | 52.88 | 0.4876 | 12,678 | 3.00 GiB | 3,849 MiB | 4.26 GB | 2.2 GB |
| B no table | 2.6871 | 111.65 | 0.4122 | 16,147 | 0.96 GiB | 1,751 MiB | 1.92 GB | 69 MB |
| C table + vault (4.5.0) | 1.8439 | 52.49 | 0.4867 | 11,851 | 4.24 GiB | 7,628 MiB | 8.49 GB | 2.2 GB |
| C2 table + vault (4.5.1) | 1.8547 | 53.31 | 0.4863 | 11,893 | 3.07 GiB | 5,876 MiB | 6.89 GB | 2.2 GB |
| D tiered 18/23/59 | 1.8536 | 52.88 | 0.4876 | 12,612 | 1.34 GiB | 2,149 MiB | 5.07 GB | 2.2 GB |
| D2 tiered 25/26/49 | 1.8536 | 52.88 | 0.4876 | 12,563 | 1.49 GiB | 2,306 MiB | 5.30 GB | 2.2 GB |

Held-out KL at each evaluation:

| arm | 500 | 1,000 | 1,500 | 2,000 |
| :--- | ---: | ---: | ---: | ---: |
| Dec 19, A, D, D2 | 2.1309 | 2.0320 | 1.8744 | 1.8633 |
| B | 3.7319 | 3.1248 | 2.8551 | 2.7429 |
| C | 2.1337 | 2.0178 | 1.8867 | 1.8526 |
| C2 | 2.1300 | 2.0136 | 1.8864 | 1.8533 |

Table and vault at the end:

| arm | table rows L1 / L2 / L3 | lookups hit L1 / L2 / L3 | vault |
| :--- | :--- | :--- | :--- |
| A | 8,388,608 / 0 / 0 | 1.0 / 0 / 0 | |
| C | 7,449,156 / 929,164 / 10,288 | 1.0 / 0 / 0 | 10,695 states; 311 MB L1, 295 MB L2, 0 on disk |
| C2 | 7,459,174 / 929,162 / 272 | 1.0 / 0 / 0 | 10,356 states; 309 MB L1, 295 MB L2, 0 on disk |
| D | 1,499,141 / 1,928,650 / 4,960,817 | 0.766 / 0.173 / 0.061 | |
| D2 | 2,118,607 / 2,159,924 / 4,110,077 | 0.843 / 0.157 / 0.00001 | |

Rebalance in C, L1 then L2, table / vault: 1,899 / 245 MiB and 181 / 331 MiB at step 250; 1,847 / 297 MiB and 230 / 282 MiB at step 2,000, moving 4–18 MiB toward the vault each time. C2 followed the same path to 1,850 / 294 and 230 / 282.

## Observations

- **The table carries most of the result.** Without it held-out KL is 2.69 instead of 1.85, perplexity 111.6 instead of 52.9 and top-1 agreement 0.41 instead of 0.49. It costs 22% of the throughput (12.7k against 16.1k tokens/s) and 2 GiB of VRAM. Whether the rows carry the teacher's knowledge or its n-gram statistics is not separated by this run.
- **The run reproduces.** Arm A matches the December 19 run at every evaluation to four decimals, so 4.5.0 left the table-only path unchanged.
- **A tiered table trains exactly like one in VRAM.** D and D2 match A bit for bit at every evaluation, at 1% lower throughput and half the peak VRAM (1.49 GiB against 3.00). With half the rows in RAM or VRAM (D2), the disk tier served 0.001% of lookups; with 41% (D), 6.1%, at the same throughput. The disk tier is a memory-mapped file on a machine with 40 GB of free RAM, so its reads came from the OS page cache: a cold disk, and a table larger than RAM, are not measured.
- **A vault beside the table added nothing measurable in 2,000 steps.** C and C2 end at 1.844 and 1.855 against 1.854 for A. The two vault runs differ by 0.011, because recall makes the vault arm non-reproducible bit for bit, so the effect is inside its own spread. It costs 6% of the throughput. The vault held about 10,500 states.
- **Rebalance gives the vault far more than it holds.** 10,695 states take about 50 MB, and rebalance handed the vault 311 MB of VRAM and 295 MB of RAM. The 10% floor alone is 214 MiB of a 2.1 GiB L1, and the bytes nobody read are shared in the ratio of what each side won. The table rows it displaced were rows no lookup read, so here it cost nothing; on a card where the read rows do not fit, it would push them out of VRAM. Rebalance also only moves the bytes both hold, so with VRAM to spare it still sent 10,288 table rows to disk in C. Neither is changed in 4.5.1, because no run has shown a cost.
- **`resize` held two copies of the table's L1** (fixed in 4.5.1). Every rebalance allocated the new L1 while the old one was alive and staged both tiers whole through host memory. That made C's peak VRAM 4.24 GiB instead of about 3 and filled 7.6 GB of the card. A probe of eight rebalances on a 4M-row table showed the peak at 1.96 GiB, twice the 1.03 GiB L1, before the fix and 1.03–1.10 GiB after it. C2 peaks at 3.07 GiB and 5.9 GB on the card, and its RSS fell from 8.49 to 6.89 GB. The remaining 2.6 GB of RSS above A is not traced.
- **`stats()` reported `hit_l1` 0.9999998** for a table held entirely in L1 (fixed in 4.5.1).

## Fixed because of this run (4.5.1)

- `KnowledgeTable.place` drops the old tiers before it allocates the new ones and moves rows in chunks of 262,144, so a resize needs one L1 of VRAM and one chunk of host staging.
- `KnowledgeTable.stats` divides by the true number of lookups.
- Two tests, each failing before its fix: a CUDA resize stays under half an L1 above the table's footprint and keeps every row, and a table held in L1 reports hit rates of exactly 1, 0, 0. The suite is 615 tests, 4 + 1 of them on CUDA, all passing on the RTX 3060 Ti.

## Not measured by this run

- A cold disk tier, and a table larger than RAM.
- What a vault adds over longer runs, or on text whose earlier context recurs.
- Whether a smaller vault floor or a floor tied to what the vault holds changes anything when the table does not fit in VRAM.

## Reproduce

```bash
cd examples/advanced
R=runs/qwen     # the December 19 run directory
python experiment_distill.py --mode train --run $R --steps 2000 --eval-every 500 \
    --out runs/arm_A --table-from <pristine copy of $R/table>
# B: add --table off   C: --vault on --rebalance-every 250
# D: --reserve-vram 5.62G --ram-fraction 0.0132 (check with --mode plan; it reads
#    more free VRAM than training sees)
```
