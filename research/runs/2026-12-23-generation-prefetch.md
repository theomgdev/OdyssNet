# Guessing the next token's rows during generation

**English** | [Türkçe](2026-12-23-generation-prefetch_TR.md)

December 23, 2026 · OdyssNet 4.8.0 with [`prefetch.patch`](2026-12-23-generation-prefetch/prefetch.patch)

## Why this run

While training, a chunk's table rows are known before it runs, so they stream in from disk during the previous chunk's compute. Generation knows a token's rows only once that token is sampled, so with the table on disk every token waits for its rows. Guessing the next token would let its rows load during the current token's forward.

## Setup

After each sampled token, a thread hashes the four tokens that most often follow it in the teacher cache (a bigram table counted once from the cache) and gathers their rows while the student reads the current token. If the next token is one of the four, it takes the gathered rows; the other guesses are cancelled. A guessed batch has the addresses a fresh gather would have, so generation does not change: a test compares every step's logits, greedy and sampled, against the same table held in RAM.

The student is arm E of [the 4.6.0 runs](2026-12-22-autopilot-translation-reading.md), 2,000 steps on the Dec 19 teacher pass, its trained 8M-row table entirely on the disk tier. 16 held-out prompts × 96 tokens, CPU (4 threads) and NVMe. "Cold" drops the table files from the page cache before every arm; arms are paired per prompt.

| sampling | ms/token, rows counted | ms/token, uncounted | 4 guesses | next token among the guesses |
| :--- | ---: | ---: | ---: | ---: |
| greedy | 4.88 | 4.09 | 4.06 | 75.9% |
| T 0.8, top-k 40 | 6.78 | 5.51 | 6.12 | 58.6% |
| T 1.0 | 6.23 | 4.85 | 4.85 | 33.9% |

Across three paired runs, the four guesses moved the time per token by −0.45 to +0.61 ms. With the files in the page cache they cost 0.09-0.18 ms per token. The bigram guesses predicted the student's sampled text better than the teacher's LM head mapped into the table's basis (top-4 61.2% against 56.3%, top-8 71.0% against 67.7%).

## What it shows

The guesses hide 16-43% of the wait for rows and cost about as much as they hide. Each guess pays a hash call (about 0.2 ms) and a gather's bookkeeping on the table's worker thread, both holding Python's GIL while the forward runs, and a cold row costs about 0.23 ms as a page fault on the memory-mapped file, which parallel threads did not make faster. Counting the rows that generation reads cost more than any guess saved: not counting them saved 0.8-1.4 ms per token.

## What changes

`Distiller.generate` reads rows without counting them, as `evaluate()` does (4.11.0). The guessing stays out, with its patch, against 4.8.0, kept beside this record.

## Not yet known

The GPU and a hard disk are not measured. The larger costs are elsewhere: the page fault per cold row and the hasher's fixed cost per call, together about a third of a CPU token.
