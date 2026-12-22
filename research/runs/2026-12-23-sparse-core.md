# A sparse chaos core

**English** | [Türkçe](2026-12-23-sparse-core_TR.md)

December 23, 2026 · OdyssNet 4.9.0 · [`2026-12-23-sparse-core.py`](2026-12-23-sparse-core.py)

## Why this run

A dense core pays N² synapses for N neurons, so at a fixed parameter budget its neuron count is the square root of the budget. A cortical neuron reaches a tiny share of the others. `OdyssNet(density=d)` keeps each off-diagonal synapse with probability d, so the same synapses can buy more neurons. The question is the primary metric's: capability per parameter.

## Setup

MNIST on the CPU, 4 threads, the zero-config `OdyssNetTrainer`, accuracy on the full 10k test set. Pixels are neurons, as in `examples/convergence_mnist.py`: 784 or 196 inputs, 10 outputs, and the rest hidden. At 28×28 a run trains on 3,000 images for 6 epochs at 10 thinking steps; at 14×14 on 20,000 images for 3 epochs at 15 steps.

The mask is drawn under a forked RNG, so a sparse core at a seed is the dense core with synapses removed, and the survivors are scaled by 1/√d, which keeps each neuron's summed input at dense variance. An absent synapse is held at zero by the three guards that hold the diagonal. Every line of the run is in [`2026-12-23-sparse-core.jsonl`](2026-12-23-sparse-core.jsonl).

## 1. Fewer synapses on the same neurons

794 neurons, 28×28:

| density | params | seed 42 | seed 123 | mean |
| :--- | ---: | ---: | ---: | ---: |
| dense | 633,612 | 92.21 | 91.14 | 91.67 |
| 0.5 | 319,341 | 91.91 | 90.88 | 91.39 |
| 0.25 | 161,187 | 91.66 | 91.51 | 91.59 |
| 0.125 | 82,671 | 91.19 | 91.24 | 91.22 |
| 0.0625 | 43,403 | 88.66 | 88.83 | 88.75 |
| 0.25, unscaled | 161,187 | 86.54 | 85.99 | 86.27 |
| 0.0625, unscaled | 43,403 | 84.44 | 84.88 | 84.66 |

Down to an eighth of the synapses the core loses 0.46pp, less than the 1.07pp between dense's own two seeds. At a sixteenth a fixed mask loses 2.9pp. Without the 1/√d scale the comparison measures the init instead: 5.3pp lost at a quarter.

## 2. The same synapses on more neurons

28×28, about 630k live synapses:

| neurons | density | params | 42 | 123 | 7 | 1 | mean | paired gain |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 794 | dense | 633,612 | 92.21 | 91.14 | 91.89 | 92.96 | 92.05 | |
| 1,588 | 0.25 | 637,503 | 92.34 | 92.13 | 91.97 | 92.86 | 92.33 | +0.28, 3 of 4 seeds |
| 3,176 | 0.0625 | 642,751 | 93.21 | 90.97 | 92.78 | 92.21 | 92.29 | +0.24, 2 of 4 |
| 1,588 | dense | 2,527,302 | 92.83 | 92.42 | | | 92.62 | +0.95 at 4.0× the params |

No measurable gain: on 3,000 images this task is not short of neurons.

14×14, 20,000 images, about 42k live synapses:

| neurons | density | params | 42 | 123 | 7 | 1 | mean | paired gain |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 206 | dense | 43,260 | 93.42 | 91.25 | 93.25 | 92.64 | 92.64 | |
| 412 | 0.25 | 44,332 | 93.79 | 93.92 | 94.10 | 95.14 | 94.24 | **+1.60, 4 of 4** |
| 824 | 0.0625 | 46,064 | 94.86 | 95.01 | 95.71 | 93.02 | 94.65 | **+2.01, 4 of 4** |
| 412 | dense | 171,186 | 95.46 | 94.74 | | | 95.10 | +2.77 at 3.96× the params |
| 824 | dense | 681,654 | 95.93 | 95.75 | | | 95.84 | +3.50 at 15.8× the params |

The live synapses are equal within 1% (42,230 to 42,562). The extra parameters, 2.5% and 6.5%, are mostly the four per-neuron vectors that grow with the neuron count. On seeds 42 and 123, 824 neurons at 6.25% recover 74% of what 824 dense neurons gain, with 6.8% of their parameters.

## Cost

Storage and the step's matmul stay dense, so 2N neurons at 25% cost 4 times the step's FLOPs and 4N at 6.25% cost 16 times. On 14×14 the three arms trained in about 10, 14 and 34 s, on a CPU shared with other jobs. Measured steps are kernel-launch-bound, so a sparse kernel has to be measured against the dense one before it is built.

## What it means

At an equal parameter budget a wider, sparser core is the better buy where the task is short of neurons, and neutral where it is not. That is the trade the primary metric asks about, and it is now one constructor argument. Not yet known: whether it holds on the record configurations and at scale, which takes a GPU; and whether a mask that moves, pruning weak synapses and regrowing others as SET and RigL do, holds accuracy at 5–10% density, where a fixed one loses 2.9pp. A sparse core cannot be plastic yet, because the Hebbian trace is dense.
