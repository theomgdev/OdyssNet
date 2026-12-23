# OdyssNet: The Temporal Revolution

**OdyssNet is the proof that Time is the ultimate Hidden Layer.**

**English** | [Türkçe](README_TR.md)

[![CI](https://github.com/theomgdev/OdyssNet/actions/workflows/ci.yml/badge.svg)](https://github.com/theomgdev/OdyssNet/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![follows Keel](https://img.shields.io/badge/follows-Keel-1f6feb)](https://github.com/theomgdev/keel)

Traditional Deep Learning relies on **Spatial Depth** (layers stacked on top of each other) to solve complexity. OdyssNet discards this orthodoxy: **Temporal Depth** (chaos evolving over time) is a vastly more efficient substitute.

> **The Zero-Hidden Breakthrough**
>
> In 1969, Minsky & Papert proved that a neural network without hidden layers cannot solve non-linear problems like XOR.
> **OdyssNet has broken this limit.**
>
> By treating the network as a **Trainable Dynamic System**, OdyssNet solves non-linear problems (XOR, MNIST) using **0 Hidden Layers**. It replaces spatial neurons with temporal thinking steps.

OdyssNet achieves its efficiency through **Space-Time Trade-off**. Instead of adding thousands of new neurons (Space) to build depth, it executes existing neurons for more steps (Time). A single physical matrix is reused across temporal steps and folds tens of layers worth of computation into a microscopic parametric footprint. This proves that intelligence is a dynamic process, not a static structure.

> **WORLD RECORD: Parametric Intelligence Density**
>
> OdyssNet reaches **89.89% accuracy** on MNIST with **634 parameters**. That is 0.14% accuracy per parameter, in a model small enough to print on a business card.

## TL;DR

- OdyssNet replaces spatial depth with temporal depth: one recurrent core "thinks" for multiple steps instead of stacking hidden layers.
- That depth does not have to be backpropagated whole. Training on truncated windows, where the state crosses each boundary detached, still learns dependencies that reach back further than any single window — the core carries them forward through signals that have already been echoed and mixed. Long contexts are therefore reachable without a gradient graph spanning every timestep.
- Optional multi-head attention over the core's own state history, with a real KV cache, attached along time instead of between layers. Off by default.
- It solves non-linear tasks (XOR, MNIST) with **zero hidden layers** via trainable dynamics.
- Achieves **89.89% MNIST accuracy** with **634 parameters**, and **96.05%** on 7x7 MNIST with 4,669.
- It runs as a *hive*. Eight bodies run the same core with no contact between them (separate states, separate caches, separate forward passes) and share one pooled Hebbian trace. Each is shown one edge of a ring drawn fresh per episode; every body then recalls edges it never observed and composes chains up to four edges long, **1.000 against 0.125 chance**, with no gradient step at run time. Run apart, the same weights on the same inputs fall to chance.
- Demonstrates memory, rhythm, attractor stability, and transferable skills across tasks.
- On an 8 GB GPU an 18M-parameter core distils Qwen3.5-0.8B to a held-out KL of 2.62 with a knowledge table (2.74 without) and goes through SFT, DPO and GRPO. On text the teacher read, a table harvested from its states takes that KL to 1.86.
- Start with [examples](examples) for proofs, then use the library API in [odyssnet](odyssnet) for your own workloads.

---

## Key Features

*   **Space-Time Conversion:** Replaces millions of parameters with a few "Thinking Steps".
*   **Layerless Architecture:** A single $N \times N$ matrix. No hidden layers.
*   **Trainable Chaos:** Uses **StepNorm** and **Tanh** to tame chaotic signals.
*   **Temporal Attention (3.0):** Optional multi-head attention over the core's *own state history* (`attn_heads=4`). There are no layers to stack it between, so it attends along time. Modern KV caching throughout: grouped-query heads, RoPE, a sliding window, and a preallocated ring buffer for allocation-free decoding. Its output projection starts at zero, so switching it on changes nothing until training says otherwise.
*   **Sparse Core:** Optional connectivity (`density=0.25`): each neuron reaches a share of the others, so the same synapses can buy more neurons. Where a task is short of neurons that is the better buy: on 14×14 MNIST the synapses of 206 dense neurons, spread over 824 at 6.25%, gain 2.0pp at every one of 4 seeds.
*   **Heterogeneous Synaptic Plasticity:** Optional online Hebbian learning (`hebb_type='temporal'|'spatial'|'both'`, `hebb_res='neuron'|'global'`): the network accumulates correlations *per example* and learns *how fast to learn* via fully differentiable logit parameters (`t_hebb_factor`, `s_hebb_decay`, etc.). The plastic contribution is scaled by a zero-initialized gain, so switching it on changes nothing until training decides otherwise, which makes `hebb_type` an exact control. The trace is kept as the writes it is made of rather than as a matrix, so it costs `steps x batch x N` and never assembles one. Ablate it: measured, it helps on sequential tasks and hurts where attention already covers the same ground.
*   **Collective Memory Across Bodies:** The persistent Hebbian buffer holds the batch mean of the live traces and is handed back to every row on the next call, so a batch can be run as a *colony*: independent bodies with private inputs and outputs, one shared memory living on the core. What one body learns at run time (no gradient, no weight update) every other body can read, including a body built after the fact. Measured in `convergence_hive_mind.py`.
*   **Knowledge Tables and Distillation:** The core reasons; a table knows. Each token reads rows addressed by a hash of its last few tokens, so a chunk's rows are known before it runs and stream in from RAM or disk while the previous chunk computes, which lets the table outgrow VRAM. `odyssnet.distill` runs a teacher LLM (e.g. Qwen3.5-0.8B) once and trains the student from its predictions; folding the teacher's hidden states into those rows keeps a memory of what it read. See `docs/KNOWLEDGE.md`.
*   **One Memory Budget:** A knowledge table and a StateVault can run on one core together. `plan_memory` splits free VRAM, RAM and disk between them from one budget (the vault first, since its states cannot be prefetched), and `rebalance` moves bytes to whichever reads more per byte as training goes. Budgets are bytes or a share of the device (`vram='max'`, `vram='30%'`, `ram='50%'`, `disk='100G'`): given a share of the card, the table measures what the run needs after its first step and fills the rest itself, and a full vault overwrites its least useful states on disk instead of growing. Zero-config by default; every share, floor and ceiling can be set by hand.
*   **Memory That Crosses Teachers and Keeps What It Reads:** `StateTranslator.between` maps one teacher's table into another's basis from the rows both filled, with an affine map and a small net on top, so an 18M student distilled from Qwen3.5-0.8B reads a translated Qwen3.5-2B table with no retraining (KL 2.06 on text both teachers read, against 2.74 with no table; 8.14 untranslated); `vault.absorb` does the same for StateVault memories. `read_tokens` learns a text into a core's memory at inference time, with the weights frozen and no teacher: on a table that never read it, one read of 4,096 held-out tokens takes their NLL from 4.95 to 3.08, while unread text stays at 4.8, and `experiment_distill.py --mode chat` learns every message into memory before it replies. `MemoryPack` carries a table and a vault's states to another machine with their hasher, basis and a checksum per file, and folds them into the memory there.
*   **Alignment (SFT, DPO, GRPO):** `odyssnet.align` tunes a pretrained or distilled core on instruction data, preference pairs or a reward, with the distillation teacher available as the judge. Knowledge tables stay frozen while aligning, so behaviour changes and the facts do not.
*   **Skill Transfer via Transplantation:** Learned temporal skills can be transplanted across model sizes and re-used in new tasks.
*   **Living Dynamics:** Demonstrates **Willpower** (Latch), **Rhythm** (Stopwatch), and **Resonance** (Sine Wave).

## The Evidence: Zero-Hidden Benchmarks

We pushed OdyssNet to the theoretical limit: **Zero Hidden Neurons**.
In these tests, the Input Layer is directly connected to the Output Layer (and itself). There are no buffer layers.

| Task | Traditional Constraint | OdyssNet Solution | Result | Script |
| :--- | :--- | :--- | :--- | :--- |
| **Identity** | Trivial | **Atomic Unit** | Loss: 0.0 | `convergence_identity.py` |
| **XOR** | Needs Hidden Layer | **Chaos Gate** (Time-folded) | **Solved (3 Neurons)** | `convergence_gates.py` |
| **MNIST** | Needs Hidden Layer | **Zero-Hidden** | **Acc: 98.71%** | `convergence_mnist.py` |
| **MNIST (8k)**| Needs Hidden Layer | **Embedded Challenge** | **Acc: 93.71%** | `convergence_mnist_embed.py` |
| **MNIST (Record)**| Needs Hidden Layer | **634-Param Core + Attention** | **Acc: 89.89%** | `convergence_mnist_record.py` |
| **MNIST Reverse (Generation)** | Needs Decoder | **728-Param Generator** | **90.71% Compression** | `convergence_mnist_reverse_record.py` |
| **Sine Wave** | Needs Oscillator | **Programmable VCO** | **Perfect Sync** | `convergence_sine_wave.py` |
| **Latch** | Needs LSTM | **Attractor Basin** (Willpower) | **Infinite Hold** | `convergence_latch.py` |
| **Stopwatch**| Needs Clock | **Internal Rhythm** | **Error: 0** | `convergence_stopwatch.py` |
| **Detective**| Needs Memory | **Cognitive Silence** (Reasoning) | **Perfect Detect**| `convergence_detective_thinking.py` |
| **Skill Transfer**| Needs Re-Training | **Add -> Multiply Transplant** | **1.7x Lower Final Loss** | `convergence_skill_transfer.py` |
| **Hive Mind**| Needs Re-Training to Share | **Pooled Plastic Trace** (Collective Memory) | **1.000 on Facts No Body Saw** (chance 0.125) | `convergence_hive_mind.py` |
| **Knowledge Transfer** | Facts Must Live in Weights | **Harvested Teacher States** (knowledge table) | **79.5% on Facts It Never Trained On** (chance 0.5%) | `convergence_knowledge_transfer.py` |
| **Reading Recall** | Needs Fine-Tuning to Learn a Text | **Memory Written at Inference** (weights frozen) | **0.59 on the Sentence Read, 0.17-0.33 in Other Words** (chance 0.10) | `convergence_reading_recall.py` |
| **Alignment** | Needs a Separate Reward Model + PPO | **DPO / GRPO on the Same Core** | **93-94% Preferred Behaviour on Unseen Prompts** (base 47%) | `convergence_alignment.py` |
| **Image Diffusion** | Needs a UNet + VAE | **573k-Param Denoiser** (trajectory memory) | **~86% Class Fidelity in 15 min** | `experiment_diffusion.py` |

### The MNIST Zero-Hidden Miracle
Standard Neural Networks require **Hidden Layers** to solve MNIST or XOR. A direct connection (Linear Model) cannot capture the complexity and fails (stuck at ~92%).

OdyssNet solves full-scale MNIST (28x28) with **Zero Hidden Layers** (Direct Input-Output).
*   **Inputs:** 784
*   **Outputs:** 10
*   **Hidden Layers:** **0**
*   **Thinking Time:** 10 Steps

The input layer "talks to itself" for 10 steps. The chaotic feedback loops extract features (edges, loops) dynamically over time and do the work of spatial layers. This proves that **Temporal Depth can replace Spatial Depth**.

### One Memory, Many Bodies

Eight bodies share one 21,280-parameter core and touch nothing else: separate hidden states, separate attention caches, separate forward passes, private inputs and private outputs. Each is shown **one edge** of an 8-node ring drawn fresh every episode. Every private carrier is then wiped (state zeroed, attention cache reset), and each body is asked to walk the ring from a query symbol, one echo step per edge.

| 320 queries per column | hop 1 | hop 2 | hop 3 |
| :--- | :--- | :--- | :--- |
| **together**, one shared memory | **1.000** | **1.000** | **1.000** |
| apart, one body alone | 0.297 | 0.134 | 0.094 |
| together, memory blank | 0.147 | 0.141 | 0.112 |

Chance is 0.125. Hop 1 is an edge another body observed; hops 2 and 3 compose edges held by different bodies, which no body could answer from its own inputs. The ring exists only for that episode, so the answer cannot be in the weights, and nothing is trained at run time: the study pass runs under `torch.no_grad()`, so the write is the architecture's own plasticity.

The only thing between the bodies is the plastic trace they leave on the shared core, which the library pools as the batch mean. The controls say so from every side: move one body's edge and a *different* body's answer follows it (1.000) while that body run alone answers bit-identically; install another colony's memory and the answers follow *that* ring (1.000); run the bodies apart and pool the memories afterwards and the result matches the batched one to 3.0e-08; with `hebb_type=None` the whole thing sits at chance. Trained to seven hops instead of three, the same colony holds 1.000 through four edges and then falls away (0.884, 0.775, 0.228). One echo step walks one edge, so composition depth is temporal depth. Full protocol in **section M**.

---

## Installation & Usage

OdyssNet is designed as a modular PyTorch library.

### Installation

```bash
# Recommended: install in development mode
pip install -e .

# Or install all dependencies (including optional LLM/dev extras)
pip install -r requirements.txt
```

> **Note on CUDA:** The `requirements.txt` points to CUDA 11.8 compatible PyTorch. A newer GPU needs a newer build, installed manually (RTX 5000 series: CUDA 12.8 or later):
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`

### Quick Start

```python
import torch
from odyssnet import OdyssNet, OdyssNetTrainer, set_seed

# Reproducible results for all examples
set_seed(42)

# Initialize a Zero-Hidden Network
# 1 Input, 1 Output. 
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = OdyssNet(num_neurons=2, input_ids=[0], output_ids=[1], device=device)
trainer = OdyssNetTrainer(model, lr=1e-4, device=device)

# Train
inputs = torch.randn(100, 1)
trainer.fit(inputs, inputs, epochs=50)
```

#### Initialization Protocols

`weight_init=['quiet', 'resonant', 'quiet', 'zero']` is the default strategy: one entry each for encoder/decoder, core matrix, memory feedback, and gate parameters. A single string like `'resonant'` is expanded across the slots.

`activation=['none', 'tanh', 'tanh', 'none']` is the default activation layout. The first 3 entries map to encoder/decoder, core, and memory paths. The 4th slot is reserved for config symmetry.

`gate=None` resolves to the default gate layout `['none', 'none', 'identity']` (encoder/decoder off, core off, memory identity gate on). You can pass `gate='sigmoid'` to gate all branches, `['none', 'none', 'sigmoid']` for memory-only gating, or `['none', 'none', 'none']` to disable all gating.

*   **All Networks (Default Core):**
    *   Use `weight_init='resonant'` and `activation='tanh'`. The core starts at the Edge of Chaos (ρ(W) = 1.0), which keeps signal fidelity across temporal steps.
    *   Bipolar Rademacher skeleton + spectral normalization to ρ = 1.0.
*   **Alternative — Large Networks (>10 Neurons):**
    *   `weight_init='orthogonal'` remains a solid fallback for pure stability.
*   **Alternative — Tiny Networks (<10 Neurons, Logic Gates):**
    *   `weight_init='xavier_uniform'` with `activation='gelu'` if resonant convergence is too slow.
*   **Optional — Parametric Gating:**
    *   Use `gate='sigmoid'` for global gating, or branch-specific lists in `[encoder_decoder, core, memory]` order.
    *   Use `'none'` to disable a branch and `'identity'` for explicit identity gating with learnable parameters.

---

## Architecture Overview

### How It Works: Inside the Storm

OdyssNet is not a feed-forward mechanism; it is a **Resonant Chamber**.

### 1. The Pulse (Input) & The Sequence
In traditional AI, input is often a static snapshot. OdyssNet handles both **Pulses** and **Streams**.
*   **Pulse Mode:** An image hits at $t=0$. The network closes its eyes and processes the ripples (MNIST).
*   **Stream Mode:** Data applies sequentially. The network can "wait" and "think" between events (The Detective).

### 2. The Echo (Internal Loops)
The signal travels from every neuron to every other neuron ($N \times N$).
*   Input neurons effectively become **Hidden Neurons** instantly after the first step.
*   Information reverberates, splits, and collides. A pixel at the top-left interacts with a pixel at the bottom-right through direct connection or intermediate echoes.
*   **Holographic Processing:** The "cat-ness" of an image isn't stored in a specific layer; it emerges from the *interference pattern* of all signals colliding.

### 3. Time-Folding (Computation)
Here lies the magic of **Zero-Hidden** performance.
*   Step 1: Raw signals mix. (Equivalent to Layer 1 of MLP)
*   Step 2: Mixed signals mix again. (Equivalent to Layer 2)
*   Step 15: Highly abstract features emerge. (Equivalent to Layer 15)

By "thinking" for 15 steps, OdyssNet simulates a 15-layer deep network using **only one physical matrix**. It folds space into time.

### 4. Controlled Chaos (Attractors)
Uncontrolled feedback loops lead to explosion. OdyssNet engineers the chaos to form stable **Attractors**.
*   **StepNorm** acts as gravity and keeps energy bounded.
*   **Tanh** filters meaningful signals while maintaining signal symmetry.
*   **ChaosGrad Optimizer (default)**: OdyssNet's bespoke zero-config optimizer. Estimates the step scale online (D-adaptation class math), applies architecture-aware per-family policy, and protects chaotic dynamics with an anchored traction limit and a loss-spike brake. No learning rate required; pass an explicit `lr` for reproducible fixed-rate mode.
*   **Heterogeneous Synaptic Plasticity**: When `hebb_type` is set, correlations (temporal $h_t \otimes h_{t-1}$ or spatial $h_t \otimes h_t$) are accumulated each step and injected. Factors like `t_hebb_factor` are a global scalar or a per-neuron vector, both learnable, so the network discovers how plastic each pathway should be.
*   **The Latch Experiment** proved OdyssNet can create a stable attractor to hold a decision forever against noise.

### 5. Why Not RNN or LSTM?

While OdyssNet looks like a Recurrent Neural Network (RNN) on paper, its philosophy is fundamentally different.

| Feature | Standard RNN / LSTM | OdyssNet |
| :--- | :--- | :--- |
| **Input Flow** | Continuous Stream (e.g., words in a sentence) | **Single Pulse** (Impulse at $t=0$) |
| **Purpose** | Sequence Processing (Parsing) | **Deep Thinking** (Digestion) |
| **Connectivity** | Structured (Input Gate, Forget Gate, etc.) | **Raw Chaos** (Fully Connected $N \times N$) |
| **Dynamics** | Engineered to avoid fading (LSTM) | **Evolves** to find resonance (Chaos) |

*   **RNNs listen to the outside world.** They process a sequence of external inputs.
*   **OdyssNet listens to its inner voice.** It takes **one** look at the problem and then closes its eyes to "think" about it for 15 steps. It creates its own temporal depth.

### 6. Biological Realism: Living Intelligence
OdyssNet mimics the brain more closely than layered networks, in **behavior** as much as in structure:

*   **No Layers:** The brain doesn't have "Layer 1" and "Layer 2". It has regions of interconnected neurons. OdyssNet is a single region.
*   **Willpower (The Latch):** Unlike standard RNNs that fade, OdyssNet can lock onto a decision and hold it against entropy, displaying "Cognitive Persistence."
*   **Rhythm (The Stopwatch):** Without any external clock, OdyssNet experiences time subjectively, so it can count, wait and act at precise moments.
*   **Patience (The Detective):** It benefits from "Thinking Time." Just as humans need a moment to process complex logic, OdyssNet solves impossible problems when given a few steps of silence to digest potential solutions.

### 7. Implicit Attention (Temporal Resonance)
By default OdyssNet carries no history buffer at all. Instead of explicit $Q \times K$ matrices, it achieves attention through **Temporal Resonance**.

*   **Mechanism:** Information from the past is maintained as a standing wave or vibration in the hidden state.
*   **Detection:** When a related input arrives, it creates a constructive interference (resonance) with the specific wave holding relevant past information, forcing it to surface.
*   **Result:** The network "attends" to relevant past events without storing the entire history buffer. Time itself acts as the indexing mechanism.

### 8. Explicit Attention (Temporal Attention, 3.0)
Resonance is memory *without* an index. Version 3.0 adds the other kind as an option: `attn_heads=4` gives every thinking step a query over the states that came before it.

*   **Where it attaches:** There are no layers to stack attention between, so it runs along the only axis this architecture has: its own past. The result is added to the same pre-activation signal the recurrence and the input feed, and the step's activation and StepNorm bound it like everything else.
*   **Query length is always 1.** The core cannot be unrolled in parallel, so a forward pass is a sequence of single-query attentions, a transformer's decode phase and never its prefill. Every cached entry is already in the past and softmax over keys is order-blind, so no mask and no reordering are ever needed.
*   **A real KV cache:** grouped-query / multi-query heads, RoPE applied to each key when it is written, a sliding window, and two representations that are tested to produce identical numbers: a preallocated ring written in place for inference, a segmented graph cache for training.
*   **Free to try:** the output projection is zero-initialized and the module is built after the core, so an attention model and a plain one at the same seed start from the same $W$ and the same output. The ablation has one variable in it.
*   **Measure it:** `python -u examples/advanced/experiment_llm.py --mode sweep --sweep attn --minutes 3 --batch 128`, whose `off` arm builds no attention at all. Full mechanics, cost model and knobs: [docs/LIBRARY.md](docs/LIBRARY.md#temporal-attention-odyssnetcoreattention).

### Mathematical Model
The network state $h_t$ evolves as:

$$h_t = \text{StepNorm}(\text{Tanh}(h_{t-1} \cdot W + B + I_t))$$

With temporal attention enabled, one more term joins the same sum: a query over the cache $\mathcal{C}_t$ of previously written states:

$$h_t = \text{StepNorm}\Big(\text{Tanh}\big(h_{t-1} \cdot W + B + I_t + \text{Attn}(h_{t-1}, \mathcal{C}_t) \cdot W_o\big)\Big), \qquad W_o \big|_{t=0} = 0$$


## Experimental Findings

We conducted extensive tests to validate OdyssNet's core hypothesis: **Temporal Depth > Spatial Depth.**

### A. The Atomic Identity (Unit Test)
*   **Target:** $f(x) = x$. The network must act as a perfect wire.
*   **Architecture:** **2 Neurons** (1 Input, 1 Output). **0 Hidden Layers**. Total **4 Parameters**.
*   **Result:** **Loss: 0.000000**.
    <details>
    <summary>See Terminal Output</summary>

    ```text
    In:  1.0 -> Out:  0.9999
    In: -1.0 -> Out: -1.0000
    ```
    </details>
*   **Script:** `examples/convergence_identity.py`
*   **Insight:** Proves the basic signal transmission and `StepNorm` stability with the absolute minimum complexity.

### B. The Impossible XOR (The Chaos Gate)
*   **Target:** Solve the classic XOR problem ($[1,1]\to0$, $[1,0]\to1$, etc.) which implies non-linearity.
*   **Challenge:** Impossible for standard linear networks without hidden layers.
*   **Result:** **Solved (Loss 0.000000)**. OdyssNet bends space-time to separate the classes.
    <details>
    <summary>See Truth Table Verification</summary>

    ```text
      A      B |   XOR (Pred) | Logic
    ----------------------------------------
      -1.0   -1.0 |      -0.9998 | 0 (Target: 0) OK
      -1.0    1.0 |       0.9996 | 1 (Target: 1) OK
       1.0   -1.0 |       0.9997 | 1 (Target: 1) OK
       1.0    1.0 |      -1.0003 | 0 (Target: 0) OK
    ```
    </details>
*   **Architecture:** **3 Neurons** (2 Input, 1 Output). **0 Hidden Neurons**. Total **9 Parameters**.
*   **Thinking Time:** **5 Steps**.
*   **Script:** `examples/convergence_gates.py`
*   **Insight:** OdyssNet uses **Time as a Hidden Layer**. By folding the input over just 5 time steps, it creates a non-linear decision boundary in a single physical layer, proving that 3 chaos-coupled neurons can solve XOR.

### C. The MNIST Marathon (Visual Intelligence)
We tested OdyssNet's vision under four conditions: full scale, continuous regeneration, tiny, and downscaled.

#### 1. The Main Benchmark (Pure Zero-Hidden)
*   **Target:** Full 28x28 MNIST (784 Pixels).
*   **Architecture:** 794 Neurons (Input+Output). **0 Hidden Layers.**
*   **Result:** **98.71% Accuracy**.
    <details>
    <summary>See Training Log</summary>

    ```text
    Epoch 100: Loss 0.0064 | Test Acc 98.71% | FPS: 5617.4
    ```
    </details>
*   **Script:** `examples/convergence_mnist.py`
*   **Insight:** Standard linear models cap at 92%. OdyssNet achieves Deep Learning performance (98.71%) without Deep Learning layers, purely through **Temporal Depth**.

#### 2. The Phoenix Experiment (Continuous Regeneration)
*   **Hypothesis:** Can we reach 100% parameter efficiency by **reviving** dead synapses (random re-initialization) instead of just killing them?
*   **Result:** **98.70% Accuracy**.
*   **Observations:**
    *   Epoch 1: **24,705 connections** were deemed "useless" and reborn (3.90% of 633612 total).
    *   Epoch 100: Rebirth had settled to **11,122 revived** (1.76%).
    *   Accuracy climbed to **98.70%** during this continuous surgery.
    <details>
    <summary>See Regeneration Log</summary>

    ```text
    Epoch 1: Loss 0.1054 | Acc 91.91% | Revived: 24705/633612 (3.90%)
    Epoch 100: Loss 0.0047 | Acc 98.70% | Revived: 11122/633612 (1.76%)
    ```
    </details>
*   **Script:** `examples/advanced/convergence_mnist_revive.py`
*   **Insight:** Unlike standard pruning which shrinks capacity, OdyssNet can maintain full capacity by constantly recycling weak connections. This allows **Continuous Learning** without saturation, at 98.70% accuracy.

#### 3. The Tiny Challenge (Extreme Constraints)
*   **Target:** 7x7 Downscaled MNIST. (Less than an icon).
*   **Architecture:** **59 Neurons** total. 4,669 parameters: a 3,717-parameter core plus one attention head of width 4.
*   **Result:** **96.05% Accuracy**.
    <details>
    <summary>See Tiny Results</summary>

    ```text
    Epoch  23: Loss 0.0155 | Test Acc 96.05%
    Epoch 100: Loss 0.0155 | Test Acc 96.05%
    ```
    </details>
*   **Script:** `examples/advanced/convergence_mnist_tiny.py`
*   **Insight:** Even with parameter counts smaller than a bootloader, the system learns robust features. The run reaches 96.05% at epoch 23 and then holds it to the digit for the remaining 77 epochs, which is a fixed point rather than a noisy plateau.

#### 4. The Scaled Test (Medium Constraints)
*   **Target:** 14x14 Downscaled MNIST.
*   **Architecture:** ~42k Parameters.
*   **Result:** **98.01% Accuracy**.
    <details>
    <summary>See Scaled Results</summary>

    ```text
    Epoch 100: Loss 0.0127 | Test Acc 98.01%
    ```
    </details>
*   **Script:** `examples/advanced/convergence_mnist_scaled.py`

### D. The Embedded Challenge (8k Params)
*   **Target:** Full MNIST (784 Pixels) using decoupled projection.
*   **Architecture:** **10 Neurons** (Thinking Core). Total **~8k Parameters**.
*   **Strategy:** 784 Pixels $\to$ Project(10) $\to$ RNN(10) $\to$ Decode(10).
*   **Result:** **93.71% Accuracy**.
    <details>
    <summary>See Training Log</summary>

    ```text
    Projected Input: 784 -> 10
    Total Params: 8090
    Epoch 1: Loss 1.4060 | Test Acc 87.13%
    Epoch 100: Loss 0.7712 | Test Acc 93.71%
    ```
    </details>
*   **Script:** `examples/advanced/convergence_mnist_embed.py`
*   **Insight:** Proves that we don't need 784 active neurons to process 784 pixels. By using an **asymmetric vocab projection**, we can squeeze the visual information into a tiny "Thinking Core" of just 10 neurons, which then solves the classification through temporal resonance. This is 10x more parameter-efficient than standard models.

### E. The Parameter Record (Elite Intelligence Density)
*   **Target:** Solve MNIST at the smallest parameter budget that still reaches 90%.
*   **The Setup:**
    *   **Architecture:** 10 core neurons with 4 temporal attention heads.
    *   **Strategy:** 16 spiral patches of 7x7 pixels, one per thinking step.
    *   **Projections:** A 4-neuron input embedding and a 10-class output decoder.
    *   **Total Parameters:** **634** (430 core, 204 attention).
*   **Result:** **Acc: 89.89%** after 100 epochs, peaking at **90.91%** (epoch 68).
    <details>
    <summary>See the "Parametric Efficiency" Log</summary>

    ```text
    Epoch    1/100 | Loss 1.2036 | Acc 86.04%
    Epoch   10/100 | Loss 0.9356 | Acc 90.23%
    Epoch   68/100 | Loss 0.9045 | Acc 90.91%
    Epoch  100/100 | Loss 0.9052 | Acc 89.89%
    ```
    </details>
*   **Script:** `examples/advanced/convergence_mnist_record.py`
*   **Insight:** 0.14% accuracy per parameter. High-level intelligence compressed into a microscopic parametric space by spending temporal thinking steps instead of parameters, and the closest thing to **Entropic Compression Limits** in modern AI. The attention branch costs 204 of the 634 parameters and is what carries an early patch to a later one; a controlled two-seed comparison put it ahead of Hebbian plasticity on this task.

### F. The Inverse Generator (728-Param Image Synthesis)
*   **Target:** REVERSE the MNIST task: generate 28×28 images from digit labels (0-9).
*   **Direction:** Digit (Scalar) → Image (784 Pixels).
*   **The Setup:**
    *   **Architecture:** OdyssNet with 12 neurons (2 input, 6 output, 4 hidden).
    *   **Strategy:** 5 warmup steps + 16 output steps = 21 total thinking steps.
    *   **Patches:** 16 patches (7×7 each) tiled into a 28×28 grid.
    *   **Total Parameters:** **728** (a 484-parameter core plus 4 temporal attention heads).
    *   **Compression:** 10×784 = 7,840 values vs. 728 parameters = **≈90.71% Neural Compression** (parameters are ≈9.29% of the baseline).
*   **Result:** Legible reconstruction of all ten digits, final loss **0.6522** after 100 epochs.
    <details>
    <summary>See Generated Images (Training Progression)</summary>

    ![MNIST Reverse Generation](img/convergence_mnist_reverse_record_summary.png)

    The network successfully learned to map each scalar input (0.0, 0.1, ..., 0.9) to its corresponding digit's visual pattern. Output shows all 10 digits cleanly reconstructed from the learned dynamics.
    </details>
*   **Script:** `examples/advanced/convergence_mnist_reverse_record.py`
*   **Insight:** Proves that OdyssNet can solve **bidirectional mappings**. Generation is the case temporal attention was built for: every patch has to agree with the ones already drawn, and the only record of those is the core's own state history. Together, the 634-parameter classifier and this 728-parameter generator form a **complete bidirectional MNIST model in under 1,400 parameters**.

### G. The Sine Wave Generator (Dynamic Resonance)
*   **Target:** Generate a sine wave where the frequency is controlled by a single input value at $t=0$.
*   **Challenge:** The network must act as a **Voltage Controlled Oscillator (VCO)**. It must transform a static magnitude into a dynamic temporal period.
*   **Result:** **Perfect Oscillation**. The network generates smooth sine waves for 30+ steps.
    <details>
    <summary>See the Frequency Control in Action</summary>

    ```text
    Frequency 0.15 (Slow Wave):
      t=1:  Target 0.1494 | OdyssNet 0.3560
      t=6:  Target 0.7833 | OdyssNet 0.7703
      t=11: Target 0.9969 | OdyssNet 0.9914
      t=16: Target 0.6755 | OdyssNet 0.6797
      t=21: Target -0.0084 | OdyssNet 0.0087
      t=26: Target -0.6878 | OdyssNet -0.6733

    Frequency 0.45 (Fast Wave):
      t=1:  Target 0.4350 | OdyssNet 0.1842
      t=26: Target -0.7620 | OdyssNet -0.7556
    ```
    </details>
*   **Script:** `examples/advanced/convergence_sine_wave.py`
*   **Insight:** OdyssNet is a **Programmable Oscillator**. This confirms it can generate infinite unique temporal trajectories from a single seed.

### H. The Delayed Adder (Memory & Logic)
*   **Target:** Input A ($t=2$), Input B ($t=8$). Output A+B ($t=14$).
*   **Challenge:** OdyssNet must "remember" A for 6 steps, ignore the silence, receive B, and compute the sum.
*   **Result:** **MSE Loss: ~0.01**.
    <details>
    <summary>See "Mental Math" Results</summary>

    ```text
    -0.3 + 0.1 = -0.20 | OdyssNet: -0.2040 (Diff: 0.0040)
     0.5 + 0.2 =  0.70 | OdyssNet:  0.6526 (Diff: 0.0474)
     0.1 + -0.1 = 0.00 | OdyssNet:  0.0101 (Diff: 0.0101)
    -0.4 + -0.4 = -0.80 | OdyssNet: -0.8082 (Diff: 0.0082)
    ```
    </details>
*   **Script:** `examples/advanced/convergence_adder.py`
*   **Insight:** Validates **Short-Term Memory**. The network holds variable $A$ in its chaotic state, waits for $B$, and performs non-linear integration (approximate arithmetic) to output the sum. This demonstrates OdyssNet's ability to process **Video-like** data streams. Similar to "Mental Math".

### I. The Latch (Willpower)
*   **Target:** Wait for a trigger pulse. Once received, switch output to ON and **hold it forever**.
*   **Challenge:** Standard RNNs fade to zero. OdyssNet must trap the energy in a stable attractor.
*   **Result:** **Perfect Stability**. Once triggered, the decision is maintained indefinitely.
    <details>
    <summary>See the "Willpower" Log</summary>

    ```text
    Trigger sent at t=5
    t=04 | Out: -0.8797 | OFF 🔴
    t=05 | Out: -0.7439 | OFF ⚡ TRIGGER!
    t=06 | Out: 0.8076 | ON  🟢
    ...
    t=19 | Out: 0.9020 | ON  🟢
    ...
    t=30 | Out: 0.9716 | ON  🟢 (stable plateau reached)
    ```
    </details>
*   **Script:** `examples/advanced/convergence_latch.py`
*   **Insight:** Demonstrates **Decision Maintaining**. OdyssNet can make a choice and stick to it, resisting decay.

### J. The Stopwatch (Internal Clock)
*   **Target:** "Wait for X steps, then fire." (No input during waiting).
*   **Challenge:** The network must count time internally without any external clock.
*   **Result:** **MSE Loss: ~0.01**. Precision timing achieved.
    <details>
    <summary>See "Rhythm" Output</summary>

    ```text
    Target Timer: 10 steps (Input val: 0.50)
    t=09 | Out: 0.4437 ████
    t=10 | Out: 0.9245 █████████ 🎯 TARGET
    t=11 | Out: 0.6489 ██████
    Result: Peak at t=10 (Error: 0)

    Target Timer: 20 steps (Input val: 1.00)
    t=19 | Out: 0.3991 ███
    t=20 | Out: 0.9087 █████████ 🎯 TARGET
    t=21 | Out: 0.6297 ██████
    Result: Peak at t=20 (Error: 0)
    ```
    </details>
*   **Script:** `examples/advanced/convergence_stopwatch.py`
*   **Insight:** Demonstrates **Rhythm & Time Perception**. OdyssNet doesn't just process data; it *experiences* time.

### K. The Thinking Detective (Context & Reasoning)
*   **Target:** Watch a stream of binary data. Fire alarm **ONLY** when `1-1` pattern occurs.
*   **Crucial Twist:** We gave the network 3 steps of "Silence" between bits to **Think**.
*   **Result:** **Perfect Detection**.
    <details>
    <summary>See the "Aha!" Moment (Thinking Steps)</summary>

    ```text
    Time  | Input | Output   | Status
    ----------------------------------------
    8     | 0     | -0.0680  |
    12    | 1     | -0.9009  |
    16    | 1     | -0.0650  | SHOULD FIRE
    17    | .     | 0.8835 🚨 | (Thinking...)
    18    | .     | 0.9051 🚨 | (Thinking...)
    19    | .     | 0.8961 🚨 | (Thinking...)
    ```
    </details>
*   **Script:** `examples/advanced/convergence_detective_thinking.py`
*   **Insight:** Proves that **Intelligence requires Time**. When allowed to "digest" information during silent steps, OdyssNet solves complex temporal logic (XOR over Time) that purely reactive networks cannot. This is the foundation for our LLM approach.

### L. Skill Transfer (Add -> Multiply Transplant)
*   **Target:** Teach a small OdyssNet to add two delayed pulses, transplant learned weights into a larger OdyssNet, then train both transplanted and scratch models on multiplication.
*   **Challenge:** Verify whether learned temporal arithmetic priors can accelerate learning of a structurally related but harder task.
*   **Result:** **Clear transfer win** in a controlled head-to-head run. The transplanted model reaches a loss the scratch model never reaches at all.
    <details>
    <summary>See Transfer vs Scratch Log</summary>

    ```text
    Small ADD final loss: 0.073182
    Transplant copied: 3448/51796 (6.7%)
    MULTIPLY final loss | transplanted=0.016486 | scratch=0.028157
    First epoch loss<=0.020 | transplanted=194 | scratch=never
    Test MAE | transplanted=0.196066 | scratch=0.203422
    ```
    </details>
*   **Script:** `examples/advanced/convergence_skill_transfer.py`
*   **Insight:** OdyssNet carries internal skill structure across sizes and tasks. Only 6.7% of the larger model's parameters come from the donor, and that fraction is enough to change where training ends up. This is a concrete step toward compositional learning.

### M. The Hive Mind (One Memory, Many Bodies)
*   **Target:** Eight bodies share one 21,280-parameter core. Each is shown **one edge** of an 8-symbol ring drawn fresh every episode, and nothing else. Every hidden state and attention cache is then wiped, and each body is asked to walk the ring from a query symbol, one echo step per edge.
*   **Challenge:** After the wipe no body holds anything privately. Bodies never touch: separate states, separate caches, separate forward passes, private inputs and outputs. Anything a body answers beyond its own edge had to arrive through the plastic trace the colony leaves on the shared core, which the library pools as the batch mean and hands back to every body on the next call.
*   **Result:** **Perfect recall of edges no body observed, and perfect composition of edges held by different bodies.** Run apart, on the same weights with the same inputs, all of it collapses to chance.
    <details>
    <summary>See the Colony vs. the Lone Bee</summary>

    ```text
                                     hop 0     hop 1     hop 2     hop 3
      together (one memory)          1.000     1.000     1.000     1.000
      apart (one bee alone)          1.000     0.297     0.134     0.094
      together, memory blank         1.000     0.147     0.141     0.112
      (chance 0.125; hop 1 is another bee's edge, hop 2 needs two bees' edges)

    One bee's edge is moved:
      a different bee's answer follows the change   1.000
      that bee, run alone, answers identically      1.000
    Another colony's memory installed:
      answers match the installed ring              1.000
      answers match the ring we asked about         0.147
    Bees run together, or run apart and pooled afterwards:
      largest difference in the memory              2.980e-08 (scale 3.173e-01)
    A bee built after the foraging, never run before:
      hop 1 on the colony's memory                  1.000
    hebb_type=None, together, hop 1                 0.125 (chance)

    the ring        1 -> 6 -> 7 -> 3 -> 5 -> 2 -> 0 -> 4 -> 1
    bee 7 was shown  4 -> 1, and nothing else
    asked to walk from 7: 7 -> 3 -> 5 -> 2   (the ring says 7 -> 3 -> 5 -> 2)
    ```
    </details>
*   **Script:** `examples/advanced/convergence_hive_mind.py`
*   **Mechanism:** `hebb_type='temporal'`, measured against the alternatives on the same protocol (1,000 steps, CPU). An edge is directed and so is `h_prev` paired with `h_t`; `h_t` paired with itself is not, and `hebb_type='spatial'` alone never leaves chance (0.169 at hop 1). Attention is not a channel here (the cache is per body and is wiped before the query), and the colony measures identically with it off.

    | | hop 1 | hop 2 | hop 3 |
    | :--- | :--- | :--- | :--- |
    | `'temporal'` (shipped), seeds 42, 7 and 123 | 1.000 | 1.000 | 1.000 |
    | `'temporal'`, attention off | 1.000 | 1.000 | 1.000 |
    | `'both'`, seed 42 / seed 7 | 1.000 | 1.000 | 1.000 / 0.200 |
    | `'spatial'` | 0.169 | 0.134 | 0.122 |
    | `None` | 0.125 | — | — |

*   **Insight:** A **collective mind, not a shared checkpoint**. What one body learns at run time (no gradient step, no weight update, on a ring that exists only for this episode) every other body can read, including a body that did not exist while the colony was foraging. Only the *reading* is trained: the study pass runs under `torch.no_grad()`, so the write is the architecture's own plasticity. And because one echo step walks one edge, composition depth is temporal depth: trained to seven hops the same colony holds 1.000 through four edges, then 0.884, 0.775, 0.228.

### N. Image Diffusion (573k Params, No UNet, No VAE)
*   **Target:** Class-conditional MNIST generation by denoising diffusion.
*   **Direction:** Noise + class + clock -> 28x28 image, over 16 denoising steps.
*   **The Setup:**
    *   **Architecture:** OdyssNet with 512 neurons (192 in, 192 out, 128 hidden).
    *   **Strategy:** 16 denoising frames x 4 echo steps = 64 thinking steps, run as **one differentiable forward pass**, so hidden state, attention cache and plastic trace all cross every denoising step.
    *   **No VAE:** `vocab_mode='continuous'` makes the model's own projections the encoder and decoder. Every learned parameter is inside OdyssNet.
    *   **Total Parameters:** **573,376**, against Stable Diffusion's ~860M-parameter UNet.
*   **Result:** **91.2% conditioning fidelity** re-scored with `--mode eval` after 15 minutes on an RTX 3060 Ti, val x0-MSE 0.0800, which is 8.6% of the do-nothing predictor. Sampling is stochastic, so the figure moves: 90.8%–92.8% across sampling batch sizes 10 to 100.
    <details>
    <summary>See Generated Images (10 samples per class)</summary>

    ![OdyssNet Diffusion samples](img/experiment_diffusion_summary.png)

    Each column is one class, each row an independent sample. Guidance scale 2.0, DDIM, 16 steps.
    </details>
*   **Mechanism:** measured against a matched memoryless control: the same frames, targets and gradient budget, issued as separate calls so the denoiser starts each frame with nothing, which is what a UNet sampler does.

    | 3 min per arm, seed 54321 | val MSE | fidelity | Frechet | params |
    | :--- | :--- | :--- | :--- | :--- |
    | **trajectory (default)** | **0.0967** | **83.6%** | 19.92 | **573,376** |
    | 4 attention heads | 0.1250 | 83.0% | 30.42 | 901,184 |
    | shared-epsilon trajectory | 0.1762 | 83.4% | **18.91** | 573,376 |
    | memoryless control | 0.3054 | 10.4% | 152.32 | 573,376 |

    The shared-epsilon row is a caution, not a settled result: deriving every frame from one epsilon lets the model learn an inversion rather than a denoiser, which the iid grid catches (0.1762 against 0.0967), but its sample penalty appeared at seed 42 and vanished at this one (83.4% against 83.6%). `--traj-noise iid` is the default because it has never been worse on the sample columns.

*   **The walk is a dial:** on a fixed grid it is not one, because the weights are fitted to a single cadence, and fidelity falls from 97.2% at 6 steps to 68.8% at 64. Drawing the step count per batch (`--k-range`, default 12–20) cuts that spread from 42.8 points to 14.8 on one seed and 45.4 to 10.4 on another, while holding the Frechet distance flat. Trained over 12–20, it holds at K=4 and K=64 either side: what it learns is that the cadence is a quantity to read, not the range it saw. Drawing the thinking depth as well (`--e-range`, default 2–6) does the same for the echo axis, cutting its spread from 10.2 to 5.8 and 6.2 to 2.6, and it flattens the step-count axis too, so the two are not independent knobs. See `--mode flex`.
*   **The path between noise and image is a table:** every sampler and target reads the schedule through `alpha_bar` and `sigma`, so the rectified-flow straight path is a change of table and nothing else; `_step_euler` was already flow-matching Euler in other coordinates. `--interpolant rf` is the default on CIFAR-10 evidence: the same conditioning fidelity as cosine with a better Frechet distance at both seeds. MNIST could not tell the two apart, which is its own result about which benchmark answers which question.

*   **Script:** `examples/advanced/experiment_diffusion.py`
*   **Insight:** Diffusion is a loop over time and OdyssNet is a network whose depth *is* time, so the denoising trajectory and the thinking trajectory are the same object, and carrying it takes conditioning fidelity from chance to 83.6% against a memoryless denoiser at identical parameter count. The example also shows what the architecture **cannot** do: the output is a rank-`n_out` view of the image, so predicting epsilon is impossible by construction: white noise is full rank, and a measured 0.791 sits at the 0.755 floor that rank implies. Predicting x0 costs 3.4% of variance instead and cuts the loss eightfold. And at fixed compute `K*E`, spending it on echo depth rather than denoising steps takes fidelity from 73.0% to **95.0%**, a question only an architecture whose depth is time can ask.

### O. Knowledge Transfer (Distilled States)
*   **Target:** Recall facts the student never trained on, from a teacher's states alone.
*   **The Setup:** 400 subjects x 8 relations -> 200 objects, written as sentences. An oracle teacher reads every sentence; the student distils from sentences about subjects 0-199 only and is asked about 200-399.
*   **Result (CPU, 400 steps):**

    | arm | params | seen subjects | held-out subjects |
    | :--- | :--- | :--- | :--- |
    | core | 43,312 | 1.1% | 0.3% |
    | core + table trained from zero | 43,312 | 99.1% | 0.1% |
    | **core + harvested table** | **43,312** | **99.5%** | **79.5%** |
    | core, 5x wider | 222,400 | 1.8% | 0.3% |

*   **Script:** `examples/advanced/convergence_knowledge_transfer.py`
*   **Insight:** The held-out facts are nowhere in the student's training text. They reach it because `run_teacher` folded the teacher's hidden states into the table rows those contexts address, and the core only had to learn to *read* rows. Knowledge and reasoning come apart: the table can grow on disk while the core stays small. The probe's facts are addressable by a two-token context; section Q is the first measurement with a real LLM.

### P. Alignment (DPO and GRPO)
*   **Target:** Move a model's behaviour toward what is preferred, on prompts it never saw.
*   **The Setup:** A base model is fine-tuned to answer `? a b c` by copying (`a b c .`) or reversing (`c b a .`) about equally. It is then told reversing is better on 700 prompts, by preference pairs (DPO) or a reward (GRPO), and sampled on 200 prompts seen in no stage.
*   **Result (CPU, 128 neurons):**

    | arm | reverse | copy | neither |
    | :--- | :--- | :--- | :--- |
    | SFT base | 46.9% | 46.6% | 6.5% |
    | **DPO** | **93.4%** | 0.1% | 6.6% |
    | DPO without the NLL term | 3.8% | 0.0% | 96.2% |
    | **GRPO** (reward = reversed) | **94.1%** | 1.8% | 4.2% |

*   **Script:** `examples/advanced/convergence_alignment.py`
*   **Insight:** Both methods change a behaviour, not a lookup: the preference reaches prompts that never appeared. Chosen and rejected answers here share every token, so pure DPO widens their gap by making both unlikely and the model stops answering; keeping the chosen answer's NLL (`sft_weight=1.0`, the trainer's default) prevents it. Sampling carries the state token to token and matches one-pass scoring exactly, so GRPO is on-policy as written.

### Q. First LLM Distillation (Qwen3.5-0.8B on an 8 GB GPU)
*   **Target:** Carry a real LLM into a small stateful core: the core reasons, a table holds what the teacher knows.
*   **The Setup:** Qwen/Qwen3.5-0.8B reads 4M tokens of wikisent2 once and folds its hidden states into an 8M-row knowledge table (2.03 GB, entirely in VRAM on this card). An 18M-parameter student distils from the teacher's cached top-k logits for 2,000 steps (batch 32 x 64), then is aligned with SFT (ultrachat_200k), DPO (ultrafeedback_binarized) and GRPO with the teacher as the judge. One RTX 3060 Ti (8 GB).
*   **Result:**

    | stage | measure | before | after |
    | :--- | :--- | :--- | :--- |
    | teach (4M tokens) | time, VRAM peak | | 19.1 min, 7.9 GB |
    | distill (2,000 steps) | KD loss | 9.77 | 2.63 (4.10 by step 60) |
    | SFT (1,000 steps) | held-out answer NLL | 6.80 | 4.64 |
    | DPO (500 steps) | preference accuracy | 0.50 | 0.55 |
    | GRPO (60 steps) | teacher log-prob of the answers | -14.4 | -8.0 |

    Distillation ran at 12-15k tokens/s with a 4.6 GB VRAM peak. Held-out KL / perplexity / top-1 agreement after 2,000 steps, on the 262,144-token tail, by the table the student reads:

    | table | KL / ppl / top-1 |
    | :--- | :--- |
    | harvested from the whole corpus, tail included (the run above) | 1.86 / 58.0 / 0.48 |
    | harvested from the training text only | 3.65 / 304.4 / 0.31 |
    | **rows trained from zero** (`--mode teach`'s default) | **2.62 / 112.2 / 0.42** |
    | none | 2.74 / 127.1 / 0.40 |
*   **Script:** `examples/advanced/experiment_distill.py`
*   **Insight:** The whole chain (teach, distill, SFT, DPO, GRPO) runs end to end on a consumer card. A harvested table is a memory of what the teacher read: on the tail it had read, the student picks the teacher's top token about half the time. A harvest of the training text alone teaches the student to trust rows that new text finds written by other contexts, which is worse than no table; on text nobody read, rows trained from zero are the best table, a small n-gram model. At this size the student's text is fluent but carries little meaning. GRPO's KL to the starting model grows fast at the default `--beta`; raise it for longer runs. The full account is in [research/](research/README.md).

### R. Reading Recall (Learning a Text at Inference Time)
*   **Target:** Answer questions about a text read at inference time, with the weights frozen.
*   **The Setup:** Every episode draws a new world of 64 people with a birthplace and an employer, so no fact can sit in the weights. The student reads one bio sentence per fact through `read_tokens`: the table rows the text addresses take one step on its next-token loss, and the vault commits the core's state after every token. The state is then wiped and each fact is asked three ways: the sentence read, cut before the value; another bio template; a question. The weights train over 600 worlds to answer from what was read; the test worlds hold 64 people never trained on.
*   **Result (CPU, 128 neurons, 44,672 parameters, seeds 42 / 123, chance 0.10):**

    | memory read into | the sentence read | another template | a question |
    | :--- | :--- | :--- | :--- |
    | nothing | 0.104 / 0.098 | 0.082 / 0.090 | 0.098 / 0.096 |
    | **table** | **0.594 / 0.592** | **0.275 / 0.166** | **0.330 / 0.225** |
    | vault | 0.096 / 0.109 | 0.082 / 0.082 | 0.096 / 0.113 |
    | table and vault | 0.674 / 0.650 | 0.307 / 0.188 | 0.340 / 0.223 |

*   **Script:** `examples/advanced/convergence_reading_recall.py`
*   **Insight:** What a text leaves in the table can be reached in other words: a question shares one row with the bio, the one the person's name addresses, and that row carries the fact. The vault, found by state, stays at chance on its own, because a question's states do not resemble the bio's. The facts live in memory the text wrote; the weights only learned to read it.

---

## Vision: The Path to OdyssNet-1B
OdyssNet is a rebellion against the factory model of AI. We believe intelligence is not a mechanical stacking of layers, but an **organic reverberation of signals**.

If we can solve vision with Zero Hidden Layers by trading Space for Time, this approach could scale to language models.

*   **Hypothesis:** A 1B parameter model (OdyssNet-1B) could theoretically match the reasoning depth of much larger models (e.g., Llama-70B) by "thinking" for more steps.
*   **Goal:** Efficient, high-reasoning AI on consumer hardware (e.g., RTX 3060).
*   **New Evidence:** The Add -> Multiply transplant experiment shows reusable skills can survive scale changes and speed up new task acquisition, which opens a realistic AGI pathway.
*   **First LLM Run:** An 18M-parameter core with an 8M-row knowledge table distils Qwen3.5-0.8B on an 8 GB card and is then aligned with SFT, DPO and GRPO (section Q). The vision, the mission and every finding so far are collected in [research/](research/README.md).

> "We don't need petabytes of VRAM. We just need Time."

We have proven that a chaotic forest of neurons, given enough time to "think" and "breathe," can outperform massive industrial factories. By trading Space for Time, we find the Soul.

---

## Contributing

Want to add a new example or experiment? See [CONTRIBUTING.md](CONTRIBUTING.md) for standards and best practices. For the full library API reference, see [docs/LIBRARY.md](docs/LIBRARY.md). For why the project exists, see the [manifesto](research/MANIFESTO.md); for the vision and the findings to date, see [research/](research/README.md).

---

## Author

**Cahit Karahan**
*   Born: 12/02/1997, Ankara.
*   "The Architect of Chaos."

---

## LICENSE

MIT
