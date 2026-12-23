# OdyssNet Library Documentation

OdyssNet is a PyTorch-based library that implements **Zero-Hidden Layer** neural networks using **Temporal Depth**. By treating the neural network as a dynamic system that evolves over time, OdyssNet achieves deep learning capabilities without stacking spatial layers.

## Core Modules

The library is organized into six primary modules:
1.  **`odyssnet.core.network`**: The recurrent core architecture and update dynamics.
2.  **`odyssnet.training.trainer`**: Optimization engine built around **ChaosGrad** with bio-inspired regularization.
3.  **`odyssnet.utils`**: Data utilities, model persistence (`odyssstore`), and dynamic expansion (`neurogenesis`).
4.  **`odyssnet.state_memory`**: Optional tiered state memory: **StateVault** (content-addressable recall) and **knowledge tables** (context-addressed rows across VRAM, pinned host RAM and memory-mapped disk).
5.  **`odyssnet.distill`**: Distillation from a teacher LLM: top-k cache, state harvesting into a knowledge table, sparse KD training.
6.  **`odyssnet.align`**: Fine-tuning toward preferences: SFT, DPO and GRPO, with a teacher model as an optional judge.

---

## OdyssNet Model (`odyssnet.core.network`)

The `OdyssNet` class defines the structure and dynamics of the network. It is a single layer where every neuron is connected to every other neuron (including itself).

### Initialization

```python
from odyssnet import OdyssNet

model = OdyssNet(
    num_neurons=10, 
    input_ids=[0, 1], 
    output_ids=[9], 
    pulse_mode=True, 
    dropout_rate=0.0, 
    device='cuda',
    weight_init=['quiet', 'resonant', 'quiet', 'zero', 'quiet'],
    activation=['none', 'tanh', 'tanh', 'none'],
    gate=None,           # Default resolves to ['none', 'none', 'identity']
    vocab_size=None,     # Optional: Decouples input/output size from neurons
    vocab_mode='hybrid', # 'hybrid', 'discrete', or 'continuous'
    hebb_type=None,      # Toggle: None, 'temporal', 'spatial', or 'both'
    hebb_res='neuron',   # Plasticity resolution: 'global' or 'neuron'
    attn_heads=None,     # Temporal attention: None/0 builds nothing at all
    attn_kv_heads=1,     # Shared KV heads (1 = multi-query)
    attn_head_dim=None,  # None derives it from num_neurons / attn_heads
    attn_window=256,     # Cache entries a query can see
    attn_write='token',  # 'token' (one entry per input token) or 'step'
    attn_read='step',    # query every step, or only when a token arrives
    attn_rope=True,      # Rotary positions, applied when an entry is written
    attn_qk_norm=True,   # RMSNorm on queries and keys
    attn_dropout=0.0,    # Dropout on the attention weights
    density=None,        # Share of synapses that exist: None is a dense core
    debug=False,         # NaN/Inf diagnosis — raises RuntimeError at the first offending operation
)
```

**Parameters:**
*   `num_neurons` (int): Total number of neurons in the single layer (No hidden layers).
*   `input_ids` (list[int]): Indices of neurons that receive external input.
*   `output_ids` (list[int]): Indices of neurons whose state is read as output.
*   `pulse_mode` (bool): 
    *   `True`: Input is applied only at $t=0$ (Impulse).
    *   `False`: Input is applied continuously at every step (Stream).
*   `dropout_rate` (float): Probability of synaptic failure during training (Biological simulation).
*   `device` (str): 'cpu' or 'cuda'.
*   `weight_init` (str or list[str]): Weight initialization strategy. Default is `['quiet', 'resonant', 'quiet', 'zero', 'quiet']` for [Encoder/Decoder, Core, Memory, Gates, Attention]. Shorter lists are filled from the defaults, so a four-entry list written before 3.0 still means what it meant. Single string values are expanded intelligently. The attention entry covers the query/key/value projections only — the output projection is always zero (see **Temporal Attention**).
    *   `'resonant'` **(Default for Core)**: Edge-of-Chaos initialization with spectral radius ρ(W) = 1.0. Uses bipolar Rademacher (±1) skeleton + small Gaussian noise (std=0.02) + spectral normalization. Ensures signals neither explode nor vanish while maintaining excitatory/inhibitory balance.
    *   `'orthogonal'`: Orthogonal matrix initialization. Excellent stability for large networks.
    *   `'xavier_uniform'` / `'xavier_normal'`: Xavier-scaled initialization. Good for small logic networks.
    *   `'kaiming_uniform'` / `'kaiming_normal'`: Kaiming-scaled initialization. ReLU-oriented.
    *   `'quiet'`: Normal(0, 0.02). Small random initialization.
    *   `'micro_quiet'`: Normal(0, 1e-6). Near-zero initialization.
    *   `'sparse'`: 90% sparse with std=0.02.
    *   `'zero'`, `'one'`, `'classic'`: Special initialization cases.
*   `activation` (str or list[str]): Activation function. Default is `['none', 'tanh', 'tanh', 'none']` for [encoder_decoder, core, memory, gate_hint]. The 4th entry is reserved for config symmetry and doesn't affect gate behavior. Supported activations: `'tanh'`, `'relu'`, `'leaky_relu'`, `'sigmoid'`, `'gelu'`, `'gelu_tanh'`, `'silu'`, `'none'`, `'identity'`. Single string applies to core path; list format allows per-component control with 1-4 entries (missing entries filled from defaults).
*   `vocab_size` (int or list/tuple, optional): Size of the input/output vocabulary. 
    *   **Symmetric**: `vocab_size=50257` (GPT-2 style).
    *   **Asymmetric**: `vocab_size=[v_in, v_out]` (e.g., `[784, 10]` for MNIST to map 784 pixels to 10 classes).
    *   **Disable**: Use `-1` to disable one side (e.g., `[-1, 1000]` for direct neuron input but decoded output).
*   `vocab_mode` (str): Controls which input encoding layers are initialized (default: `'hybrid'`).
    *   `'hybrid'`: Initializes both Embedding (for integer/token inputs) and Linear Projection (for float inputs). Use when input type varies.
    *   `'discrete'`: Initializes only Embedding layer. Use for token-only inputs (e.g., NLP tasks). Saves VRAM.
    *   `'continuous'`: Initializes only Linear Projection. Use for float-only inputs (e.g., vision, audio). Saves VRAM.
*   `tie_embeddings` (bool): 
    *   If `True`, ties the input embedding weights to the output decoder weights, saving significant VRAM and parameter count (Symmetric `vocab_size` only). Default is `False`.
*   `hebb_type` (str or None): Controls the active mechanism for **Heterogeneous Synaptic Plasticity**. Default is `None` (plasticity disabled).
    *   `'temporal'`: STDP-style learning; correlates current state $h_t$ with previous state $h_{t-1}$.
    *   `'spatial'`: Co-activation learning (classic Hebbian); correlates current state $h_t$ with itself $h_t$ (neurons firing simultaneously).
    *   `'both'`: Combines both temporal and spatial mechanisms.
*   `hebb_res` (str): Controls the structural resolution of plasticity. Default is `'neuron'`.

    | `hebb_res` | Parameter Shape | Extra Params per Path | Mechanics |
    |---|---|---|---|
    | `"global"` | scalar `()` | +2 | Uniform plasticity — the whole network is equally plastic. |
    | `"neuron"` | vector `(N,)` | +2N | Per-neuron plasticity — each neuron learns its own adaptation rate. |

    *   For each active path (`t_` for temporal, `s_` for spatial), two learnable logit parameters are created according to the resolution:
        *   `t_hebb_factor` / `s_hebb_factor` (raw logit → `sigmoid` → learning rate ≈ 0.047 initially)
        *   `t_hebb_decay` / `s_hebb_decay` (raw logit → `sigmoid` → retention ≈ 0.90 initially)
    *   During each forward pass the model accumulates correlations (temporal $h_t \otimes h_{t-1}$ and/or spatial $h_t \otimes h_t$) and applies them to the effective weights.
    *   The Hebbian states are persisted across forward calls via registered buffers (`t_hebb_state_W`, `s_hebb_state_W`, etc.) and are cleared by `reset_state()`.
    *   Both factors and decays are fully differentiable — gradients flow into them via the recurrent computation so the network **learns how to learn** online.

#### How the plastic contribution reaches the recurrence

*   **Normalized, zero-initialized gain (`hebb_norm`, +N parameters).** The trace is RMS-normalized and scaled by a learnable gain before it is added to `W`. The factor decides *which* synapses are plastic, the gain decides *how much*. The gain starts at zero, so `hebb_type` is a one-variable switch: a plastic model and a plain one at the same seed share a core and agree exactly until training moves the gain.
*   **Differentiable correlation.** The correlation carries gradient; only the trace's own history is truncated (`local.detach()` in the update).
*   **Novelty gate.** A write is damped by `1 / (1 + rms(W_eff[j,:]))`, the presynaptic row it lands on — co-activation into an already-strong row says the weights fired the neuron, not that the pattern is new. Parameter-free and detached, so it opens no second-order path through `W`.
*   **Per-example trace.** The live trace is `(B, N, N)`; every example writes its own associations, so a batched forward computes the same function as the same examples run singly. The persistent buffer stays `(N, N)` and holds the batch mean, leaving checkpoints, neurogenesis padding and weight transplants untouched.
*   **Pooled across the batch, between calls.** The buffer is written at the end of a forward pass and read back at the start of the next one, expanded to every row. Within a call each example reads only what it wrote; across a call boundary all of them read the mean of what they all wrote.

**The trace is never assembled.** Every write is an outer product and the recurrence only ever asks the trace for `h @ L`, so the trace is kept as the `(B, N)` writes it is made of and contracted on demand — both the product and the row norms its RMSNorm needs. The persistent buffer is materialized once per call, already averaged over the batch. Memory is therefore `steps x B x N`, not `steps x B x N²`: at 1024 neurons, batch 8 and 96 echo steps the whole plastic path holds 109 MB.

Three properties keep it affordable. The history lives in a preallocated buffer and every contraction runs over all of it behind a mask, so every step has the same shapes and `torch.compile` can trace them. The read is recomputed in the backward pass rather than kept, which is sound because the history is immutable once written. And the novelty gate, being detached, is carried as running sums rather than read back out of the trace.

**Cost.** The step is bound by kernel launches rather than arithmetic, and the trace issues more of them than a plain step does. `torch.compile` closes most of that — 7.5x on the plastic path at 64 neurons over 16 steps, 4.4x at 512 over 96 — but the loop unrolls, so warmup grows with the step count and is minutes rather than seconds at 96. Plasticity remains the one term that scales with the batch.

**When to use it.** Plasticity earns its place where step *T* extends what step *T-1* built, and acts as overfit noise where each step handles an independent chunk. Temporal attention fills the same role on sequential classification and measured better there, so the two are alternatives more than complements. Ablate rather than assume — that is what the zero-initialized gain is for.

#### One memory across many bodies

Because the buffer pools the batch and is broadcast back, a batch can be read as a *colony*: independent bodies with private inputs, private outputs, their own hidden state and their own attention cache, sharing one core and one memory on it. Nothing else crosses between rows — the recurrence, the norm and the attention cache are per-row — so anything a body knows that its own inputs never contained came through the trace.

`examples/advanced/convergence_hive_mind.py` measures that. Eight bodies are each shown one edge of an 8-symbol ring, drawn fresh every episode; every hidden state and attention cache is then wiped, and each body is asked to walk from a query symbol, one edge per echo step. Only the reading is trained — the study pass runs under `torch.no_grad()`, so the write is the plasticity rule itself.

| 320 queries per column | hop 0 | hop 1 | hop 2 | hop 3 |
|---|---|---|---|---|
| together, one memory | 1.000 | **1.000** | **1.000** | **1.000** |
| apart, one bee alone | 1.000 | 0.297 | 0.134 | 0.094 |
| together, memory blank | 1.000 | 0.147 | 0.141 | 0.112 |

Chance is 0.125. Hop 1 is an edge another body observed; hops 2 and 3 compose edges held by different bodies. Running the colony as one batch and running each body separately then averaging the memories afterwards agree to 3.0e-08 on a memory of scale 0.317, so the batch axis is only the vectorized form of pooling that could equally be done across machines.

**Which mechanism carries it**, same protocol, 1,000 optimizer steps on CPU:

| | hop 1 | hop 2 | hop 3 |
|---|---|---|---|
| `hebb_type='temporal'` (shipped), seeds 42, 7 and 123 | 1.000 | 1.000 | 1.000 |
| `hebb_type='temporal'`, attention off | 1.000 | 1.000 | 1.000 |
| `hebb_type='both'`, seed 42 / seed 7 | 1.000 | 1.000 | 1.000 / 0.200 |
| `hebb_type='spatial'` | 0.169 | 0.134 | 0.122 |
| `hebb_type=None` | 0.125 | — | — |

An edge is directed and so is `h_prev ⊗ h_t`, which is why the temporal path carries the colony; `h_t ⊗ h_t` binds a state to itself, stores no direction, and alone never leaves chance. Carried alongside the temporal path it does not add to it — with `'both'` the deepest hop is a coin flip between runs (1.000 and 0.200 at two seeds) where temporal alone repeats 1.000 at three. Attention is not a channel on this task at all: the cache is per body and is wiped with the state before the query, and the colony measures the same with it off. `hebb_type=None` is the leak test — with no plastic trace there is no channel, and nothing above chance may appear.

**How deep it goes.** Trained to seven hops instead of three, the same colony holds 1.000 through hop 4, then 0.884, 0.775 and 0.228 — one echo step per edge, so this is the depth of composition the shared memory supports, not a property of the ring.

Two protocol properties transfer to any use of the buffer this way:

*   **Keep the write short.** A cold start makes the first state a near-one-hot of the injected pattern, so the temporal correlation written on the next step lands on that pattern's row. Longer study passes add correlations between dense states, which are common to every body and bury the addressed row. Two and three steps both hold on the ring task; a six-step write leaves single-edge recall standing (0.994) and takes the composition with it (hop 2: 0.503, hop 3: 0.194).
*   **Pass `current_state` explicitly when reading.** `forward` calls `reset_state` when the batch size differs from the stored state, and `reset_state` zeroes the Hebbian buffers. An evaluation pass at a different batch size — one body instead of eight — silently wipes the memory it was about to read unless the state is handed in.

*   `gate` (None, str, or list[str]): Optional parametric gating mechanism. Default is `None`, which resolves to `['none', 'none', 'identity']`.
    *   `None`: Default configuration with memory identity gate enabled, others disabled.
    *   `str` (e.g., `'sigmoid'`): Applies the same gate activation to all three branches `[encoder_decoder, core, memory]`.
    *   `list[str]`: Specify individual gate activations for up to 3 branches in `[encoder_decoder, core, memory]` order. Missing entries use defaults.
    *   `'none'`: Completely disables the gate branch (no learnable parameters).
    *   `'identity'`: Enables identity gating with learnable parameters (starts at identity function but can adapt).
    *   Gate parameters are initialized using the 4th entry in `weight_init` (default: `'zero'`).
*   `attn_heads` (int or None): Number of query heads for **Temporal Attention**. Default `None` — no module, no parameters, no per-step cost. Any positive value switches attention on; see the **Temporal Attention** section for what it does and what it costs.
*   `attn_kv_heads` (int): Key/value heads, shared across query heads (grouped-query attention). Must divide `attn_heads`. Default `1` (multi-query), because the KV cache — not the projections — is what decides whether a batch fits. Set it equal to `attn_heads` for classic multi-head.
*   `attn_head_dim` (int or None): Width per head. Default `None` derives `min(64, num_neurons // attn_heads)`, rounded down to even. Pin it explicitly if you plan to `transplant_weights` between cores of different sizes, or the attention geometry moves with the neuron count.
*   `attn_window` (int): How many cache entries a query can attend. Oldest evicted first. Default `256`.
*   `attn_write` (str): `'token'` (default) writes one cache entry per input token — the state at the end of that token's thinking steps. `'step'` writes every thinking step, letting the model attend to its own intermediate steps at `(think_gap+1)x` the cache. Identical when there is one step per token.
*   `attn_read` (str): `'step'` (default) issues a query on every thinking step. `'token'` queries only on the step a token arrives, leaving the echo steps to run on state alone exactly as `pulse_mode` does with the input itself. The query — not the cache entry — is what extra thinking steps multiply, so this is the cheaper of the two whenever there are several steps per token (~1.3x throughput at `think_gap=1`), and the two are identical at one step per token.
*   `attn_rope` (bool): Rotary position embedding, applied to each key at write time against its absolute position. Default `True`. With it off, attention is a pure content lookup with no sense of *when*.
*   `attn_qk_norm` (bool): RMSNorm on queries and keys before the dot product. Default `True` — the core is chaotic and its state norm is only bounded at the end of a step.
*   `attn_dropout` (float): Dropout on the attention weights during training. Default `0.0`.
*   `density` (float or None): Share of the N(N−1) possible synapses in `W` that exist. Default `None` (dense; `1.0` is the same). Each off-diagonal synapse is kept with this probability, drawn once under a forked RNG, so a sparse core at a seed is the dense one with synapses removed, and the survivors are scaled by 1/√density, which keeps each neuron's summed input at dense variance. An absent synapse is held at zero the way the diagonal is: by the gradient hook, inside ChaosGrad's step, and by the trainer after the step and under synaptic noise. The mask is the boolean buffer `W_mask`, saved with the model (`None`, and not saved, when dense), and `model.density` reads the realized share back. Storage and the step's matmul stay dense: a sparse core has fewer parameters, not fewer FLOPs. Not available with `hebb_type`, because the Hebbian trace is dense. At an equal synapse budget a wider, sparser core is the better buy where the task is short of neurons: on 14×14 MNIST (20k images, 3 epochs, 4 seeds) the ~42k synapses of 206 dense neurons reach 92.64%, on 412 neurons at 25% 94.24% and on 824 neurons at 6.25% 94.65% (`research/runs/2026-12-23-sparse-core.md`).
*   `debug` (bool): Enables NaN/Inf diagnosis mode. Default is `False`. When `True`, every critical operation in the forward pass (linear recurrence, memory feedback, activation, StepNorm, Hebbian correlation and accumulation) is checked after execution; the first non-finite value raises `RuntimeError` with the operation name and step index. Also automatically calls `torch.autograd.set_detect_anomaly(True)` so backward-pass NaN is caught with a full stack trace. Disable after the root cause is found — overhead is zero when `False`.

### Vocabulary Decoupling

When `vocab_size` is typically much larger than `num_neurons` (e.g., 50k vocab vs 1024 neurons), OdyssNet uses decoupled layers. This can be configured as symmetric (same size for in/out) or asymmetric.

1.  **Encoder (Input)**: Maps `v_in` -> `len(input_ids)` (Neurons).
    *   Integers (Tokens) use `nn.Embedding`.
    *   Floats (Vectors) use `nn.Linear` (Projection).
    *   *Disabled if `v_in == -1`.*
2.  **Decoder (Output)**: Maps `len(output_ids)` (Neurons) -> `v_out`.
    *   Uses `nn.Linear` (Decoding).
    *   *Disabled if `v_out == -1`.*

**Benefit:** This allows the "Thinking Core" (Neurons) to remain small and efficient while handling complex input formats or large output spaces without manual slicing.

```python
# Asymmetric Example: MNIST (784 pixels -> 10 classes)
model = OdyssNet(
    num_neurons=10,
    input_ids=range(10),
    output_ids=range(10),
    vocab_size=[784, 10], # Input 784, Output 10
    vocab_mode='continuous'
)
# No need for slice_output: model(x) returns (Batch, Steps, 10)
```

---

## Input Modalities and Data Handling

OdyssNet processes data through three distinct modalities. Choosing the right one is critical for performance and VRAM efficiency.

### 1. Pulse Mode (Impulse Computing)
**Use case**: Static data like images (MNIST) or single-shot logic (XOR).
*   **Behavior**: Set `pulse_mode=True`. Input is injected at $t=0$ only.
*   **Thinking**: The model continues computation for the specified number of `steps` without further input.
*   **VRAM Efficiency**: Optimal. Only (Batch, Neurons) is stored.

```python
# Image Classification (784 pixels -> 100 steps thinking)
model = OdyssNet(..., pulse_mode=True)
output = model(image_tensor, steps=100)
```

### 2. Continuous Mode (Static Control)
**Use case**: Control systems, VCO (Sine Wave), or real-time sensor monitoring.
*   **Behavior**: Set `pulse_mode=False`. The same input is injected at every time step $t$.
*   **Thinking**: The model state is constantly influenced by the static input.
*   **VRAM Efficiency**: High. Only (Batch, Neurons) is stored.

```python
# Frequency Control for Oscillator
model = OdyssNet(..., pulse_mode=False)
output = model(freq_input, steps=30)
```

### 3. Sequential Mode (Temporal Stretching)
**Use case**: Large Language Models (LLM), Time-Series, and reasoning agents.
*   **Behavior**: Provide a sequence `(Batch, Tokens)`. If `steps` > `tokens`, OdyssNet automatically scales the temporal resolution.
*   **Mechanism**: If 100 tokens are provided with 500 `steps`, the model intersperses 4 "silent" thinking steps between each token.
*   **VRAM Efficiency**: High. Eliminates the need for manually dilated/padded input tensors.

```python
# LLM: 128 tokens with 5 thinking steps per token (Total 640 steps)
tokens = torch.randint(0, 50257, (batch, 128))
output = model(tokens, steps=640)
```

#### Comparison of Sequential Input Formats
| Input Type | Format | Modality | Recommended Use Case |
| :--- | :--- | :--- | :--- |
| **Index (ID)** | `(Batch, Steps)` (Long) | Sequential | LLMs, Tokenized text. |
| **Dense** | `(Batch, Steps, Dim)` (Float) | Sequential | Audio, Video, Vector Streams. |
| **Pulse** | `(Batch, Dim)` (Float) | Instant | Static Images, Logic Gates. |
| **Continuous**| `(Batch, Dim)` (Float) | Periodic | Oscillators, Constant Signals. |

---

### Key Methods

#### `model.get_num_params()`
Returns the **effective** trainable parameter count of the network. It accounts for the `memory_feedback` separation by discounting the synapses of `W` that do not exist (its diagonal, and on a sparse core every synapse the mask removes) — and only while `W` is being trained, so a frozen core is counted as zero rather than as minus its diagonal.

#### `model.compile()`
Optimizes the model using `torch.compile` (PyTorch 2.0+) for faster execution. Returns the compiled model.

#### `model.forward(x_input, steps=1, current_state=None, return_sequence=True, x_extra=None)`
Runs the dynamic system.
*   `x_input`: Input tensor. Can be a single pulse or a sequence (index-based or dense).
*   `steps`: **Thinking Time**. How many times the signal reverberates in the echo chamber.
*   `current_state`: Optional. Pass a previous state to continue from.
*   `return_sequence` (bool, default `True`): Controls output allocation strategy.
    *   `True`: Collects the full output sequence and returns `all_states` of shape `(Batch, Steps, Neurons)`. Required when loss is computed over all time steps (`full_sequence=True` in the trainer).
    *   `False`: Skips building the `(Batch, Steps, Neurons)` tensor entirely and returns only the final step as `(Batch, 1, Neurons)`. Saves VRAM proportional to `thinking_steps` — use this whenever only the last output matters (e.g., classification, pulse-mode inference).
*   `x_extra` (vocab mode): Optional `(Batch, Seq, len(input_ids))` added to each token's embedded vector; the channel `KnowledgeOdyssWrapper` reads a table through. `None` leaves the forward untouched.
*   **Returns**: `(all_states, final_state)`
    *   `all_states`: Shape `(Batch, Steps, Neurons)` when `return_sequence=True`; shape `(Batch, 1, Neurons)` when `False`.
    *   `final_state`: Tensor of shape `(Batch, Neurons)` — the last hidden state, regardless of `return_sequence`.

> **Trainer transparency**: `OdyssNetTrainer` automatically passes `return_sequence=full_sequence` in `train_batch()` and `predict()`. You only need to set this manually when calling `model.forward()` directly.

---

## OdyssNet Trainer (`odyssnet.training.trainer`)

The `OdyssNetTrainer` handles the training loop, gradient accumulation, mixed precision (AMP), and experimental features like Ghost Gradients. **ChaosGrad** is the default optimizer — fully zero-config: it estimates the step scale online, so no learning rate is required.

### Initialization

```python
from odyssnet import OdyssNetTrainer

# Zero-config (recommended): ChaosGrad estimates the step scale online
trainer = OdyssNetTrainer(model, device='cuda')

# Fixed learning rate: ChaosGrad in fixed-rate mode (AdamW-equivalent,
# byte-for-byte reproducible loss curves)
trainer = OdyssNetTrainer(model, lr=1e-4, device='cuda')

# With optional features
trainer = OdyssNetTrainer(
    model,
    device='cuda',
    gradient_persistence=0.0,
    synaptic_noise=0.0,
    anomaly_hook=my_hook
)

# Expert overrides on the default optimizer
from odyssnet import ChaosGrad
trainer = OdyssNetTrainer(model, optimizer=ChaosGrad.from_model(model, d_coef=0.5))

# Any torch optimizer still works
import torch
trainer = OdyssNetTrainer(model, optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4))
```

**Parameters:**
*   `device` (str, optional): Where to train. Default: the model's own device, so a model built with `device='cuda'` stays there.
*   `lr` (float or None): Learning rate. Default: `None`.
    *   `None`: **ChaosGrad** estimates the step scale online — no manual tuning required. Recommended default. Loss curves vary slightly across runs because the estimate adapts to the observed landscape.
    *   float (e.g. `1e-4`): ChaosGrad runs in **fixed-rate mode** (automatic estimation disabled; AdamW-equivalent updates under the same family policy). Use for byte-for-byte reproducibility studies and benchmarking against fixed baselines.
*   `gradient_persistence` (float): **Ghost Gradients / Persistence**.
    *   `0.0`: Standard behavior (`zero_grad()` after every step).
    *   `> 0.0` (e.g., `0.1`): Keeps a percentage of the previous step's gradient. This creates a "momentum" over time, effectively simulating a larger batch size or longer temporal context. Useful for difficult convergence landscapes.
*   `synaptic_noise` (float): **Thermal Noise**.
    *   Adds Gaussian noise (std dev = `synaptic_noise`) to all weights *before* every training step.
    *   Simulates biological thermal noise and prevents overfitting (Stochastic Resonance).
    *   **Default:** `0.0` (Enable for regularization, e.g. `1e-6`, on large or overfitting-prone networks).
*   `anomaly_hook` (Callable, optional): A user-defined function `hook(anomaly_type, loss_val)` triggered automatically when training encounters anomalies. Supported `anomaly_type` values:
    *   `"spike"`: A sudden, violent surge in loss (e.g., exploded gradient).
    *   `"increase"`: Triggered *every single time* the current step's loss is strictly greater than the previous step's loss (even by 0.0001). Perfect for custom patience counters or algorithmic early stopping.
    *   `"plateau"`: The loss has stagnated and is barely moving over a window.
    *   **Usage**: Allows for smart interventions (like custom logging or early stopping when stuck).

### Key Methods

#### `trainer.fit(...)`
Runs a full training loop.

```python
history = trainer.fit(
    input_features=X, 
    target_values=Y, 
    epochs=100, 
    batch_size=32, 
    thinking_steps=10       # Temporal Depth
)
```

#### `trainer.train_batch(...)`
Runs a single custom training step. Useful for custom loops (RL, Generative, etc.).
*   `thinking_steps`: How long the model "thinks" before loss is calculated.
*   `gradient_accumulation_steps`: Simulates larger batch sizes.
*   `full_sequence` (bool): If `True`, calculates loss on the entire sequence output `(Batch, Steps, Out)` instead of just the last step. Essential for Seq2Seq tasks.
*   `mask` (Tensor, optional): A binary or weighted mask `(Batch, Steps, Out)` to ignore specific steps or outputs during loss calculation. Useful for tasks with "thinking delays" or variable-length sequences.
*   `output_transform` (Callable, optional): A function to transform the predicted outputs before loss calculation. Useful for reshaping logits (e.g., flatten for CrossEntropy) or applying custom activations.
*   A step whose gradient norm is not finite is skipped with a `RuntimeWarning`: weights and optimizer state are left as they were.
*   A `KnowledgeOdyssWrapper` model also gets its table rows stepped after the backward, with the AMP loss scale divided out (`trainer.loss_scale` holds the scale used).

#### `trainer.predict(input_features, thinking_steps, full_sequence=False)`
Runs inference in evaluation mode from a reset state and puts the model back in the mode it was in. Takes the same inputs as `train_batch`, integer index tensors included.
*   `full_sequence` (bool): If `True`, returns outputs for all time steps `(Batch, Steps, Out)`.

#### `trainer.regenerate_synapses(threshold=0.01)`
Triggers **Darwinian Regeneration**. Instead of pruning weak weights, this method **re-initializes** them.
*   **Logic**: If $|W| < threshold$, the synapse is considered "dead/useless". It is wiped and assigned a new random value using the model's original initialization strategy (e.g., Xavier/Orthogonal).
*   **Purpose**: Allows the network to escape local minima and constantly explore new pathways. Transforms "dead" capacity into "fresh" capacity.
*   **Sparse cores**: only existing synapses are revived, at the sparse init scale; the mask never moves.
*   **Returns**: `(revived_count, total_synapses)`

#### `trainer.get_diagnostics(debug=False)`
Returns comprehensive training diagnostics.

**Parameters:**
*   `debug` (bool): If `True`, includes computationally intensive diagnostics such as gradient statistics, persistent gradient info, and detailed optimizer metrics. Default: `False`.

**Returns:**
A dictionary containing:
*   `step_count`: Number of optimization steps taken
*   `last_loss`: Most recent loss value
*   `current_lr`: Effective learning rate (ChaosGrad's live estimate when automatic)
*   `gradient_persistence`: Gradient persistence coefficient
*   `optimizer`: ChaosGrad health metrics (present when ChaosGrad is active; per-family detail in debug mode)
*   `persistent_grads_active`: Number of active persistent gradients (debug mode only)
*   `anomaly_tracking`: Anomaly detection state (debug mode only)
*   `loss_tracking`: Loss buffer statistics (debug mode only)
*   `scaler_state`: AMP scaler information (debug mode only)
*   `gradient_stats`: Gradient norms and means across parameters (debug mode only)

---

## ChaosGrad Optimizer (`odyssnet.training.chaos_optimizer`)

ChaosGrad is OdyssNet's bespoke zero-config optimizer — "the learning teacher." It combines three mechanisms tuned to the chaos core's dynamics:

1.  **Per-synapse preconditioning** (Adam-style second moment): temporal weight reuse across thinking steps makes gradient scales wildly heterogeneous across the NxN matrix; every synapse gets its own effective step size.
2.  **Online distance adaptation** (D-adaptation class estimator): the global step scale is *estimated* from the observed distance traveled toward the solution. No learning rate is ever required.
3.  **Architecture-aware policy**: parameters are auto-classified into families — `chaos_core` (W), `memory_feedback`, `projections` (embed/proj/decoder), `plasticity` (Hebbian logits), and `modulation` (gates, scales, bias, norms). Weight decay applies only to connective structure; the chaos core's zero-diagonal constraint, and a sparse core's mask, are enforced inside the step. A masked core is a parameter group of its own; its mask is the model's buffer, not optimizer state, so `state_dict()` leaves it out and `load_state_dict` keeps the live one.

Two safety systems keep the estimator honest on chaotic landscapes:

*   **Traction limit** (`trust_ratio`): the applied step scale never exceeds `trust_ratio × RMS(initial weights)`, anchored at construction. Shields tiny networks (e.g. the 9-parameter XOR core) from early estimator overshoot.
*   **Loss-spike brake** (`brake_factor`): on a statistical loss spike (3σ and +20% over the running EWMA), a transient ceiling on the *applied* step is cut — the estimator's own bookkeeping is never touched, so it keeps learning the true scale while suppressed. The ceiling releases back toward 1.0 only once the loss has recovered to its pre-spike level; while the loss stays elevated it barely moves, so a slow divergence can't win its step size back just by avoiding further spikes. Counteracts the monotone step-scale growth that destabilizes sharpening temporal tasks. The trainer feeds the loss stream automatically; custom loops call `optimizer.report_loss(loss)`.

### Usage

```python
from odyssnet import ChaosGrad

# Zero-config (what the trainer does internally)
optimizer = ChaosGrad.from_model(model)

# Fixed-rate mode: AdamW-equivalent, reproducible
optimizer = ChaosGrad.from_model(model, lr=1e-4)

# Expert knobs (all optional)
optimizer = ChaosGrad.from_model(
    model,
    d_coef=1.0,            # step-scale multiplier: 0.5 cautious, 2.0 bold
    d0=1e-6,               # initial step-scale estimate
    growth_rate=float('inf'),  # finite values (e.g. 1.02) act as warmup
    d_mode='global',       # 'per_group' = independent estimate per family
    trust_ratio=0.25,      # traction limit (None disables)
    brake_factor=0.5,      # loss-spike brake (None disables)
    betas=(0.9, 0.999),
    use_bias_correction=True,
)

# Plain parameter iterables also work (single group, global estimation,
# but no family policy — prefer from_model for OdyssNet models)
optimizer = ChaosGrad(model.parameters())
```

### Key Methods

*   `ChaosGrad.from_model(model, lr=None, **kwargs)`: zero-config entry point with architecture-aware family grouping.
*   `ChaosGrad.classify_params(model)`: returns the family param-group dicts (useful for custom policies).
*   `optimizer.report_loss(loss)`: feeds the loss-spike brake. Automatic under `OdyssNetTrainer`.
*   `optimizer.get_diagnostics(debug=False)`: `global_step`, `effective_lr`, and per-family stats in debug mode.

---

## Temporal Attention (`odyssnet.core.attention`)

A transformer stacks attention *between layers*. OdyssNet has no layers, so attention goes along the axis it does have: **at every thinking step, the state queries a cache of the states that came before it.**

```python
model = OdyssNet(
    num_neurons=1024,
    input_ids=range(256), output_ids=range(256, 768),
    vocab_size=2048, vocab_mode='discrete',
    attn_heads=4,          # this is the whole switch
)
```

Per step: `q_t = h_t W_q` queries the cache, and the result is added to the same pre-activation signal the recurrence, the memory feedback and the token embedding feed — then the step's activation and RMSNorm bound it like everything else. What the chaos core does by mixing everything through one matrix, attention does by naming what it wants.

### Switching it on changes nothing

`o_proj` is zero-initialized, and the module is constructed *after* the core is initialized so it draws no RNG the core would otherwise have used. Two models built with the same seed, one with `attn_heads=4` and one without, have **the same `W` and produce the same output** until training moves the attention weights. An ablation of attention is therefore a one-variable comparison, and no known-good initialization story (`resonant`, edge of chaos) has to be re-validated to try it.

### …and widening it does not change the scale either

The branch's output is divided by `sqrt(attn_heads · attn_head_dim)`, which is load-bearing rather than cosmetic. `o_proj` starts at zero and every optimizer here is Adam-family, so its magnitude after *k* steps is set by the step size rather than by the gradient — `|o_proj| ~ k·lr` whatever the width — and the contribution it produces would otherwise grow as `sqrt(heads · head_dim)`. A wide branch would then reach a destructive scale in the same number of steps a narrow one takes to reach a useful one.

This was measured, not assumed. On multi-query associative recall at 128 neurons (2 key/value pairs, 400 steps, chance 6.2%), **before** the division:

| | accuracy |
|---|---|
| no attention | 54.6% |
| attention, `o_proj` frozen at zero | 54.1% |
| **1 head × 16** | **54.6%** |
| **4 heads × 64** | **5.9%** — collapsed to chance |

The wide branch had drowned the recurrence it was meant to assist; the narrow one, reaching the same `|o_proj|` but a 4× smaller contribution, was harmless. After the division every width lands on the baseline (54.1–56.5%, including 8 heads × 64). It is the same reasoning behind GPT-2's `1/sqrt(2·n_layers)` residual-branch initialization, with steps in place of layers.

### The KV cache

The query length is always 1 — the core cannot be unrolled in parallel, since step *t*'s input is step *t-1*'s output — so a forward pass is a sequence of single-query attentions, exactly like a transformer's decode phase. Two consequences shape the implementation:

*   **Nothing needs masking or reordering.** Every cached entry is strictly in the past, and softmax over keys is permutation-invariant. Position is carried by RoPE applied to each key *at write time*, so a rotated key stays correct wherever it later sits in the buffer.
*   **The cache is never re-materialized.** The carried history and the current call's writes are attended as separate segments and joined at the *scores* — one row per key, the cheap end of the join — under a single softmax. The result is exactly what one softmax over the concatenated keys gives, while the keys themselves are copied nowhere, so the carry costs one saved tensor no matter how many steps read it.

There are two representations, switched automatically:

| | grad enabled (training) | grad disabled (eval, generation) |
|---|---|---|
| storage | frozen carry + differentiable pending list | preallocated ring, written in place |
| per-step allocation | one concat of the pending segment | none |
| why | in-place writes are illegal under autograd | a KV cache exists to not allocate |

Both evict identically, and the test suite pins them to the same numbers (`tests/core/test_attention.py::TestKVCache::test_ring_and_segmented_paths_agree`). Incremental decoding matches a one-shot pass to float tolerance, so generation and scoring are the same computation.

### What it costs

| term | scaling | notes |
|---|---|---|
| parameters | `2·N·(H·D)` + `2·N·(H_kv·D)` | q/o are full-width, k/v shrink with `attn_kv_heads` |
| cache (inference) | `2·B·H_kv·window·D` | `model.attn.cache_bytes(batch)` |
| keys/values kept for backward | `2·B·H_kv·D·(window + n²/2)` | `n` = writes per forward call; `model.attn.training_cache_bytes(batch, n)` |

That `n²` is in **writes per truncated-BPTT window**, not run length — 48 tokens per optimizer step, not the 226M tokens of a run. It is also why `attn_kv_heads` defaults to 1 and why `attn_write='token'` is the default: `think_gap` then buys extra *reads* of the cache rather than extra *entries* in it.

**Time is the larger cost, and it is per step rather than per token.** Every operation on this path is tiny and there are many of them, so it is bound by kernel launches, not arithmetic — a larger batch rides along nearly free. Measured on an RTX 3060 Ti at 1024 neurons, `think_gap=1`, `chunk=48`, four heads, multi-query:

| batch | attention off | on | on, `attn_read='token'` | cost |
|---|---|---|---|---|
| 64 | 46,160 tok/s | 13,265 | 17,408 | 3.48x |
| 128 | 91,803 | 26,530 | 34,700 | 3.46x |
| 256 | 162,014 | 52,838 | 68,687 | 3.07x |
| 512 | 280,870 | 98,236 | 125,388 | 2.86x |

One head costs the same as four (26,286 vs 27,175 tok/s at batch 128), which is the signature of that regime rather than a rounding error. Take the absolute numbers as this GPU's, not as constants: a consumer card measured immediately after 40 minutes of continuous load reported 55-166k tok/s for the same rows, so let it settle before comparing runs — the ratios held (2.9-4.5x) but the throughput did not. Two design decisions follow from it and are already applied: attention runs with **autocast disabled** (a query of length 1 gains nothing from fp16, while the implicit casts around it cost more than the math — worth 21% on its own), and segments are joined once at the scores instead of being merged afterwards. Together those took batch-128 attention from 18,376 to 27,175 tok/s.

**`torch.compile` is the largest speedup available**, and how much of it survives depends on the configuration. The echo loop issues thousands of small kernels per step and is bound by launching them: fusing it is worth 2.2x on a bare core and 4.0x with plasticity. Attention is traced with the rest of the step, so it fuses too: a 128-neuron core with 2 heads trains a batch in 5.9 ms compiled against 17.4 eager, and 16.3 against 87.4 with plasticity on as well (CPU, 2 threads). Under autocast the fp32 region is traced too: on an RTX 3060 Ti (torch 2.7.1) a 256-neuron, 2-head core trains a batch in 10.9 ms compiled against 39 eager in fp16 and bf16, and 27.6 against 150 with plasticity on as well, matching eager to 7e-8 in the state. One region stays eager on purpose: a forward without grad leaves the graph at its first line when attention is on: the inference ring is indexed by integers that move on every write, and a break inside the step loop makes Dynamo give up on the whole function, training graphs included. Expect a few compiles while the carried cache first fills (empty, partly full, then a size Dynamo marks dynamic); the write position is a host tensor, so a growing count does not add more. Measure rather than assume.

Attention itself stays in float32 whatever the surrounding precision, which keeps the cache single-dtype and the softmax exact. Half-precision attention was measured at ~0.017 of loss behind on embedded MNIST with four heads, so the autocast-disabled region is the cheaper side of that trade.

The knob that remains yours is `attn_read`: at `think_gap=1` querying once per token instead of once per step is worth ~1.3x, and at `think_gap=0` the two are the same thing.

### Interaction with the rest of the library

*   **Truncated BPTT**: what a call writes is differentiable inside it; what carries into the next call is a constant. `detach_state()` and the end of every `forward()` handle this, mirroring the hidden state exactly.
*   **`model.reset_rows(mask)`**: zeroes the state *and* the attention history of selected batch rows. Staggered cold starts need both — a row whose state is zeroed but whose cache is intact is neither cold nor warm.
*   **ChaosGrad**: the projections land in an `attention` family with weight decay; the QK-norm gains do not (they are not connective structure).
*   **Neurogenesis**: q/k/v grow new input columns as small noise and `o_proj` grows new output rows as zeros — the same asymmetry the core uses — and the cache is dropped, since every entry in it was written by a projection of a different shape.
*   **Checkpoints**: six tensors (`attn.{q,k,v,o}_proj.weight`, `attn.{q,k}_norm.weight`). The cache itself is runtime state and is never serialized, exactly like `model.state`.

### Does it help? Measured, on TinyStories

`examples/advanced/experiment_llm.py` exposes every knob on the command line and ships an ablation preset whose `off` arm builds no attention at all — same seed, same `W`:

```bash
python -u experiment_llm.py --mode sweep --sweep attn --minutes 3 --batch 128     # equal wall-clock
python -u experiment_llm.py --mode sweep --sweep attn --max-steps 600 --batch 128 # equal tokens
python -u experiment_llm.py --mode train --tag attn --attn-heads 4 --batch 256 --minutes 25
```

The two questions have opposite answers, and both are worth knowing. 1024 neurons, 2.6M parameters, vocab 2048, `think_gap=1`, batch 128, RTX 3060 Ti:

| | equal tokens (600 steps, 3.69M tok) | equal wall-clock (2 min) |
|---|---|---|
| no attention | 22.19 ppl | **14.55 ppl** on 10.91M tokens |
| 4 heads, multi-query | **18.57 ppl** | 20.11 ppl on 3.16M tokens |
| 4 heads, `attn_read='token'` | 19.75 ppl | 17.75 ppl on 4.19M tokens |
| 4 heads, multi-head | 21.40 ppl | 27.38 ppl on 3.06M tokens |

**Attention learns more per token — 16% better perplexity at the default heads — and costs more per second.** Which fact decides a run depends on whether it is token-limited or time-limited. On a 2.6M-parameter core on a consumer GPU, the clock binds and the no-attention arm still wins the wall-clock comparison; the per-token advantage is the half that scales with hardware and with core width, since the throughput cost is launch overhead rather than arithmetic. `0.0%` collapsed cold starts in every arm, attention on or off.

---

## State Vault (`odyssnet.state_memory`)

Optional, opt-in tiered state memory. The core stays compact; an external
addressable store holds state vectors across VRAM (L1), pinned host RAM (L2)
and memory-mapped NVMe shards (L3), with content-addressable recall and
surprise-gated consolidation.

```python
from odyssnet import OdyssNet
from odyssnet.state_memory import StateVault, StatefulOdyssWrapper, TierBudget

model = OdyssNet(num_neurons=256, input_ids=list(range(32)),
                 output_ids=list(range(32)), attn_heads=4, device='cuda')
vault = StateVault(
    dim=model.num_neurons,
    root='vault/',                  # None keeps it entirely in memory
    budget=TierBudget(dim=256, l1_bytes=32 << 20, l2_bytes=256 << 20),
    top_k=8,
    write_threshold=0.25,           # cosine distance a new entry must clear
    attention=model.attn,           # parameter-free bridge when available
    codec='int8',                   # fp32 / fp16 / bf16 / int8
    device='cuda',
)
stateful = StatefulOdyssWrapper(model, vault)
out, h = stateful(x, steps=32)      # recall -> step -> commit
```

The bridge is where it attaches without touching the core. `TemporalAttention`
already joins cache segments at the *scores* under one exact softmax, so
recalled states enter as one more segment and add **no parameters**; for a core
with `attn_heads=None` the `gated` strategy carries the read through a
zero-initialized gate instead. Both leave `W` bit-identical at construction, so
`vault=None` is a one-variable ablation.

A commit is not an append: novelty below `write_threshold` merges into the
resonant entry by EMA rather than storing a near-duplicate, which is what keeps
L3 small. `TierBudget(l3_bytes=...)` caps it in bytes: once its shard files are
full, a spill overwrites the least useful records no warm tier holds
(`stats()['dropped']` counts them). `compact()` prunes what nothing ever recalled. `vault.absorb(other)`
commits every state another vault holds through that same gate, so two runs'
memories become one; with `translator=` the other vault may belong to another
core.

By default a state is filed under its own key, so a recall answers "where have I
been like this". `StatefulOdyssWrapper(model, vault, commit_key='start')` files a
call's end state under the state it started from instead, so a recall answers
"what came next from here"; `vault.commit(states, key_states=...)` is the same
choice for a caller-driven loop. `commit_key='next'` files a state one chunk
earlier still, which is what a one-token `stride` needs for next-token use.
`read_tokens(model, tokens)` reads a text into whatever memory wraps a core,
weights frozen, and `stateful_of(model)` finds the vault wrapper in either
stacking order.

`StatefulOdyssWrapper` also wraps a `KnowledgeOdyssWrapper`, so one core reads a
knowledge table per token and recalls vault states per call; the trainer steps
the table's rows through it. `vault.resize(l1_bytes, l2_bytes)` moves the tier
ceilings between steps, and `plan_memory(..., vault_dim=...)` with
`rebalance(table, vault)` sizes the two from one budget. Growing a core under a
vault raises, since its stored states are as wide as the core.

Measured on an RTX 3060 Ti at 256 neurons, 100,000 states, top_k 8, batch 64:

| | |
|---|---|
| write throughput | 19,963 states/s (96,545 admitted, 3,455 merged) |
| recall throughput | 7,532 queries/s over 96,545 indexed keys; 13,223 with `--index-device cuda` |
| on-disk density (fp32) | 1,206 B/state — 111 MiB for 96.5k states |
| int8 reconstruction | cosine 0.999987, MSE 2.8e-05, at a quarter the bytes |
| byte ceilings | L1 31 of 32 MiB, L2 255 of 256 MiB — both held |

Interleaved recall+commit at 92k states costs 10.7 ms per call with the index in host RAM and 4.8 ms with it in VRAM. `examples/advanced/benchmark_state_vault.py` reproduces the table and
`--mode smoke` exercises every path in seconds. `docs/STATE_VAULT.md` carries
the state contract, the `.ostate` shard layout, and why prefetching is a
caller's tool rather than the wrapper's: a prefetch only warms L1, so it can
never change an answer, and the wrapper's only guess — the state a call starts
with — is not the key the next recall uses.

---

## Knowledge Tables and Distillation (`odyssnet.state_memory`, `odyssnet.distill`)

A small core reasons; a large table knows. Each token reads `M` table rows
addressed by a hash of its last few tokens, so the rows a chunk needs are known
before it runs and are gathered from RAM or disk while the previous chunk
computes. Distillation runs a teacher LLM once, records its top-k predictions,
folds its hidden states into the rows its contexts address, and trains the
student to match the teacher and read the table.

```python
from odyssnet.state_memory import ContextHasher, KnowledgeOdyssWrapper, KnowledgeTable, plan_memory
from odyssnet.distill import HFTeacher, run_teacher, VocabMap, Distiller

plan = plan_memory(rows=1 << 26, dim=64, device='cuda', root='know/')   # vram='max', ram='50%', disk='max'
table = KnowledgeTable(1 << 26, 64, root='know/', device='cuda', **plan.table_kwargs())
hasher = ContextHasher(table.rows, orders=(2, 3), heads=2)

cache, _ = run_teacher(HFTeacher('Qwen/Qwen3.5-0.8B'), tokens, 'cache/', k=32,
                       table=table, hasher=hasher)          # one pass, resumable
vocab = VocabMap.from_counts(np.load('cache/counts.npy'), 16384)
student = KnowledgeOdyssWrapper(core, table, hasher, token_map=vocab.to_teacher)
d = Distiller(student, cache, vocab=vocab, seq_len=64, batch_size=32, think_gap=1)
d.train(seconds=2 * 3600, eval_every=1000, checkpoint='run/')
```

| piece | what it does |
|---|---|
| `ContextHasher` | `(B, T)` tokens -> `(B, T, M)` addresses; chunked calls with a prefix match one whole call |
| `KnowledgeTable` | rows over L1 VRAM / L2 pinned RAM / L3 memmap; `prefetch`, `assemble`, row-wise Adagrad `step`, `accumulate`, `place`, `save`/`open`, `export` (fp16, frozen), `merge` (count-weighted; `translator=` across teachers) |
| `KnowledgeOdyssWrapper` | core + table + reader; `train_batch` steps the rows a batch read (custom loops call `knowledge_step(grad_scale)`), `queue()` for a prefetched batch |
| `plan_memory` | splits a table, and with `vault_dim` a StateVault beside it, across this machine's free VRAM, RAM and disk from one budget; `vram=`/`ram=`/`disk=` take bytes (`'2G'`) or a share (`'max'`, `'30%'`), a share of the card makes L1 follow the device (`KnowledgeTable.after_step`), and `disk=` counts the table's files whole and gives the vault's shards the rest; `plan.table_kwargs()`, `plan.vault_budget()` |
| `rebalance(table, vault)` | re-splits the L1 and L2 bytes both hold by reads per byte (lookup counts against recall hits); `vault_floor`, `vault_weight`, `apply=False` for a dry run |
| `knowledge_of(model)` | the `KnowledgeOdyssWrapper` inside any wrapper, e.g. `StatefulOdyssWrapper(KnowledgeOdyssWrapper(core, ...), vault)` |
| `StateTranslator` | affine map between two spaces, optionally plus a residual net: `between(src_table, dst_table)` fits on the rows both filled, scores a held-out tenth (`.score`) and keeps the net (`hidden=1024`, `steps=3000`, on `dst`'s device) only if it scores better there; `fit(src, dst)` for any paired states, `.refined(src, dst)` adds the net; feeds `table.merge` and `vault.absorb` |
| `MemoryPack` | a run's table, vault states, hasher config, basis and provenance in one directory with a SHA-256 per file; `write`, `open` (checks every file), `merge_into(table, hasher, basis=)` (refuses another hasher; translates another basis and returns the translator), `states()` for `vault.absorb`, `digest(path)` to name a projector's basis |
| `HFTeacher`, `FunctionTeacher` | `(tokens, k) -> (top-k ids, top-k log p, hidden)` |
| `run_teacher` | the teacher pass: `TeacherCache` + harvest through `KnowledgeProjector` |
| `VocabMap` | teacher ids -> a student vocabulary of the most frequent ids + one unknown |
| `SparseKDLoss` | cross-entropy to the renormalised top-k, plus an optional hard-label weight |
| `Distiller` | stream readers, prefetching loader, `train` (`rebalance_every` with a table and a vault), `evaluate` (KL, PPL, agreement, and NLL over the teacher's whole vocabulary, in bits per byte with `bytes_per_token`; a vault recalls but does not commit there), `generate` (never samples the unknown id unless `allow_unknown`; reads rows uncounted), `read` (learns a text into the table at inference time, weights frozen), `save`/`load` |

Measured on CPU with `examples/advanced/convergence_knowledge_transfer.py`: a
student trained on facts about half of 400 subjects recalls **79.5%** of the
facts about the other half when its table was harvested from a teacher that read
them, against 0.1-0.3% for the same core without a table, with a table trained
from zero, or 5x wider (chance 0.5%). `examples/advanced/experiment_distill.py`
is the end-to-end script (`--mode smoke` runs the whole loop on CPU with a tiny
Qwen3.5-architecture teacher, `--mode auto` runs the teacher pass and training
in one resumable line, and `--mode chat` learns every message into memory before
it replies). On an RTX 3060 Ti (8 GB) with Qwen3.5-0.8B as
teacher, 4M wikisent2 tokens and an 8M-row table held in VRAM, an 18M-parameter
student reaches held-out KL 2.62, perplexity 112 and top-1 agreement 0.42 after
2,000 steps at 12-15k tokens/s, with the table's rows trained from zero (2.74
without a table). A harvest is a memory of the text the teacher read: with the
held-out text harvested too, the same student reaches 1.86 there. Qwen3.5 needs a
recent `transformers` (5.27.1 works, 5.0.0.dev0 does not). `docs/KNOWLEDGE.md`
covers the tiers, the pipeline's exactness guarantee, the full GPU run and what
is not yet measured.
`experiment_distill.py` runs memory arms on one teacher pass: `--table off`,
`--vault on` (a StateVault sharing the table's budget, `--rebalance-every N`),
each in its own `--out` with its own copy of the table (`--table-from`), and
`--vram` / `--ram` budget the table's tiers for a run (`--vram max`, the
default, lets L1 fill the card once a step has been measured; `--vram 30%`
holds the process to 30% of it; bytes such as `2G` fix L1), and `--disk`
budgets the table's files and the vault's shards (`--disk 100G`; the default,
`max`, is nine tenths of the free disk).

---

## Alignment (`odyssnet.align`)

After pretraining or distillation, a vocab-mode OdyssNet (bare or wrapped with a
knowledge table) can be tuned toward what people or a judge prefer. Sequences
are `prompt + answer` lists of the model's own token ids; only answer tokens
are scored, every sequence starts from a cold state, and training runs through
`OdyssNetTrainer` (zero-config ChaosGrad unless `lr` is given).

```python
from odyssnet.align import SFTTrainer, DPOTrainer, GRPOTrainer, TeacherReward

sft = SFTTrainer(model, [(prompt, answer), ...], think_gap=1, eval_examples=held_out)
sft.train(2000); print(sft.evaluate())        # nll, ppl, acc on held-out answers
sft.save('aligned_sft.pt')                    # every trainer: weights, plus a trained table
dpo = DPOTrainer(model, [(prompt, chosen, rejected), ...], beta=0.1,
                 think_gap=1, eval_pairs=held_out)
dpo.train(500); print(dpo.evaluate())        # pref_acc, margin, likelier
grpo = GRPOTrainer(model, prompts, reward_fn, group=8, max_new=64, think_gap=1)
grpo.train(300); print(grpo.evaluate())      # mean reward
reward_fn = TeacherReward(HFTeacher('Qwen/Qwen3.5-0.8B'), vocab)   # the teacher as judge
```

| piece | what it does |
|---|---|
| `SFTTrainer` / `SFTLoss` | answer-token NLL; the usual first stage; `evaluate()` gives held-out NLL, perplexity and top-1 accuracy |
| `DPOTrainer` / `DPOLoss` | Direct Preference Optimization (`kind='sigmoid'`) or IPO (`'ipo'`); reference log-probs scored once up front, so one model in memory; `sft_weight` (trainer default 1.0) adds the chosen answer's NLL |
| `GRPOTrainer` / `GRPOLoss` | `group` sampled answers per prompt, advantage = reward against the group mean; KL to a frozen copy of the starting model weighted by `beta` |
| `TeacherReward` | a distillation teacher's mean log-probability of the answer, as the reward |
| `sample`, `sequence_logprobs`, `pack` | batched sampling with the state carried token to token; one-pass scoring (the two agree exactly); right-padded packing with an answer mask |

A knowledge table is **frozen** while aligning unless `train_table=True`:
alignment should change how the core uses what it knows, not what the table
holds, and a frozen table keeps the GRPO reference exact (it shares the table).

Pure DPO only orders each pair. When chosen and rejected share most of their
tokens it can widen the gap by making both unlikely, and the model stops
producing either; that is why `DPOTrainer` keeps the chosen answer's NLL by
default. Measured on CPU with `examples/advanced/convergence_alignment.py`: a
base model that copies or reverses `? a b c` about equally (46.9% / 46.6%) is
told that reversing is better on 700 prompts; on 200 prompts never seen in any
stage it reverses **93.4%** after DPO and **94.1%** after GRPO, while pure DPO
(`sft_weight=0`) produces neither answer 96.2% of the time.
`experiment_distill.py --mode sft|dpo|grpo` runs the three stages on a distilled
student: SFT from prompt/completion rows or chat transcripts (`--sft-data`,
e.g. `HuggingFaceH4/ultrachat_200k`), DPO from a preference dataset (`--pairs`,
e.g. `trl-lib/ultrafeedback_binarized`), GRPO with the teacher as the judge.
SFT and DPO share one chat layout, plain `role: content` lines in the words the
student was distilled on (`--chat-template` uses the teacher's template instead;
template tokens that never occur in the distillation corpus map to UNK, so on a
wiki corpus it trains like the plain layout). In the first GPU run on that
student, SFT on ultrachat took held-out answer NLL from 6.80 to 4.64, DPO took
preference accuracy from 0.50 to 0.55, and GRPO with the teacher as the judge
took the teacher's log-probability of the answers from -14.4 to -8.0; GRPO's KL
grows fast at the default `--beta`, so raise it for longer runs.

Empty example, pair or prompt lists, a GRPO prompt without tokens and a GRPO
`group` below 2 raise `ValueError` rather than looping or learning nothing.

---

## Language Modeling (`examples/advanced/experiment_llm.py`)

Tokens are injected one at a time, the signal echoes for `think_gap` extra steps, and the readout neurons are decoded to vocabulary logits. Depth is temporal, so the question is not how many layers but how many steps per token, and whether that is worth the wall clock. Every figure below is RTX 3060 Ti, 1024 neurons, 2.6M parameters, vocab 2048, on TinyStories.

### Choosing a tokenizer

The industrial answer is a large vocabulary — Llama 3 at 128k, Qwen ~151k, Gemma 256k, and even the deliberately small models at 32k–49k. It does not transfer here: those models are 2048 wide or more, so an embedding table amortizes against a large body of compute, while a 1024-neuron core would *become* the table. Measured on a held-out 906 KB slice of `tinystories.txt`:

| tokenizer | vocabulary | bytes/token | embed+decoder |
|---|---|---|---|
| `byte` | 256 | 1.000 | 0.20M |
| trained BPE | 1,024 | 3.079 | 0.79M |
| **trained BPE (default)** | **2,048** | **3.601** | **1.57M** |
| trained BPE | 4,096 | 3.908 | 3.15M |
| tiktoken `gpt2` | 50,257 | 3.914 | 38.6M |
| tiktoken `cl100k_base` | 100,277 | 4.146 | 77.1M |
| tiktoken `o200k_base` | 200,019 | 4.190 | 153.8M |

A 4,096-token BPE trained on this corpus matches GPT-2's 50k vocabulary to within 0.2% at one twelfth the ids, because an in-domain vocabulary spends every merge on text the model will actually see. `cl100k_base` buys 6% more compression for 24x the embedding parameters — 2.6M becomes 78M, 98% of it lookup table — and is unrunnable at the documented batch, since the `batch x chunk x vocab` logits tensor alone is 4.9 GB in fp32 at 256 x 48 x 100,277. `--tokenizer <encoding>` is there for a standard vocabulary to compare against, a larger core, or skipping the training pass; bits-per-byte is reported so those runs stay comparable, since perplexity is not across vocabularies.

`--tokenizer byte` is chosen for a different reason than cost. It is the only option under which a character is reliably its own token, which is what character-level work needs — a model that has only ever seen `100` as one id has learned nothing about the three digits in it. The price is sequence length: one byte per token against the BPE's 3.6, and this architecture is latency-bound on sequential steps.

### How many steps per token

`--sweep gap`, 1.3 min/arm, batch 128 — temporal depth pays, but only the first step of it. `gap=1` reached val ppl 16.85 on 5.68M tokens while `gap=0` reached only 48.04 on 11.85M: one extra echo step per token beat twice the data. `gap=3` and `gap=5` cost 4-6x per token and never got far enough to compete (ppl ~410-415 at 1.5-2.3M tokens) — a verdict about wall clock, not about depth per token.

### Cold starts, and the state that never resets

`--sweep coldstart`, 1500 steps, batch 128. The default `gap=1` configuration develops a degenerate absorbing state that only cold starts reveal. With state carried indefinitely (`cold_start_every=0`), 15.6% of held-out shards collapsed to ~240 nats/token and pooled val loss read 39.55 while *training* loss looked healthy at 2.689. With staggered per-row resets (`cold_start_every=32`), 0% collapsed and pooled val loss was 2.68 (ppl 14.60) at a training loss of 2.706. Same seed, same steps, same tokens — the failure is removed at no measurable cost in fit quality.

This is also why eval batch size matters: it sets how many shards the val split is cut into and therefore which corpus positions each shard starts at, and only some starting positions fall into the absorbing state.

### Speed

The echo loop issues thousands of small kernels per step and is bound by launching them — profiled on a 10-neuron core at batch 32 over 16 steps, ~5,800 launches for about 20 ms of GPU work. So `--compile` is the largest speedup on offer: 2.2x on a bare core, 4.0x with `--hebb both`, 3.6x with plasticity and attention together. It is what makes plasticity affordable, adding 132% to the step eager against 26% compiled. The price is a warmup of a minute or two, longer with plasticity and attention on; the graph is stable across the train/eval alternation afterwards.

Batch is nearly free for the same reason: throughput scaled ~linearly from 6k to 274k tok/s between batch 8 and 512.

One trap if you compile your own loop rather than using this one: give the model fixed shapes. A ragged final batch is a new shape, and enough recompiles exhaust Dynamo's budget and silently drop the process back to eager for good, the only symptom being a step time that never improved. This script feeds fixed-size batches from the token cache.

### Reference run

`--mode train --minutes 25 --batch 256` at the defaults, 2,625,280 parameters: held-out **loss 2.2009, ppl 9.03, bits/byte 0.8764**, median cold start 2.3154, **0.0% collapsed cold starts**, 226.15M tokens at 150,761 tok/s. `--mode eval --tag base` re-scores the saved checkpoint. These figures are defined against the exact token cache that run was trained on — a rebuilt cache moves the held-out split and the score with it.

---

## Image Diffusion (`examples/advanced/experiment_diffusion.py`)

Diffusion is a loop over time, and OdyssNet is a network whose depth *is* time, so the denoising trajectory and the thinking trajectory can be the same object. With `pulse_mode=False` and a `(B, K, F)` input run for `K*E` steps, `forward` resolves `ratio = E` on its own:

| | |
|---|---|
| frame *k* injected at step `k*E` | one denoising timestep |
| `E` echo steps through the `N x N` core | temporal depth in place of UNet layers |
| output collected at step `(k+1)*E - 1` | the prediction for that timestep |
| `h_t` crosses every frame boundary | the denoiser remembers its own trajectory |
| `attn_write='token'` | one cache entry per denoising step |

The whole reverse trajectory is a single differentiable forward pass, so `train_batch(..., full_sequence=True)` against the trainer's default `MSELoss` is the entire training call. `vocab_size=[F_in, P]` with `vocab_mode='continuous'` makes the model's own `proj` and `output_decoder` the encoder and decoder — there is no VAE, and every learned parameter is inside OdyssNet.

### Why `--predict x0` is the default

The answer is read off `n_out` neurons, so whatever the network emits is a **rank-`n_out` view** of a `P`-dimensional image, and the parameterisation decides whether that rank is enough.

Epsilon is white noise: isotropic, full rank, incompressible. A rank-192 view of it keeps `192/784` of the variance, which pins the achievable MSE at **0.755** however long training runs — and a 573k-parameter run measured **0.791**, saturated rather than undertrained. Natural images are low rank: the same 192 directions carry all but **3.4%** of MNIST's variance.

Measured at 3 minutes per arm, each target against its own do-nothing predictor:

| target | val MSE / trivial | at pure noise | at nearly clean |
|---|---|---|---|
| **x_0** | **10.2%** | 0.215 | **0.048** |
| v | 56.3% | 0.218 | 1.001 |
| eps | 79.2% | 0.770 | 1.001 |

`v` is x_0-like at high `t` and epsilon-like at low `t`, so it inherits the rank problem over half the range. `--sweep size` carries epsilon arms at four widths, and they behave as the rank argument requires: always above the bound, monotone in `n_out`, closing on it with training, and sampling at chance throughout.

| `n_out` | bound `1 - n_out/P` | measured |
|---|---|---|
| 96 | 0.878 | 0.896 (2,200 steps) |
| 144 | 0.816 | 0.845 (2,115 steps) |
| 192 | 0.755 | 0.791 (3,003 steps) |
| 288 | 0.633 | 0.681 (3,643 steps) |

### Does the trajectory memory help? Measured, on MNIST

```bash
python -u experiment_diffusion.py --mode sweep --sweep memory --minutes 4                     # equal wall-clock
python -u experiment_diffusion.py --mode sweep --sweep memory --max-steps 600 --minutes 25    # equal gradients
python -u experiment_diffusion.py --mode train --tag attn --attn-heads 4 --minutes 20
```

`independent` is the control: the same frames, the same targets and the same gradient budget, issued as K separate calls so the denoiser starts each frame with nothing — which is what a UNet sampler does. 512 neurons, 573k parameters, 16 frames x 4 echo, guidance 2.0, seed 54321, 3 minutes per arm, RTX 3060 Ti:

| arm | val MSE | conditioning fidelity | Frechet | params |
|---|---|---|---|---|
| **trajectory (default)** | **0.0967** | **83.6%** | 19.92 | **573,376** |
| 4 attention heads | 0.1250 | 83.0% | 30.42 | 901,184 |
| shared-epsilon trajectory | 0.1762 | 83.4% | **18.91** | 573,376 |
| attention + plasticity | 0.1980 | 19.6% | 169.11 | 902,720 |
| plasticity, spatial | 0.2037 | 11.6% | 202.66 | 574,912 |
| plasticity, temporal | 0.2059 | 10.8% | 214.90 | 574,912 |
| `independent` (memoryless) | 0.3054 | 10.4% | 152.32 | 573,376 |

**Carrying the trajectory takes conditioning fidelity from chance to 83.6% and the Frechet distance from 152.3 to 19.9 against a memoryless denoiser at an identical parameter count.** That is the claim this example exists to test, and it survived its control.

The same claim, without a second training run: `--mode eval` samples one checkpoint twice, carried and wiped between denoising steps — identical weights, identical guidance, one line of difference at inference time.

| same checkpoint, sampling only | conditioning fidelity | Frechet |
|---|---|---|
| trajectory carried | **91.4%** | **9.8** |
| wiped each step | 53.6% | 40.8 |

Two of the other rows are cautionary. The **shared-epsilon** arm derives all K frames from one epsilon, which leaves two frames enough to recover `x_0` by linear algebra, so the model can learn an inversion rather than a denoiser — and an inversion cannot follow it into sampling. Scored on the iid grid that is exactly what shows up: 0.1762 against `trajectory`'s 0.0967. Its samples did not follow — 54.2% conditioning fidelity against 78.4% at seed 42, but 83.4% against 83.6% at seed 54321, both at equal wall clock. `--traj-noise iid` is the default because it has never been worse on the sample columns, not because the gap is settled, and both are reported so an arm that trades one for the other stays visible.

**Attention** leads on Frechet by 5% at seed 42 but is behind `trajectory` on all three columns at seed 54321, for 57% more parameters — on one seed at 500 samples that is not a separation, and per parameter it is a loss. It is available (`--attn-heads 4`) and is not the default. **Plasticity** is behind on every column, and it is slow: at equal wall clock the plastic arms reach roughly 6% of the plain arm's step count and attention roughly 28%, because the retained trace grows with the step count, the batch and the neuron count together.

Frechet distances here are taken in a small fixed classifier's feature space, not InceptionV3's, so they are **not FID** and are comparable only between arms of the same sweep.

### Is temporal depth worth more than denoising steps?

`K` frames and `E` echo steps between them multiply into the same compute, so `--sweep depth` holds `K*E = 64` fixed and varies the split. On a UNet this question does not exist — the number of denoising steps and the depth spent inside one are different resources. MNIST, seed 54321, x_0, guidance 2.0, 3 minutes per arm, 573,376 parameters throughout:

| arm | frames | echo | val MSE | conditioning fidelity | Frechet | steps |
|---|---|---|---|---|---|---|
| k32_e2 | 32 | 2 | **0.0860** | 73.0% | **13.06** | 3,593 |
| k16_e4 | 16 | 4 | 0.0914 | 83.6% | 15.97 | 3,800 |
| k8_e8 | 8 | 8 | 0.0947 | 88.0% | 13.96 | 3,932 |
| **k4_e16** | **4** | **16** | 0.0999 | **95.0%** | 15.66 | 4,004 |

**Fidelity climbs monotonically with echo depth at identical compute**, and the deepest arm samples in four denoising steps rather than thirty-two — the cheapest inference in the table by a factor of eight. Frechet stays flat across all four in no order, which is what rules out the climb being the sample distribution narrowing onto a few modes. Held-out loss runs the other way, and that is the denoising grid rather than the model: fewer frames means coarser timesteps, so each one is a harder prediction.

The default stays `16 x 4`. This is one seed at equal wall clock, the step counts spread 11% in the deepest arm's favour, and the ranked table crowns `k32_e2` because `RANK_KEY` is Frechet and Frechet is the one column that does not separate here — read the fidelity column for this sweep.

### The width curve

`--sweep size`, same budget and seed, the x_0 arms:

| arm | neurons | `n_out` | params | val MSE | conditioning fidelity | Frechet |
|---|---|---|---|---|---|---|
| n256 | 256 | 96 | 221,152 | 0.1107 | 75.6% | 27.63 |
| n384 | 384 | 144 | 380,880 | 0.0959 | 83.0% | 21.17 |
| n512 | 512 | 192 | 573,376 | 0.0918 | 85.8% | 14.73 |
| n768 | 768 | 288 | 1,056,672 | **0.0866** | **87.6%** | **11.52** |

Returns are still positive at a million parameters and already shallow: 4.8x the parameters of `n256` buys twelve points of fidelity. `n_out` scales with the width in this grid, so the curve mixes capacity with output rank — and the epsilon arms carried alongside it move rank alone, staying at chance fidelity whatever the width.

### Samplers

`--sampler` offers `ddim`, `ddpm`, `euler`, `euler_a` and `dpmpp_2m`; `--sigma-schedule` picks `uniform` or `karras` on a separate axis, so "DPM++ 2M Karras" is `--sampler dpmpp_2m --sigma-schedule karras`.

Every one of them calls the model exactly once per denoising step. That is a constraint the architecture imposes: a multistage solver evaluates the denoiser twice within one step, and a second call would advance the hidden state, the KV cache and the plastic trace a second time. Multistep solvers reuse their own previous output instead, so they compose with a stateful denoiser; multistage ones do not.

`--mode bench` scores a trained checkpoint across the whole grid over several seeds and trains nothing, which is what separates it from `--sweep` — the sampler is chosen after the weights exist. MNIST `base`, 500 samples, mean of seeds 42/123/54321, cfg 3.0, eta 0:

| sampler | uniform fidelity | uniform Frechet | karras fidelity | karras Frechet |
|---|---|---|---|---|
| ddim | 92.3% | 9.522 | 57.1% | 19.396 |
| ddpm | **92.6%** | 10.304 | **69.9%** | 18.424 |
| euler | 92.1% | 9.522 | 57.1% | 19.396 |
| euler_a | 92.5% | **9.182** | 56.5% | 20.260 |
| dpmpp_2m | 90.7% | 9.517 | 54.9% | **18.853** |

`euler` and `ddim` agree to three decimals because at eta=0 they integrate the same probability-flow ODE, one written in `alpha_bar` and one in `sigma` — a check on the arithmetic rather than a result.

Two results run against expectation. **The second-order solver is behind the first-order ones**, by 1.6 points of fidelity on MNIST and 2.5 on CIFAR-10. `dpmpp_2m` extrapolates through the previous step's `x_0` on the assumption that the denoiser is a pure function of `(x_t, t)`; this denoiser carries its own history, so the solver's history is a second memory resting on an assumption the architecture breaks. **And `karras` loses by 20 to 50 points** on both datasets — the placement is the standard one, but it moves the stops onto timesteps the model never trained on, and here the training grid *is* the sampling grid. Both stay available: the first is a genuine finding about stateful denoisers, and the second should behave normally once a model is trained across the full schedule rather than a fixed grid.

The default is `ddim` with `uniform` placement, which is what every figure above was measured with.

### The walk as a dial

A fixed grid makes it one. The training grid is the sampling grid, so weights trained that way are fitted to a single cadence and every other K asks them to walk a schedule they never saw. On a fixed-grid checkpoint fidelity falls monotonically from 97.2% at K=6 to 68.8% at K=64 (MNIST) and 77.6% to 32.6% at K=32 (CIFAR-10), while the Frechet distance is best near the trained grid. Everywhere else in diffusion the step count is the caller's to choose; here it was part of the architecture.

`--k-range LO,HI` draws K per batch over a random monotone grid, so the weights meet many cadences. It is the default at `12,20`; `--k-range off` restores the fixed grid. `--mode flex` scores one checkpoint across step counts and `--sweep flexk` trains the arms against a fixed-grid control. MNIST, 6 minutes per arm at equal wall clock, echo 2, 500 samples at each of nine step counts, two seeds:

| arm | K=4 | K=16 | K=64 | span (s42) | span (s123) |
|---|---|---|---|---|---|
| fixed | 98.4% | 88.6% | 55.8% | 42.8 | 45.4 |
| **rand_k** (default) | 97.4% | 92.2% | 82.6% | **14.8** | **10.4** |
| cadence | 99.2% | 93.0% | 68.0% | 31.2 | 41.6 |
| rand_cadence | **99.8%** | **94.8%** | **83.4%** | 16.4 | 19.6 |

The span across step counts is the result. `--k-range` cuts it three to four times on both seeds and holds the Frechet distance flat from K=12 to K=64, where the fixed arm's climbs from 9.3 to 15.7; the cost is one to three points at K=4. Both arms draw K from 12 to 20 and the flexibility reaches K=4 and K=64 either side of that range, so what is learned is that cadence is a quantity to be read rather than the set of step counts seen — a narrow range suffices, which is why the default is narrow.

`--cadence` is the other half of the idea and it did not survive its second seed. It widens each frame with the log-sigma stride it is about to take and the fraction of the walk behind it, reasoning that a frame cannot infer its own stride until it has seen two of them. The fidelity lift is real and reproduces, but the flexibility gain (31.2 against 42.8) came back at 41.6 against 45.4 on the second seed, and adding it to `--k-range` makes both the span and the Frechet distance consistently worse. It stays available and off; why the two signals interfere is not measured.

The val MSE column ranks `fixed` first and disagrees with all of this. It is scored on the fixed `--frames` grid, which is that arm's own training distribution and one cadence out of many for the others — the sample columns decide.

K decides which timesteps are visited; **E decides how long the core thinks between them**, and it was the other value baked into the weights. `--e-range LO,HI` draws it per call, default `2,6`. Same protocol at echo 4, two seeds, reported as the span across nine step counts (at E=4) and across six echo depths (at K=16):

| arm | span K (s42) | span E (s42) | span K (s123) | span E (s123) |
|---|---|---|---|---|
| fixed | 17.6 | 10.2 | 16.6 | 6.2 |
| rand_k | 10.8 | 8.0 | 7.2 | 5.2 |
| **rand_e** (default) | 9.2 | 5.8 | **3.6** | **2.6** |
| rand_ke | **5.2** | 3.0 | 6.0 | 3.2 |
| ecad | 20.8 | 16.6 | 18.0 | 10.4 |
| rand_e_ecad | 8.8 | **2.8** | 6.4 | 3.2 |

A drawn E beats the fixed control on both axes at both seeds and keeps the Frechet distance flat. It also flattens the K axis while drawing only E, so the two are not independent knobs — `rand_ke` is no better than either alone and its Frechet distance is worse everywhere.

### Which path between noise and image

Everything downstream of the schedule reads it through `alpha_bar` and `sigma`, so an interpolant is a table and nothing else. The rectified-flow straight path `x_u = (1-u) x_0 + u eps`, divided by its own norm, is exactly this file's `sqrt(ab) x_0 + sqrt(1-ab) eps` at `ab = (1-u)²/((1-u)² + u²)`, with `sigma = u/(1-u)`; both identities are checked in `--mode smoke`, and `_step_euler` was already rectified-flow Euler written in sigma. The rank ceiling belongs to what the network outputs rather than to the path it walks, so `--predict x0` stays — a velocity target carries epsilon at full rank and hits the same ceiling `eps` does.

MNIST cannot answer this. All four arms sit at 96–98% at K=4, and the `cosine` arm's own Frechet distance moved 17.1 to 10.5 between seeds, wider than the gaps under test. CIFAR-10 separates them — 768 neurons, 10 minutes per arm at equal wall clock, two seeds, averaged over K=8 to 64:

| arm | frechet (s42) | frechet (s123) | fidelity (s42) | fidelity (s123) |
|---|---|---|---|---|
| cosine | 7.48 | 8.25 | 48.3% | 48.3% |
| **rf** (default) | **7.22** | **6.13** | 48.0% | **49.1%** |
| logitnorm | 8.03 | 7.30 | 39.2% | 37.9% |
| rf_logitnorm | 5.01 | 7.70 | 45.5% | 45.8% |

`--interpolant rf` is the default: the same fidelity as cosine with a better Frechet distance at both seeds. `--t-density logit_normal` draws `--k-range`'s interior stops from a logistic instead of uniformly, concentrating them where the image is decided (Esser et al. 2024). It does what it claims — the middle half of the schedule holds 52% of uniform stops and 73% of these — and it costs nine to eleven points of fidelity at both seeds, so it stays off. The likely reason is a constraint this file has and that paper does not: here the training grid *is* the sampling grid, so thinning the noisy end leaves the sampler walking timesteps training barely visited. Untested. `rf_logitnorm` leads the Frechet column on one seed and not the other, which is not a lead.

### Telling the core how much thinking is left

`--echo-cadence` names a hole in the mechanism. A frame is injected once and repeated for every echo step of its run, byte for byte, so the core can count the steps it has taken and never the ones it has left: the last step of an E=2 run and the second step of an E=6 run are the same input to the same state. The flag widens the frame axis to K\*E and gives each step a sinusoidal embedding of the steps remaining and the fraction elapsed — run the same frame for two steps, built once for E=2 and once for E=6, and the hidden states go from bit-identical to 2.3e-1 apart. It is off because it loses. Alone it is *worse* than the control at both seeds, since at a fixed E the signal is the same constant sequence every batch and pins the model to that depth harder. Paired with a drawn E it split the seeds on MNIST, so the pair was re-run on CIFAR-10 where the arms separate — the E-axis span is 7.2 and 4.0 against `rand_e`'s 3.8 and 2.4, behind at both seeds on the one axis the flag exists to improve, and 9.6 points of fidelity worse at one of them. K\*E entries also make the frame tensor E times larger for 18% fewer gradient steps. The signal is real and moves the state; giving it to a diffusion model does not help.

---

## Advanced Capabilities

### 1. Temporal Depth (Space-Time Tradeoff)
OdyssNet replaces spatial layers with temporal steps. 
*   **Vertical vs Horizontal**: A standard 10-layer network has fixed depth. OdyssNet can be run for 10 or 100 steps on-the-fly.
*   **Dynamic Complexity**: Higher `steps` allow the network more time to reverberate signals through its recurrent core, enabling deeper reasoning without increasing parameter count.

### 2. Gradient Accumulation (Virtual Batch Size)
OdyssNet allows you to simulate massive batch sizes on limited hardware (e.g., consumer GPUs).
*   **How it works:** Instead of updating weights after every batch, it accumulates gradients for `N` steps and then performs a single update.
*   **Usage:**
    ```python
    # Simulates a batch size of 32 * 4 = 128
    trainer.train_batch(x, y, thinking_steps=10, gradient_accumulation_steps=4)
    ```
*   **Benefit:** Allows training large models or using large batch stability without running out of VRAM.

### 3. Gradient Persistence (Ghost Gradients)
By setting `gradient_persistence > 0`, the network retains a fraction of the previous batch's gradient. 
*   **Mechanism**: Uses a decaying echo (linear scaling) of previous gradients.
*   **Use Case**: Smoothing optimization in non-convex landscapes or simulated long-context training.

### 4. Synaptic Regeneration (Darwinian Revive)
OdyssNet can re-initialize synapses that are no longer contributing to the loss signal (stagnant weights).
*   **Concept**: Instead of pruning, near-zero weights are re-initialized using the original weight strategy.
*   **Benefit**: Maximizes network plasticity and parameter efficiency by converting dead capacity into fresh exploration.
*   **Usage**: 
    *   **Threshold Mode**: `trainer.regenerate_synapses(threshold=0.01)`
    *   **Percent Mode**: `trainer.regenerate_synapses(percentage=0.05)`

---

## Model Persistence (`odyssnet.utils.odyssstore`)

The `odyssstore` module provides checkpoint management utilities, including a unique **Weight Transplantation** feature for transferring learned knowledge between models of different sizes.

### Functions

#### `save_checkpoint(model, optimizer, epoch, loss, path, extra_data=None, trainer_state=None)`
Saves a training checkpoint to disk; `optimizer=None` saves the weights only. Pass `trainer_state=trainer.state_dict()` to also persist the trainer's runtime state (step counter, scaler, persistent gradients). The file is written beside `path` and renamed over it, so an interrupted save leaves the previous checkpoint intact.

#### `load_checkpoint(model, optimizer, path, device='cpu', strict=True, lr=None, trainer=None)`
Loads a checkpoint. Set `strict=False` to skip missing or unexpected keys; a size mismatch raises either way, so use `transplant_weights` to load across sizes. Pass `lr` to overwrite the saved learning rate after loading. Pass `trainer` (an `OdyssNetTrainer` instance) to restore runtime trainer state (step counter, scaler, persistent gradients).

#### `transplant_weights(model, checkpoint_path, device='cpu', verbose=True, init_new='micro_quiet_warm')`
🧬 **Weight Transplantation**: Transfers learned weights from a checkpoint to a model, **even if the number of neurons is different**.

*   **Scaling Up**: Start a 512-neuron model with knowledge from a 256-neuron model. The overlapping 256×256 region is copied, the rest stays initialized.
*   **Scaling Down**: Compress a 1024-neuron model into a 256-neuron model. The first 256×256 block (neurons 0–255) is kept.
*   **Warm Starts**: Any learned weights are better than random. Gradients will find their way faster.
*   **New regions**: the non-overlapping part of `W` and the core projections is filled with the `init_new` strategy.
*   **Masks**: a mask is copied like a weight, so a sparse source brings its connectivity into the overlap; synapses the target's mask removes are zeroed after the load.

```python
from odyssnet import OdyssNet, transplant_weights

# Create a NEW, larger model
big_model = OdyssNet(num_neurons=512, ...)

# Transplant weights from a smaller, trained checkpoint
transplant_weights(big_model, 'small_model_checkpoint.pth')

# big_model now has a "warm start" - training will converge faster!
```

#### `get_checkpoint_info(path, device='cpu')`
Reads checkpoint metadata (epoch, loss, num_neurons, total_params, keys) without loading into a model. A wrapped core (`model.W`) is read too.

---

## Neurogenesis (Network Expansion)

OdyssNet supports dynamic growth, allowing you to add neurons to a live network during training. This mimics biological neurogenesis.

### `trainer.expand(amount=1, verbose=True)`
Dynamically adds `amount` empty neurons to the model.
*   **Continuity**: Optimizers are migrated, so momentum and history are preserved.
*   **State**: The training state is preserved.
*   **Wrappers**: on a `KnowledgeOdyssWrapper` the core grows and the reader keeps its optimizer state.
*   **Sparse cores**: new synapses are drawn at the core's density; the existing block of the mask is kept.

```python
# Add 1 neuron if loss stagnates
if loss > prev_loss:
    trainer.expand(amount=1)
```

> **Initialization:** Connections to and from a new neuron are initialized with `micro_quiet_warm` (Normal(0, 1e-3)) noise, in both directions, so they remain dormant relative to trained weights and do not destabilize the existing dynamics. Optimizer momentum is migrated from the old parameters to the expanded ones.

---

## Utilities (`odyssnet.utils`)

### 1. Data Utilities (`odyssnet.utils.data`)

#### `prepare_input(input_features, model_input_ids, num_neurons, device)`
Maps raw input features (numpy or tensor) to the full network state tensor.
*   **Pulse Mode:** Plugs data into `t=0`, leaves rest as 0.
*   **Stream Mode:** Maps sequence data `(Batch, Steps, Features)` to correct neurons.
*   **Auto-Device:** Automatically moves data to the model's device.

```python
from odyssnet.utils.data import prepare_input

x_in, batch_size = prepare_input(X_train, model.input_ids, model.num_neurons, 'cuda')
```

#### `to_tensor(data, device)`
Safely converts any list/array/int/float into a PyTorch tensor on the target device.

```python
from odyssnet.utils.data import to_tensor

data_tensor = to_tensor(data, 'cuda')
```

#### `set_seed(seed=42)`
Sets a fixed seed for **reproducible results** across all random sources (Python, NumPy, PyTorch, CUDA).

*   **Purpose**: Ensures consistent behavior across runs for reliable experimentation and debugging.
*   **Seed Value**: The provided seed is applied to all randomization sources simultaneously.
*   **CUDA Support**: Automatically configures CUDA random state if GPU is available.

```python
from odyssnet import set_seed

# At the start of your script for full reproducibility
set_seed(42)

# Train or run experiments - results will be identical across runs
model = OdyssNet(...)
trainer = OdyssNetTrainer(model)
trainer.fit(x, y, epochs=100)
```

**Best Practice:**
*   Call `set_seed()` **at the start of your script**, before any random operations.
*   Use consistent seed values (e.g., 42) for reproducible example and experiment validation.
*   Different seeds can be used for ensemble training or robustness testing.

### 2. Neurogenesis (`odyssnet.utils.neurogenesis`)
See **Neurogenesis** section above.

### 3. OdyssStore (`odyssnet.utils.odyssstore`)
This module manages model serialization and the transdimensional weight transplantation feature described in the **Advanced Capabilities** section.

### 4. TrainingHistory (`odyssnet.utils.history`)

Lightweight metric accumulator with built-in multi-panel plotting. All example scripts use this to visualize training dynamics.

```python
from odyssnet import TrainingHistory

history = TrainingHistory()

for epoch in range(epochs):
    loss = trainer.train_batch(x, y, thinking_steps=10)
    history.record(loss=loss, lr=current_lr, accuracy=acc)

# Interactive display
history.plot(title="My Experiment")

# Save to file
history.plot(save_path="results/training.png", title="My Experiment")
```

**Methods:**
*   `record(**kwargs)`: Record one or more named metrics for the current step. Values are converted to float.
*   `get(key)`: Return the list of recorded values for a metric name.
*   `metrics`: Property returning names of all recorded metrics.
*   `plot(save_path=None, title="Training History")`: Generate a multi-subplot figure with one panel per metric. If `save_path` is given, saves to disk; otherwise shows interactively. If the environment variable `ODYSSNET_DISABLE_PLOT=1` is set, plotting is skipped entirely (useful for automated testing).

---

## Usage Examples

### Example 1: XOR Logic
```python
# 2 Inputs, 1 Output. 0 Hidden Layers.
model = OdyssNet(num_neurons=3, input_ids=[0, 1], output_ids=[2], device='cuda')
trainer = OdyssNetTrainer(model, lr=5e-3, gradient_persistence=0.1)

# Training logic...
trainer.fit(X, Y, epochs=100, thinking_steps=5)
```

### Example 2: MNIST Asymmetric Vocab
```python
# 784 pixels -> 10 neurons -> 10 logits
model = OdyssNet(num_neurons=10, input_ids=range(10), output_ids=range(10), vocab_size=[784, 10])
# Model handles projection and decoding automatically.
```
