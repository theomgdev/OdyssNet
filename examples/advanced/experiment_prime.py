"""
OdyssNet-Prime — temporal-depth prime completion.

Same recurrent core as experiment_llm.py, aimed at a different question: give
the model the leading digits of a number and have it complete the trailing
digits so the whole thing is prime, emitting ``<EON>`` ("end of number") when
done. The vocabulary is 11 symbols — digits 0-9 plus ``<EON>`` — so there is
no tokenizer to train and no corpus file: every batch is a fresh stream of
randomly generated primes, computed on the fly and never cached, which is
also why there is no ``--resume``-safe stream position to restore.

Numbers run 1 to 24 digits by default. The upper bound is not arbitrary:
primality here is proven by deterministic Miller-Rabin over a fixed witness
set, which is exact below 3.3e24, so a 25-digit label would quietly become
probabilistic. Generation is greedy (``--temperature 0``) for the same kind
of reason — a completion either is prime or is not, and that answer should
not move between two invocations of the same checkpoint.

Generating primes is pure Python bignum arithmetic while the training step is
GPU work, so by default ``--gen-workers 4`` runs the generator in worker
processes feeding a shared reservoir and the two overlap. Processes, not
threads: CPython's ``pow()`` holds the GIL for the whole modular
exponentiation, so Miller-Rabin never releases it. ``--gen-workers 0``
generates inline instead, which is slower but makes each row's digits a
function of ``(seed, row)``.

    python -u experiment_prime.py --mode smoke
    python -u experiment_prime.py --mode train --tag base --minutes 10
    python -u experiment_prime.py --mode sweep --sweep attn --minutes 3
    python -u experiment_prime.py --mode eval  --tag base
    python -u experiment_prime.py --mode gen   --tag base --prompt "13"

`--help` lists every flag. Everything about the recurrent core, its
optimizer, its sweeps and its smoke test is identical to experiment_llm.py —
only the data source and the vocabulary changed, so every architecture
variant that script can try (attention, plasticity, gating, chunk/window,
batch) applies here unmodified.
"""

import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import random
import time
from dataclasses import dataclass, asdict, replace

import numpy as np
import torch
import torch.nn.functional as F

from odyssnet import (
    OdyssNet,
    OdyssNetTrainer,
    save_checkpoint,
    load_checkpoint,
    set_seed,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "ckpt")

# digits 0-9 are ids 0-9; <EON> ("end of number") is the 11th symbol.
EON_ID = 10
VOCAB_SIZE = 11

# A collapsed stream reads as uniform-guessing twice over; scaled to the
# vocabulary rather than pinned, so it stays meaningful if the vocabulary
# ever changes.
FAIL_NATS = 2.0 * math.log(VOCAB_SIZE)


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #

@dataclass
class Cfg:
    # --- prime corpus (generated live, never cached) ---
    min_digits: int = 1              # shortest digit-length sampled
    max_digits: int = 24             # longest digit-length sampled. 24 is the
                                     # ceiling _WITNESSES makes exact: past
                                     # 3.3e24 Miller-Rabin over that base set
                                     # stops being deterministic, so a longer
                                     # number would be labelled prime by a
                                     # probable-prime test instead of a proof.
    val_seed: int = 999_983          # kept apart from --seed so validation
                                     # never draws the same stream as training
    gen_workers: int = 4             # worker processes filling the digit
                                     # reservoir. Generation is Python bignum
                                     # arithmetic while the step is GPU work,
                                     # so overlapping them is what keeps the
                                     # data path off the critical path; the
                                     # queue saturates around 4 (measured) and
                                     # 0 selects the inline per-row generator.

    # --- architecture ---
    neurons: int = 256
    n_in: int = 16                   # neurons that receive the digit embedding
    n_out: int = 16                  # neurons the vocab decoder reads
    activation: tuple = ("none", "gelu_tanh", "tanh")
    weight_init: tuple = ("quiet", "resonant", "quiet", "zero")
    gates: tuple = ("none", "none", "identity")
    hebb_type: str | None = None
    hebb_res: str = "neuron"
    dropout: float = 0.0
    tie_embeddings: bool = False

    # --- temporal attention (OdyssNet 3.0) ---
    attn_heads: int = 0
    attn_kv_heads: int = 1
    attn_head_dim: int = 0
    attn_window: int = 256
    attn_write: str = "token"
    attn_read: str = "step"
    attn_rope: bool = True
    attn_qk_norm: bool = True
    attn_dropout: float = 0.0

    # --- temporal depth ---
    pulse_mode: bool = True
    think_gap: int = 1
    chunk: int = 32                  # tokens (digits) per optimizer step. A
                                     # 24-digit number plus <EON> is 25 tokens,
                                     # so a shorter window could not hold one
                                     # whole number -- and the write-then-read
                                     # pair the model has to learn is "digits
                                     # seen -> terminator".
    cold_start_every: int = 32

    # --- optimization ---
    batch: int = -1                  # -1 = empirical autotune
    lr: float | None = None
    lr_force_auto: bool = False
    label_smoothing: float = 0.0
    grad_persistence: float = 0.0
    grad_ckpt: bool = False
    compile: bool = False

    # --- runtime ---
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    minutes: float = 0.0
    max_steps: int = 0
    eval_every: int = 400
    val_tokens: int = 50_000
    val_batch: int = 64
    val_warmup_chunks: int = 2
    val_amp: bool = False
    log_every: int = 50
    tag: str = "base"

    def io_ids(self):
        input_ids = list(range(self.n_in))
        output_ids = list(range(self.n_in, self.n_in + self.n_out))
        needed = self.n_in + self.n_out
        if needed > self.neurons:
            raise ValueError(
                f"n_in + n_out = {needed} exceeds neurons = {self.neurons}"
            )
        return input_ids, output_ids


# --------------------------------------------------------------------------- #
# Tokenizer: digits + <EON>, nothing to train, nothing to pin                 #
# --------------------------------------------------------------------------- #

class PrimeTokenizer:
    """11-symbol vocabulary: '0'-'9' map to ids 0-9, '<EON>' is id 10."""

    bos_id = EON_ID  # a reasonable "start a new number" marker too

    def encode(self, text):
        ids, i = [], 0
        while i < len(text):
            if text[i:i + 5] == "<EON>":
                ids.append(EON_ID)
                i += 5
            elif text[i].isdigit():
                ids.append(int(text[i]))
                i += 1
            else:
                raise ValueError(
                    f"PrimeTokenizer can only encode digits and <EON>, "
                    f"got {text[i]!r} in {text!r}"
                )
        return ids

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    def decode(self, ids):
        return "".join("<EON>" if i == EON_ID else str(i) for i in ids)

    def get_vocab_size(self):
        return VOCAB_SIZE


def digits_before_eon(ids):
    """The leading digit run of a token list, stopping at the first <EON>."""
    out = []
    for i in ids:
        if i == EON_ID:
            break
        out.append(str(i))
    return "".join(out)


# --------------------------------------------------------------------------- #
# Primality: deterministic Miller-Rabin, no dependency for one function      #
# --------------------------------------------------------------------------- #

_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)

#: Longest digit-length this witness set still *proves* prime. Miller-Rabin
#: over _WITNESSES is deterministic below 3.3e24, i.e. every 24-digit number.
MAX_PROVEN_DIGITS = 24


def is_probable_prime(n):
    """Deterministic for every n < 3.3e24 (Miller-Rabin over _WITNESSES)."""
    if n < 2:
        return False
    for p in _WITNESSES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _WITNESSES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime_at_or_above(n):
    """Smallest prime >= n."""
    if n <= 2:
        return 2
    if n % 2 == 0:
        n += 1
    while not is_probable_prime(n):
        n += 2
    return n


def _digit_block(rng, min_digits, max_digits, n_primes):
    """`n_primes` primes as one flat digit+<EON> array."""
    out = []
    for _ in range(n_primes):
        d = rng.randint(min_digits, max_digits)
        lo, hi = 10 ** (d - 1), 10 ** d - 1
        p = next_prime_at_or_above(rng.randint(lo, hi))
        out.extend(int(c) for c in str(p))
        out.append(EON_ID)
    return np.asarray(out, dtype=np.int8)


# --------------------------------------------------------------------------- #
# Live corpus: one infinite digit stream per batch row                       #
# --------------------------------------------------------------------------- #

#: Primes per queue item. The queue, not the primality test, is the ceiling
#: (measured: throughput saturates around 4 workers and collapses at 12), so
#: items are batched to amortize the pickle/transfer cost per put.
_PRIMES_PER_BLOCK = 24


def _reservoir_worker(seed, min_digits, max_digits, queue):
    """
    Fill `queue` with digit blocks forever.

    A separate process, not a thread: CPython's `pow()` holds the GIL for the
    whole modular exponentiation, so Miller-Rabin does not release it and
    threads cannot reach the other cores (measured 1.00x on 8 threads).
    Blocks cross as int8 arrays rather than Python lists because the transfer
    is what saturates first.
    """
    rng = random.Random(seed)
    try:
        while True:
            queue.put(_digit_block(rng, min_digits, max_digits,
                                   _PRIMES_PER_BLOCK))
    except (KeyboardInterrupt, EOFError, BrokenPipeError):
        pass


class PrimeReservoir:
    """
    A shared pool of generated digit blocks, filled by worker processes.

    Generation is pure Python bignum arithmetic and the training step is GPU
    work, so the two overlap once generation is off the critical path — which
    is the whole point here. Every block is a whole number of primes, each
    terminated by <EON>, so blocks can be concatenated in any order and the
    result is still a valid prime stream.

    What this is NOT is per-row seeded: rows pull blocks from one shared
    queue, so which primes a given row sees is not a function of (seed, row).
    `--gen-workers 0` selects the inline generator when exact per-row
    reproducibility matters more than throughput.
    """

    def __init__(self, seed, min_digits, max_digits, workers, queue_blocks=256):
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue(maxsize=queue_blocks)
        self.procs = [
            ctx.Process(target=_reservoir_worker,
                        args=(hash((seed, i)) & 0x7FFFFFFF,
                              min_digits, max_digits, self.queue),
                        daemon=True)
            for i in range(workers)
        ]
        for p in self.procs:
            p.start()

    def block(self):
        return self.queue.get()

    def close(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            p.join(timeout=2)


class ReservoirRow:
    """
    One row's view of the reservoir: its own contiguous digit stream.

    Per-row buffering is not an optimization, it is the correctness
    requirement. The hidden state carries across chunks (`keep_state=True`),
    so a row's next chunk has to continue the text its state is about — a row
    that jumped elsewhere in the stream would present the first half of one
    number followed by the second half of another, and the model would be
    supervised on digit sequences that never existed.
    """

    __slots__ = ("reservoir", "buf")

    def __init__(self, reservoir):
        self.reservoir = reservoir
        self.buf = np.empty(0, dtype=np.int8)

    def take(self, n):
        while len(self.buf) < n + 1:
            self.buf = np.concatenate([self.buf, self.reservoir.block()])
        window = self.buf[:n + 1].astype(np.int64)
        self.buf = self.buf[n:]
        return window


class PrimeDigitSource:
    """
    One row's unbounded stream of digit tokens: primes separated by <EON>.

    Each row draws from its own seeded RNG and generates on demand — there is
    no file to read and no set of examples to exhaust or repeat, so "resume"
    simply means starting a fresh (seed-derived) stream rather than rewinding
    one.
    """

    def __init__(self, seed, min_digits, max_digits):
        self.rng = random.Random(seed)
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.buf = []
        self.cursor = 0

    def take(self, n):
        """Returns n+1 consecutive tokens; advances the cursor by n."""
        while len(self.buf) < self.cursor + n + 1:
            self.buf.extend(_digit_block(self.rng, self.min_digits,
                                         self.max_digits, 1).tolist())
        window = self.buf[self.cursor: self.cursor + n + 1]
        self.cursor += n
        # Compact periodically rather than every call: the list otherwise
        # grows without bound over a long run.
        if self.cursor > 1_000_000:
            self.buf = self.buf[self.cursor:]
            self.cursor = 0
        return window


class PrimeStreamShards:
    """
    B parallel readers over generated digit streams — the drop-in replacement
    for a corpus-shard reader when the corpus is generated instead of stored.
    Never wraps: the stream does not run out.

    With `workers > 0` every row draws from one shared PrimeReservoir filled
    by worker processes, which is what keeps generation off the training
    step's critical path. With `workers == 0` each row owns a seeded
    PrimeDigitSource and generates inline, which is slower but makes a row's
    digits a function of (seed, row, start_step).
    """

    def __init__(self, batch, chunk, device, seed, min_digits, max_digits,
                start_step=0, workers=0, reservoir=None):
        self.batch = batch
        self.chunk = chunk
        self.device = device
        # Only close what this object created: the autotuner shares one
        # reservoir across every rung of its ladder.
        self.owns_reservoir = reservoir is None and workers > 0
        if reservoir is None and workers > 0:
            # start_step folds into the seed so a --resume run draws a fresh
            # stream instead of replaying primes it already trained on.
            reservoir = PrimeReservoir(
                seed=hash((seed, start_step)) & 0x7FFFFFFF,
                min_digits=min_digits, max_digits=max_digits, workers=workers)
        self.reservoir = reservoir
        if reservoir is not None:
            self.rows = [ReservoirRow(reservoir) for _ in range(batch)]
        else:
            self.rows = [
                PrimeDigitSource(
                    seed=hash((seed, b, start_step)) & 0x7FFFFFFF,
                    min_digits=min_digits, max_digits=max_digits)
                for b in range(batch)
            ]

    def next(self):
        rows_x = np.empty((self.batch, self.chunk), dtype=np.int64)
        rows_y = np.empty((self.batch, self.chunk), dtype=np.int64)
        for b, row in enumerate(self.rows):
            window = row.take(self.chunk)
            rows_x[b] = window[:-1]
            rows_y[b] = window[1:]
        x = torch.from_numpy(rows_x).to(self.device, non_blocking=True)
        y = torch.from_numpy(rows_y).to(self.device, non_blocking=True)
        return x, y, False

    def tokens_per_step(self):
        return self.batch * self.chunk

    def state(self):
        return None, 0

    def restore(self, pos, wraps=0):
        pass  # nothing to restore: see start_step above.

    def close(self):
        if self.reservoir is not None and self.owns_reservoir:
            self.reservoir.close()
        self.reservoir = None


# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #

def build(cfg, vocab_size):
    input_ids, output_ids = cfg.io_ids()
    model = OdyssNet(
        num_neurons=cfg.neurons,
        input_ids=input_ids,
        output_ids=output_ids,
        device=cfg.device,
        pulse_mode=cfg.pulse_mode,
        activation=list(cfg.activation),
        weight_init=list(cfg.weight_init),
        gate=list(cfg.gates),
        hebb_type=cfg.hebb_type,
        hebb_res=cfg.hebb_res,
        attn_heads=cfg.attn_heads or None,
        attn_kv_heads=cfg.attn_kv_heads,
        attn_head_dim=cfg.attn_head_dim or None,
        attn_window=cfg.attn_window,
        attn_write=cfg.attn_write,
        attn_read=cfg.attn_read,
        attn_rope=cfg.attn_rope,
        attn_qk_norm=cfg.attn_qk_norm,
        attn_dropout=cfg.attn_dropout,
        dropout_rate=cfg.dropout,
        gradient_checkpointing=cfg.grad_ckpt,
        vocab_size=vocab_size,
        vocab_mode="discrete",
        tie_embeddings=cfg.tie_embeddings,
    )
    if cfg.compile:
        model.forward = torch.compile(model.forward)

    trainer = OdyssNetTrainer(model, lr=cfg.lr, device=cfg.device,
                              gradient_persistence=cfg.grad_persistence)
    trainer.loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    return model, trainer


def snapshot_state(model):
    snap = {"state": model.state.clone()}
    if model.hebb_type is not None:
        for name in ("t_hebb_state_W", "t_hebb_state_mem",
                     "s_hebb_state_W", "s_hebb_state_mem"):
            buf = getattr(model, name, None)
            if buf is not None:
                snap[name] = buf.clone()
    if getattr(model, "attn", None) is not None:
        snap["attn"] = model.attn.snapshot()
    return snap


def restore_state(model, snap):
    model.state = snap["state"]
    for name, buf in snap.items():
        if name == "state":
            continue
        if name == "attn":
            model.attn.restore(buf)
            continue
        getattr(model, name).copy_(buf)


def plasticity_advisory(cfg, model):
    if model.hebb_type is None:
        return
    paths = 2 if model.hebb_type == "both" else 1
    steps = cfg.chunk * (cfg.think_gap + 1)
    budget_gb = 2.0
    row_gb = (26 if paths == 1 else 35) * steps * cfg.neurons * 4 / 1e9
    trace_gb = row_gb * cfg.batch
    print(f"🧬 plasticity {model.hebb_type}/{model.hebb_res} | "
          f"{steps} steps x batch {cfg.batch} x {cfg.neurons} neurons | "
          f"trace kept for backward {trace_gb:.1f} GB")
    if trace_gb > budget_gb:
        print(f"⚠️  that trace alone is {trace_gb:.1f} GB. It is linear in the "
              f"batch and in the step count — try --batch "
              f"{max(1, int(budget_gb / row_gb))} or a shorter --chunk.")


def attention_advisory(cfg, model):
    attn = getattr(model, "attn", None)
    if attn is None:
        return
    params = sum(p.numel() for p in attn.parameters())
    writes = cfg.chunk if cfg.attn_write == "token" else cfg.chunk * (cfg.think_gap + 1)
    train_gb = attn.training_cache_bytes(cfg.batch, writes) / 1e9
    print(f"👁️  attention {attn.heads}x{attn.head_dim} "
          f"({attn.kv_heads} kv head{'s' if attn.kv_heads > 1 else ''}) | "
          f"window {attn.window} | write per {cfg.attn_write} | "
          f"{params/1e6:.2f}M params | "
          f"KV kept for backward {train_gb:.2f} GB "
          f"({writes} writes/step at batch {cfg.batch})")
    if train_gb > 2.0:
        smaller = max(1, int(cfg.batch * 2.0 / max(train_gb, 1e-9)))
        print(f"⚠️  that KV term alone is {train_gb:.1f} GB. It grows with "
              f"chunk² — try --batch {smaller}, a shorter --chunk, or "
              f"--attn-kv-heads 1 (already the default) before blaming the "
              f"core.")


# --------------------------------------------------------------------------- #
# Evaluation                                                                  #
# --------------------------------------------------------------------------- #

class Validator:
    """
    Fixed held-out evaluation: a deterministic set of generated primes,
    independent of --seed, so numbers from different arms (and different
    runs of this script) are directly comparable.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.chunk = cfg.chunk
        self.batch = cfg.val_batch
        self.n_chunks = max(cfg.val_warmup_chunks + 1,
                            cfg.val_tokens // (self.batch * cfg.chunk))
        length = self.n_chunks * cfg.chunk + 1
        rows = [
            PrimeDigitSource(
                seed=hash((cfg.val_seed, b)) & 0x7FFFFFFF,
                min_digits=cfg.min_digits, max_digits=cfg.max_digits)
            for b in range(self.batch)
        ]
        self.tokens = np.asarray([row.take(length - 1) for row in rows],
                                 dtype=np.int64)  # (batch, length)
        self.scored_chunks = self.n_chunks - cfg.val_warmup_chunks
        self.scored_tokens = self.batch * self.scored_chunks * cfg.chunk

    @torch.no_grad()
    def run(self, model):
        cfg = self.cfg
        was_training = model.training
        snap = snapshot_state(model)
        model.eval()
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return self._score(model)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
            restore_state(model, snap)
            if was_training:
                model.train()

    def _score(self, model):
        cfg = self.cfg
        vocab = model.output_decoder.out_features
        steps = self.chunk * (cfg.think_gap + 1)
        model.reset_state(batch_size=self.batch)

        total_nll = 0.0
        shard_nll = torch.zeros(self.batch, device=cfg.device)
        amp = torch.amp.autocast(
            device_type="cuda" if cfg.device.startswith("cuda") else "cpu",
            enabled=cfg.val_amp and cfg.device.startswith("cuda"))
        for c in range(self.n_chunks):
            off = c * self.chunk
            x = torch.from_numpy(self.tokens[:, off: off + self.chunk]).to(cfg.device)
            y = torch.from_numpy(self.tokens[:, off + 1: off + self.chunk + 1]) \
                .to(cfg.device).reshape(-1)

            with amp:
                logits, _ = model(x, steps=steps, return_sequence=True)
            if c < cfg.val_warmup_chunks:
                continue
            per_row = F.cross_entropy(
                logits.reshape(-1, vocab).float(), y,
                reduction="none").view(self.batch, -1).sum(dim=1)
            shard_nll += per_row
            total_nll += float(per_row.sum())

        shard_loss = (shard_nll / (self.scored_chunks * self.chunk)).tolist()
        nll_per_token = total_nll / self.scored_tokens
        median = sorted(shard_loss)[len(shard_loss) // 2]
        failed = sum(1 for s in shard_loss if s > FAIL_NATS)
        return {
            "val_loss": nll_per_token,
            "val_ppl": math.exp(min(nll_per_token, 30.0)),
            "val_p50": median,
            "val_coldfail": failed / len(shard_loss),
        }


# --------------------------------------------------------------------------- #
# Generation                                                                  #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def generate(model, tokenizer, cfg, prompt="13", length=32, min_length=0,
            temperature=0.0, top_k=4, top_p=0.9):
    """
    Completes `prompt`'s digits, stopping as soon as <EON> is emitted.

    `temperature=0` is greedy and the default: a completion is either prime or
    it is not, so a run's answer should not change between two invocations of
    the same checkpoint. Sampling (and with it top_k/top_p, which only shape a
    distribution being drawn from) is opt-in via a positive temperature.

    `min_length` counts the digits of the whole number, prompt included, and
    holds the terminator closed until that many exist — so a model that has
    learned to answer every prompt with the shortest prime it can reach is
    still asked for a long one. The mask goes on the logit before temperature
    and top-k, so greedy and sampled decoding are constrained identically.
    """
    was_training = model.training
    snap = snapshot_state(model)
    model.eval()

    ids = tokenizer.encode(prompt) or [tokenizer.bos_id]
    gap = cfg.think_gap + 1
    model.reset_state(batch_size=1)

    x = torch.tensor([ids], dtype=torch.long, device=cfg.device)
    model(x, steps=len(ids) * gap, return_sequence=False)

    n_digits = len(digits_before_eon(ids))
    last = ids[-1]
    for _ in range(length):
        step_in = torch.tensor([[last]], dtype=torch.long, device=cfg.device)
        logits, _ = model(step_in, steps=gap, return_sequence=True)
        logits = logits[0, -1, :].float()

        if n_digits < min_length:
            logits[EON_ID] = float("-inf")

        if temperature <= 0:
            last = int(torch.argmax(logits).item())
            ids.append(last)
            if last == EON_ID:
                break
            n_digits += 1
            continue

        logits = logits / temperature
        if top_k:
            kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if 0 < top_p < 1.0:
            order = torch.argsort(logits, descending=True)
            cum = torch.cumsum(torch.softmax(logits[order], dim=-1), dim=-1)
            drop = cum > top_p
            drop[1:] = drop[:-1].clone()
            drop[0] = False
            logits = logits.masked_fill(
                torch.zeros_like(drop).scatter(0, order, drop), float("-inf"))

        probs = torch.softmax(logits, dim=0)
        if not torch.isfinite(probs).all() or probs.sum() <= 0:
            probs = torch.ones_like(probs) / probs.numel()
        last = int(torch.multinomial(probs, 1).item())
        ids.append(last)
        if last == EON_ID:
            break
        n_digits += 1

    restore_state(model, snap)
    if was_training:
        model.train()
    return tokenizer.decode(ids)


# --------------------------------------------------------------------------- #
# Empirical batch autotune                                                   #
# --------------------------------------------------------------------------- #

def autotune_batch(cfg, vocab_size, ladder=(8, 32, 128, 256, 512, 1024, 2048, 4096)):
    print("\n⚖️  Autotuning batch size (measured tokens/s, not estimated)")
    set_seed(cfg.seed)
    model, trainer = build(cfg, vocab_size)
    steps = cfg.chunk * (cfg.think_gap + 1)
    flatten = lambda o: o.reshape(-1, o.shape[-1])

    best, best_rate = ladder[0], 0.0
    # One reservoir for the whole ladder: worker spawn and queue warmup cost
    # seconds, and paying them inside a rung's timed region would measure
    # startup rather than throughput.
    reservoir = None
    if cfg.gen_workers > 0:
        reservoir = PrimeReservoir(cfg.seed, cfg.min_digits, cfg.max_digits,
                                   cfg.gen_workers)
    try:
        for b in ladder:
            shards = PrimeStreamShards(b, cfg.chunk, cfg.device, cfg.seed,
                                       cfg.min_digits, cfg.max_digits,
                                       reservoir=reservoir)
            try:
                for i in range(3):
                    x, y, _ = shards.next()
                    trainer.train_batch(x, y.reshape(-1), thinking_steps=steps,
                                        full_sequence=True, output_transform=flatten,
                                        keep_state=(i > 0))
                _sync(cfg.device)
                t0 = time.time()
                for _ in range(4):
                    x, y, _ = shards.next()
                    trainer.train_batch(x, y.reshape(-1), thinking_steps=steps,
                                        full_sequence=True, output_transform=flatten,
                                        keep_state=True)
                _sync(cfg.device)
                rate = 4 * b * cfg.chunk / (time.time() - t0)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                print(f"   batch {b:>4}: OOM — stopping ladder")
                trainer.optimizer.zero_grad(set_to_none=True)
                _empty_cache(cfg.device)
                break

            mark = ""
            if rate > best_rate * 1.03:
                best, best_rate, mark = b, rate, "  <-- best"
            print(f"   batch {b:>4}: {rate:9,.0f} tok/s{mark}")
            if rate < best_rate * 0.85:
                break
    finally:
        if reservoir is not None:
            reservoir.close()

    del model, trainer
    _empty_cache(cfg.device)
    print(f"   selected batch = {best} ({best_rate:,.0f} tok/s)")
    return best


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _empty_cache(device):
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Training session                                                           #
# --------------------------------------------------------------------------- #

ARCH_FIELDS = ("neurons", "n_in", "n_out",
               "activation", "weight_init", "gates", "hebb_type", "hebb_res",
               "tie_embeddings", "think_gap", "pulse_mode",
               "attn_heads", "attn_kv_heads", "attn_head_dim", "attn_window",
               "attn_write", "attn_read", "attn_rope", "attn_qk_norm")

RESUME_FIELDS = ("neurons", "n_in", "n_out",
                 "gates", "hebb_type", "hebb_res", "tie_embeddings",
                 "attn_heads", "attn_kv_heads", "attn_head_dim", "attn_qk_norm")


def adopt_saved_arch(cfg, path, fields):
    saved = torch.load(path, map_location="cpu").get("cfg")
    if not saved:
        return cfg
    changes = {}
    for k in fields:
        if k not in saved:
            continue
        want = tuple(saved[k]) if isinstance(getattr(cfg, k), tuple) else saved[k]
        if want != getattr(cfg, k):
            changes[k] = want
    if changes:
        print(f"🔧 Adopting checkpoint architecture: {changes}")
    return replace(cfg, **changes)


def ckpt_paths(cfg):
    os.makedirs(CKPT_DIR, exist_ok=True)
    base = os.path.join(CKPT_DIR, f"prime_odyss_{cfg.tag}")
    return base + "_latest.pth", base + "_best.pth"


def guard_overwrite(cfg, overwrite=False):
    latest, best = ckpt_paths(cfg)
    existing = [p for p in (latest, best) if os.path.exists(p)]
    if not existing or overwrite:
        return
    raise SystemExit(
        f"\n✋ Refusing to overwrite existing checkpoints for tag '{cfg.tag}':\n"
        + "".join(f"     {p}\n" for p in existing)
        + f"\n   Continue that run:   --mode train --tag {cfg.tag} --resume\n"
        f"   Start somewhere new: --mode train --tag {cfg.tag}_v2\n"
        f"   Overwrite anyway:    --mode train --tag {cfg.tag} --overwrite\n"
    )


def run_session(cfg, tokenizer, budget_sec=0.0, resume=False, resume_best=False,
                quiet=False, sample_every=0, save=True):
    vocab_size = tokenizer.get_vocab_size()

    set_seed(cfg.seed)
    if cfg.batch <= 0:
        cfg = replace(cfg, batch=autotune_batch(cfg, vocab_size))
        set_seed(cfg.seed)

    model, trainer = build(cfg, vocab_size)
    validator = Validator(cfg)
    latest_path, best_path = ckpt_paths(cfg)

    best_val = float("inf")
    start_step = 0
    resume_path = best_path if resume_best else latest_path
    flag = "--resume-best" if resume_best else "--resume"
    if resume and not os.path.exists(resume_path):
        if resume_best and os.path.exists(latest_path):
            raise SystemExit(
                f"\n✋ --resume-best: no best checkpoint at {resume_path}, but "
                f"tag '{cfg.tag}' has a latest one.\n"
                f"   Starting fresh would overwrite it at the first "
                f"evaluation, so this run stops instead.\n"
                f"   Continue from latest:  --mode train --tag {cfg.tag} "
                f"--resume\n"
            )
        print(f"ℹ️  {flag} given but no checkpoint at {resume_path}; "
              f"starting fresh.")
    if resume and os.path.exists(resume_path):
        try:
            data = load_checkpoint(model, trainer.optimizer, resume_path,
                                   device=cfg.device, strict=True, lr=cfg.lr)
        except Exception as e:
            raise SystemExit(
                f"\n✋ Could not load the checkpoint for tag '{cfg.tag}':\n"
                f"     {e}\n\n"
                f"   The file is intact; this run refuses to overwrite it with "
                f"a fresh model.\n"
                f"   Train elsewhere:   --mode train --tag {cfg.tag}_v2\n"
                f"   Start over anyway: --mode train --tag {cfg.tag} --overwrite "
                f"(destroys it)\n"
            ) from e

        if cfg.lr is None and cfg.lr_force_auto:
            switched = any(g.get('lr') is not None
                           for g in trainer.optimizer.param_groups)
            for g in trainer.optimizer.param_groups:
                g['lr'] = None
            if switched:
                print("🔁 --lr auto: checkpoint was fixed-rate; optimizer "
                      "returned to ChaosGrad's online estimate.")
        best_val = data.get("best_val", float("inf"))
        start_step = int(data.get("step", 0))

        ts = data.get("trainer_state_dict")
        if ts:
            try:
                trainer.load_state_dict(ts)
            except Exception as e:
                print(f"⚠️  Weights and optimizer resumed, but the trainer "
                      f"state did not ({e}). Continuing with the loaded model; "
                      f"AMP scaler and anomaly-detector history restart.")
        print(f"📂 Resumed from {os.path.basename(resume_path)} at step "
              f"{start_step:,} (best val PPL {math.exp(min(best_val,30)):.2f})")
        if resume_best:
            print(f"   ↩️  Rewound to the best checkpoint: step counter and "
                  f"optimizer state both come from it. The next evaluation "
                  f"rewrites {os.path.basename(latest_path)}.")

    # The digit stream is generated, not stored, so there is no position to
    # restore — folding start_step into the row seeds (see PrimeStreamShards)
    # is what keeps a resumed run from replaying primes it already trained on.
    shards = PrimeStreamShards(cfg.batch, cfg.chunk, cfg.device, cfg.seed,
                               cfg.min_digits, cfg.max_digits,
                               start_step=start_step, workers=cfg.gen_workers)

    live_lr = trainer.optimizer.param_groups[0].get('lr') \
        if trainer.optimizer.param_groups else cfg.lr
    if not quiet:
        attention_advisory(cfg, model)
        plasticity_advisory(cfg, model)
        print(f"\n🧠 {model.get_num_params():,} trainable params | "
              f"{cfg.neurons} neurons | in {cfg.n_in} / out {cfg.n_out} | "
              f"gap {cfg.think_gap} | chunk {cfg.chunk} | batch {cfg.batch} | "
              f"digits {cfg.min_digits}-{cfg.max_digits} | "
              f"lr {'auto' if live_lr is None else live_lr}"
              + (f" | hebb {cfg.hebb_type}/{cfg.hebb_res}" if cfg.hebb_type else ""))
        if (live_lr is None) != (cfg.lr is None):
            print(f"ℹ️  Resumed optimizer keeps the checkpoint's "
                  f"{'auto' if live_lr is None else f'fixed-rate ({live_lr})'} "
                  f"mode; pass an explicit --lr to change it.")

    steps_per_chunk = cfg.chunk * (cfg.think_gap + 1)
    flatten = lambda o: o.reshape(-1, o.shape[-1])

    metrics = {k: float("nan") for k in
               ("val_loss", "val_ppl", "val_p50", "val_coldfail")}
    tokens_seen = 0
    step = start_step
    running = 0.0
    running_n = 0
    keep = False
    t_start = time.time()
    interrupted = False

    try:
        while True:
            if budget_sec and time.time() - t_start >= budget_sec:
                break
            if cfg.max_steps and step - start_step >= cfg.max_steps:
                break

            x, y, _ = shards.next()
            if keep and cfg.cold_start_every:
                hit = torch.rand(model.state.shape[0], device=model.state.device) \
                    < (1.0 / cfg.cold_start_every)
                model.reset_rows(hit)

            loss = trainer.train_batch(
                x, y.reshape(-1),
                thinking_steps=steps_per_chunk,
                full_sequence=True,
                output_transform=flatten,
                keep_state=keep,
            )
            keep = True
            step += 1
            tokens_seen += shards.tokens_per_step()
            running += loss
            running_n += 1

            if not quiet and cfg.log_every and step % cfg.log_every == 0:
                el = time.time() - t_start
                avg = running / max(running_n, 1)
                print(f"step {step:>7,} | loss {avg:6.4f} | ppl {math.exp(min(avg,30)):8.2f} | "
                      f"lr {trainer._current_lr():.2e} | "
                      f"{tokens_seen/max(el,1e-6):7,.0f} tok/s | {tokens_seen/1e6:6.2f}M tok | "
                      f"{el/60:5.1f}m")
                running, running_n = 0.0, 0

            if cfg.eval_every and step % cfg.eval_every == 0:
                metrics = validator.run(model)
                mark = ""
                if metrics["val_loss"] < best_val:
                    best_val = metrics["val_loss"]
                    mark = "  🏆"
                    if save:
                        _save(cfg, model, trainer, shards, step, best_val, metrics, best_path)
                if not quiet:
                    print(f"   ↳ VAL  loss {metrics['val_loss']:.4f} | "
                          f"ppl {metrics['val_ppl']:.2f} | "
                          f"p50 {metrics['val_p50']:.3f} | "
                          f"coldfail {metrics['val_coldfail']:.1%}{mark}")
                if save:
                    _save(cfg, model, trainer, shards, step, best_val, metrics, latest_path)
                if sample_every and (step // cfg.eval_every) % sample_every == 0:
                    sample = generate(model, tokenizer, cfg, length=32)
                    digits = digits_before_eon(tokenizer.encode(sample))
                    prime = digits and is_probable_prime(int(digits))
                    print(f"   ── sample ── {sample}"
                          f" ({'prime ✅' if prime else 'not prime ❌' if digits else 'no EON'})")
    except KeyboardInterrupt:
        interrupted = True
        print("\n⏹️  Interrupted — finishing cleanly.")

    elapsed = max(time.time() - t_start, 1e-6)
    # Daemon workers die with the parent, but a sweep runs many sessions in
    # one process, so a session that does not release its own workers leaves
    # every later arm competing with them for cores.
    shards.close()
    if step > start_step:
        metrics = validator.run(model)
        if save:
            if metrics["val_loss"] < best_val:
                best_val = metrics["val_loss"]
                _save(cfg, model, trainer, shards, step, best_val, metrics, best_path)
            _save(cfg, model, trainer, shards, step, best_val, metrics, latest_path)

    metrics.update({
        "tokens": tokens_seen,
        "steps": step - start_step,
        "tok_s": tokens_seen / elapsed,
        "minutes": elapsed / 60.0,
        "params": model.get_num_params(),
        "batch": cfg.batch,
        "interrupted": interrupted,
    })
    return metrics, model, trainer, tokenizer


def _save(cfg, model, trainer, shards, step, best_val, metrics, path):
    pos, wraps = shards.state()
    save_checkpoint(
        model, trainer.optimizer, step, metrics.get("val_loss", float("nan")), path,
        extra_data={
            "cfg": {k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in asdict(cfg).items()},
            "stream": {"pos": pos, "wraps": wraps},
            "best_val": best_val,
            "step": step,
            "metrics": metrics,
            "trainer_state_dict": trainer.state_dict(),
        },
    )


# --------------------------------------------------------------------------- #
# Sweeps                                                                      #
# --------------------------------------------------------------------------- #

SWEEPS = {
    "gap": [
        ("gap0", dict(think_gap=0)),
        ("gap1", dict(think_gap=1)),
        ("gap3", dict(think_gap=3)),
        ("gap5", dict(think_gap=5)),
    ],
    "arch": [
        ("baseline",   dict()),
        ("core_gate",  dict(gates=("none", "sigmoid", "identity"))),
        ("mem_off",    dict(gates=("none", "none", "none"))),
        ("hebb_temp",  dict(hebb_type="temporal", hebb_res="neuron")),
        ("hebb_both",  dict(hebb_type="both", hebb_res="neuron")),
        ("lr_fixed",   dict(lr=1e-4)),
        ("tied_embed", dict(tie_embeddings=True, n_in=16, n_out=16)),
    ],
    "coldstart": [
        ("never", dict(cold_start_every=0)),
        ("c128",  dict(cold_start_every=128)),
        ("c32",   dict(cold_start_every=32)),
        ("c8",    dict(cold_start_every=8)),
    ],
    "optim": [
        ("auto_b128",   dict(batch=128)),
        ("auto_b1024",  dict(batch=1024)),
        ("fix1e4_b128", dict(batch=128, lr=1e-4)),
        ("fix1e4_b1k",  dict(batch=1024, lr=1e-4)),
        ("fix3e4_b1k",  dict(batch=1024, lr=3e-4)),
        ("fix1e3_b1k",  dict(batch=1024, lr=1e-3)),
    ],
    "batch": [
        ("b64",   dict(batch=64)),
        ("b128",  dict(batch=128)),
        ("b256",  dict(batch=256)),
        ("b512",  dict(batch=512)),
        ("b1024", dict(batch=1024)),
    ],
    "attn": [
        ("off",        dict(attn_heads=0)),
        ("mqa4",       dict(attn_heads=4)),
        ("mha4",       dict(attn_heads=4, attn_kv_heads=4)),
        ("window32",   dict(attn_heads=4, attn_window=32)),
        ("no_rope",    dict(attn_heads=4, attn_rope=False)),
        ("read_token", dict(attn_heads=4, attn_read="token")),
        ("write_step", dict(attn_heads=4, attn_write="step")),
    ],
    "window": [
        ("chunk8",   dict(chunk=8)),
        ("chunk16",  dict(chunk=16)),
        ("chunk48",  dict(chunk=48)),
        ("ckpt_on",  dict(chunk=48, grad_ckpt=True)),
    ],
    # Is the digit range itself a difficulty knob worth separating from
    # architecture? Longer numbers mean more steps before <EON> can fire.
    "digits": [
        ("d1_4",   dict(min_digits=1, max_digits=4)),
        ("d1_12",  dict(min_digits=1, max_digits=12)),
        ("d1_24",  dict(min_digits=1, max_digits=24)),
        ("d18_24", dict(min_digits=18, max_digits=24)),
    ],
}


def run_sweep(cfg, tokenizer, name, minutes, arms=None):
    plan = SWEEPS[name]
    if arms:
        wanted = {a.strip() for a in arms.split(",")}
        plan = [p for p in plan if p[0] in wanted]
        if not plan:
            raise SystemExit(f"No arms named {sorted(wanted)} in sweep '{name}'")

    budget = minutes * 60.0
    print(f"\n{'='*78}")
    print(f"🔬 SWEEP '{name}' — {len(plan)} arms x {minutes:.1f} min "
          f"(compute-matched, seed {cfg.seed})")
    print(f"{'='*78}")

    results = []
    for i, (arm, over) in enumerate(plan, 1):
        arm_cfg = replace(cfg, tag=f"sweep_{name}_{arm}", eval_every=0, **over)
        print(f"\n[{i}/{len(plan)}] ▶ {arm}: {over or 'baseline'}")
        try:
            m, model, _, tok = run_session(
                arm_cfg, tokenizer, budget_sec=budget, quiet=True, save=False)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"   ✗ OOM — arm skipped")
            _empty_cache(cfg.device)
            continue
        m["arm"] = arm
        results.append(m)
        print(f"   loss {m['val_loss']:.4f} | ppl {m['val_ppl']:8.2f} | "
              f"p50 {m['val_p50']:.3f} | coldfail {m['val_coldfail']:.1%} | "
              f"{m['tokens']/1e6:.2f}M tok | {m['tok_s']:,.0f} tok/s | "
              f"{m['params']:,} params")
        print("   " + generate(model, tok, arm_cfg, length=32))
        del model
        _empty_cache(cfg.device)

    if not results:
        return results

    results.sort(key=lambda r: (r["val_p50"], r["val_coldfail"]))
    print(f"\n{'='*86}")
    print(f"🏁 SWEEP '{name}' RESULTS — ranked by median cold-start shard loss")
    print(f"{'='*86}")
    print(f"{'arm':<12} {'p50 loss':>9} {'p50 ppl':>9} {'coldfail':>9} "
          f"{'pooled':>9} {'Mtokens':>9} {'tok/s':>9}")
    print("-" * 86)
    for r in results:
        print(f"{r['arm']:<12} {r['val_p50']:>9.4f} "
              f"{math.exp(min(r['val_p50'], 30)):>9.2f} {r['val_coldfail']:>8.1%} "
              f"{r['val_loss']:>9.3f} "
              f"{r['tokens']/1e6:>9.2f} {r['tok_s']:>9,.0f}")
    print("-" * 86)
    print(f"🥇 {results[0]['arm']}")

    out = os.path.join(CKPT_DIR, f"sweep_{name}_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"📄 {out}")
    return results


# --------------------------------------------------------------------------- #
# Smoke test                                                                  #
# --------------------------------------------------------------------------- #

def run_smoke(cfg, tokenizer):
    print(f"\n{'='*78}")
    print("🔥 SMOKE TEST")
    print(f"{'='*78}")

    for stale in glob.glob(os.path.join(CKPT_DIR, "prime_odyss_smoke*.pth")):
        os.remove(stale)

    base = replace(
        cfg, neurons=48, n_in=12, n_out=16, chunk=6, batch=4, think_gap=1,
        min_digits=1, max_digits=3,
        max_steps=12, eval_every=6, log_every=6, val_tokens=4000, val_batch=8,
        # Inline generation: a dozen 12-step sessions would otherwise pay
        # worker spawn repeatedly, and a smoke test asserts wiring rather
        # than throughput. The reservoir path gets its own variant below.
        val_warmup_chunks=1, gen_workers=0, tag="smoke",
    )

    variants = [
        ("plain",     dict()),
        ("hebbian",   dict(hebb_type="both", hebb_res="neuron")),
        ("gated",     dict(gates=("none", "sigmoid", "sigmoid"))),
        ("grad_ckpt", dict(grad_ckpt=True, lr=1e-4)),
        ("gap0",      dict(think_gap=0)),
        ("attn",      dict(attn_heads=4)),
        ("attn_mha",  dict(attn_heads=4, attn_kv_heads=4, attn_window=4,
                           attn_write="step", attn_rope=False)),
        ("attn_ckpt", dict(attn_heads=2, grad_ckpt=True, lr=1e-4)),
        # The reservoir is the default path for real runs, so one variant has
        # to actually spawn workers, pull through the queue and release them.
        ("reservoir", dict(gen_workers=2)),
    ]

    ok = True
    for name, over in variants:
        c = replace(base, **over)
        t0 = time.time()
        try:
            m, model, trainer, tok = run_session(c, tokenizer, quiet=True, save=False)
            txt = generate(model, tok, c, prompt="1", length=12)
            assert math.isfinite(m["val_loss"]), "non-finite validation loss"
            assert m["steps"] == c.max_steps, f"ran {m['steps']} of {c.max_steps} steps"
            diag = trainer.get_diagnostics()
            print(f"  ✅ {name:<10} loss {m['val_loss']:6.3f} | p50 {m['val_p50']:6.3f} | "
                  f"lr {diag['current_lr']:.2e} | "
                  f"{time.time()-t0:4.1f}s | {txt[:20]!r}")
        except Exception as e:
            ok = False
            print(f"  ❌ {name:<10} {type(e).__name__}: {e}")

    print("\n  → checkpoint round-trip")
    for label, over in (("plain", dict()), ("attn", dict(attn_heads=4))):
        try:
            c = replace(base, tag=f"smoke_ckpt_{label}", eval_every=0, **over)
            _, model1, _, _ = run_session(c, tokenizer, quiet=True, save=True)
            validator = Validator(c)
            v1 = validator.run(model1)["val_loss"]
            del model1

            model2, trainer2 = build(c, tokenizer.get_vocab_size())
            load_checkpoint(model2, trainer2.optimizer, ckpt_paths(c)[0],
                            device=c.device, strict=True)
            v2 = validator.run(model2)["val_loss"]
            if abs(v1 - v2) < 1e-4:
                print(f"  ✅ round-trip {label:<6} {v1:.6f} == {v2:.6f}")
            else:
                ok = False
                print(f"  ❌ round-trip {label:<6} {v1:.6f} != {v2:.6f}")
        except Exception as e:
            ok = False
            print(f"  ❌ round-trip {label:<6} {type(e).__name__}: {e}")

    print("\n  → learning check (200 steps on a tiny digit range)")
    c = replace(base, max_steps=200, eval_every=0, log_every=0, tag="smoke_learn",
               min_digits=1, max_digits=2)
    m, model, trainer, tok = run_session(c, tokenizer, quiet=True, save=False)
    v = Validator(c).run(model)
    uniform = math.log(tokenizer.get_vocab_size())
    print(f"  {'✅' if v['val_loss'] < uniform else '❌'} val loss "
          f"{v['val_loss']:.3f} vs uniform-guess {uniform:.3f}")
    ok = ok and v["val_loss"] < uniform

    print(f"\n{'🎉 SMOKE PASSED' if ok else '💥 SMOKE FAILED'}")
    return ok


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

EPILOG = """\
examples:
  # end-to-end self-test; safe to run twice, touches no real checkpoint
  %(prog)s --mode smoke
  %(prog)s --mode smoke --device cpu

  # start a fresh run under a new tag (refuses to clobber an existing one)
  %(prog)s --mode train --tag base --minutes 10

  # continue it
  %(prog)s --mode train --tag base --resume --minutes 10

  # compute-matched ablations; every arm gets the same wall-clock
  %(prog)s --mode sweep --sweep gap  --minutes 3
  %(prog)s --mode sweep --sweep attn --minutes 3
  %(prog)s --mode sweep --sweep digits --minutes 3

  # score or sample a saved checkpoint (architecture is read from the file)
  %(prog)s --mode eval --tag base
  %(prog)s --mode gen  --tag base --prompt "13"

  # demand a long completion: <EON> stays closed until 20 digits exist
  %(prog)s --mode gen  --tag base --prompt "13" --min-length 20

  # try longer target numbers
  %(prog)s --mode train --tag long --min-digits 6 --max-digits 10 --minutes 10

  # more generator processes for a large batch; 0 generates inline, which is
  # slower but makes each row's digits a function of (seed, row)
  %(prog)s --mode train --tag big --batch 1024 --gen-workers 8
  %(prog)s --mode train --tag repro --gen-workers 0
"""

_STALE = (". If the library gained this name recently, the accepted list in "
          "parse_args() needs updating.")


def parse_args():
    d = Cfg()
    p = argparse.ArgumentParser(
        prog="experiment_prime.py",
        description=__doc__,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    g = p.add_argument_group("mode")
    g.add_argument("--mode", default="train",
                   choices=["train", "sweep", "smoke", "eval", "gen"],
                   help="train: (resumable) training loop. sweep: compute-matched "
                        "ablation. smoke: fast self-test. eval/gen: score or sample "
                        "a saved checkpoint. (default: %(default)s)")
    g.add_argument("--sweep", default="gap", choices=sorted(SWEEPS),
                   help="which ablation preset to run in --mode sweep "
                        "(default: %(default)s)")
    g.add_argument("--arms", default=None, metavar="A,B",
                   help="comma-separated subset of the preset's arms, e.g. never,c32")

    g = p.add_argument_group(
        "prime corpus",
        "Generated live: every batch samples fresh random primes, so there is "
        "no dataset file and nothing ever repeats.")
    g.add_argument("--min-digits", type=int, default=d.min_digits, metavar="N",
                   help="shortest digit-length sampled for a target prime "
                        "(default: %(default)s)")
    g.add_argument("--max-digits", type=int, default=d.max_digits, metavar="N",
                   help=f"longest digit-length sampled for a target prime; "
                        f"capped at {MAX_PROVEN_DIGITS}, the largest this "
                        f"script's witness set still proves prime rather than "
                        f"probably-prime (default: %(default)s)")
    g.add_argument("--val-seed", type=int, default=d.val_seed, metavar="N",
                   help="seeds the held-out validation primes, kept separate "
                        "from --seed so validation never draws the training "
                        "stream (default: %(default)s)")
    g.add_argument("--gen-workers", type=int, default=d.gen_workers, metavar="N",
                   help="worker processes generating primes into a shared "
                        "reservoir, so generation overlaps the training step "
                        "instead of blocking it. Threads cannot help here "
                        "(CPython's pow() holds the GIL), and the queue "
                        "saturates around 4 workers. 0 generates inline, "
                        "which is slower but makes each row's digits a "
                        "function of (seed, row). (default: %(default)s)")

    g = p.add_argument_group("architecture")
    g.add_argument("--neurons", type=int, default=d.neurons, metavar="N",
                   help="size of the NxN chaos core (default: %(default)s)")
    g.add_argument("--n-in", type=int, default=d.n_in, metavar="N",
                   help="neurons receiving the digit embedding (default: %(default)s)")
    g.add_argument("--n-out", type=int, default=d.n_out, metavar="N",
                   help="neurons the vocab decoder reads; n_in + n_out must be "
                        "<= --neurons (default: %(default)s)")
    g.add_argument("--think-gap", type=int, default=d.think_gap, metavar="N",
                   help="extra echo steps per digit; total steps per digit is N+1 "
                        "(default: %(default)s)")
    g.add_argument("--injection", default="pulse" if d.pulse_mode else "continuous",
                   choices=("pulse", "continuous"),
                   help="sets the model's pulse_mode (default: %(default)s)")
    g.add_argument("--activation", default=",".join(d.activation),
                   metavar="ENC,CORE,MEM",
                   help="three activations: encoder/decoder, the core step, and "
                        "memory feedback (default: %(default)s)")
    g.add_argument("--weight-init", default=",".join(d.weight_init),
                   metavar="ENC,CORE,MEM,GATE",
                   help="four initialization strategies (default: %(default)s)")
    g.add_argument("--gates", default=",".join(d.gates), metavar="IN,CORE,MEM",
                   help="three gate activations; 'none' disables a gate outright "
                        "(default: %(default)s)")
    g.add_argument("--hebb", default="none",
                   choices=["none", "temporal", "spatial", "both"],
                   help="Hebbian plasticity mechanism (default: %(default)s)")
    g.add_argument("--hebb-res", default=d.hebb_res,
                   choices=["global", "neuron"],
                   help="plasticity resolution (default: %(default)s)")
    g.add_argument("--tie-embeddings", action="store_true",
                   help="share embed/decoder weights; requires n_in == n_out")
    g.add_argument("--dropout", type=float, default=d.dropout, metavar="P",
                   help="dropout applied every thinking step (default: %(default)s)")

    g = p.add_argument_group(
        "attention",
        "Temporal attention: at every thinking step the state queries a cache "
        "of the states before it. Off unless --attn-heads is given.")
    g.add_argument("--attn-heads", type=int, default=d.attn_heads, metavar="N",
                   help="query heads; 0 disables attention entirely (default: %(default)s)")
    g.add_argument("--attn-kv-heads", type=int, default=d.attn_kv_heads, metavar="N",
                   help="key/value heads, shared across query heads (default: %(default)s)")
    g.add_argument("--attn-head-dim", type=int, default=d.attn_head_dim, metavar="N",
                   help="width per head; 0 derives it from --neurons and "
                        "--attn-heads (default: %(default)s)")
    g.add_argument("--attn-window", type=int, default=d.attn_window, metavar="N",
                   help="cache entries a query can see (default: %(default)s)")
    g.add_argument("--attn-write", default=d.attn_write, choices=("token", "step"),
                   help="'token' writes one cache entry per input digit "
                        "(default: %(default)s)")
    g.add_argument("--attn-read", default=d.attn_read, choices=("token", "step"),
                   help="'step' queries the cache every thinking step "
                        "(default: %(default)s)")
    g.add_argument("--attn-rope", action=argparse.BooleanOptionalAction,
                   default=d.attn_rope,
                   help="rotary position embedding on each written key "
                        "(default: %(default)s)")
    g.add_argument("--attn-qk-norm", action=argparse.BooleanOptionalAction,
                   default=d.attn_qk_norm,
                   help="RMSNorm on queries and keys before the dot product "
                        "(default: %(default)s)")
    g.add_argument("--attn-dropout", type=float, default=d.attn_dropout, metavar="P",
                   help="dropout on the attention weights during training "
                        "(default: %(default)s)")

    g = p.add_argument_group("optimization")
    g.add_argument("--batch", type=int, default=d.batch, metavar="N",
                   help="parallel digit streams; -1 measures throughput and "
                        "picks the fastest (default: %(default)s)")
    g.add_argument("--chunk", type=int, default=d.chunk, metavar="N",
                   help="digits per optimizer step; the truncated-BPTT window "
                        "(default: %(default)s)")
    g.add_argument("--cold-start-every", type=int, default=d.cold_start_every,
                   metavar="N",
                   help="each row's state is zeroed with probability 1/N per step "
                        "(default: %(default)s)")
    g.add_argument("--lr", default="keep", metavar="RATE",
                   help="'auto' for ChaosGrad's online estimate, a float for "
                        "fixed-rate mode. Default 'keep': fresh run uses auto; "
                        "--resume keeps the checkpoint's mode.")
    g.add_argument("--label-smoothing", type=float, default=d.label_smoothing,
                   metavar="P", help="training loss only (default: %(default)s)")
    g.add_argument("--grad-persistence", type=float, default=d.grad_persistence,
                   metavar="P", help="'ghost gradients' carried into the next "
                        "step (default: %(default)s)")
    g.add_argument("--grad-ckpt", action="store_true",
                   help="gradient checkpointing: less memory, slower per step")
    g.add_argument("--compile", action="store_true",
                   help="torch.compile the forward pass")

    g = p.add_argument_group("run control")
    g.add_argument("--minutes", type=float, default=d.minutes, metavar="M",
                   help="wall-clock budget; 0 runs until Ctrl-C (default: %(default)s)")
    g.add_argument("--max-steps", type=int, default=d.max_steps, metavar="N",
                   help="optimizer-step budget; 0 is unlimited (default: %(default)s)")
    g.add_argument("--tag", default=d.tag, metavar="NAME",
                   help="names the checkpoint pair prime_odyss_<NAME>_{latest,best}.pth "
                        "(default: %(default)s)")
    g.add_argument("--resume", action="store_true",
                   help="continue --tag's latest checkpoint")
    g.add_argument("--resume-best", action="store_true",
                   help="resume from --tag's *best* checkpoint instead of its latest")
    g.add_argument("--overwrite", action="store_true",
                   help="allow a fresh run to destroy an existing tag's checkpoints")
    g.add_argument("--seed", type=int, default=d.seed, metavar="N",
                   help="seeds init and the training digit streams (default: %(default)s)")
    g.add_argument("--device", default=d.device, metavar="DEV",
                   help="cuda or cpu (default: %(default)s)")

    g = p.add_argument_group("evaluation and logging")
    g.add_argument("--eval-every", type=int, default=d.eval_every, metavar="N",
                   help="steps between held-out validations; 0 disables "
                        "(default: %(default)s)")
    g.add_argument("--log-every", type=int, default=d.log_every, metavar="N",
                   help="steps between progress lines; 0 is silent (default: %(default)s)")
    g.add_argument("--sample-every", type=int, default=2, metavar="N",
                   help="print a generated sample every N validations; 0 never "
                        "(default: %(default)s)")
    g.add_argument("--val-tokens", type=int, default=d.val_tokens, metavar="N",
                   help="held-out digit-tokens scored per validation (default: %(default)s)")
    g.add_argument("--val-batch", type=int, default=d.val_batch, metavar="N",
                   help="independent cold-start rows the validation score averages "
                        "(default: %(default)s)")
    g.add_argument("--val-amp", action="store_true",
                   help="evaluate under AMP instead of fp32")

    g = p.add_argument_group("generation")
    g.add_argument("--prompt", default="13", metavar="DIGITS",
                   help="leading digits to complete in --mode gen (default: %(default)s)")
    g.add_argument("--length", type=int, default=32, metavar="N",
                   help="max digits to generate before giving up on <EON>; the "
                        "default clears --max-digits 24 plus the terminator "
                        "(default: %(default)s)")
    g.add_argument("--min-length", type=int, default=0, metavar="N",
                   help="hold <EON> closed until the number has this many "
                        "digits, counting the prompt's. Use it to ask for a "
                        "long prime from a model that would otherwise answer "
                        "with the shortest one it can reach; 0 lets the model "
                        "stop whenever it likes. Note that above "
                        f"{MAX_PROVEN_DIGITS} digits the primality verdict "
                        "becomes probabilistic and says so. (default: %(default)s)")
    g.add_argument("--temperature", type=float, default=0.0, metavar="T",
                   help="0 is greedy and deterministic, so the same checkpoint "
                        "always answers a prompt the same way. A positive value "
                        "samples instead, and only then do top-k/top-p apply. "
                        "(default: %(default)s)")

    a = p.parse_args()

    if a.resume_best:
        a.resume = True

    for name in ("neurons", "n_in", "n_out", "chunk", "val_tokens", "val_batch"):
        if getattr(a, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive, "
                    f"got {getattr(a, name)}")
    if a.n_in + a.n_out > a.neurons:
        p.error(f"--n-in ({a.n_in}) + --n-out ({a.n_out}) = {a.n_in + a.n_out} "
                f"exceeds --neurons ({a.neurons})")
    if a.min_digits < 1:
        p.error(f"--min-digits must be >= 1, got {a.min_digits}")
    if a.gen_workers < 0:
        p.error(f"--gen-workers must be >= 0 (0 = inline), got {a.gen_workers}")
    if a.min_length < 0:
        p.error(f"--min-length must be >= 0, got {a.min_length}")
    # --length is the step budget the mask has to fit inside, so asking for
    # more digits than it allows cannot be satisfied: <EON> would stay closed
    # until the loop simply ran out, returning a truncated number with no
    # terminator and nothing saying why.
    if a.min_length > a.length:
        p.error(f"--min-length ({a.min_length}) exceeds --length "
                f"({a.length}), so <EON> could never open before generation "
                f"stops. Raise --length to at least {a.min_length + 1}.")
    if a.max_digits < a.min_digits:
        p.error(f"--max-digits ({a.max_digits}) must be >= --min-digits "
                f"({a.min_digits})")
    # Past 24 digits the witness set stops proving primality, so a label would
    # become probabilistic without anything in the output saying so.
    if a.max_digits > MAX_PROVEN_DIGITS:
        p.error(f"--max-digits must be <= {MAX_PROVEN_DIGITS}, got "
                f"{a.max_digits}: Miller-Rabin over this script's witness set "
                f"is only deterministic below 3.3e24, so longer numbers would "
                f"be labelled prime by a probabilistic test. Extend "
                f"_WITNESSES to raise this.")
    if str(a.lr) not in ("auto", "keep"):
        try:
            if float(a.lr) <= 0:
                raise ValueError
        except ValueError:
            p.error(f"--lr must be 'auto', 'keep' or a positive float, got {a.lr!r}")

    a.gates = tuple(s.strip() for s in a.gates.split(","))
    if len(a.gates) != 3:
        p.error(f"--gates needs exactly three comma-separated entries "
                f"(input,core,memory), got {len(a.gates)}: {','.join(a.gates)}")
    known = ("none", "identity", "tanh", "relu", "leaky_relu", "sigmoid",
             "gelu", "gelu_tanh", "silu")
    unknown = [g for g in a.gates if g.lower() not in known]
    if unknown:
        p.error(f"--gates: unknown activation(s) {unknown}; "
                f"choose from {list(known)}{_STALE}")

    a.activation = tuple(s.strip() for s in a.activation.split(","))
    if len(a.activation) != 3:
        p.error(f"--activation needs exactly three comma-separated entries "
                f"(encoder,core,memory), got {len(a.activation)}: "
                f"{','.join(a.activation)}")
    unknown = [s for s in a.activation if s.lower() not in known]
    if unknown:
        p.error(f"--activation: unknown activation(s) {unknown}; "
                f"choose from {list(known)}{_STALE}")

    a.weight_init = tuple(s.strip() for s in a.weight_init.split(","))
    if len(a.weight_init) != 4:
        p.error(f"--weight-init needs exactly four comma-separated entries "
                f"(encoder,core,memory,gate), got {len(a.weight_init)}: "
                f"{','.join(a.weight_init)}")
    inits = ("quiet", "micro_quiet", "micro_quiet_warm", "classic",
             "xavier_uniform", "xavier_normal", "kaiming_uniform",
             "kaiming_normal", "orthogonal", "sparse", "zero", "one",
             "resonant")
    unknown = [s for s in a.weight_init if s.lower() not in inits]
    if unknown:
        p.error(f"--weight-init: unknown strategy/strategies {unknown}; "
                f"choose from {list(inits)}{_STALE}")
    if a.think_gap < 0:
        p.error(f"--think-gap must be >= 0, got {a.think_gap}")
    if not 0.0 <= a.grad_persistence <= 0.9:
        p.error(f"--grad-persistence must be between 0.0 and 0.9, "
                f"got {a.grad_persistence}")
    if a.cold_start_every < 0:
        p.error(f"--cold-start-every must be >= 0, got {a.cold_start_every}")
    if a.tie_embeddings and a.n_in != a.n_out:
        p.error(f"--tie-embeddings requires --n-in == --n-out, "
                f"got {a.n_in} and {a.n_out}")

    if a.attn_heads < 0:
        p.error(f"--attn-heads must be >= 0 (0 disables), got {a.attn_heads}")
    if a.attn_heads:
        if a.attn_kv_heads < 1:
            p.error(f"--attn-kv-heads must be >= 1, got {a.attn_kv_heads}")
        if a.attn_heads % a.attn_kv_heads:
            p.error(f"--attn-heads ({a.attn_heads}) must be divisible by "
                    f"--attn-kv-heads ({a.attn_kv_heads})")
        if a.attn_head_dim < 0:
            p.error(f"--attn-head-dim must be >= 0 (0 = automatic), "
                    f"got {a.attn_head_dim}")
        if a.attn_head_dim and a.attn_rope and a.attn_head_dim % 2:
            p.error(f"--attn-head-dim must be even when RoPE is on "
                    f"(it rotates coordinate pairs), got {a.attn_head_dim}. "
                    f"Use --no-attn-rope or an even width.")
        if a.attn_window < 1:
            p.error(f"--attn-window must be >= 1, got {a.attn_window}")
        if not 0.0 <= a.attn_dropout < 1.0:
            p.error(f"--attn-dropout must be in [0.0, 1.0), got {a.attn_dropout}")
    elif any((a.attn_kv_heads != d.attn_kv_heads, a.attn_head_dim != d.attn_head_dim,
              a.attn_window != d.attn_window, a.attn_write != d.attn_write,
              a.attn_read != d.attn_read, a.attn_rope != d.attn_rope,
              a.attn_qk_norm != d.attn_qk_norm,
              a.attn_dropout != d.attn_dropout)):
        print("ℹ️  attention flags ignored: --attn-heads is 0, so no attention "
              "is built. Pass --attn-heads 4 to switch it on.")
    return a


def cfg_from_args(a):
    return Cfg(
        min_digits=a.min_digits, max_digits=a.max_digits, val_seed=a.val_seed,
        gen_workers=a.gen_workers,
        neurons=a.neurons, n_in=a.n_in, n_out=a.n_out, think_gap=a.think_gap,
        chunk=a.chunk, cold_start_every=a.cold_start_every, val_amp=a.val_amp,
        gates=a.gates, activation=a.activation, weight_init=a.weight_init,
        pulse_mode=(a.injection == "pulse"), val_batch=a.val_batch,
        batch=a.batch,
        lr=None if str(a.lr) in ("auto", "keep") else float(a.lr),
        lr_force_auto=(str(a.lr) == "auto"),
        dropout=a.dropout, label_smoothing=a.label_smoothing,
        grad_persistence=a.grad_persistence,
        hebb_type=None if a.hebb == "none" else a.hebb,
        hebb_res=a.hebb_res, grad_ckpt=a.grad_ckpt, compile=a.compile,
        attn_heads=a.attn_heads, attn_kv_heads=a.attn_kv_heads,
        attn_head_dim=a.attn_head_dim, attn_window=a.attn_window,
        attn_write=a.attn_write, attn_read=a.attn_read,
        attn_rope=a.attn_rope,
        attn_qk_norm=a.attn_qk_norm, attn_dropout=a.attn_dropout,
        tie_embeddings=a.tie_embeddings, minutes=a.minutes, max_steps=a.max_steps,
        eval_every=a.eval_every, log_every=a.log_every,
        val_tokens=a.val_tokens, seed=a.seed, device=a.device, tag=a.tag,
    )


def _report_prime(generated):
    """
    Checks the digits before <EON> in a decoded sample.

    Past MAX_PROVEN_DIGITS the witness set no longer proves primality, and
    --min-length can ask for a number that long, so the verdict names which
    test produced it rather than reading the same either way.
    """
    digits = digits_before_eon(PrimeTokenizer().encode(generated))
    if not digits:
        return "no digits"
    n = int(digits)
    if not is_probable_prime(n):
        return f"{n} ({len(digits)} digits) is not prime ❌"
    if len(digits) > MAX_PROVEN_DIGITS:
        return (f"{n} ({len(digits)} digits) is probably prime ⚠️ "
                f"— past {MAX_PROVEN_DIGITS} digits this witness set tests "
                f"rather than proves")
    return f"{n} ({len(digits)} digits) is prime ✅"


def main():
    a = parse_args()
    cfg = cfg_from_args(a)
    set_seed(cfg.seed)

    if cfg.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print("🚀 OdyssNet-Prime — temporal depth prime completion")
    print(f"   mode {a.mode} | device {cfg.device} | seed {cfg.seed} | "
          f"digits {cfg.min_digits}-{cfg.max_digits}")

    tokenizer = PrimeTokenizer()

    path = None
    if a.mode in ("eval", "gen"):
        latest, best = ckpt_paths(cfg)
        path = best if os.path.exists(best) else latest
        if not os.path.exists(path):
            raise SystemExit(f"No checkpoint for tag '{cfg.tag}' (looked for {path})")
        cfg = adopt_saved_arch(cfg, path, fields=ARCH_FIELDS)
    elif a.mode == "train" and a.resume:
        latest, best = ckpt_paths(cfg)
        src = best if a.resume_best else latest
        if os.path.exists(src):
            cfg = adopt_saved_arch(cfg, src, fields=RESUME_FIELDS)

    if a.mode == "smoke":
        sys.exit(0 if run_smoke(cfg, tokenizer) else 1)

    if a.mode == "sweep":
        run_sweep(cfg, tokenizer, a.sweep, a.minutes or 3.0, arms=a.arms)
        return

    if a.mode in ("eval", "gen"):
        set_seed(cfg.seed)
        model, trainer = build(cfg, tokenizer.get_vocab_size())
        load_checkpoint(model, trainer.optimizer, path, device=cfg.device, strict=True)
        print(f"📂 {path}")
        if a.mode == "eval":
            m = Validator(cfg).run(model)
            print(f"\n📊 val loss {m['val_loss']:.4f} | ppl {m['val_ppl']:.2f}")
            print(f"   median cold start {m['val_p50']:.4f} "
                  f"(ppl {math.exp(min(m['val_p50'],30)):.2f}) | "
                  f"collapsed cold starts {m['val_coldfail']:.1%}")
        else:
            text = generate(model, tokenizer, cfg, prompt=a.prompt,
                            length=a.length, min_length=a.min_length,
                            temperature=a.temperature)
            print(f"\n{text}")
            print(f"   {_report_prime(text)}")
        return

    # --- train ---
    if not a.resume:
        guard_overwrite(cfg, overwrite=a.overwrite)

    metrics, model, trainer, tok = run_session(
        cfg, tokenizer, budget_sec=cfg.minutes * 60.0, resume=a.resume,
        resume_best=a.resume_best, sample_every=a.sample_every)

    print(f"\n{'='*78}")
    print(f"📊 FINAL  val loss {metrics['val_loss']:.4f} | ppl {metrics['val_ppl']:.2f}")
    print(f"   median cold start {metrics['val_p50']:.4f} "
          f"(ppl {math.exp(min(metrics['val_p50'],30)):.2f}) | "
          f"collapsed cold starts {metrics['val_coldfail']:.1%}")
    print(f"   {metrics['tokens']/1e6:.2f}M tokens in {metrics['minutes']:.1f} min "
          f"({metrics['tok_s']:,.0f} tok/s), {metrics['params']:,} params")
    print(f"{'='*78}")
    text = generate(model, tok, cfg, prompt=a.prompt, length=a.length,
                    min_length=a.min_length, temperature=a.temperature)
    print(f"\n{text}")
    print(f"   {_report_prime(text)}")


if __name__ == "__main__":
    main()
