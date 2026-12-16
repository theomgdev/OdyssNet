"""
Alignment: SFT, then DPO or GRPO, on behaviour the model must generalise.

A base model is fine-tuned (SFT) on prompts `? a b c` answered half the time
by copying (`a b c .`) and half by reversing (`c b a .`), so it does both.
Then it is told — by preference pairs (DPO) or by a reward (GRPO) — that
reversing is better, on 700 prompts. It is measured on 300 prompts it never
saw in any stage: how often a sampled answer is the reverse, the copy, or
neither.

It also shows why `DPOTrainer` keeps an NLL term on the chosen answer by
default (`sft_weight=1.0`): pure DPO only orders each pair, and here chosen
and rejected share every token, so it can widen the gap by making both
unlikely — the "neither" column.
"""

import copy
import random
import time

import torch

from odyssnet import OdyssNet, TrainingHistory, set_seed
from odyssnet.align import DPOTrainer, GRPOTrainer, SFTTrainer, sample

EOS, Q, D0, DIGITS = 0, 1, 2, 10
VOCAB = D0 + DIGITS
NEURONS, THINK_GAP = 128, 1          # one extra thinking step per token
SFT_STEPS, DPO_STEPS, GRPO_STEPS = 3000, 200, 400


def copy_of(p):
    return p[1:] + [EOS]


def reverse_of(p):
    return p[1:][::-1] + [EOS]


def student():
    set_seed(42)
    n_in, n_out = NEURONS // 4, NEURONS // 2
    return OdyssNet(NEURONS, input_ids=list(range(n_in)),
                    output_ids=list(range(n_in, n_in + n_out)), vocab_size=VOCAB,
                    activation=['none', 'gelu_tanh', 'tanh'],
                    weight_init=['quiet', 'resonant', 'quiet', 'zero'],
                    gate=['none', 'none', 'identity'])


def behaviour(model, prompts, k=8):
    """Fractions of sampled answers that reverse, copy, or do neither."""
    g = torch.Generator().manual_seed(1)
    rev = cop = n = 0
    for p in prompts:
        for a in sample(model, p, k, max_new=5, think_gap=THINK_GAP, eos_id=EOS, generator=g):
            rev += a == reverse_of(p)
            cop += a == copy_of(p)
            n += 1
    return rev / n, cop / n, 1 - (rev + cop) / n


def main():
    set_seed(42)
    rng = random.Random(0)
    # Palindromes (a == c) answer the same both ways, so they cannot carry a
    # preference; they stay out.
    prompts = [[Q, D0 + a, D0 + b, D0 + c] for a in range(DIGITS)
               for b in range(DIGITS) for c in range(DIGITS) if a != c]
    rng.shuffle(prompts)
    train, held = prompts[:700], prompts[700:]

    model = student()
    t0 = time.time()
    examples = [(p, copy_of(p) if rng.random() < 0.5 else reverse_of(p))
                for p in train for _ in range(4)]
    SFTTrainer(model, examples, batch_size=32, think_gap=THINK_GAP, log=None).train(
        SFT_STEPS, log_every=0)
    base = copy.deepcopy(model.state_dict())
    rows = [('SFT base (copy or reverse)', behaviour(model, held), time.time() - t0)]

    pairs = [(p, reverse_of(p), copy_of(p)) for p in train]
    for name, weight in (('DPO', 1.0), ('DPO, pure (sft_weight=0)', 0.0)):
        model.load_state_dict(base)
        t0 = time.time()
        DPOTrainer(model, pairs, sft_weight=weight, batch_size=16, think_gap=THINK_GAP,
                   log=None).train(DPO_STEPS, log_every=0)
        rows.append((name, behaviour(model, held), time.time() - t0))

    model.load_state_dict(base)
    t0 = time.time()
    GRPOTrainer(model, train, lambda p, a: float(a == reverse_of(p)), group=8,
                prompts_per_step=8, max_new=5, eos_id=EOS, think_gap=THINK_GAP,
                log=None).train(GRPO_STEPS, log_every=0)
    rows.append(('GRPO (reward = reversed)', behaviour(model, held), time.time() - t0))

    history = TrainingHistory()   # one point per arm, in table order
    print(f"Held-out prompts: {len(held)}, never seen in any stage.\n")
    print(f"{'arm':28s} {'reverse':>8s} {'copy':>7s} {'neither':>8s} {'time':>7s}")
    for name, (rev, cop, other), secs in rows:
        print(f"{name:28s} {rev:8.1%} {cop:7.1%} {other:8.1%} {secs:6.1f}s")
        history.record(reverse=rev, copy=cop, neither=other)

    dpo, pure, grpo = rows[1][1], rows[2][1], rows[3][1]
    if dpo[0] > 0.75 and grpo[0] > 0.75 and dpo[2] < 0.25:
        print("\n✅ Both preference and reward moved unseen prompts to the preferred answer.")
    else:
        print("\n❌ Alignment did not carry to unseen prompts.")
    if pure[2] > dpo[2]:
        print(f"   Pure DPO lost the task on {pure[2]:.0%} of answers; "
              f"the NLL term kept it to {dpo[2]:.0%}.")
    history.plot(title="Alignment: reverse / copy / neither per arm (base, DPO, pure DPO, GRPO)")


if __name__ == "__main__":
    main()
