"""Prompt + answer sequences: packing, scoring and sampling."""

import torch


def token_logprobs(logits, ids):
    """`log p(ids)` under `logits` `(B, T, V)`; ids `< 0` score 0."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    out = lp.gather(-1, ids.clamp_min(0).long().unsqueeze(-1)).squeeze(-1)
    return out.masked_fill(ids < 0, 0.0)


def pack(prompts, answers, pad_id=0):
    """
    Right-pad `prompt + answer` pairs into one batch.

    Returns `x` `(B, L)` (the sequence without its last token), `nxt` `(B, L)`
    (the token each position predicts, `-1` past the end) and `mask` `(B, L)`
    (1 where that token belongs to the answer). An empty prompt is allowed;
    the answer's first token is then never scored, since nothing predicts it.
    """
    seqs = [list(p) + list(a) for p, a in zip(prompts, answers)]
    L = max(1, max(len(s) for s in seqs) - 1)
    x = torch.full((len(seqs), L), int(pad_id), dtype=torch.long)
    nxt = torch.full((len(seqs), L), -1, dtype=torch.long)
    mask = torch.zeros(len(seqs), L)
    for i, (s, p) in enumerate(zip(seqs, prompts)):
        n = len(s) - 1
        if n <= 0:
            continue
        x[i, :n] = torch.tensor(s[:-1])
        nxt[i, :n] = torch.tensor(s[1:])
        mask[i, max(0, len(p) - 1):n] = 1.0
    return x, nxt, mask


@torch.no_grad()
def sequence_logprobs(model, x, nxt, mask, think_gap=0, batch_size=32):
    """
    Per-token log-probabilities `(B, L)` of `nxt` under `model`, answer
    positions only, each row from a cold state. Runs in eval mode.
    """
    was = model.training
    model.eval()
    steps = x.shape[1] * (int(think_gap) + 1)
    out = []
    try:
        for s in range(0, x.shape[0], batch_size):
            xb = x[s:s + batch_size].to(model.device)
            model.reset_state(xb.shape[0])
            logits, _ = model(xb, steps=steps)
            lp = token_logprobs(logits, nxt[s:s + batch_size].to(logits.device))
            out.append((lp * mask[s:s + batch_size].to(lp.device)).cpu())
    finally:
        model.train(was)
    return torch.cat(out)


@torch.no_grad()
def sample(model, prompt, n=1, max_new=32, think_gap=0, temperature=1.0, top_k=0,
           eos_id=None, generator=None):
    """
    Draw `n` answers to one prompt (lists of ids). The state carries from the
    prompt into each new token, so this is the same distribution the trainers
    score in one pass. An answer stops after `eos_id`, which it keeps.
    """
    if not len(prompt):
        raise ValueError("sample needs at least one prompt token")
    was = model.training
    model.eval()
    gap = int(think_gap) + 1
    dev = model.device
    try:
        x = torch.tensor([list(prompt)] * n, dtype=torch.long, device=dev)
        model.reset_state(n)
        logits, _ = model(x, steps=x.shape[1] * gap)
        out = torch.empty(n, 0, dtype=torch.long)
        done = torch.zeros(n, dtype=torch.bool)
        for _ in range(int(max_new)):
            z = logits[:, -1].float().cpu()
            if temperature > 0:
                z = z / temperature
                if top_k:
                    kth = torch.topk(z, min(top_k, z.shape[-1]), dim=-1).values[:, -1:]
                    z = z.masked_fill(z < kth, float('-inf'))
                nxt = torch.multinomial(torch.softmax(z, -1), 1, generator=generator)
            else:
                nxt = z.argmax(-1, keepdim=True)
            out = torch.cat((out, nxt), 1)
            if eos_id is not None:
                done |= nxt[:, 0] == eos_id
                if bool(done.all()):
                    break
            logits, _ = model(nxt.to(dev), steps=gap)
    finally:
        model.train(was)
    answers = []
    for row in out.tolist():
        if eos_id is not None and eos_id in row:
            row = row[:row.index(eos_id) + 1]
        answers.append(row)
    return answers
