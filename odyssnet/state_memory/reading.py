"""
Reading at inference time: a text goes into memory and the weights stay put.

The rows the text addresses step on its own next-token loss and a wrapping
vault commits the states the core passes through, so whatever the model keeps
from the text is kept by its memory alone and travels with it.
"""

import math

import torch
import torch.nn.functional as F

from .knowledge import knowledge_of
from .vault import stateful_of


def read_tokens(model, tokens, seq_len=128, think_gap=0, learn=True, hash_tokens=None):
    """
    Read `tokens` and return their next-token NLL, each chunk scored before
    anything learns from it.

    `tokens` are the model's ids, `(L,)` for one stream or `(B, L)` for `B`
    streams, each read from a cold state in chunks of `seq_len`. With `learn`,
    the table rows a chunk addresses step on its NLL and a vault that commits
    keeps what the core reached; without it nothing is written or counted.
    `hash_tokens`, shaped like `tokens`, are the ids the table is addressed by
    when they are not the model's own: a distilled student reads its own ids
    from a table keyed on its teacher's, which its vocabulary may have dropped.

    Returns `{'nll', 'ppl', 'tokens'}`.
    """
    tok = torch.as_tensor(tokens).long()
    tok = tok.view(1, -1) if tok.ndim == 1 else tok
    if tok.shape[1] < 2:
        raise ValueError("reading needs at least two tokens")
    kw, holder = knowledge_of(model), stateful_of(model)
    rows = bool(learn) and kw is not None and kw.table.trainable
    if kw is not None:
        if hash_tokens is not None:
            addr_tok = torch.as_tensor(hash_tokens).long().view(tok.shape)
        else:
            addr_tok = tok if kw.token_map is None else kw.token_map(tok)
        c = kw.hasher.context
        prefix = torch.full((tok.shape[0], c), -1, dtype=torch.long)
    dev = model.device
    was = model.training
    weights = [p for p in model.parameters() if p.requires_grad]
    commit = None if holder is None else holder.commit_on
    if holder is not None:
        holder.commit_on = commit and bool(learn)
    model.train(rows)
    for p in weights:
        p.requires_grad_(False)
    tot, n = 0.0, 0
    try:
        model.reset_state(tok.shape[0])
        for s in range(0, tok.shape[1] - 1, seq_len):
            chunk = tok[:, s:s + seq_len + 1]
            x, nxt = chunk[:, :-1], chunk[:, 1:].to(dev)
            if kw is not None:
                a = addr_tok[:, s:s + x.shape[1]]
                kw.queue(kw.table.prefetch(kw.hasher(a, prefix=prefix), count=rows))
                if c:
                    prefix = torch.cat((prefix, a), 1)[:, -c:]
            with torch.set_grad_enabled(rows):
                logits, _ = model(x.to(dev), steps=x.shape[1] * (think_gap + 1))
                nll = F.cross_entropy(logits.flatten(0, 1).float(), nxt.flatten(),
                                      reduction='sum')
            if rows:
                (nll / nxt.numel()).backward()
                kw.knowledge_step()
                model.detach_state()
            tot, n = tot + float(nll), n + nxt.numel()
    finally:
        for p in weights:
            p.requires_grad_(True)
        model.train(was)
        if holder is not None:
            holder.commit_on = commit
    nll = tot / n
    return {'nll': nll, 'ppl': math.exp(min(nll, 30.0)), 'tokens': n}
