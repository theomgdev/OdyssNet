"""
One pass of the teacher over a corpus: its predictions go to a `TeacherCache`,
its hidden states into a `KnowledgeTable`.

Every position's context hashes to `M` table rows (see `ContextHasher`); each
of those rows becomes the running mean of the teacher's hidden state, projected
to the table width, over every position whose context lands on it. The table
then holds what the teacher thought after each recurring short context — its
knowledge, laid out where the student will look it up — before the student has
seen a single gradient.
"""

import os
import time

import numpy as np
import torch

from .cache import TeacherCache


class KnowledgeProjector:
    """
    PCA with whitening from the teacher's hidden width to the table's.

    Whitening gives each kept direction unit variance, so a harvested row and
    a row trained from zero live on the same scale and the reader's
    initialisation suits both. `gain` scales the whole projection.
    """

    def __init__(self, mean, components, scale):
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.components = torch.as_tensor(components, dtype=torch.float32)  # (H, dim)
        self.scale = torch.as_tensor(scale, dtype=torch.float32)            # (dim,)

    @property
    def dim(self):
        return self.components.shape[1]

    @classmethod
    def fit(cls, hidden, dim, gain=1.0, eps=1e-6):
        """Fit on `hidden` `(n, H)`; `n` in the tens of thousands is plenty."""
        x = hidden.reshape(-1, hidden.shape[-1]).double()
        if x.shape[1] < dim:
            raise ValueError(f"hidden width {x.shape[1]} is below table width {dim}")
        mean = x.mean(0)
        x = x - mean
        cov = x.T @ x / max(1, x.shape[0] - 1)
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)[:dim]
        scale = gain / (evals[order].clamp_min(0) + eps).sqrt()
        return cls(mean.float(), evecs[:, order].float(), scale.float())

    def __call__(self, hidden):
        h = hidden.float().to(self.mean.device)
        return ((h - self.mean) @ self.components) * self.scale

    def save(self, path):
        np.savez(path, mean=self.mean.numpy(), components=self.components.numpy(),
                 scale=self.scale.numpy())

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z['mean'], z['components'], z['scale'])


def _windows(n, window):
    return [(s, min(n, s + window)) for s in range(0, n, window)]


def run_teacher(teacher, tokens, cache_root, k=32, window=512, overlap=128,
                batch_size=8, table=None, hasher=None, projector=None,
                fit_rows=65536, max_tokens=None, harvest_tokens=None,
                log_every=50, log=print):
    """
    Run `teacher` over a token stream once.

    Args:
        teacher: A teacher (`FunctionTeacher`, `HFTeacher`, or any callable
            `(tokens (B, T), k) -> (ids, logp, hidden)`).
        tokens: The corpus as one 1-D sequence of teacher token ids.
        cache_root (str): Where the `TeacherCache` goes. A cache already there
            is resumed from its length.
        window (int): Positions recorded per teacher call.
        overlap (int): Tokens before each window fed only as context, so a
            window boundary does not cut the teacher's view short.
        table, hasher: When given, harvest into `table` at `hasher` addresses.
        projector (KnowledgeProjector, optional): Hidden -> table width. Fitted
            on the first `fit_rows` positions when absent and saved next to
            the cache as `projector.npz`.
        harvest_tokens (int, optional): Harvest only the first this many
            positions. The rest is cached but never read into the table, so
            a held-out tail measures text the table has not seen.

    Returns:
        `(cache, projector)`.
    """
    tokens = torch.as_tensor(np.asarray(tokens), dtype=torch.long).reshape(-1)
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    cache = TeacherCache(cache_root, k=k, meta={
        'teacher_vocab': int(getattr(teacher, 'vocab_size', 0)),
        'hidden_size': int(getattr(teacher, 'hidden_size', 0)),
        'window': int(window), 'overlap': int(overlap)})
    if cache.k != k:
        raise ValueError(f"cache at {cache_root} holds k={cache.k}, asked for k={k}")
    harvest = table is not None
    if harvest and hasher is None:
        raise ValueError("harvesting needs the hasher that addresses the table")
    if harvest and projector is None and os.path.exists(os.path.join(cache_root, 'projector.npz')):
        projector = KnowledgeProjector.load(os.path.join(cache_root, 'projector.npz'))

    counts_path = os.path.join(cache_root, 'counts.npy')
    vocab = int(getattr(teacher, 'vocab_size', 0)) or int(tokens.max()) + 1
    counts = np.load(counts_path) if os.path.exists(counts_path) else np.zeros(vocab, np.int64)

    done = len(cache)
    spans = [w for w in _windows(len(tokens), window) if w[0] >= done]
    if spans and spans[0][0] != done:
        raise ValueError(f"cache length {done} is not on a window boundary")
    c = hasher.context if harvest else 0
    stop = len(tokens) if harvest_tokens is None else int(harvest_tokens)
    pending = []  # (addresses, hidden) awaiting a fitted projector
    t0, seen = time.time(), 0

    def fold(addr, hidden):
        rows = projector(hidden)
        table.accumulate(addr.reshape(-1), rows.repeat_interleave(addr.shape[-1], 0))

    for i in range(0, len(spans), batch_size):
        group = spans[i:i + batch_size]
        width = max(e - s for s, e in group)
        ctx = [min(overlap, s) for s, _ in group]
        lead = max(ctx)
        # Left-pad short rows with their own first token: the padding is
        # context the teacher reads, never a position anyone records.
        x = torch.empty((len(group), lead + width), dtype=torch.long)
        for r, ((s, e), cl) in enumerate(zip(group, ctx)):
            seg = tokens[s - cl:e]
            pad = lead - cl
            x[r, :pad] = seg[0]
            x[r, pad:pad + len(seg)] = seg
            x[r, pad + len(seg):] = seg[-1]
        ids, logp, hidden = teacher(x, k)
        ids, logp, hidden = ids[:, lead:].cpu(), logp[:, lead:].cpu(), hidden[:, lead:].cpu()
        for r, (s, e) in enumerate(group):
            n = e - s
            seg = tokens[s:e]
            cache.append(seg.numpy(), ids[r, :n].numpy(), logp[r, :n].float().numpy())
            np.add.at(counts, seg.numpy(), 1)
            if harvest and s < stop:
                prefix = tokens[max(0, s - c):s]
                prefix = torch.cat((torch.full((c - len(prefix),), -1, dtype=torch.long), prefix))
                addr = hasher(seg[None], prefix=prefix[None])[0]
                keep = min(n, stop - s)
                pending.append((addr[:keep], hidden[r, :keep]))
            seen += n
        if harvest and projector is None and sum(len(a) for a, _ in pending) >= fit_rows:
            projector = KnowledgeProjector.fit(torch.cat([h for _, h in pending])[:fit_rows], table.dim)
            projector.save(os.path.join(cache_root, 'projector.npz'))
        if harvest and projector is not None:
            for a, h in pending:
                fold(a, h)
            pending.clear()
        if log and log_every and (i // batch_size) % log_every == 0:
            rate = seen / max(1e-9, time.time() - t0)
            log(f"teacher {done + seen:,}/{len(tokens):,} tokens  {rate:,.0f} tok/s")

    if harvest and pending:
        if projector is None:
            projector = KnowledgeProjector.fit(torch.cat([h for _, h in pending]), table.dim)
            projector.save(os.path.join(cache_root, 'projector.npz'))
        for a, h in pending:
            fold(a, h)
    np.save(counts_path, counts)
    if harvest:
        table.flush()
    return cache, projector
