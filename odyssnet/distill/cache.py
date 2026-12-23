"""
What a teacher said, on disk, and the student's view of its vocabulary.

A teacher pass is the expensive part of distillation, so it runs once and the
student trains from the record as many times as it likes. Per token the cache
keeps the token, the teacher's top-k next-token ids and their log
probabilities: `4 + 6k` bytes, 196 at k=32, against 2 KB for a hidden state.
"""

import json
import os

import numpy as np
import torch


class TeacherCache:
    """
    Append-only arrays under `root`: `tokens.bin` (int32), `topk_ids.bin`
    (int32, `n x k`), `topk_logp.bin` (float16, `n x k`), `meta.json`.

    Row `t` holds token `t` and the teacher's prediction for token `t + 1`.
    """

    def __init__(self, root, k=None, meta=None):
        self.root = root
        path = os.path.join(root, 'meta.json')
        if os.path.exists(path):
            with open(path) as f:
                self.meta = json.load(f)
        else:
            if k is None:
                raise ValueError("a new cache needs k")
            os.makedirs(root, exist_ok=True)
            self.meta = dict(meta or {}, k=int(k))
            for name in ('tokens', 'topk_ids', 'topk_logp'):
                open(os.path.join(root, name + '.bin'), 'wb').close()
            self._write_meta()
        self.k = int(self.meta['k'])

    def _write_meta(self):
        tmp = os.path.join(self.root, 'meta.json.tmp')
        with open(tmp, 'w') as f:
            json.dump(self.meta, f, indent=1)
        os.replace(tmp, os.path.join(self.root, 'meta.json'))

    def append(self, tokens, ids, logp):
        """Rows for `tokens` `(n,)` with their top-k `(n, k)`."""
        tokens = np.asarray(tokens, dtype=np.int32).reshape(-1)
        ids = np.asarray(ids, dtype=np.int32).reshape(len(tokens), self.k)
        logp = np.asarray(logp, dtype=np.float16).reshape(len(tokens), self.k)
        # Payloads first and `tokens` last: a crash mid-append leaves the token
        # file, which defines the length, no longer than the rows behind it.
        for name, arr in (('topk_ids', ids), ('topk_logp', logp), ('tokens', tokens)):
            with open(os.path.join(self.root, name + '.bin'), 'ab') as f:
                f.write(arr.tobytes())

    def __len__(self):
        return os.path.getsize(os.path.join(self.root, 'tokens.bin')) // 4

    def arrays(self):
        """Read-only memmaps `(tokens, topk_ids, topk_logp)`, length-matched."""
        n = len(self)
        if n == 0:
            raise ValueError(f"cache at {self.root} is empty")
        open_ = lambda name, dt, shape: np.memmap(
            os.path.join(self.root, name + '.bin'), dtype=dt, mode='r', shape=shape)
        return (open_('tokens', np.int32, (n,)),
                open_('topk_ids', np.int32, (n, self.k)),
                open_('topk_logp', np.float16, (n, self.k)))

    def update_meta(self, **kw):
        self.meta.update(kw)
        self._write_meta()


class VocabMap:
    """
    Teacher token ids -> student ids, keeping the `size - 1` most frequent and
    sending the rest to one shared unknown id, `size - 1`.

    A student does not need a 248k-row embedding to speak one domain's
    language; the vocabulary a corpus actually uses is usually a few percent
    of the teacher's, and every dropped row is VRAM back for the table.
    """

    def __init__(self, keep, teacher_vocab):
        keep = torch.as_tensor(keep, dtype=torch.long)
        self.teacher_vocab = int(teacher_vocab)
        self.keep = keep
        self.size = len(keep) + 1
        self.unk = len(keep)
        self.lut = torch.full((self.teacher_vocab,), self.unk, dtype=torch.long)
        self.lut[keep] = torch.arange(len(keep))

    @classmethod
    def from_counts(cls, counts, size):
        """The `size - 1` most counted teacher ids; `counts` is `(teacher_vocab,)`."""
        counts = torch.as_tensor(np.asarray(counts), dtype=torch.float64)
        order = torch.argsort(-counts, stable=True)
        keep = order[:size - 1]
        keep = keep[counts[keep] > 0].sort().values
        return cls(keep, len(counts))

    @classmethod
    def identity(cls, vocab):
        return cls(torch.arange(vocab), vocab)

    def __call__(self, ids):
        ids = torch.as_tensor(ids)
        return self.lut.to(ids.device)[ids.long()]

    def unknown_cost(self, counts):
        """
        Per teacher id, the nats a target of it costs beyond the unknown id's
        own: `-log` of its add-one share of the dropped ids' `counts`, zero for
        a kept id. The shares are a distribution over the dropped ids.
        """
        counts = np.asarray(counts, dtype=np.float64)
        dropped = (self.lut == self.unk).numpy()
        cost = np.zeros(self.teacher_vocab)
        if dropped.any():
            cost[dropped] = -np.log((counts[dropped] + 1) /
                                    (counts[dropped].sum() + dropped.sum()))
        return cost

    def to_teacher(self, ids):
        """Student ids back to teacher ids; the unknown id maps to -1."""
        ids = torch.as_tensor(ids).long()
        full = torch.cat((self.keep, torch.tensor([-1])))
        return full.to(ids.device)[ids]

    def save(self, path):
        np.savez(path, keep=self.keep.numpy(), teacher_vocab=self.teacher_vocab)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z['keep'], int(z['teacher_vocab']))
