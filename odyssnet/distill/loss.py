"""
Matching a teacher's top-k with a student's full softmax.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def pack_targets(next_ids, topk_ids, topk_logp):
    """
    One float tensor `(..., 1 + 2k)`: `[next id, k teacher ids, k log probs]`,
    all in student ids. Float32 holds ids exactly up to 2^24, and one tensor
    passes through `OdyssNetTrainer.train_batch` as its target unchanged.
    """
    return torch.cat((next_ids.unsqueeze(-1).float(), topk_ids.float(),
                      topk_logp.float()), dim=-1)


def unpack_targets(target):
    k = (target.shape[-1] - 1) // 2
    return (target[..., 0].long(), target[..., 1:1 + k].long(),
            target[..., 1 + k:])


class SparseKDLoss(nn.Module):
    """
    Cross-entropy from the teacher's top-k, renormalised, to the student.

        loss = (1 - hard_weight) * T^2 * H(p_T, q_T) + hard_weight * CE(next)

    `p_T` is the teacher's top-k at temperature `T` renormalised over the k
    entries; the tail outside the top-k is dropped rather than guessed. Teacher
    ids that the student's vocabulary folds together (into its unknown id)
    pull on that one logit together. Positions whose next id is negative are
    ignored.

    `hard_weight` mixes in the corpus's own next token: the teacher is right
    most of the time, the corpus all of the time.
    """

    def __init__(self, temperature=1.0, hard_weight=0.0):
        super().__init__()
        self.temperature = float(temperature)
        self.hard_weight = float(hard_weight)

    def forward(self, logits, target):
        nxt, ids, logp = unpack_targets(target.reshape(-1, target.shape[-1]))
        logits = logits.reshape(nxt.shape[0], -1).float()
        keep = nxt >= 0
        t = self.temperature
        p = torch.softmax(logp / t, dim=-1)
        q = torch.log_softmax(logits / t, dim=-1)
        kd = -(p * q.gather(1, ids)).sum(-1) * (t * t)
        loss = kd
        if self.hard_weight:
            ce = F.cross_entropy(logits, nxt.clamp_min(0), reduction='none')
            loss = (1 - self.hard_weight) * kd + self.hard_weight * ce
        return (loss * keep).sum() / keep.sum().clamp_min(1)


@torch.no_grad()
def kd_metrics(logits, target):
    """
    Per-batch sums for evaluation: teacher-student KL on the top-k support,
    next-token NLL, top-1 agreement with the teacher, and the position count.
    """
    nxt, ids, logp = unpack_targets(target.reshape(-1, target.shape[-1]))
    logits = logits.reshape(nxt.shape[0], -1).float()
    keep = nxt >= 0
    p = torch.softmax(logp, dim=-1)
    q = torch.log_softmax(logits, dim=-1)
    kl = (p * (p.clamp_min(1e-12).log() - q.gather(1, ids))).sum(-1)
    nll = F.cross_entropy(logits, nxt.clamp_min(0), reduction='none')
    agree = (logits.argmax(-1) == ids[:, 0]).float()
    return {'kl': float((kl * keep).sum()), 'nll': float((nll * keep).sum()),
            'agree': float((agree * keep).sum()), 'n': int(keep.sum())}
