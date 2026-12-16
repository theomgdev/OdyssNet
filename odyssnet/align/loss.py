"""
Alignment losses on packed targets, so `OdyssNetTrainer.train_batch` (AMP,
gradient accumulation, ChaosGrad) runs them unchanged. Each takes the
model's logits `(B, L, V)` and a float target whose first two channels are
the next token and the answer mask.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sequences import token_logprobs


def _split(pred, target):
    nxt = target[..., 0].round().long()
    mask = target[..., 1]
    return token_logprobs(pred, nxt) * mask, mask


class SFTLoss(nn.Module):
    """Mean NLL over answer tokens. Target `(B, L, 2)`."""

    def forward(self, pred, target):
        lp, mask = _split(pred, target)
        return -lp.sum() / mask.sum().clamp_min(1.0)


class DPOLoss(nn.Module):
    """
    Direct Preference Optimization. Target `(2B, L, 3)`: rows `[0, B)` are the
    chosen answers, rows `[B, 2B)` the rejected ones in the same order, and
    channel 2 holds each row's reference log-probability (any position).

    `kind='sigmoid'` is DPO; `'ipo'` regresses the log-ratio gap to
    `1 / (2 beta)`, which does not keep pushing once a pair is separated.
    `normalize=True` scores answers by mean rather than summed log-prob, for
    pairs of very different lengths. `sft_weight` adds the chosen answers'
    per-token NLL: pure DPO only orders the pair, and when chosen and
    rejected share most tokens it can widen the gap by lowering both, so the
    model stops producing either; the NLL term holds the chosen answer up. The batch's reward margin and accuracy
    are left in `self.last` as tensors (read them without forcing a sync).
    """

    def __init__(self, beta=0.1, kind='sigmoid', label_smoothing=0.0, normalize=False,
                 sft_weight=0.0):
        super().__init__()
        self.sft_weight = float(sft_weight)
        if kind not in ('sigmoid', 'ipo'):
            raise ValueError("kind is 'sigmoid' or 'ipo'")
        self.beta, self.kind = float(beta), kind
        self.label_smoothing, self.normalize = float(label_smoothing), bool(normalize)
        self.last = {}

    def forward(self, pred, target):
        lp, mask = _split(pred, target)
        seq = lp.sum(1)
        ref = target[:, 0, 2].float()
        ratio = seq - ref
        if self.normalize:
            ratio = ratio / mask.sum(1).clamp_min(1.0)
        b = ratio.shape[0] // 2
        gap = ratio[:b] - ratio[b:]
        if self.kind == 'ipo':
            loss = (gap - 1.0 / (2.0 * self.beta)).square().mean()
        else:
            d = self.beta * gap
            ls = self.label_smoothing
            loss = (-(1 - ls) * F.logsigmoid(d) - ls * F.logsigmoid(-d)).mean()
        if self.sft_weight:
            loss = loss - self.sft_weight * lp[:b].sum() / mask[:b].sum().clamp_min(1.0)
        self.last = {'margin': (self.beta * gap).detach().mean(),
                     'acc': (gap > 0).float().detach().mean()}
        return loss


class GRPOLoss(nn.Module):
    """
    Group-relative policy gradient. Target `(B, L, 4)`: next token, answer
    mask, the answer's advantage (same at every position) and the reference
    model's log-probability of each token.

    One gradient step per sampled batch, so the policy ratio is 1 and needs
    no clipping. The KL to the reference uses the unbiased, always positive
    estimator `exp(r) - r - 1` with `r = ref - policy`, weighted by `beta`.
    """

    def __init__(self, beta=0.04):
        super().__init__()
        self.beta = float(beta)
        self.last = {}

    def forward(self, pred, target):
        lp, mask = _split(pred, target)
        adv = target[..., 2]
        n = mask.sum().clamp_min(1.0)
        pg = -(adv * lp * mask).sum() / n
        # Clamped so a token the policy has all but ruled out cannot overflow exp.
        r = ((target[..., 3] - lp) * mask).clamp(max=20.0)
        kl = ((torch.exp(r) - r - 1.0) * mask).sum() / n
        self.last = {'kl': kl.detach()}
        return pg + self.beta * kl
