"""
Carrying states from one representation into another.

Networks that learned from the same text tend to hold it in spaces related by
a linear map: an affine map stitches the residual streams of models of
different sizes in one family (Chen et al., 2025, "Transferring Linear
Features Across Language Models With Model Stitching"), and embeddings of
unrelated encoders share a geometry that can be aligned (Jha et al., 2025,
"Harnessing the Universal Geometry of Embeddings"). Fitting such a map needs
pairs, the same input seen by both sides. The relation is only mostly linear,
so a small net can be fitted on top of the map to what it leaves over.

Two knowledge tables on one hasher come with the pairs for free: a row both
tables have filled is the same contexts as two teachers saw them. So a table
harvested from one teacher can be read by a student that learned another's,
or merged into that student's table, after a fit on the rows they share.
"""

import numpy as np
import torch
import torch.nn.functional as F

# The residual net's batch of pairs and peak Adam rate.
BATCH, LR = 4096, 1e-3


class StateTranslator:
    """
    An affine map `y = (x - src_mean) @ matrix + dst_mean`, fitted by
    weighted ridge least squares on paired states, optionally plus a residual
    net on the standardized input.

        tr = StateTranslator.fit(states_a, states_b)    # same inputs, two nets
        tr = tr.refined(states_a, states_b)             # plus what is not affine
        tr(states_a)                                    # in b's space
        tr = StateTranslator.between(table_a, table_b)  # pairs from shared rows
    """

    def __init__(self, src_mean, dst_mean, matrix, score=None, net=None):
        self.src_mean = torch.as_tensor(src_mean, dtype=torch.float32)
        self.dst_mean = torch.as_tensor(dst_mean, dtype=torch.float32)
        self.matrix = torch.as_tensor(matrix, dtype=torch.float32)
        self.score = score
        # (scale, w1, b1, w2, b2), or None for the affine map alone.
        self.net = None if net is None else \
            tuple(torch.as_tensor(t, dtype=torch.float32) for t in net)

    @classmethod
    def fit(cls, src, dst, weight=None, ridge=1e-3):
        """
        Fit on `src` `(n, a)` and `dst` `(n, b)`, row `i` of each the same
        input. `weight` `(n,)` trusts some pairs more; `ridge` is relative to
        the mean variance of `src`, so it means the same at any scale.
        """
        x = torch.as_tensor(src).double().reshape(len(src), -1)
        y = torch.as_tensor(dst).double().reshape(len(dst), -1)
        if len(x) != len(y):
            raise ValueError(f"{len(x)} source states against {len(y)} targets")
        w = torch.ones(len(x), dtype=torch.float64) if weight is None else \
            torch.as_tensor(weight).double().reshape(-1)
        w = w / w.sum()
        mx, my = w @ x, w @ y
        xc, yc = x - mx, y - my
        gram = xc.T @ (xc * w[:, None])
        lam = ridge * gram.diagonal().mean()
        matrix = torch.linalg.solve(gram + lam * torch.eye(len(gram), dtype=gram.dtype),
                                    xc.T @ (yc * w[:, None]))
        return cls(mx, my, matrix)

    def refined(self, src, dst, weight=None, hidden=1024, steps=3000, seed=0):
        """
        This affine map plus a residual net, one GELU layer of `hidden` units,
        fitted to what the map leaves over by `steps` weighted Adam steps on
        the device `src` is on. The net's output layer starts at zero, so
        training starts from the affine map.
        """
        x = torch.as_tensor(src).float().reshape(len(src), -1)
        dev, n = x.device, len(x)
        y = torch.as_tensor(dst).float().reshape(n, -1).to(dev)
        w = torch.ones(n, device=dev) if weight is None else \
            torch.as_tensor(weight).float().reshape(-1).to(dev)
        c = x - self.src_mean.to(dev)
        scale = c.pow(2).mean(0).sqrt() + 1e-6
        u, rest = c / scale, y - (c @ self.matrix.to(dev) + self.dst_mean.to(dev))
        g = torch.Generator(device=dev).manual_seed(seed)
        bound = u.shape[1] ** -0.5
        w1 = (torch.rand(u.shape[1], hidden, generator=g, device=dev) * 2 - 1) * bound
        b1 = (torch.rand(hidden, generator=g, device=dev) * 2 - 1) * bound
        w2 = torch.zeros(hidden, y.shape[1], device=dev)
        b2 = torch.zeros(y.shape[1], device=dev)
        batch = min(BATCH, n)
        opt = torch.optim.Adam([p.requires_grad_() for p in (w1, b1, w2, b2)], lr=LR)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
        for _ in range(steps):
            j = torch.randint(0, n, (batch,), generator=g, device=dev)
            err = F.gelu(u[j] @ w1 + b1) @ w2 + b2 - rest[j]
            loss = (w[j] * err.pow(2).sum(1)).sum() / w[j].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net = tuple(t.detach().cpu() for t in (scale, w1, b1, w2, b2))
        return StateTranslator(self.src_mean, self.dst_mean, self.matrix, net=net)

    def __call__(self, x):
        dev = x.device
        c = x.float() - self.src_mean.to(dev)
        y = (c @ self.matrix.to(dev)) + self.dst_mean.to(dev)
        if self.net is not None:
            scale, w1, b1, w2, b2 = (t.to(dev) for t in self.net)
            y = y + F.gelu((c / scale) @ w1 + b1) @ w2 + b2
        return y

    def evaluate(self, src, dst, weight=None):
        """`{'r2', 'cosine'}` of the translated `src` against `dst`."""
        y = torch.as_tensor(dst).double()
        p = self(torch.as_tensor(src)).double()
        w = torch.ones(len(y), dtype=torch.float64) if weight is None else \
            torch.as_tensor(weight).double()
        w = w / w.sum()
        res = (w * ((y - p) ** 2).sum(1)).sum()
        tot = (w * ((y - w @ y) ** 2).sum(1)).sum()
        cos = torch.nn.functional.cosine_similarity(p, y, dim=1)
        return {'r2': float(1 - res / tot), 'cosine': float(w @ cos)}

    @classmethod
    def between(cls, src, dst, max_pairs=1 << 18, holdout=0.1, ridge=1e-3, hidden=1024,
                steps=3000, seed=0):
        """
        Fit `src` table rows onto `dst` rows from the rows both have filled,
        weighted by the smaller of their two counts: a row seen once by either
        side is a noisy mean. `holdout` of the pairs is kept out of the fit and
        scored, so `translator.score` says how well it carries unseen rows.
        With a holdout and at least a batch of pairs to fit, the map is also
        `refined` on `dst`'s device, and the net is kept only if it scores
        better there; `steps=0` keeps the affine map alone.
        """
        if src.rows != dst.rows:
            raise ValueError("the tables must share a hasher: rows differ")
        src.flush()
        dst.flush()
        both = torch.nonzero((src.counts > 0) & (dst.counts > 0)).squeeze(1)
        if len(both) < 2 * max(src.dim, dst.dim):
            raise ValueError(f"only {len(both)} rows are filled in both tables")
        g = torch.Generator().manual_seed(seed)
        both = both[torch.randperm(len(both), generator=g)[:max_pairs]].sort().values
        weight = torch.minimum(src.counts[both], dst.counts[both])
        x = src._l3[both, :src.dim].float()
        y = dst._l3[both, :dst.dim].float()
        cut = int(len(both) * (1 - holdout))
        perm = torch.randperm(len(both), generator=g)
        fit, test = perm[:cut], perm[cut:]
        tr = cls.fit(x[fit], y[fit], weight[fit], ridge=ridge)
        if len(test):
            tr.score = tr.evaluate(x[test], y[test], weight[test])
        if len(test) and steps and len(fit) >= BATCH:
            dev = dst.device
            deep = tr.refined(x[fit].to(dev), y[fit].to(dev), weight[fit].to(dev),
                              hidden=hidden, steps=steps, seed=seed)
            deep.score = deep.evaluate(x[test], y[test], weight[test])
            if deep.score['r2'] > tr.score['r2']:
                return deep
        return tr

    def save(self, path):
        net = {} if self.net is None else \
            dict(zip(('scale', 'w1', 'b1', 'w2', 'b2'), (t.numpy() for t in self.net)))
        np.savez(path, src_mean=self.src_mean.numpy(), dst_mean=self.dst_mean.numpy(),
                 matrix=self.matrix.numpy(), **net)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        net = tuple(z[k] for k in ('scale', 'w1', 'b1', 'w2', 'b2')) if 'w1' in z else None
        return cls(z['src_mean'], z['dst_mean'], z['matrix'], net=net)
