"""
Carrying states from one representation into another.

Networks that learned from the same text tend to hold it in spaces related by
a linear map: an affine map stitches the residual streams of models of
different sizes in one family (Chen et al., 2025, "Transferring Linear
Features Across Language Models With Model Stitching"), and embeddings of
unrelated encoders share a geometry that can be aligned (Jha et al., 2025,
"Harnessing the Universal Geometry of Embeddings"). Fitting such a map needs
pairs, the same input seen by both sides.

Two knowledge tables on one hasher come with the pairs for free: a row both
tables have filled is the same contexts as two teachers saw them. So a table
harvested from one teacher can be read by a student that learned another's,
or merged into that student's table, after a fit on the rows they share.
"""

import numpy as np
import torch


class StateTranslator:
    """
    An affine map `y = (x - src_mean) @ matrix + dst_mean`, fitted by
    weighted ridge least squares on paired states.

        tr = StateTranslator.fit(states_a, states_b)    # same inputs, two nets
        tr(states_a)                                    # in b's space
        tr = StateTranslator.between(table_a, table_b)  # pairs from shared rows
    """

    def __init__(self, src_mean, dst_mean, matrix, score=None):
        self.src_mean = torch.as_tensor(src_mean, dtype=torch.float32)
        self.dst_mean = torch.as_tensor(dst_mean, dtype=torch.float32)
        self.matrix = torch.as_tensor(matrix, dtype=torch.float32)
        self.score = score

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

    def __call__(self, x):
        dev = x.device
        x = x.float()
        return ((x - self.src_mean.to(dev)) @ self.matrix.to(dev)) + self.dst_mean.to(dev)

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
    def between(cls, src, dst, max_pairs=1 << 18, holdout=0.1, ridge=1e-3, seed=0):
        """
        Fit `src` table rows onto `dst` rows from the rows both have filled,
        weighted by the smaller of their two counts: a row seen once by either
        side is a noisy mean. `holdout` of the pairs is kept out of the fit and
        scored, so `translator.score` says how well it carries unseen rows.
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
        return tr

    def save(self, path):
        np.savez(path, src_mean=self.src_mean.numpy(), dst_mean=self.dst_mean.numpy(),
                 matrix=self.matrix.numpy())

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z['src_mean'], z['dst_mean'], z['matrix'])
