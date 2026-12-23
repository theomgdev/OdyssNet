"""Held-out R² of the residual net against the affine map as the number of
fitting pairs and the width change, at a fixed 3,000 steps of batch 4,096.
Arguments: the 2B harvest's table directory, then the 0.8B harvest's."""
import sys, time
import numpy as np, torch
from odyssnet.state_memory import StateTranslator
torch.set_num_threads(4); torch.manual_seed(0)
R, W, D = 8 << 20, 65, 64
mm = lambda root: (np.memmap(root + '/rows.bin', dtype=np.float32, mode='r', shape=(R, W)),
                   np.memmap(root + '/counts.bin', dtype=np.float32, mode='r', shape=(R,)))
src, sc = mm(sys.argv[1]); dst, dc = mm(sys.argv[2])
both = np.nonzero((sc > 0) & (dc > 0))[0]
x = torch.from_numpy(np.ascontiguousarray(src[both, :D])); y = torch.from_numpy(np.ascontiguousarray(dst[both, :D]))
w = torch.from_numpy(np.minimum(sc[both], dc[both]).astype(np.float32))
perm = torch.randperm(len(both), generator=torch.Generator().manual_seed(0))
cut = int(len(both) * 0.9); fit_all, test = perm[:cut], perm[cut:]
def score(pred):
    yt, wt = y[test].double(), w[test].double() / w[test].double().sum()
    res = (wt * ((yt - pred.double()) ** 2).sum(1)).sum(); tot = (wt * ((yt - wt @ yt) ** 2).sum(1)).sum()
    return round(float(1 - res / tot), 4)
for n in (1 << 16, 1 << 18, 1 << 20):
    fit = fit_all[:n]
    tr = StateTranslator.fit(x[fit], y[fit], w[fit])
    print(f'pairs {n:,} affine {score(tr(x[test]))}', flush=True)
    for hidden in (256, 1024):
        mu, sd = x[fit].mean(0), x[fit].std(0) + 1e-6
        net = torch.nn.Sequential(torch.nn.Linear(D, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, D))
        torch.nn.init.zeros_(net[2].weight); torch.nn.init.zeros_(net[2].bias)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        steps, bs = 3000, 4096
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
        base = tr(x[fit]); t0 = time.time()
        for s in range(steps):
            j = torch.randint(0, n, (bs,))
            p = base[j] + net((x[fit][j] - mu) / sd)
            loss = (w[fit][j] * ((p - y[fit][j]) ** 2).sum(1)).sum() / w[fit][j].sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            pred = torch.cat([tr(x[test[k:k + 65536]]) + net((x[test[k:k + 65536]] - mu) / sd)
                              for k in range(0, len(test), 65536)])
        print(f'pairs {n:,} mlp {hidden} {score(pred)} {time.time() - t0:.0f}s', flush=True)
print('SCALE_FIT_DONE')
