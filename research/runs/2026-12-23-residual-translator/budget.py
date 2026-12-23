"""Held-out R² and wall time of the residual net on between()'s own sample
(2^18 pairs, 90/10), by width, steps and device; scored on the sample's
holdout and on 500K shared rows outside the sample. Arguments: the 2B
harvest's table directory, then the 0.8B harvest's."""
import sys, time
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
R, W, D = 8 << 20, 65, 64
mm = lambda root: (np.memmap(root + '/rows.bin', dtype=np.float32, mode='r', shape=(R, W)),
                   np.memmap(root + '/counts.bin', dtype=np.float32, mode='r', shape=(R,)))
src, sc = mm(sys.argv[1])
dst, dc = mm(sys.argv[2])
both = torch.from_numpy(np.nonzero((sc > 0) & (dc > 0))[0])
g = torch.Generator().manual_seed(0)
order = torch.randperm(len(both), generator=g)
pick, rest = both[order[:1 << 18]].sort().values, both[order[1 << 18:][:500_000]].sort().values
perm = torch.randperm(len(pick), generator=g)
cut = int(len(pick) * 0.9)
def get(ids):
    i = ids.numpy()
    return (torch.from_numpy(np.ascontiguousarray(src[i, :D])), torch.from_numpy(np.ascontiguousarray(dst[i, :D])),
            torch.from_numpy(np.minimum(sc[i], dc[i]).astype(np.float32)))
x, y, w = get(pick)
xr, yr, wr = get(rest)
fit, test = perm[:cut], perm[cut:]
from odyssnet.state_memory import StateTranslator
tr = StateTranslator.fit(x[fit], y[fit], w[fit])
def r2(p, yt, wt):
    yt, wt, p = yt.double(), wt.double() / wt.double().sum(), p.double()
    return float(1 - (wt * ((yt - p) ** 2).sum(1)).sum() / (wt * ((yt - wt @ yt) ** 2).sum(1)).sum())
print(f"affine  holdout {r2(tr(x[test]), y[test], w[test]):.4f}  rest {r2(tr(xr), yr, wr):.4f}", flush=True)
for dev, hidden, steps in [('cuda', 1024, 1000), ('cuda', 1024, 2000), ('cuda', 1024, 3000), ('cuda', 256, 3000),
                           ('cuda', 2048, 3000), ('cpu', 1024, 1000), ('cpu', 256, 3000)]:
    torch.manual_seed(0)
    xf, yf, wf = x[fit].to(dev), y[fit].to(dev), w[fit].to(dev)
    m, s = tr.src_mean.to(dev), xf.std(0) + 1e-6
    base = tr(xf)
    net = torch.nn.Sequential(torch.nn.Linear(D, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, D)).to(dev)
    torch.nn.init.zeros_(net[2].weight); torch.nn.init.zeros_(net[2].bias)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    if dev == 'cuda': torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        j = torch.randint(0, len(xf), (4096,), device=dev)
        loss = (wf[j] * ((base[j] + net((xf[j] - m) / s) - yf[j]) ** 2).sum(1)).sum() / wf[j].sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if dev == 'cuda': torch.cuda.synchronize()
    t = time.time() - t0
    net = net.cpu(); m, s = m.cpu(), s.cpu()
    with torch.no_grad():
        f = lambda v: tr(v) + net((v - m) / s)
        print(f"{dev} {hidden:5d} x {steps}  holdout {r2(f(x[test]), y[test], w[test]):.4f}  "
              f"rest {r2(torch.cat([f(xr[k:k + 65536]) for k in range(0, len(xr), 65536)]), yr, wr):.4f}  {t:.1f}s", flush=True)
print('BUDGET_DONE')
