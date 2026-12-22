"""Held-out KL / NLL / top-1 for one arm, exactly as Distiller.evaluate computes
them, plus the same per bucket: how often the next token occurs in the training
stretch, and whether the 4-gram ending in it (and the 3-gram context before it)
occurs there at all. Usage: probe.py ARM_DIR [--table off]"""
import json, os, sys, types, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, 'examples/advanced')
import experiment_distill as ed
from odyssnet.distill import CacheStreams, unpack_targets

arm = sys.argv[1]
table = 'off' if '--table' in sys.argv and sys.argv[sys.argv.index('--table') + 1] == 'off' else 'on'
ns = types.SimpleNamespace(run='tmp/gpurun/qwen2', device=os.environ.get('PROBE_DEVICE', 'cuda'), table=table, vault='off', out=arm,
                           vram=None, ram=None, table_from=None, vault_states=None)
cfg, d = ed.open_run(ns.run, ns.device, 'r', args=ns)

tok = np.load('tmp/gpurun/qwen2/tokens.npy').astype(np.int64)
n = len(tok); S = n - d.eval_tokens
freq = np.bincount(tok[:S], minlength=1 << 18)
rank = np.empty_like(freq); rank[np.argsort(-freq, kind='stable')] = np.arange(len(freq))

def grams(t, lo, hi, k):       # k-gram ending at each position in [lo, hi), mixed to 64 bits
    h = np.zeros(hi - lo, np.uint64)
    for j in range(k):
        h = (h * np.uint64(0x9E3779B97F4A7C15)) ^ t[lo - k + 1 + j:hi - k + 1 + j].astype(np.uint64)
    return h

train4 = np.unique(grams(tok, 3, S, 4)); train3 = np.unique(grams(tok, 2, S, 3))

lo = S
b = min(d.eval_batch, max(1, d.eval_tokens // (d.seq_len + 1)))
context = d.kw.hasher.context if d.knowledge else 0
streams = CacheStreams(d.arrays, d.vocab, b, d.seq_len, lo, n, context)
chunks = (d.eval_tokens // b - 1) // d.seq_len
chunks = min(chunks, int(os.environ.get('PROBE_CHUNKS', chunks)))
d.model.eval(); d.model.reset_state(b)
T, KL, NLL, AG = [], [], [], []
with torch.no_grad():
    for _ in range(chunks):
        p0 = streams.pos.copy()
        batch = streams.next()
        if d.knowledge:
            addr = d.kw.hasher(batch['hash_tokens'], prefix=batch['prefix'])
            d.kw.queue(d.kw.table.prefetch(addr, count=False))
        logits, _ = d.model(batch['x'].to(d.model.device), steps=d.steps_per_chunk)
        target = batch['target'].to(logits.device)
        nxt, ids, logp = unpack_targets(target.reshape(-1, target.shape[-1]))
        lg = logits.reshape(nxt.shape[0], -1).float()
        p = torch.softmax(logp, -1); q = torch.log_softmax(lg, -1)
        KL.append((p * (p.clamp_min(1e-12).log() - q.gather(1, ids))).sum(-1).cpu())
        NLL.append(F.cross_entropy(lg, nxt.clamp_min(0), reduction='none').cpu())
        AG.append((lg.argmax(-1) == ids[:, 0]).float().cpu())
        keep = (nxt >= 0).cpu()
        assert bool(keep.all())
        T.append(torch.as_tensor(p0[:, None] + np.arange(d.seq_len)[None]).reshape(-1))
t = torch.cat(T).numpy(); kl, nll, ag = (torch.cat(x).numpy() for x in (KL, NLL, AG))
nx = tok[t + 1]
seen4 = np.isin(grams(tok, t.min() + 1, t.max() + 2, 4)[t + 1 - (t.min() + 1)], train4)
seen3 = np.isin(grams(tok, t.min(), t.max() + 1, 3)[t - t.min()], train3)
r = rank[nx]
buckets = {
    'all': np.ones_like(t, bool),
    'next rank <100': r < 100, 'next rank 100-1k': (r >= 100) & (r < 1000),
    'next rank 1k-10k': (r >= 1000) & (r < 10000), 'next rank >=10k': (r >= 10000) & (freq[nx] > 0),
    'next unseen in training': freq[nx] == 0,
    '4-gram seen in training': seen4, '4-gram novel': ~seen4,
    'context seen, 4-gram novel': seen3 & ~seen4, 'context novel': ~seen3,
}
res = {k: {'share': float(m.mean()), 'kl': float(kl[m].mean()), 'nll': float(nll[m].mean()),
           'agree': float(ag[m].mean())} for k, m in buckets.items() if m.any()}
name = os.path.basename(os.path.normpath(arm)) + ('' if table == 'on' else '_notable')
os.makedirs('tmp/knowledge/probe', exist_ok=True)
json.dump(res, open(f'tmp/knowledge/probe/{name}.json', 'w'), indent=1)
for k, v in res.items():
    print(f"{k:28s} share {v['share']:.3f}  kl {v['kl']:.4f}  nll {v['nll']:.4f}  agree {v['agree']:.3f}")
