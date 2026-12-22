"""Re-run the 0.8B teacher over the held-out tail exactly as the Dec 19 pass did
(window 512, overlap 64, batch 8, tail window-aligned) and save what the tail
contributed to each table row: unique ids, float64 sums of projected states,
counts. Checks the reproduction against the cached top-k ids."""
import sys, time, numpy as np, torch
from odyssnet.distill import HFTeacher, KnowledgeProjector, TeacherCache
from odyssnet.state_memory import ContextHasher

run = 'tmp/gpurun/qwen2'
tokens = torch.as_tensor(np.load(f'{run}/tokens.npy').astype(np.int64))
n = len(tokens); S = n - (1 << 18)
window, overlap, bs, k = 512, 64, 8, 32
hasher = ContextHasher(8 << 20, orders=(2, 3), heads=2, seed=0)
c = hasher.context
proj = KnowledgeProjector.load(f'{run}/cache/projector.npz')
cache = TeacherCache(f'{run}/cache')
teacher = HFTeacher('Qwen/Qwen3.5-0.8B', device='cuda')
spans = [(s, min(n, s + window)) for s in range(S, n, window)]
A, V, top1 = [], [], []
t0 = time.time()
for i in range(0, len(spans), bs):
    group = spans[i:i + bs]
    x = torch.stack([tokens[s - overlap:e] for s, e in group])
    ids, logp, hidden = teacher(x, k)
    ids, hidden = ids[:, overlap:].cpu(), hidden[:, overlap:].cpu()
    for r, (s, e) in enumerate(group):
        seg = tokens[s:e]
        addr = hasher(seg[None], prefix=tokens[s - c:s][None])[0]      # (T, M)
        A.append(addr.reshape(-1))
        V.append(proj(hidden[r]).repeat_interleave(addr.shape[-1], 0))
        top1.append(ids[r, :, 0].numpy())
print(f"teacher tail {n - S:,} tokens in {time.time() - t0:.0f}s", flush=True)
A = torch.cat(A); V = torch.cat(V).double()
uniq, inv, cnt = torch.unique(A, return_inverse=True, return_counts=True)
sums = torch.zeros(len(uniq), V.shape[1], dtype=torch.float64).index_add_(0, inv, V)
np.savez('tmp/knowledge/tail_delta.npz', ids=uniq.numpy(), sums=sums.numpy(), counts=cnt.numpy(),
         top1=np.concatenate(top1))
ref = np.asarray(cache.arrays()[1][S:n, 0])
print(f"top-1 matches the cached pass at {(np.concatenate(top1) == ref).mean():.4%} of tail positions")
print(f"{len(uniq):,} rows touched by the tail; {int(cnt.sum()):,} updates")
