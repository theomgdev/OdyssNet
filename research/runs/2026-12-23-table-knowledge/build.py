"""Tables for the knowledge-or-statistics study, all on the Dec 19 hasher
(8M rows, dim 64, orders 2,3, heads 2), written beside the pristine harvest.

  H_train  the harvest with the held-out tail's contribution taken out
  N_train  count statistics: each row the whitened mean of the teacher's output
           embedding of the token that actually came next (training stretch)
  N_all    the same over the whole corpus, tail included
  S_train  H_train with its filled rows permuted among themselves
  Z        all zero (rows trained from nothing)
  H_train_min4  H_train with every row written fewer than 4 times emptied
"""
import json, os, shutil, sys, numpy as np, torch
from odyssnet.distill import KnowledgeProjector
from odyssnet.state_memory import ContextHasher

run, pristine, out = 'tmp/gpurun/qwen2', 'tmp/gpurun/qwen2_table_pristine', 'tmp/knowledge/tables'
R, D = 8 << 20, 64
tokens = torch.as_tensor(np.load(f'{run}/tokens.npy').astype(np.int64))
n = len(tokens); S = n - (1 << 18)


def write(name, rows, counts):
    root = os.path.join(out, name)
    os.makedirs(root, exist_ok=True)
    shutil.copy(os.path.join(pristine, 'manifest.json'), root)
    v = np.memmap(os.path.join(root, 'rows.bin'), np.float32, 'w+', shape=(R, D + 1))
    for s in range(0, R, 1 << 20):
        v[s:s + (1 << 20), :D] = rows[s:s + (1 << 20)]
        v[s:s + (1 << 20), D] = 0
    v.flush()
    np.asarray(counts, np.float32).tofile(os.path.join(root, 'counts.bin'))
    print(f"{name}: {(np.asarray(counts) > 0).sum():,} rows filled", flush=True)


def pristine_table():
    v = np.memmap(os.path.join(pristine, 'rows.bin'), np.float32, 'r', shape=(R, D + 1))
    c = np.fromfile(os.path.join(pristine, 'counts.bin'), np.float32)
    return v, c


def harvest_train():
    v, c = pristine_table()
    assert float(np.abs(v[::4096, D]).max()) == 0.0, "pristine accumulator not zero"
    z = np.load('tmp/knowledge/tail_delta.npz')
    ids, sums, cnt = z['ids'], z['sums'], z['counts'].astype(np.float64)
    rows = np.array(v[:, :D])                     # 2 GiB in RAM
    counts = c.astype(np.float64)
    assert (counts[ids] >= cnt).all(), "tail counts exceed the harvest's"
    left = counts[ids] - cnt
    total = rows[ids].astype(np.float64) * counts[ids, None] - sums
    keep = left > 0
    rows[ids] = np.where(keep[:, None], total / np.maximum(left, 1)[:, None], 0.0)
    counts[ids] = left
    print(f"tail touched {len(ids):,} rows; {int((~keep).sum()):,} of them only the tail filled")
    write('H_train', rows, counts)
    filled = np.flatnonzero(counts > 0)
    perm = np.random.RandomState(0).permutation(len(filled))
    rows[filled] = rows[filled[perm]]
    counts[filled] = counts[filled[perm]]
    write('S_train', rows, counts)


def ngram():
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-0.8B', dtype=torch.float32)
    E = m.get_output_embeddings().weight.detach().float()
    del m
    proj = KnowledgeProjector.fit(E[tokens[1:65537]], D)
    code = proj(E)                                # (V, D), whitened over next tokens
    del E
    hasher = ContextHasher(R, orders=(2, 3), heads=2, seed=0)
    addr = hasher(tokens[None], prefix=torch.full((1, hasher.context), -1))[0]   # (n, M)
    M = addr.shape[1]
    sums = torch.zeros(R, D, dtype=torch.float64)
    counts = torch.zeros(R, dtype=torch.float64)

    def fold(lo, hi):
        for s in range(lo, hi, 1 << 19):
            e = min(hi, s + (1 << 19))
            a = addr[s:e].reshape(-1)
            sums.index_add_(0, a, code[tokens[s + 1:e + 1]].double().repeat_interleave(M, 0))
            counts.index_add_(0, a, torch.ones(len(a), dtype=torch.float64))

    def emit(name):
        rows = (sums / counts.clamp_min(1)[:, None]).float().numpy()
        write(name, rows, counts.numpy())

    fold(0, S - 1)            # position t predicts t+1; the last training position's next is held out
    emit('N_train')
    fold(S - 1, n - 1)
    emit('N_all')


def floor(name='H_train_min4', at=4):
    v = np.memmap(os.path.join(out, 'H_train', 'rows.bin'), np.float32, 'r', shape=(R, D + 1))
    c = np.fromfile(os.path.join(out, 'H_train', 'counts.bin'), np.float32)
    keep = c >= at
    write(name, np.where(keep[:, None], v[:, :D], 0).astype(np.float32), np.where(keep, c, 0))


def zero():
    write('Z', np.zeros((R, D), np.float32), np.zeros(R, np.float32))


if __name__ == '__main__':
    {'htrain': harvest_train, 'ngram': ngram, 'zero': zero, 'floor': floor}[sys.argv[1]]()
