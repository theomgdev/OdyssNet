"""Harvest the 0.8B teacher over 4M tokens of wikisent2 the run never used: a
fixed random sample of the lines after the corpus (which is lines 1-139,073 of
the sorted file), in the run's projector basis and on its hasher."""
import os, random, numpy as np, torch, transformers
from odyssnet.distill import HFTeacher, KnowledgeProjector, run_teacher
from odyssnet.state_memory import ContextHasher, KnowledgeTable

run, out = 'tmp/gpurun/qwen2', 'tmp/knowledge'
N = 4 << 20
tok_path = f'{out}/other_tokens.npy'
if not os.path.exists(tok_path):
    lines = open('data/wikisent2.txt', encoding='utf-8').read().split('\n')[139073:]
    random.Random(0).shuffle(lines)
    tk = transformers.AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B')
    ids, n = [], 0
    for s in range(0, len(lines), 2000):
        x = tk(''.join(l + '\n' for l in lines[s:s + 2000]), add_special_tokens=False)['input_ids']
        x.append(tk.eos_token_id)
        ids.append(np.asarray(x, np.int32)); n += len(x)
        if n >= N:
            break
    np.save(tok_path, np.concatenate(ids)[:N])
tokens = np.load(tok_path)
print(f"other corpus: {len(tokens):,} tokens", flush=True)
table = KnowledgeTable(8 << 20, 64, root=f'{out}/tables/H_other', lr=0.05, device='cpu')
hasher = ContextHasher(8 << 20, orders=(2, 3), heads=2, seed=0)
proj = KnowledgeProjector.load(f'{run}/cache/projector.npz')
teacher = HFTeacher('Qwen/Qwen3.5-0.8B', device='cuda')
run_teacher(teacher, tokens, f'{out}/other_cache', k=32, window=512, overlap=64, batch_size=4,
            table=table, hasher=hasher, projector=proj, log_every=100)
table.save({'hasher': hasher.config()})
print(table.stats())
