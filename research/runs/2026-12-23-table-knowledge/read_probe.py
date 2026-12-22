"""Inference-time reading on a student whose table never read the held-out tail."""
import os, shutil, sys, types, json
R = '.'                         # run from the repository root
sys.path.insert(0, R); sys.path.insert(0, R + '/examples/advanced')
import torch
from experiment_distill import open_run

arm = sys.argv[1]
out = os.path.join(R, 'tmp/knowledge/read', os.path.basename(arm.rstrip('/')))
os.makedirs(out, exist_ok=True)
for f in ('student.pt', 'distill.json', 'vocab.npz'):
    shutil.copy(os.path.join(R, arm, f), out)
args = types.SimpleNamespace(out=out, table='on', vault='off', vram=None, ram=None,
                             table_from=os.path.join(R, arm, 'table'), weights=None)
cfg, d = open_run(R + '/tmp/gpurun/qwen2', 'cuda', args=args)
tok = d.arrays[0]
n, L = len(tok), 4096
a = torch.as_tensor(tok[n - 2 * L - 1:n - L - 1].astype('int64'))
b = torch.as_tensor(tok[n - L:].astype('int64'))
f = lambda r: round(r['nll'], 4)
rec = {'arm': arm, 'tokens': L, 'a0': f(d.read(a, learn=False)), 'b0': f(d.read(b, learn=False))}
for i in range(1, 4):
    rec[f'read{i}'] = f(d.read(a))
    rec[f'a{i}'] = f(d.read(a, learn=False))
    rec[f'b{i}'] = f(d.read(b, learn=False))
print(json.dumps(rec), flush=True)
json.dump(rec, open(out + '/probe.json', 'w'), indent=1)
shutil.rmtree(os.path.join(out, 'table'), ignore_errors=True)
