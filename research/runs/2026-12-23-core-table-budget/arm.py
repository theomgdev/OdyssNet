"""A run directory on the Dec 19 teacher pass with some of its config changed:
config.json and vocab.npz, and an empty table of the configured size."""
import json, os, shutil, sys
R = '.'  # run from the repository root
sys.path.insert(0, R + '/examples/advanced')
from experiment_distill import table_for, hasher_for

src, out = R + '/tmp/gpurun/qwen2', sys.argv[1]
cfg = json.load(open(src + '/config.json'))
make_table = 'table=off' not in sys.argv[2:]
for a in (a for a in sys.argv[2:] if a != 'table=off'):
    k, v = a.split('=')
    cfg[k] = type(cfg[k])(v) if isinstance(cfg.get(k), (int, float)) and not isinstance(cfg[k], bool) else v
cfg['harvest'] = False
os.makedirs(out, exist_ok=True)
json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
shutil.copy(src + '/vocab.npz', out)
if make_table and cfg['dim'] and not os.path.exists(os.path.join(out, 'table', 'manifest.json')):
    t = table_for(cfg, out, 'cpu')
    t.save({'hasher': hasher_for(cfg).config()})
print(out, {k: cfg[k] for k in ('neurons', 'rows', 'dim', 'think_gap')})
