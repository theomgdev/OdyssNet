"""An arm on a teacher pass: its config with some keys changed, its
vocabulary, its cache linked in place, and (unless table=off) an empty table.
Arguments: the teacher pass, the arm's directory, then key=value changes."""
import json, os, shutil, sys
sys.path.insert(0, './examples/advanced')  # run from the repository root
from experiment_distill import table_for, hasher_for

src, out, changes = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(os.path.join(src, 'config.json')))
make_table = 'table=off' not in changes
for a in (a for a in changes if a != 'table=off'):
    k, v = a.split('=')
    cfg[k] = type(cfg[k])(v) if isinstance(cfg[k], int) and not isinstance(cfg[k], bool) else v
cfg['harvest'] = False
os.makedirs(out, exist_ok=True)
json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
shutil.copy(os.path.join(src, 'vocab.npz'), out)
if make_table and not os.path.exists(os.path.join(out, 'table', 'manifest.json')):
    table_for(cfg, out, 'cpu').save({'hasher': hasher_for(cfg).config()})
cache, link = os.path.abspath(os.path.join(src, 'cache')), os.path.abspath(os.path.join(out, 'cache'))
if not os.path.exists(link):
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(cache, link)
    else:
        os.symlink(cache, link)
print(out, {k: cfg[k] for k in ('neurons', 'rows', 'think_gap')}, 'table' if make_table else 'no table')
