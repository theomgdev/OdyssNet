"""StateTranslator.between from the 2B harvest onto the 0.8B harvest, the
latter on the GPU, merged into an empty table beside a copy of a student:
once as returned (`net`) and once as its affine part (`affine`).
Arguments: the 2B harvest's table, the 0.8B harvest's, the student's
directory (student.pt, distill.json, vocab.npz), the directory for the arms."""
import os, shutil, sys, time
import torch
from odyssnet.state_memory import KnowledgeTable, StateTranslator

src_root, dst_root, student, out = sys.argv[1:5]
src = KnowledgeTable.open(src_root, io_workers=0)
dst = KnowledgeTable.open(dst_root, device='cuda', io_workers=0)
t0 = time.time()
flat = StateTranslator.between(src, dst, steps=0)
t1 = time.time()
deep = StateTranslator.between(src, dst)
print(f"affine {flat.score} {t1 - t0:.1f}s")
print(f"between {deep.score} net={deep.net is not None} {time.time() - t1:.1f}s")
for name, tr in (('affine', flat), ('net', deep)):
    arm = os.path.join(out, name)
    os.makedirs(arm, exist_ok=True)
    for f in ('student.pt', 'distill.json', 'vocab.npz'):
        shutil.copy(os.path.join(student, f), arm)
    t = KnowledgeTable(src.rows, dst.dim, root=os.path.join(arm, 'table'), lr=0.05, io_workers=0)
    t.merge(src, translator=tr)
    t.save(dst.manifest['extra'])
    t.close()
