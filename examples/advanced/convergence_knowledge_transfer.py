"""
Knowledge transfer: a teacher's states put facts in a student it never taught.

A world of 400 subjects x 8 relations -> 200 objects is written as a stream of
sentences "subject relation object .". An oracle teacher knows every fact; its
hidden state at a relation token encodes the object it predicts. The student
is trained by distillation on sentences about the first 200 subjects only,
then asked about the other 200.

    arm                     what it can know about an unseen subject
    core                    nothing: facts must live in its weights
    core + table (zero)     nothing: rows only learn from training text
    core + table (harvest)  everything the teacher read: its states, folded
                            into the rows those contexts address
    big core                nothing, with 5x the parameters

The harvested arm recalls facts about subjects it never trained on, because the
knowledge sits in the table and the core only learned to read it. That is the
split between a small reasoning core and external knowledge states.

Runs on CPU in about a minute.
"""

import os
import shutil
import tempfile
import time

import torch

from odyssnet import OdyssNet, TrainingHistory, set_seed
from odyssnet.distill import CacheStreams, Distiller, FunctionTeacher, run_teacher
from odyssnet.state_memory import ContextHasher, KnowledgeOdyssWrapper, KnowledgeTable

SUBJECTS, RELATIONS, OBJECTS = 400, 8, 200
DOT, S0 = 0, 1
R0 = S0 + SUBJECTS
O0 = R0 + RELATIONS
VOCAB = O0 + OBJECTS
HIDDEN = 64
SENTENCES_SEEN, SENTENCES_UNSEEN = 30_000, 8_000
STEPS = 400


def build_world():
    g = torch.Generator().manual_seed(42)
    facts = torch.randint(0, OBJECTS, (SUBJECTS, RELATIONS), generator=g)

    def sentences(subjects, n):
        s = subjects[torch.randint(0, len(subjects), (n,), generator=g)]
        r = torch.randint(0, RELATIONS, (n,), generator=g)
        return torch.stack((S0 + s, R0 + r, O0 + facts[s, r], torch.zeros_like(s)), 1).reshape(-1)

    tokens = torch.cat((sentences(torch.arange(SUBJECTS // 2), SENTENCES_SEEN),
                        sentences(torch.arange(SUBJECTS // 2, SUBJECTS), SENTENCES_UNSEEN)))
    code = torch.randn(VOCAB, HIDDEN, generator=torch.Generator().manual_seed(7))

    def oracle(x):
        prev = torch.cat((x[:, :1], x[:, :-1]), 1)
        at_rel = (x >= R0) & (x < O0)
        obj = O0 + facts[(prev - S0).clamp(0, SUBJECTS - 1), (x - R0).clamp(0, RELATIONS - 1)]
        nxt = torch.where(at_rel, obj, torch.zeros_like(x))       # object, or "." after one
        logits = torch.full(x.shape + (VOCAB,), -20.0)
        logits[..., S0:R0] = torch.where((x == DOT).unsqueeze(-1), 0.0, -20.0)
        logits[..., R0:O0] = torch.where(((x >= S0) & (x < R0)).unsqueeze(-1), 0.0, -20.0)
        logits.scatter_(-1, nxt.unsqueeze(-1),
                        torch.where(at_rel | (x >= O0), 6.0, -20.0).unsqueeze(-1))
        return logits, code[nxt] * at_rel.unsqueeze(-1)

    return tokens, FunctionTeacher(oracle, VOCAB, HIDDEN)


def student(neurons):
    set_seed(42)
    n_in, n_out = neurons // 4, neurons // 2
    return OdyssNet(neurons, input_ids=list(range(n_in)),
                    output_ids=list(range(n_in, n_in + n_out)), vocab_size=VOCAB,
                    activation=['none', 'gelu_tanh', 'tanh'],
                    weight_init=['quiet', 'resonant', 'quiet', 'zero'],
                    gate=['none', 'none', 'identity'])


@torch.no_grad()
def recall(d, lo, hi, chunks=16):
    """Top-1 accuracy on object tokens in cache rows [lo, hi)."""
    m = d.model
    m.eval()
    ctx = m.hasher.context if d.knowledge else 0
    streams = CacheStreams(d.arrays, d.vocab, 8, d.seq_len, lo, hi, ctx)
    m.reset_state(8)
    hit = total = 0
    for _ in range(chunks):
        b = streams.next()
        kw = {}
        if d.knowledge:
            kw['knowledge'] = m.table.prefetch(m.hasher(b['hash_tokens'], prefix=b['prefix']),
                                               count=False)
        logits, _ = m(b['x'], steps=d.steps_per_chunk, **kw)
        at_obj = (b['x'] >= R0) & (b['x'] < O0)
        hit += ((logits.argmax(-1) == b['target'][..., 0].long()) & at_obj).sum().item()
        total += at_obj.sum().item()
    m.train()
    return hit / total


def main():
    set_seed(42)
    root = tempfile.mkdtemp(prefix='odyss_knowledge_')
    try:
        tokens, teacher = build_world()
        seen_end = SENTENCES_SEEN * 4
        unseen = SENTENCES_UNSEEN * 4
        print(f"World: {SUBJECTS} subjects x {RELATIONS} relations -> {OBJECTS} objects, "
              f"{len(tokens):,} tokens")
        print(f"Student trains on subjects 0-{SUBJECTS // 2 - 1} only; "
              f"subjects {SUBJECTS // 2}-{SUBJECTS - 1} are held out.\n")
        cache, _ = run_teacher(teacher, tokens, os.path.join(root, 'cache'), k=8,
                               window=512, overlap=4, log_every=0)

        arms = [('core', 64, None), ('core + table (zero)', 64, 'zero'),
                ('core + table (harvest)', 64, 'harvest'), ('big core', 256, None)]
        results = []
        history = TrainingHistory()   # one point per arm, in arm order
        print(f"{'arm':24s} {'params':>8s} {'seen':>7s} {'unseen':>7s} {'time':>7s}")
        for name, neurons, table_mode in arms:
            core = student(neurons)
            model = core
            if table_mode:
                table = KnowledgeTable(1 << 14, 32, l1_bytes=(1 << 14) * 33 * 4)
                hasher = ContextHasher(table.rows, orders=(2,), heads=1)
                if table_mode == 'harvest':
                    # The teacher reads the whole corpus, held-out subjects too.
                    run_teacher(teacher, tokens, os.path.join(root, 'harvest'), k=8,
                                window=512, overlap=4, table=table, hasher=hasher,
                                log_every=0)
                model = KnowledgeOdyssWrapper(core, table, hasher)
            d = Distiller(model, cache, seq_len=32, batch_size=16, think_gap=1,
                          eval_tokens=unseen, log=None)
            t0 = time.time()
            d.train(steps=STEPS, log_every=0)
            seen, held = recall(d, 0, seen_end), recall(d, seen_end, len(tokens))
            results.append((name, seen, held))
            history.record(seen_recall=seen, heldout_recall=held)
            print(f"{name:24s} {core.get_num_params():8,d} {seen:7.1%} {held:7.1%} "
                  f"{time.time() - t0:6.1f}s")

        print(f"\nTable arms read 1 row per token from 16,384 rows x 32 values; "
              f"rows are memory, not parameters.")
        chance = 1 / OBJECTS
        harvest = dict((n, h) for n, _, h in results)['core + table (harvest)']
        others = max(h for n, _, h in results if n != 'core + table (harvest)')
        print(f"Chance: {chance:.1%}. Held-out recall comes only from harvested states.")
        if harvest > 0.5 and others < 5 * chance:
            print("✅ The teacher's states carried facts the student never trained on.")
        else:
            print("❌ Held-out recall did not separate the harvested arm.")
        history.plot(title="Knowledge Transfer: recall per arm (core, zero table, harvested, big core)")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
