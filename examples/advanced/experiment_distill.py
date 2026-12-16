"""
Distil a Hugging Face LLM into a stateful OdyssNet: a small core plus a
knowledge table spread over VRAM, RAM and disk.

    # 1. plan the table for this machine
    python experiment_distill.py --mode plan --rows 64M --dim 64

    # 2. one teacher pass: top-k cache + harvested table + student vocabulary
    python experiment_distill.py --mode teach --teacher Qwen/Qwen3.5-0.8B \\
        --text corpus.txt --tokens 200M --run runs/qwen

    # 3. train the student from the cache (resumable)
    python experiment_distill.py --mode train --run runs/qwen --minutes 120

    # 4. evaluate and talk to it
    python experiment_distill.py --mode eval --run runs/qwen
    python experiment_distill.py --mode gen  --run runs/qwen --prompt "Once upon a time"

    # the whole loop on CPU with a tiny random teacher, in a minute
    python experiment_distill.py --mode smoke

`--dataset name[:config]` streams a Hugging Face dataset instead of `--text`.
Everything a later mode needs is written to `--run`: `config.json`, the
teacher cache (`cache/`), the table (`table/`), the vocabulary map and the
student checkpoint.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

from odyssnet import OdyssNet, set_seed
from odyssnet.distill import (Distiller, FunctionTeacher, HFTeacher, TeacherCache,
                              VocabMap, run_teacher)
from odyssnet.state_memory import (ContextHasher, KnowledgeOdyssWrapper,
                                   KnowledgeTable, plan_memory)

DEFAULTS = dict(
    # student core
    neurons=1024, n_in=256, n_out=512, think_gap=1, attn_heads=0,
    # knowledge table
    rows='16M', dim=64, orders='2,3', heads=2, table_lr=0.05, harvest=True,
    # distillation
    k=32, student_vocab=16384, seq_len=64, batch=32, temperature=1.0,
    hard_weight=0.1, cold_start_every=32, eval_tokens=1 << 18,
)


def size(text):
    """'64M' -> 67108864."""
    text = str(text).strip().upper()
    mult = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30}.get(text[-1:], 1)
    return int(float(text.rstrip('KMG')) * mult)


# -- corpus ---------------------------------------------------------------------- #

def iter_text(args):
    if args.text:
        with open(args.text, encoding='utf-8', errors='replace') as f:
            buf = []
            for line in f:
                buf.append(line)
                if len(buf) >= 2000:
                    yield ''.join(buf)
                    buf = []
            if buf:
                yield ''.join(buf)
    elif args.dataset:
        import datasets
        name, _, config = args.dataset.partition(':')
        ds = datasets.load_dataset(name, config or None, split=args.split, streaming=True)
        for row in ds:
            yield row[args.text_field]
    else:
        sys.exit("give --text or --dataset")


def tokenize(tokenizer, args, limit):
    eos = tokenizer.eos_token_id
    out, n = [], 0
    for block in iter_text(args):
        ids = tokenizer(block, add_special_tokens=False)['input_ids']
        if eos is not None:
            ids = ids + [eos]
        out.append(np.asarray(ids, dtype=np.int32))
        n += len(ids)
        if n >= limit:
            break
        if len(out) % 200 == 0:
            print(f"   tokenized {n:,}", flush=True)
    return np.concatenate(out)[:limit]


# -- building blocks ----------------------------------------------------------- #

def table_for(cfg, run, device, mode='w'):
    root = os.path.join(run, 'table')
    plan = plan_memory(size(cfg['rows']), cfg['dim'], device, root,
                       reserve_vram=cfg.get('reserve_vram', 0))
    print(plan)
    if mode == 'r':
        return KnowledgeTable.open(root, device=device, **plan.table_kwargs())
    return KnowledgeTable(size(cfg['rows']), cfg['dim'], root=root, lr=cfg['table_lr'],
                          device=device, **plan.table_kwargs())


def hasher_for(cfg):
    orders = tuple(int(o) for o in str(cfg['orders']).split(','))
    return ContextHasher(size(cfg['rows']), orders=orders, heads=cfg['heads'], seed=0)


def student_for(cfg, vocab_size, device):
    set_seed(42)
    core = OdyssNet(cfg['neurons'], input_ids=list(range(cfg['n_in'])),
                    output_ids=list(range(cfg['n_in'], cfg['n_in'] + cfg['n_out'])),
                    vocab_size=vocab_size, device=device, pulse_mode=True,
                    activation=['none', 'gelu_tanh', 'tanh'],
                    weight_init=['quiet', 'resonant', 'quiet', 'zero'],
                    gate=['none', 'none', 'identity'],
                    attn_heads=cfg['attn_heads'] or None)
    print(f"student core: {core.get_num_params():,} parameters")
    return core


def open_run(run, device, table_mode='r'):
    with open(os.path.join(run, 'config.json')) as f:
        cfg = json.load(f)
    vocab = VocabMap.load(os.path.join(run, 'vocab.npz'))
    core = student_for(cfg, vocab.size, device)
    model = core
    if cfg['dim']:
        model = KnowledgeOdyssWrapper(core, table_for(cfg, run, device, table_mode),
                                      hasher_for(cfg), token_map=vocab.to_teacher)
    cache = TeacherCache(os.path.join(run, 'cache'))
    d = Distiller(model, cache, vocab=vocab, seq_len=cfg['seq_len'], batch_size=cfg['batch'],
                  think_gap=cfg['think_gap'], temperature=cfg['temperature'],
                  hard_weight=cfg['hard_weight'], eval_tokens=cfg['eval_tokens'],
                  cold_start_every=cfg['cold_start_every'])
    if os.path.exists(os.path.join(run, 'student.pt')):
        d.load(run)
        print(f"resumed at step {d.step:,} ({d.tokens_seen:,} tokens)")
    return cfg, d


# -- modes ----------------------------------------------------------------------- #

def mode_plan(args):
    cfg = {**DEFAULTS, **{k: v for k, v in vars(args).items() if v is not None}}
    print(plan_memory(size(cfg['rows']), cfg['dim'], args.device, args.run or '.',
                      reserve_vram=size(args.reserve_vram or 0)))


def mode_teach(args, teacher=None, tokens=None, tokenizer_name=None):
    cfg = {**DEFAULTS, **{k: v for k, v in vars(args).items()
                          if v is not None and k in DEFAULTS}}
    cfg['teacher'] = tokenizer_name or args.teacher
    cfg['reserve_vram'] = size(args.reserve_vram or 0)
    os.makedirs(args.run, exist_ok=True)
    if teacher is None:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(args.teacher)
        tokens_path = os.path.join(args.run, 'tokens.npy')
        if os.path.exists(tokens_path):
            tokens = np.load(tokens_path)
        else:
            tokens = tokenize(tok, args, size(args.tokens))
            np.save(tokens_path, tokens)
        print(f"corpus: {len(tokens):,} teacher tokens")
        teacher = HFTeacher(args.teacher, device=args.device,
                            dtype=torch.bfloat16 if 'cuda' in args.device else torch.float32)
    with open(os.path.join(args.run, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1)
    table = hasher = None
    if cfg['dim'] and cfg['harvest']:
        table, hasher = table_for(cfg, args.run, args.device), hasher_for(cfg)
    cache, _ = run_teacher(teacher, tokens, os.path.join(args.run, 'cache'), k=cfg['k'],
                           window=args.window, overlap=args.overlap,
                           batch_size=args.teacher_batch, table=table, hasher=hasher)
    if table is not None:
        table.place()          # hottest harvested rows to VRAM, next to RAM
        table.save({'hasher': hasher.config()})
        print(table.stats())
    counts = np.load(os.path.join(args.run, 'cache', 'counts.npy'))
    vocab = VocabMap.from_counts(counts, cfg['student_vocab'])
    vocab.save(os.path.join(args.run, 'vocab.npz'))
    covered = counts[vocab.keep.numpy()].sum() / counts.sum()
    print(f"student vocabulary: {vocab.size:,} ids cover {covered:.2%} of corpus tokens")


def mode_train(args):
    cfg, d = open_run(args.run, args.device)
    d.train(steps=args.steps, seconds=args.minutes * 60 if args.minutes else None,
            eval_every=args.eval_every, checkpoint=args.run)
    print(json.dumps(d.evaluate(max_chunks=args.eval_chunks), indent=1))


def mode_eval(args):
    _, d = open_run(args.run, args.device)
    print(json.dumps(d.evaluate(max_chunks=args.eval_chunks), indent=1))


def mode_gen(args, decode=None, encode=None):
    cfg, d = open_run(args.run, args.device)
    if encode is None:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(cfg['teacher'])
        encode = lambda s: tok(s, add_special_tokens=False)['input_ids']
        decode = lambda ids: tok.decode([i for i in ids if i >= 0])
    ids = d.generate(encode(args.prompt), length=args.length,
                     temperature=args.sample_temperature)
    print(args.prompt + decode(ids))


def mode_smoke(args):
    """Teach, train, evaluate and generate with a tiny random teacher on CPU."""
    run = tempfile.mkdtemp(prefix='odyss_distill_')
    try:
        g = torch.Generator().manual_seed(0)
        words = torch.randint(5, 300, (60, 3), generator=g)
        tokens = words[torch.randint(0, 60, (6000,), generator=g)].reshape(-1)
        try:
            import transformers
            cfg_cls = getattr(transformers, 'Qwen3_5TextConfig', None) or transformers.Qwen3Config
            torch.manual_seed(0)
            hf = transformers.AutoModelForCausalLM.from_config(cfg_cls(
                vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16)).eval()
            teacher = HFTeacher(hf, device='cpu', dtype=torch.float32)
            print(f"teacher: random {type(hf).__name__}, {sum(p.numel() for p in hf.parameters()):,} params")
        except ImportError:
            emb = torch.randn(300, 64, generator=g)
            teacher = FunctionTeacher(lambda x: (emb[x] @ emb.T, emb[x]), 300, 64)
            print("teacher: random function (transformers not installed)")
        smoke = argparse.Namespace(**{**vars(args), 'run': run, 'rows': '64K', 'dim': 16,
                                      'neurons': 96, 'n_in': 24, 'n_out': 48, 'k': 8,
                                      'student_vocab': 256, 'seq_len': 24, 'batch': 8,
                                      'eval_tokens': 2048, 'window': 256, 'overlap': 32,
                                      'teacher_batch': 4, 'steps': 60, 'minutes': 0,
                                      'eval_every': 30, 'eval_chunks': 4, 'length': 12})
        mode_teach(smoke, teacher=teacher, tokens=tokens, tokenizer_name='smoke')
        mode_train(smoke)
        mode_gen(smoke, encode=lambda s: tokens[:6].tolist(),
                 decode=lambda ids: ' ' + ' '.join(map(str, ids)))
        print("✅ smoke run finished")
    finally:
        shutil.rmtree(run, ignore_errors=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', default='smoke',
                   choices=['plan', 'teach', 'train', 'eval', 'gen', 'smoke'])
    p.add_argument('--run', default=None, help='run directory')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    g = p.add_argument_group('teacher pass')
    g.add_argument('--teacher', default='Qwen/Qwen3.5-0.8B')
    g.add_argument('--text', default=None)
    g.add_argument('--dataset', default=None, help='name[:config] of a HF dataset')
    g.add_argument('--split', default='train')
    g.add_argument('--text-field', default='text')
    g.add_argument('--tokens', default='50M', help='corpus size in teacher tokens')
    g.add_argument('--window', type=int, default=1024)
    g.add_argument('--overlap', type=int, default=256)
    g.add_argument('--teacher-batch', type=int, default=8)
    g = p.add_argument_group('student and table (stored in config.json at teach time)')
    for key, val in DEFAULTS.items():
        kind = type(val) if not isinstance(val, bool) else (lambda s: s.lower() in ('1', 'true', 'yes'))
        g.add_argument('--' + key.replace('_', '-'), type=kind, default=None,
                       help=f'default {val}')
    g.add_argument('--reserve-vram', default=None, help='bytes kept free of L1, e.g. 6G')
    g = p.add_argument_group('training')
    g.add_argument('--steps', type=int, default=None)
    g.add_argument('--minutes', type=float, default=0)
    g.add_argument('--eval-every', type=int, default=1000)
    g.add_argument('--eval-chunks', type=int, default=64)
    g = p.add_argument_group('generation')
    g.add_argument('--prompt', default='Once upon a time')
    g.add_argument('--length', type=int, default=80)
    g.add_argument('--sample-temperature', type=float, default=0.8)
    args = p.parse_args()
    if args.mode not in ('plan', 'smoke') and not args.run:
        p.error('--run is required')
    if args.mode == 'train' and not args.steps and not args.minutes:
        p.error('give --steps or --minutes')
    return args


def main():
    set_seed(42)
    args = parse_args()
    {'plan': mode_plan, 'teach': mode_teach, 'train': mode_train, 'eval': mode_eval,
     'gen': mode_gen, 'smoke': mode_smoke}[args.mode](args)


if __name__ == '__main__':
    main()
