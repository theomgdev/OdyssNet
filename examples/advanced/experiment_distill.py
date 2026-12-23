"""
Distil a Hugging Face LLM into a stateful OdyssNet: a small core plus a
knowledge table spread over VRAM, RAM and disk.

    # 1. plan the table for this machine
    python experiment_distill.py --mode plan --rows 64M --dim 64

    # 2. one teacher pass: top-k cache + table + student vocabulary; with
    #    --harvest true the table also keeps what the teacher read
    python experiment_distill.py --mode teach --teacher Qwen/Qwen3.5-0.8B \\
        --text corpus.txt --tokens 200M --run runs/qwen

    # 3. train the student from the cache (resumable)
    python experiment_distill.py --mode train --run runs/qwen --minutes 120

    # or 2 and 3 in one line, which resumes where it stopped
    python experiment_distill.py --mode auto --teacher Qwen/Qwen3.5-0.8B \\
        --text corpus.txt --tokens 200M --run runs/qwen --minutes 120

    # 4. evaluate and talk to it
    python experiment_distill.py --mode eval --run runs/qwen
    python experiment_distill.py --mode gen  --run runs/qwen --prompt "Once upon a time"

    # learn a document into the table at inference time; the weights stay put
    python experiment_distill.py --mode read --run runs/qwen --text notes.txt

    # talk to it: each message is learned into its memory before it answers
    python experiment_distill.py --mode chat --run runs/qwen

    # 5. align it (optional): instructions, preference pairs, the teacher as judge
    python experiment_distill.py --mode sft  --run runs/qwen \\
        --sft-data HuggingFaceH4/ultrachat_200k --split train_sft --steps 3000
    python experiment_distill.py --mode dpo  --run runs/qwen --weights runs/qwen/aligned_sft.pt \\
        --pairs trl-lib/ultrafeedback_binarized --steps 2000
    python experiment_distill.py --mode grpo --run runs/qwen --steps 300
    python experiment_distill.py --mode gen  --run runs/qwen --weights runs/qwen/aligned_dpo.pt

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

from odyssnet import OdyssNet, OdyssNetTrainer, set_seed
from odyssnet.align import DPOTrainer, GRPOTrainer, SFTTrainer, TeacherReward
from odyssnet.distill import (Distiller, FunctionTeacher, HFTeacher, TeacherCache,
                              VocabMap, run_teacher)
from odyssnet.state_memory import (ContextHasher, KnowledgeOdyssWrapper,
                                   KnowledgeTable, StatefulOdyssWrapper, StateVault,
                                   parse_bytes, plan_memory)

DEFAULTS = dict(
    # student core
    neurons=1024, n_in=256, n_out=512, think_gap=1, attn_heads=0,
    # knowledge table
    rows='16M', dim=64, orders='2,3', heads=2, table_lr=0.05, harvest=False,
    # distillation
    k=32, student_vocab=16384, seq_len=64, batch=32, temperature=1.0,
    hard_weight=0.1, cold_start_every=32, eval_tokens=1 << 18,
)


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

def memory_plan(cfg, root, device, vault=False, vault_states=None):
    """One budget for the table and, with `vault`, the StateVault beside it."""
    return plan_memory(parse_bytes(cfg['rows']), cfg['dim'], device, root,
                       vram=cfg.get('vram') or 'max', ram=cfg.get('ram') or '50%',
                       disk=cfg.get('disk') or 'max',
                       vault_dim=cfg['neurons'] if vault else None,
                       vault_states=vault_states)


def table_for(cfg, run, device, mode='w', plan=None, root=None):
    root = root or os.path.join(run, 'table')
    plan = plan or memory_plan(cfg, root, device)
    print(plan)
    if mode == 'r':
        return KnowledgeTable.open(root, device=device, **plan.table_kwargs())
    return KnowledgeTable(parse_bytes(cfg['rows']), cfg['dim'], root=root, lr=cfg['table_lr'],
                          device=device, **plan.table_kwargs())


def hasher_for(cfg):
    orders = tuple(int(o) for o in str(cfg['orders']).split(','))
    return ContextHasher(parse_bytes(cfg['rows']), orders=orders, heads=cfg['heads'], seed=0)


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


def out_dir(args):
    """Where this arm's student lives: `--out`, or the run itself."""
    return getattr(args, 'out', None) or args.run


def open_run(run, device, table_mode='r', weights=None, args=None):
    """
    The run's student, with the table unless `--table off` and with a
    StateVault beside it under `--vault on`, both sized from one budget.
    An arm with its own `--out` trains its own copy of the table, so arms
    started from one teacher pass do not train each other's rows.
    """
    with open(os.path.join(run, 'config.json')) as f:
        cfg = json.load(f)
    if args is not None:
        # Memory placement is this machine's, not the run's: an arm may move it.
        cfg.update({k: getattr(args, k, None) for k in ('vram', 'ram', 'disk')})
    use_table = bool(cfg['dim']) and getattr(args, 'table', 'on') != 'off'
    use_vault = getattr(args, 'vault', 'off') == 'on'
    out = out_dir(args) if args is not None else run
    vocab = VocabMap.load(os.path.join(run, 'vocab.npz'))
    core = student_for(cfg, vocab.size, device)
    if getattr(args, 'compile', False):
        # The bound method, not the module: the wrappers, checkpoints and
        # state resets all reach the real core.
        core.forward = torch.compile(core.forward)
    model = core
    root = os.path.join(run, 'table')
    if use_table and os.path.abspath(out) != os.path.abspath(run):
        root = os.path.join(out, 'table')
        if not os.path.exists(os.path.join(root, 'manifest.json')):
            src = getattr(args, 'table_from', None) or os.path.join(run, 'table')
            print(f"copying the table {src} -> {root}")
            shutil.copytree(src, root, dirs_exist_ok=True)
    plan = memory_plan(cfg if use_table else {**cfg, 'rows': 0, 'dim': 0}, root, device,
                       vault=use_vault, vault_states=getattr(args, 'vault_states', None))
    if use_table:
        model = KnowledgeOdyssWrapper(core, table_for(cfg, run, device, table_mode,
                                                      plan=plan, root=root),
                                      hasher_for(cfg), token_map=vocab.to_teacher)
    elif use_vault:
        print(plan)
    if use_vault:
        vault = StateVault(cfg['neurons'], root=os.path.join(out, 'vault'),
                           budget=plan.vault_budget(), attention=core.attn, device=device)
        model = StatefulOdyssWrapper(model, vault)
    cache = TeacherCache(os.path.join(run, 'cache'))
    d = Distiller(model, cache, vocab=vocab, seq_len=cfg['seq_len'], batch_size=cfg['batch'],
                  think_gap=cfg['think_gap'], temperature=cfg['temperature'],
                  hard_weight=cfg['hard_weight'], eval_tokens=cfg['eval_tokens'],
                  cold_start_every=cfg['cold_start_every'],
                  bytes_per_token=cfg.get('bytes_per_token'))
    if os.path.exists(os.path.join(out, 'student.pt')):
        d.load(out)
        print(f"resumed at step {d.step:,} ({d.tokens_seen:,} tokens)")
    if weights:
        model.load_state_dict(torch.load(weights, map_location=device))
        print(f"weights: {weights}")
    return cfg, d


# -- modes ----------------------------------------------------------------------- #

def mode_plan(args):
    cfg = {**DEFAULTS, **{k: v for k, v in vars(args).items() if v is not None}}
    print(memory_plan(cfg, args.run or '.', args.device, vault=args.vault == 'on',
                      vault_states=args.vault_states))


def mode_teach(args, teacher=None, tokens=None, tokenizer_name=None):
    cfg = {**DEFAULTS, **{k: v for k, v in vars(args).items()
                          if v is not None and k in DEFAULTS}}
    cfg['teacher'] = tokenizer_name or args.teacher
    os.makedirs(args.run, exist_ok=True)
    if teacher is None:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(args.teacher)
        tokens_path = os.path.join(args.run, 'tokens.npy')
        if os.path.exists(tokens_path):
            tokens = np.load(tokens_path)
        else:
            tokens = tokenize(tok, args, parse_bytes(args.tokens))
            np.save(tokens_path, tokens)
        print(f"corpus: {len(tokens):,} teacher tokens")
        tail = tokens[-min(cfg['eval_tokens'], len(tokens) // 2):].tolist()
        cfg['bytes_per_token'] = len(tok.decode(tail).encode('utf-8')) / len(tail)
        teacher = HFTeacher(args.teacher, device=args.device,
                            dtype=torch.bfloat16 if 'cuda' in args.device else torch.float32)
    with open(os.path.join(args.run, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1)
    table = hasher = None
    if cfg['dim']:
        table, hasher = table_for(cfg, args.run, args.device), hasher_for(cfg)
    # A harvest is a memory of what the teacher read: rows written where the
    # student trains teach it to trust rows that new text finds written by
    # other contexts, so rows start at zero unless asked. The tail `Distiller`
    # holds out stays unread either way.
    harvest = table is not None and cfg['harvest']
    held = min(cfg['eval_tokens'], len(tokens) // 2)
    cache, _ = run_teacher(teacher, tokens, os.path.join(args.run, 'cache'), k=cfg['k'],
                           window=args.window, overlap=args.overlap,
                           batch_size=args.teacher_batch, table=table if harvest else None,
                           hasher=hasher if harvest else None,
                           harvest_tokens=len(tokens) - held)
    if table is not None:
        if harvest:
            table.place()      # hottest harvested rows to VRAM, next to RAM
        table.save({'hasher': hasher.config()})
        print(table.stats())
    counts = np.load(os.path.join(args.run, 'cache', 'counts.npy'))
    vocab = VocabMap.from_counts(counts, cfg['student_vocab'])
    vocab.save(os.path.join(args.run, 'vocab.npz'))
    covered = counts[vocab.keep.numpy()].sum() / counts.sum()
    print(f"student vocabulary: {vocab.size:,} ids cover {covered:.2%} of corpus tokens")


def mode_auto(args):
    """The teacher pass unless the run has one, then training, resumed where it stopped."""
    if not os.path.exists(os.path.join(args.run, 'vocab.npz')):
        mode_teach(args)
    mode_train(args)


def mode_train(args):
    cfg, d = open_run(args.run, args.device, args=args)
    d.train(steps=args.steps, seconds=args.minutes * 60 if args.minutes else None,
            eval_every=args.eval_every, checkpoint=out_dir(args), log_every=args.log_every,
            rebalance_every=args.rebalance_every)
    if d.knowledge:
        print(f"table: {d.kw.table.stats()}")
    if d.vault is not None:
        print(f"vault: {d.vault.store.distinct:,} states, {d.vault.store.footprint()}")
    if torch.cuda.is_available() and 'cuda' in str(args.device):
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / (1 << 30):.2f} GiB")
    print(json.dumps(d.evaluate(max_chunks=args.eval_chunks), indent=1))


def mode_eval(args):
    _, d = open_run(args.run, args.device, weights=args.weights, args=args)
    print(json.dumps(d.evaluate(max_chunks=args.eval_chunks), indent=1))


def mode_gen(args, decode=None, encode=None):
    cfg, d = open_run(args.run, args.device, weights=args.weights, args=args)
    if encode is None:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(cfg['teacher'])
        encode = lambda s: tok(s, add_special_tokens=False)['input_ids']
        decode = lambda ids: tok.decode([i for i in ids if i >= 0])
    ids = d.generate(encode(args.prompt), length=args.length,
                     temperature=args.sample_temperature)
    print(args.prompt + decode(ids))


def mode_chat(args, lines=None, encode=None, decode=None):
    """
    Answer each message after reading it into memory with the weights frozen,
    so the student keeps what it is told; an empty line ends the chat and the
    memory is saved. Only the user's words are read: the student's own samples
    would teach it what it already predicts. Returns each message's NLL as read.
    """
    cfg, d = open_run(args.run, args.device, weights=args.weights, args=args)
    if not d.knowledge and d.vault is None:
        sys.exit("chat learns into the table or the vault; this run has neither")
    if encode is None:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(cfg['teacher'])
        encode = lambda s: tok(s, add_special_tokens=False)['input_ids']
        decode = lambda ids: tok.decode([i for i in ids if i >= 0])
    nlls = []
    for line in typed() if lines is None else lines:
        ids = encode(line)
        if not ids:
            continue
        nlls.append(d.read(ids)['nll'])
        print(decode(d.generate(ids, length=args.length, temperature=args.sample_temperature)))
    if d.knowledge:
        d.kw.table.save()
    if d.vault is not None:
        d.vault.flush()
    return nlls


def typed():
    """Lines typed at the prompt, until an empty one or the end of input."""
    while True:
        try:
            line = input('> ')
        except EOFError:
            return
        if not line.strip():
            return
        yield line


def mode_read(args, tokens=None):
    """Learn a text into the table with the weights frozen; its NLL before and after."""
    cfg, d = open_run(args.run, args.device, weights=args.weights, args=args)
    if not d.knowledge:
        sys.exit("reading learns into the table; this run has none")
    if tokens is None:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(cfg['teacher'])
        tokens = tokenize(tok, args, parse_bytes(args.tokens))
    before = d.read(tokens, learn=False)
    for _ in range(args.passes):
        d.read(tokens)
    after = d.read(tokens, learn=False)
    d.kw.table.save()
    print(f"read {before['tokens']:,} tokens  nll {before['nll']:.4f} -> {after['nll']:.4f}")
    return before, after


# -- alignment ------------------------------------------------------------------- #

def as_text(value):
    """A dataset field as text: plain, or the last turn of a chat transcript."""
    if isinstance(value, list):
        if value and isinstance(value[-1], dict):
            return as_text(value[-1].get('content', ''))
        return ' '.join(map(str, value))
    return '' if value is None else str(value)


def is_chat(value):
    return isinstance(value, list) and bool(value) and isinstance(value[0], dict)


class ChatFormat:
    """
    How prompts and answers become text. SFT and DPO share it, so a model
    aligned in two stages sees one prompt layout. A chat transcript becomes
    "role: content" lines ending in "assistant:", made of words the student
    saw while distilling; `template=True` uses the teacher's chat template
    instead, whose special tokens the student only knows if the corpus had them.
    """

    def __init__(self, tokenizer=None, template=False):
        self.tok = tokenizer
        self.template = bool(template and getattr(tokenizer, 'chat_template', None))

    def example(self, prompt, answer):
        """(prompt, answer) text; a transcript in `answer` carries its own prompt."""
        if is_chat(answer) and len(answer) > 1:
            prompt = answer[:-1]
        if not is_chat(prompt):
            return as_text(prompt), as_text(answer)
        if self.template:
            text = self.tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
            return text, as_text(answer)
        lines = ''.join(f"{t.get('role', 'user')}: {as_text(t.get('content', ''))}\n"
                        for t in prompt)
        return lines + 'assistant:', ' ' + as_text(answer).lstrip()


def text_encoder(cfg, args):
    """Teacher-token encoder and chat format for this run's teacher."""
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(cfg['teacher'])
    encode = lambda s: tok(s, add_special_tokens=False)['input_ids'] if s else []
    return encode, ChatFormat(tok, template=args.chat_template)


def iter_rows(source, split):
    """Rows of a JSONL file, or of a streamed Hugging Face dataset `name[:config]`."""
    if os.path.exists(source):
        with open(source, encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    import datasets
    name, _, config = source.partition(':')
    return datasets.load_dataset(name, config or None, split=split, streaming=True)


def shuffled(items, seed=0):
    """A fixed shuffle, so the held-out slice is not just the file's first rows."""
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[i] for i in order]


def student_ids(vocab):
    return lambda ids: vocab(torch.tensor(ids, dtype=torch.long)).tolist() if ids else []


def load_examples(args, encode, vocab, fmt):
    """
    (prompt, answer) in student ids for SFT. A row is either `prompt` plus
    `completion` (text, or chat turns), or one chat transcript (`messages`)
    whose last turn is the answer.
    """
    student = student_ids(vocab)
    out = []
    for row in iter_rows(args.sft_data, args.split):
        if args.answer_field in row:
            answer = row[args.answer_field]
        elif args.messages_field in row:
            answer = row[args.messages_field]
        else:
            continue
        if is_chat(answer) and answer[-1].get('role', 'assistant') != 'assistant':
            continue   # a transcript that ends on the user's turn has no answer to learn
        prompt, answer = fmt.example(row.get(args.prompt_field), answer)
        p = encode(prompt)[-args.max_prompt:]
        a = encode(answer)[:args.max_answer]
        if p and a:
            out.append((student(p), student(a)))
        if len(out) >= args.pairs_limit:
            break
    return out


def load_pairs(args, encode, vocab, fmt):
    """(prompt, chosen, rejected) in student ids, from a dataset or a JSONL file."""
    student = student_ids(vocab)
    out = []
    for row in iter_rows(args.pairs, args.split):
        prompt = row.get(args.prompt_field)
        p, c = fmt.example(prompt, row[args.chosen_field])
        _, r = fmt.example(prompt, row[args.rejected_field])
        p, c, r = encode(p)[-args.max_prompt:], encode(c)[:args.max_answer], encode(r)[:args.max_answer]
        if p and c and r and c != r:
            out.append((student(p), student(c), student(r)))
        if len(out) >= args.pairs_limit:
            break
    return out


def held_out(items, what):
    if len(items) < 2:
        sys.exit(f"need at least 2 {what} (one is held out), got {len(items)}")
    items = shuffled(items)
    held = max(1, len(items) // 20)
    return items[held:], items[:held]


def mode_sft(args, examples=None):
    """Supervised fine-tuning on prompt/answer data, the usual stage before DPO."""
    cfg, d = open_run(args.run, args.device, weights=args.weights, args=args)
    if examples is None:
        encode, fmt = text_encoder(cfg, args)
        examples = load_examples(args, encode, d.vocab, fmt)
    print(f"sft examples: {len(examples):,}")
    train, held = held_out(examples, 'examples')
    sft = SFTTrainer(d.model, train, batch_size=args.align_batch, think_gap=cfg['think_gap'],
                     eval_examples=held,
                     trainer=OdyssNetTrainer(d.model, device=d.model.device))
    before = sft.evaluate()
    print(f"before: {fmt_eval(before)}")
    sft.train(args.steps, log_every=max(1, args.steps // 20))
    after = sft.evaluate()
    print(f"after:  {fmt_eval(after)}")
    path = os.path.join(out_dir(args), 'aligned_sft.pt')
    sft.save(path)
    print(f"saved {path}")
    return sft, before, after


def fmt_eval(r):
    return '  '.join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items())


def mode_dpo(args, pairs=None):
    cfg, d = open_run(args.run, args.device, weights=args.weights, args=args)
    if pairs is None:
        encode, fmt = text_encoder(cfg, args)
        pairs = load_pairs(args, encode, d.vocab, fmt)
    print(f"preference pairs: {len(pairs):,}")
    train, held = held_out(pairs, 'pairs')
    dpo = DPOTrainer(d.model, train, beta=args.beta, batch_size=args.align_batch,
                     think_gap=cfg['think_gap'], eval_pairs=held,
                     trainer=OdyssNetTrainer(d.model, device=d.model.device))
    print(f"before: {fmt_eval(dpo.evaluate())}")
    dpo.train(args.steps, log_every=max(1, args.steps // 20))
    print(f"after:  {fmt_eval(dpo.evaluate())}")
    path = os.path.join(out_dir(args), 'aligned_dpo.pt')
    dpo.save(path)
    print(f"saved {path}")
    return dpo


def mode_grpo(args, teacher=None):
    """GRPO with the teacher as the judge, on prompts cut from the corpus."""
    cfg, d = open_run(args.run, args.device, weights=args.weights, args=args)
    if teacher is None:
        teacher = HFTeacher(cfg['teacher'], device=args.device,
                            dtype=torch.bfloat16 if 'cuda' in args.device else torch.float32)
    tokens = d.arrays[0]
    g = np.random.default_rng(0)
    starts = g.integers(0, len(tokens) - args.max_prompt, size=args.prompts)
    prompts = [d.vocab(torch.as_tensor(tokens[s:s + args.max_prompt].astype(np.int64))).tolist()
               for s in starts]
    reward = TeacherReward(teacher, d.vocab, k=64)
    grpo = GRPOTrainer(d.model, prompts, reward, group=args.group,
                       prompts_per_step=args.align_batch, max_new=args.length,
                       temperature=args.sample_temperature, think_gap=cfg['think_gap'],
                       trainer=OdyssNetTrainer(d.model, device=d.model.device))
    print(f"before: mean teacher log-prob {grpo.evaluate(prompts[:16], samples=4):.3f}")
    grpo.train(args.steps, log_every=max(1, args.steps // 20))
    print(f"after:  mean teacher log-prob {grpo.evaluate(prompts[:16], samples=4):.3f}")
    path = os.path.join(out_dir(args), 'aligned_grpo.pt')
    grpo.save(path)
    print(f"saved {path}")
    return grpo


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
        before, after = mode_read(smoke, tokens=tokens[-600:])
        assert after['nll'] < before['nll'], (before, after)
        # The memory arms on the same teacher pass: no table, and table + vault
        # sharing one budget, each in its own directory.
        for name, arm in (('no_table', {'table': 'off'}),
                          ('table_vault', {'vault': 'on', 'rebalance_every': 30})):
            mode_train(argparse.Namespace(**{**vars(smoke), **arm,
                                             'out': os.path.join(run, name)}))
        # Alignment: prefer the corpus's own continuation over a shuffled one.
        vocab = VocabMap.load(os.path.join(run, 'vocab.npz'))
        sid = lambda t: vocab(t.long()).tolist()
        pairs = []
        for i in range(64):
            s = 7 * i
            c = tokens[s + 6:s + 12]
            pairs.append((sid(tokens[s:s + 6]), sid(c), sid(c[torch.randperm(6, generator=g)])))
        align = argparse.Namespace(**{**vars(smoke), 'steps': 30, 'beta': 0.1,
                                      'align_batch': 8, 'weights': None})
        examples = [(p, c) for p, c, _ in pairs]
        _, before, after = mode_sft(align, examples=examples)
        assert after['nll'] < before['nll'], (before, after)
        align.weights = os.path.join(run, 'aligned_sft.pt')
        dpo = mode_dpo(align, pairs=pairs)
        assert dpo.evaluate()['pref_acc'] > 0.5
        align.weights, align.steps, align.length = os.path.join(run, 'aligned_dpo.pt'), 4, 6
        align.prompts, align.group = 16, 4
        mode_grpo(align, teacher=teacher)
        # A message told twice is less surprising the second time.
        told = mode_chat(smoke, lines=['a', 'a'], encode=lambda s: tokens[-1200:-600].tolist(),
                         decode=lambda ids: ' ' + ' '.join(map(str, ids)))
        assert told[1] < told[0], told
        mode_auto(smoke)       # the run has its teacher pass: training resumes
        print("✅ smoke run finished")
    finally:
        shutil.rmtree(run, ignore_errors=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', default='smoke',
                   choices=['plan', 'teach', 'train', 'auto', 'eval', 'gen', 'read', 'chat',
                            'sft', 'dpo', 'grpo', 'smoke'])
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
    g.add_argument('--vram', default=None,
                   help="table L1: a share of the card it fills once a step is measured "
                        "('max', '60%%'), or bytes ('2G'); default max")
    g.add_argument('--ram', default=None,
                   help="pinned RAM for L2: a share of available RAM ('max', '50%%') "
                        "or bytes; default 50%%")
    g.add_argument('--disk', default=None,
                   help="the table's files and the vault's shards: a share of free disk "
                        "('max', '50%%') or bytes ('100G'); default max")
    g = p.add_argument_group('memory arms (train, eval, gen, align)')
    g.add_argument('--compile', action='store_true',
                   help='torch.compile the core (the step is launch-bound; warmup '
                        'takes minutes, and each new batch shape compiles again)')
    g.add_argument('--table', choices=('on', 'off'), default='on',
                   help='read the knowledge table (off: the same student without it)')
    g.add_argument('--vault', choices=('on', 'off'), default='off',
                   help='attach a StateVault that shares the table\'s memory budget')
    g.add_argument('--vault-states', type=int, default=None,
                   help='states the vault is expected to hold (default: its whole share)')
    g.add_argument('--rebalance-every', type=int, default=0,
                   help='steps between re-splitting VRAM/RAM between table and vault')
    g.add_argument('--out', default=None,
                   help='this arm\'s directory for the student, its table copy and its vault')
    g.add_argument('--table-from', default=None,
                   help='table to copy into --out (default: the run\'s own table)')
    g = p.add_argument_group('training')
    g.add_argument('--steps', type=int, default=None)
    g.add_argument('--minutes', type=float, default=0)
    g.add_argument('--eval-every', type=int, default=1000)
    g.add_argument('--eval-chunks', type=int, default=64)
    g.add_argument('--log-every', type=int, default=50, help='steps per loss line')
    g = p.add_argument_group('alignment (sft, dpo, grpo)')
    g.add_argument('--weights', default=None,
                   help='student weights to load over student.pt (e.g. an aligned_*.pt)')
    g.add_argument('--sft-data', default=None,
                   help='SFT examples: HF dataset name[:config] or a JSONL file')
    g.add_argument('--pairs', default=None,
                   help='preference pairs: HF dataset name[:config] or a JSONL file')
    g.add_argument('--prompt-field', default='prompt')
    g.add_argument('--answer-field', default='completion', help='SFT answer field')
    g.add_argument('--messages-field', default='messages',
                   help='SFT chat transcript field, used when a row has no answer field')
    g.add_argument('--chat-template', action='store_true',
                   help="format chat turns with the teacher's chat template "
                        "(default: plain 'role: content' lines)")
    g.add_argument('--chosen-field', default='chosen')
    g.add_argument('--rejected-field', default='rejected')
    g.add_argument('--pairs-limit', type=int, default=20000, help='SFT examples or pairs read')
    g.add_argument('--max-prompt', type=int, default=128, help='prompt tokens kept (tail)')
    g.add_argument('--max-answer', type=int, default=128, help='answer tokens kept (head)')
    g.add_argument('--beta', type=float, default=0.1)
    g.add_argument('--align-batch', type=int, default=8, help='examples, pairs, or GRPO prompts per step')
    g.add_argument('--group', type=int, default=8, help='GRPO answers per prompt')
    g.add_argument('--prompts', type=int, default=2000, help='GRPO prompts cut from the corpus')
    g = p.add_argument_group('generation')
    g.add_argument('--prompt', default='Once upon a time')
    g.add_argument('--length', type=int, default=80)
    g.add_argument('--sample-temperature', type=float, default=0.8)
    g.add_argument('--passes', type=int, default=1, help='times read goes over --text')
    args = p.parse_args()
    if args.mode not in ('plan', 'smoke') and not args.run:
        p.error('--run is required')
    if args.mode in ('train', 'auto') and not args.steps and not args.minutes:
        p.error('give --steps or --minutes')
    if args.mode in ('sft', 'dpo', 'grpo') and not args.steps:
        p.error('give --steps')
    if args.mode == 'sft' and not args.sft_data:
        p.error('give --sft-data')
    if args.mode == 'dpo' and not args.pairs:
        p.error('give --pairs')
    return args


def main():
    # A Windows console or pipe may be cp1252: a mark it cannot encode must not end the run.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    set_seed(42)
    args = parse_args()
    {'plan': mode_plan, 'teach': mode_teach, 'train': mode_train, 'auto': mode_auto,
     'eval': mode_eval, 'gen': mode_gen, 'read': mode_read, 'chat': mode_chat,
     'sft': mode_sft, 'dpo': mode_dpo, 'grpo': mode_grpo, 'smoke': mode_smoke}[args.mode](args)


if __name__ == '__main__':
    main()
