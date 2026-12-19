"""
Sample the Dec 19 run's checkpoints side by side, and let the teacher score them.

    python research/runs/2026-12-19-samples.py --run runs/qwen --out samples.json

Every stage reads the same prompts with the same seed per prompt, so the
columns differ only by the weights. The knowledge table is the one the
distillation left: SFT, DPO and GRPO do not train it (`train_table=False`).
The teacher's per-token NLL of each continuation, given its prompt, is a
rough meaning score: lower is text the teacher finds more plausible.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'examples', 'advanced'))
from experiment_distill import open_run  # noqa: E402

from odyssnet import set_seed  # noqa: E402

STAGES = [('distilled', None), ('sft', 'aligned_sft.pt'),
          ('sft_template', 'aligned_sft_template.pt'),
          ('dpo', 'aligned_dpo.pt'), ('grpo', 'aligned_grpo.pt')]

PROMPTS = [
    # (kind, prompt)
    ('fact', 'The capital of France is'),
    ('fact', 'Water boils at a temperature of'),
    ('fact', 'user: What is the capital of France?\nassistant:'),
    ('open', 'user: Why is the sky blue?\nassistant:'),
    ('open', "user: What should I do if I can't sleep at night?\nassistant:"),
    ('chat', 'user: Hi! How are you today?\nassistant:'),
    ('chat', 'user: Can you give me three tips for learning a new language?\nassistant:'),
    ('continue', 'Once upon a time'),
    ('continue', 'In 1905, Albert Einstein'),
    ('continue', 'The river flows through'),
    ('tr', "Türkiye'nin başkenti"),
    ('tr', 'user: Merhaba, nasılsın?\nassistant:'),
    ('tr', 'Bir varmış bir yokmuş,'),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--length', type=int, default=40)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--seed', type=int, default=1234)
    args = p.parse_args()

    import transformers
    cfg, d = open_run(args.run, args.device)
    tok = transformers.AutoTokenizer.from_pretrained(cfg['teacher'])
    encode = lambda s: tok(s, add_special_tokens=False)['input_ids']
    base = {k: v.clone() for k, v in d.model.state_dict().items()}

    rows = []
    for stage, weights in STAGES:
        path = os.path.join(args.run, weights) if weights else None
        if path and not os.path.exists(path):
            continue
        d.model.load_state_dict(torch.load(path, map_location=args.device) if path else base)
        for i, (kind, prompt) in enumerate(PROMPTS):
            for mode, temp in (('sampled', args.temperature), ('greedy', 0.0)):
                set_seed(args.seed + i)
                ids = d.generate(encode(prompt), length=args.length,
                                 temperature=temp, top_k=args.top_k)
                rows.append(dict(stage=stage, kind=kind, prompt=prompt, mode=mode,
                                 ids=ids, text=tok.decode([t for t in ids if t >= 0])))
        print(f"{stage}: done", flush=True)

    # Teacher NLL of each continuation given its prompt.
    del d
    torch.cuda.empty_cache()
    teacher = transformers.AutoModelForCausalLM.from_pretrained(
        cfg['teacher'], dtype=torch.bfloat16).to(args.device).eval()
    with torch.no_grad():
        for r in rows:
            p_ids = encode(r['prompt'])
            x = torch.tensor([p_ids + r['ids']], device=args.device)
            logp = torch.log_softmax(teacher(x).logits[0, :-1].float(), -1)
            tgt = x[0, 1:]
            nll = -logp.gather(1, tgt[:, None])[:, 0][len(p_ids) - 1:]
            r['teacher_nll'] = float(nll.mean())
            del r['ids']
    settings = dict(vars(args), teacher=cfg['teacher'])
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(dict(settings=settings, samples=rows), f, ensure_ascii=False, indent=1)
    print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
