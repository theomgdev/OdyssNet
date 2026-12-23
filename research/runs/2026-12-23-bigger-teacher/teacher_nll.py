"""A teacher's NLL on the run's held-out tail, in nats per token and bits per byte.

Sliding windows of 1024 tokens over the tail, each scoring the positions the
one before it did not (stride 768), so every position past the first window
sees at least 256 tokens of context."""
import json, math, sys, time
import numpy as np, torch
from odyssnet.distill import HFTeacher

TAIL, WINDOW, STRIDE = 262144, 1024, 768
name, tokens_path = sys.argv[1], sys.argv[2]
tokens = torch.from_numpy(np.load(tokens_path)[-TAIL:].astype(np.int64))
t = HFTeacher(name, device='cuda', dtype=torch.bfloat16, slice_tokens=512)
total, n, t0 = 0.0, 0, time.time()
with torch.no_grad():
    for s in range(0, TAIL - 1, STRIDE):
        x = tokens[s:s + WINDOW + 1]
        if len(x) < 2:
            break
        inp, tgt = x[:-1].view(1, -1).cuda(), x[1:].cuda()
        h = t.model(input_ids=inp, output_hidden_states=True, use_cache=False,
                    logits_to_keep=1).hidden_states[-1][0]
        first = 0 if s == 0 else WINDOW - STRIDE
        for a in range(first, h.shape[0], 512):
            logp = torch.log_softmax(t.head(h[a:a + 512]).float(), -1)
            total -= logp.gather(1, tgt[a:a + 512].view(-1, 1)).sum().item()
            n += min(512, h.shape[0] - a)
import transformers
tok = transformers.AutoTokenizer.from_pretrained(name)
nbytes = len(tok.decode(tokens[1:].tolist()).encode('utf-8'))
print(json.dumps({'teacher': name, 'tokens': n, 'nll': total / n, 'bytes': nbytes,
                  'bpb': total / math.log(2) / nbytes, 'seconds': round(time.time() - t0, 1)}))
