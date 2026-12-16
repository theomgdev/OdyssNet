"""
Teachers: anything that, given token ids, says what comes next and how it
represents the context.

A teacher hands back two things per position: its top-k next-token log
probabilities, which the student is trained to match, and a hidden state,
which harvesting folds into the knowledge table. Only the top-k cross the bus:
a 248k-entry vocabulary at full width would be 1 MB per token.
"""

import torch


class FunctionTeacher:
    """
    A teacher from a callable `fn(tokens) -> (logits, hidden)`.

    For tests, for an OdyssNet or any other in-process model, and for oracle
    teachers in controlled probes. `logits` is `(B, T, V)`, `hidden` `(B, T, H)`.
    """

    def __init__(self, fn, vocab_size, hidden_size):
        self.fn = fn
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)

    @torch.no_grad()
    def __call__(self, tokens, k):
        logits, hidden = self.fn(tokens)
        logp = torch.log_softmax(logits.float(), dim=-1)
        top, ids = logp.topk(k, dim=-1)
        return ids, top, hidden.float()


class HFTeacher:
    """
    A Hugging Face causal LM as teacher (needs `transformers`).

    Args:
        model: A model id or path, or an already loaded model.
        device: Where it runs.
        dtype: Its weight type; bfloat16 halves the memory of float32 and is
            what modern checkpoints ship in.
        layer (int): Which `hidden_states` entry is harvested. `-1` is the
            final normed state, the one the LM head reads.
        slice_tokens (int): Positions sent through the LM head at once, so the
            full-vocabulary logits never exist for the whole batch.
    """

    def __init__(self, model, device='cuda', dtype=torch.bfloat16, layer=-1,
                 slice_tokens=1024):
        if isinstance(model, str):
            import transformers
            try:
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    model, dtype=dtype)
            except ValueError:
                # Checkpoints published as image-text-to-text (Qwen3.5 and its
                # kin) carry a text decoder that AutoModelForCausalLM does not
                # map; the multimodal class loads it and the text path runs alone.
                model = transformers.AutoModelForImageTextToText.from_pretrained(
                    model, dtype=dtype)
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.layer = int(layer)
        self.slice_tokens = int(slice_tokens)
        self.head = model.get_output_embeddings()
        cfg = model.config
        text = getattr(cfg, 'text_config', None) or cfg
        self.hidden_size = int(text.hidden_size)
        self.vocab_size = int(self.head.weight.shape[0])

    @torch.no_grad()
    def __call__(self, tokens, k):
        tokens = tokens.to(self.device)
        out = self.model(input_ids=tokens, output_hidden_states=True,
                         use_cache=False, logits_to_keep=1)
        states = out.hidden_states
        last = states[-1]
        b, t, h = last.shape
        flat = last.reshape(-1, h)
        ids, tops = [], []
        for s in range(0, flat.shape[0], self.slice_tokens):
            logp = torch.log_softmax(self.head(flat[s:s + self.slice_tokens]).float(), -1)
            top, idx = logp.topk(k, dim=-1)
            ids.append(idx)
            tops.append(top)
        ids = torch.cat(ids).view(b, t, k)
        top = torch.cat(tops).view(b, t, k)
        return ids, top, states[self.layer].float()
