"""
Training a student from a `TeacherCache`.

The student is a vocab-mode OdyssNet, alone or wrapped in a
`KnowledgeOdyssWrapper`. Batches are `B` readers walking their own contiguous
stretch of the corpus, so state carried across chunks (`keep_state`) is always
state about that row's text, as in `experiment_llm.py`. A loader thread cuts
the next batch and starts gathering its table rows while the current one
trains: the rows a chunk needs are known from its tokens alone, so RAM and disk
reads hide behind compute.
"""

import json
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..state_memory.knowledge import knowledge_of
from ..state_memory.planner import rebalance
from ..training.trainer import OdyssNetTrainer
from .cache import TeacherCache, VocabMap
from .loss import SparseKDLoss, kd_metrics, pack_targets


class CacheStreams:
    """
    `batch` readers over cache rows `[lo, hi)`, each on its own shard.

    `next()` returns a dict: `x` (student ids `(B, L)`), `target` (packed,
    `(B, L, 1 + 2k)`), `hash_tokens` (teacher ids `(B, L)`), `prefix` (the
    `context` teacher ids before each row, `-1` where none) and `wrapped`.
    """

    def __init__(self, arrays, vocab, batch, chunk, lo, hi, context=0):
        self.tokens, self.ids, self.logp = arrays
        self.vocab, self.batch, self.chunk, self.context = vocab, batch, chunk, context
        shard = (hi - lo) // batch
        if shard < chunk + 1:
            raise ValueError(f"{hi - lo:,} cached tokens cannot feed batch={batch} "
                             f"at seq_len={chunk}")
        self.starts = lo + np.arange(batch, dtype=np.int64) * shard
        self.limits = self.starts + shard
        self.pos = self.starts.copy()

    def next(self):
        wrapped = False
        L, c = self.chunk, self.context
        tok = np.empty((self.batch, L + 1), np.int64)
        ids = np.empty((self.batch, L, self.ids.shape[1]), np.int64)
        logp = np.empty((self.batch, L, self.ids.shape[1]), np.float32)
        prefix = np.full((self.batch, c), -1, np.int64)
        for b in range(self.batch):
            if self.pos[b] + L + 1 > self.limits[b]:
                self.pos[b] = self.starts[b]
                wrapped = True
            p = int(self.pos[b])
            tok[b] = self.tokens[p:p + L + 1]
            ids[b] = self.ids[p:p + L]
            logp[b] = self.logp[p:p + L]
            if c:
                # The prefix is what the hasher sees before this chunk: the
                # stream's own tokens, never another shard's.
                q = max(int(self.starts[b]), p - c)
                if p > q:
                    prefix[b, c - (p - q):] = self.tokens[q:p]
            self.pos[b] = p + L
        tok = torch.from_numpy(tok)
        target = pack_targets(self.vocab(tok[:, 1:]), self.vocab(torch.from_numpy(ids)),
                              torch.from_numpy(logp))
        return {'x': self.vocab(tok[:, :-1]), 'target': target,
                'hash_tokens': tok[:, :-1], 'prefix': torch.from_numpy(prefix),
                'wrapped': wrapped}

    def state(self):
        return self.pos.tolist()

    def restore(self, pos):
        pos = np.asarray(pos, dtype=np.int64)
        if pos.shape == self.pos.shape:
            self.pos = np.clip(pos, self.starts, self.limits - self.chunk - 1)


class Distiller:
    """
    Distil a `TeacherCache` into a student.

        cache = TeacherCache('cache/')
        d = Distiller(student, cache, vocab=VocabMap.load('cache/vocab.npz'))
        d.train(steps=10_000, eval_every=500, checkpoint='run/')
        print(d.evaluate())

    Args:
        model: Vocab-mode OdyssNet or `KnowledgeOdyssWrapper`, whose output
            width matches `vocab.size`.
        cache (TeacherCache): The teacher's record.
        vocab (VocabMap, optional): Teacher -> student ids. Identity if absent.
        seq_len (int): Tokens per chunk; state carries across chunks.
        think_gap (int): Extra thinking steps per token (`steps = seq_len *
            (think_gap + 1)`).
        temperature, hard_weight: See `SparseKDLoss`.
        eval_tokens (int): Cache tail held out for `evaluate`.
        cold_start_every (int): Reset each row's state with probability
            `1 / cold_start_every` per chunk, so the student also learns to
            start from nothing (0 = never).
    """

    def __init__(self, model, cache, vocab=None, trainer=None, seq_len=128,
                 batch_size=16, think_gap=0, temperature=1.0, hard_weight=0.0,
                 lr=None, eval_tokens=1 << 16, eval_batch=8, cold_start_every=0,
                 prefetch=2, log=print):
        self.model, self.cache = model, cache
        self.arrays = cache.arrays()
        n = len(self.arrays[0])
        self.vocab = vocab or VocabMap.identity(int(cache.meta.get('teacher_vocab') or
                                                     int(np.max(self.arrays[0])) + 1))
        # The table and the vault, found through any wrapping order.
        self.kw = knowledge_of(model)
        self.knowledge = self.kw is not None
        self.vault = _vault_of(model)
        self.seq_len, self.batch_size = int(seq_len), int(batch_size)
        self.steps_per_chunk = self.seq_len * (int(think_gap) + 1)
        self.cold_start_every = int(cold_start_every)
        self.log = log or (lambda *a: None)
        self.loss_fn = SparseKDLoss(temperature, hard_weight)
        self.trainer = trainer or OdyssNetTrainer(model, lr=lr, device=model.device)
        self.trainer.loss_fn = self.loss_fn
        self.eval_tokens = min(int(eval_tokens), n // 2)
        self.eval_batch = int(eval_batch)
        context = self.kw.hasher.context if self.knowledge else 0
        if self.knowledge and self.kw.token_map is None:
            # The table is keyed on teacher ids; the student reads student ids.
            self.kw.token_map = self.vocab.to_teacher
        self.streams = CacheStreams(self.arrays, self.vocab, self.batch_size,
                                    self.seq_len, 0, n - self.eval_tokens, context)
        self.step = 0
        self.tokens_seen = 0
        self.history = []
        self._prefetch = int(prefetch)
        self._queue = None
        self._thread = None
        self._stop = threading.Event()

    # -- data --------------------------------------------------------------- #

    def _make(self):
        b = self.streams.next()
        if self.knowledge:
            b['addr'] = self.kw.hasher(b['hash_tokens'], prefix=b['prefix'])
            b['knowledge'] = self.kw.table.prefetch(b['addr'])
        dev = self.model.device
        b['x'] = b['x'].to(dev, non_blocking=True)
        b['target'] = b['target'].to(dev, non_blocking=True)
        return b

    def _loader(self):
        try:
            while not self._stop.is_set():
                b = self._make()
                while not self._stop.is_set():
                    try:
                        self._queue.put(b, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # surfaces in the training thread
            self._queue.put(e)

    def _start(self):
        if self._thread is None:
            self._stop.clear()
            self._queue = queue.Queue(maxsize=max(1, self._prefetch))
            if self._prefetch:
                self._thread = threading.Thread(target=self._loader, daemon=True)
                self._thread.start()

    def _next(self):
        if not self._prefetch:
            return self._make()
        b = self._queue.get()
        if isinstance(b, BaseException):
            raise b
        return b

    def close(self):
        """Stop the loader. The streams lose the batches it had cut ahead."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        if self.knowledge:
            self.kw.table.drain()

    def rebalance(self, **kw):
        """
        Re-split the table's and the vault's bytes by what training has read
        (`odyssnet.state_memory.rebalance`). Batches the loader prefetched are
        gathered again by the table when they are used.
        """
        if not (self.knowledge and self.vault is not None):
            return None
        return rebalance(self.kw.table, self.vault, **kw)

    # -- training ----------------------------------------------------------- #

    def train(self, steps=None, seconds=None, eval_every=0, checkpoint=None,
              log_every=50, rebalance_every=0):
        """
        Train until `steps` more steps or `seconds` pass. Returns the history.
        With `checkpoint`, saves there after each evaluation and at the end.
        With a table and a vault, `rebalance_every` steps re-split their one
        memory budget by what each has read.
        """
        if steps is None and seconds is None:
            raise ValueError("give steps or seconds")
        self._start()
        t0, done, keep, run = time.time(), 0, False, []
        try:
            while (steps is None or done < steps) and \
                    (seconds is None or time.time() - t0 < seconds):
                b = self._next()
                if b['wrapped']:
                    keep = False
                elif keep and self.cold_start_every:
                    hit = torch.rand(self.batch_size, device=self.model.device) \
                        < 1.0 / self.cold_start_every
                    self.model.reset_rows(hit)
                if self.knowledge:
                    self.kw.queue(b['knowledge'])
                # train_batch also steps the table rows, with its loss scale.
                loss = self.trainer.train_batch(
                    b['x'], b['target'], thinking_steps=self.steps_per_chunk,
                    full_sequence=True, keep_state=keep)
                keep = True
                done += 1
                self.step += 1
                self.tokens_seen += self.batch_size * self.seq_len
                run.append(loss)
                if log_every and self.step % log_every == 0:
                    rate = self.tokens_seen / max(1e-9, time.time() - t0)
                    self.log(f"step {self.step:6d}  kd {np.mean(run):.4f}  "
                             f"{rate:,.0f} tok/s")
                    run = []
                if rebalance_every and self.step % rebalance_every == 0:
                    split = self.rebalance()
                    if split:
                        g = lambda x: f"{x / (1 << 20):,.0f} MiB"
                        self.log(f"rebalance  L1 table {g(split['l1'][0])} vault "
                                 f"{g(split['l1'][1])}  L2 table {g(split['l2'][0])} "
                                 f"vault {g(split['l2'][1])}")
                if eval_every and self.step % eval_every == 0:
                    rec = dict(self.evaluate(), step=self.step, tokens=self.tokens_seen)
                    self.history.append(rec)
                    self.log(f"eval  step {self.step}  kl {rec['kl']:.4f}  "
                             f"ppl {rec['ppl']:.2f}  agree {rec['agree']:.3f}")
                    keep = False   # evaluation ran on its own state
                    if checkpoint:
                        self.save(checkpoint)
        finally:
            self.close()
        if checkpoint:
            self.save(checkpoint)
        return self.history

    # -- evaluation --------------------------------------------------------- #

    @torch.no_grad()
    def evaluate(self, max_chunks=None):
        """
        Held-out KL to the teacher (top-k support), next-token NLL and
        perplexity, and top-1 agreement with the teacher, from a cold start
        per row. Table rows are read, never trained or counted.
        """
        n = len(self.arrays[0])
        lo = n - self.eval_tokens
        b = min(self.eval_batch, max(1, self.eval_tokens // (self.seq_len + 1)))
        context = self.kw.hasher.context if self.knowledge else 0
        streams = CacheStreams(self.arrays, self.vocab, b, self.seq_len, lo, n, context)
        chunks = (self.eval_tokens // b - 1) // self.seq_len
        if max_chunks:
            chunks = min(chunks, max_chunks)
        if chunks < 1:
            raise ValueError(f"{self.eval_tokens} held-out tokens make no chunk of "
                             f"{self.seq_len}; raise eval_tokens or use a longer cache")
        was = self.model.training
        self.model.eval()
        self.model.reset_state(b)
        tot = {'kl': 0.0, 'nll': 0.0, 'agree': 0.0, 'n': 0}
        # Held-out text is read, not remembered: the vault recalls but does
        # not commit what it sees here.
        commit = self._commit(False)
        try:
            for _ in range(chunks):
                batch = streams.next()
                if self.knowledge:
                    addr = self.kw.hasher(batch['hash_tokens'], prefix=batch['prefix'])
                    self.kw.queue(self.kw.table.prefetch(addr, count=False))
                logits, _ = self.model(batch['x'].to(self.model.device),
                                       steps=self.steps_per_chunk)
                for k, v in kd_metrics(logits, batch['target'].to(logits.device)).items():
                    tot[k] += v
        finally:
            self._commit(commit)
            self.model.train(was)
        n = max(1, tot['n'])
        nll = tot['nll'] / n
        return {'kl': tot['kl'] / n, 'nll': nll, 'ppl': math.exp(min(nll, 30.0)),
                'agree': tot['agree'] / n, 'tokens': tot['n']}

    def read(self, tokens, learn=True):
        """
        Read `tokens` (teacher ids) as one stream from a cold state and return
        its next-token NLL, each chunk scored before anything learns from it.
        With `learn`, the table rows the text addresses step on that NLL and
        a wrapping vault commits what it sees; the weights never move, so
        what is learned is kept by the memory alone.
        """
        tok = torch.as_tensor(tokens).long().view(1, -1)
        if tok.shape[1] < 2:
            raise ValueError("read needs at least two tokens")
        learn = bool(learn) and self.knowledge and self.kw.table.trainable
        dev = self.model.device
        gap = self.steps_per_chunk // self.seq_len
        c = self.kw.hasher.context if self.knowledge else 0
        prefix = torch.full((1, c), -1, dtype=torch.long)
        was = self.model.training
        weights = [p for p in self.model.parameters() if p.requires_grad]
        commit = self._commit(learn)
        self.model.train(learn)
        for p in weights:
            p.requires_grad_(False)
        tot, n = 0.0, 0
        try:
            self.model.reset_state(1)
            for s in range(0, tok.shape[1] - 1, self.seq_len):
                chunk = tok[:, s:s + self.seq_len + 1]
                if self.knowledge:
                    addr = self.kw.hasher(chunk[:, :-1], prefix=prefix)
                    self.kw.queue(self.kw.table.prefetch(addr, count=learn))
                    if c:
                        prefix = torch.cat((prefix, chunk[:, :-1]), 1)[:, -c:]
                x, nxt = self.vocab(chunk[:, :-1]), self.vocab(chunk[:, 1:]).to(dev)
                with torch.set_grad_enabled(learn):
                    logits, _ = self.model(x.to(dev), steps=x.shape[1] * gap)
                    nll = F.cross_entropy(logits.flatten(0, 1).float(), nxt.flatten(),
                                          reduction='sum')
                if learn:
                    (nll / nxt.numel()).backward()
                    self.kw.knowledge_step()
                    self.model.detach_state()
                tot, n = tot + float(nll), n + nxt.numel()
        finally:
            for p in weights:
                p.requires_grad_(True)
            self.model.train(was)
            self._commit(commit)
        nll = tot / n
        return {'nll': nll, 'ppl': math.exp(min(nll, 30.0)), 'tokens': n}

    def _commit(self, on):
        """Set a wrapping vault's commits on or off; returns the old setting."""
        holder = _vault_holder(self.model)
        if holder is None:
            return None
        was = holder.commit_on
        if on is not None:
            holder.commit_on = bool(on)
        return was

    # -- generation --------------------------------------------------------- #

    @torch.no_grad()
    def generate(self, prompt, length=64, temperature=0.8, top_k=40, allow_unknown=False):
        """
        Continue `prompt` (teacher ids) by `length` tokens; returns teacher ids.
        The student's unknown id stands for every token it dropped, so it is
        not sampled unless `allow_unknown` (then it comes back as `-1`).
        """
        was = self.model.training
        self.model.eval()
        dev = self.model.device
        gap = self.steps_per_chunk // self.seq_len
        ids = self.vocab(torch.as_tensor(prompt).long().view(1, -1))
        if ids.shape[1] == 0:
            raise ValueError("generate needs at least one prompt token")
        out = []
        try:
            self.model.reset_state(1)
            logits, _ = self.model(ids.to(dev), steps=ids.shape[1] * gap)
            for _ in range(length):
                z = logits[0, -1].float()
                if not allow_unknown and self.vocab.unk < z.numel():
                    z[self.vocab.unk] = float('-inf')
                if temperature > 0:
                    z = z / temperature
                    if top_k:
                        kth = torch.topk(z, min(top_k, z.numel())).values[-1]
                        z = z.masked_fill(z < kth, float('-inf'))
                    nxt = int(torch.multinomial(torch.softmax(z, -1), 1))
                else:
                    nxt = int(z.argmax())
                out.append(nxt)
                logits, _ = self.model(torch.tensor([[nxt]], device=dev), steps=gap)
        finally:
            self.model.train(was)
        return self.vocab.to_teacher(torch.tensor(out, dtype=torch.long)).tolist()

    # -- persistence -------------------------------------------------------- #

    def save(self, root):
        """
        `student.pt` (weights, reader, trainer state, stream positions) and
        `distill.json` under `root`; the table saves itself at its own root.
        """
        os.makedirs(root, exist_ok=True)
        torch.save({'model': self.model.state_dict(),
                    'trainer': self.trainer.state_dict(),
                    'streams': self.streams.state(),
                    'step': self.step, 'tokens_seen': self.tokens_seen,
                    'history': self.history},
                   os.path.join(root, 'student.pt.tmp'))
        os.replace(os.path.join(root, 'student.pt.tmp'), os.path.join(root, 'student.pt'))
        self.vocab.save(os.path.join(root, 'vocab.npz'))
        meta = {'seq_len': self.seq_len, 'steps_per_chunk': self.steps_per_chunk,
                'cache': os.path.abspath(self.cache.root)}
        if self.knowledge:
            if self.kw.table.root:
                self.kw.table.save()
                meta['table'] = os.path.abspath(self.kw.table.root)
            meta['hasher'] = self.kw.hasher.config()
        with open(os.path.join(root, 'distill.json'), 'w') as f:
            json.dump(meta, f, indent=1)

    def load(self, root):
        """Restore what `save` wrote into this distiller's model and trainer."""
        state = torch.load(os.path.join(root, 'student.pt'), map_location=self.model.device,
                           weights_only=False)
        self.model.load_state_dict(state['model'])
        self.trainer.load_state_dict(state['trainer'])
        self.streams.restore(state['streams'])
        self.step, self.tokens_seen = state['step'], state['tokens_seen']
        self.history = state.get('history', [])


def _vault_holder(model):
    """The wrapper in `model` that holds a `StateVault` as `.vault`, or `None`."""
    for _ in range(8):
        if model is None:
            return None
        mods = model.__dict__.get('_modules', {})
        if mods.get('vault') is not None:
            return model
        model = mods.get('model')
    return None


def _vault_of(model):
    holder = _vault_holder(model)
    return None if holder is None else holder.vault
