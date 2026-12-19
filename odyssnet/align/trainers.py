"""SFT, DPO and GRPO trainers over `OdyssNetTrainer`."""

import contextlib
import copy
import math
import os
import random

import torch

from ..state_memory import KnowledgeOdyssWrapper, knowledge_of
from ..training.trainer import OdyssNetTrainer
from .loss import DPOLoss, GRPOLoss, SFTLoss
from .sequences import pack, sample, sequence_logprobs, token_logprobs


class _Tuner:
    """Shared plumbing: the trainer, the step count and the table freeze."""

    def __init__(self, model, loss_fn, trainer, lr, think_gap, batch_size,
                 train_table, pad_id, seed, log):
        self.model = model
        self.loss_fn = loss_fn
        self.trainer = trainer or OdyssNetTrainer(model, lr=lr, device=model.device)
        self.trainer.loss_fn = loss_fn
        self.think_gap = int(think_gap)
        self.batch_size = int(batch_size)
        self.kw = knowledge_of(model)
        self.knowledge = self.kw is not None
        self.train_table = bool(train_table)
        self.pad_id = int(pad_id)
        self.rng = random.Random(seed)
        self.log = log or (lambda *a: None)
        self.step = 0
        self.history = []

    @contextlib.contextmanager
    def _table(self):
        """Freeze the table for the duration unless it is being trained."""
        if not self.knowledge or self.train_table:
            yield
            return
        was = self.kw.table.trainable
        self.kw.table.trainable = False
        try:
            yield
        finally:
            self.kw.table.trainable = was

    def _fit(self, x, target):
        # train_batch also steps a trainable table, with its own loss scale.
        loss = self.trainer.train_batch(
            x, target, thinking_steps=x.shape[1] * (self.think_gap + 1),
            full_sequence=True, keep_state=False)
        self.step += 1
        return loss

    def _batches(self, n):
        order = list(range(n))
        while True:
            self.rng.shuffle(order)
            for s in range(0, n - self.batch_size + 1 if n >= self.batch_size else 1,
                           self.batch_size):
                yield order[s:s + self.batch_size]

    def save(self, path):
        """
        The model's `state_dict` to `path` (what `experiment_distill.py
        --weights` loads). A table that was trained here saves at its own root.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(self.model.state_dict(), path + '.tmp')
        os.replace(path + '.tmp', path)
        if self.knowledge and self.train_table and self.kw.table.root:
            self.kw.table.save()


def _require(items, what):
    items = list(items)
    if not items:
        raise ValueError(f"no {what} given")
    return items


class SFTTrainer(_Tuner):
    """
    Supervised fine-tuning on `(prompt, answer)` pairs of token ids: the
    usual first stage before DPO or GRPO. Loss is the answer tokens' NLL.
    `eval_examples` are held out for `evaluate`.
    """

    def __init__(self, model, examples, batch_size=16, think_gap=0, lr=None,
                 trainer=None, eval_examples=None, train_table=False, pad_id=0, seed=0,
                 log=print):
        super().__init__(model, SFTLoss(), trainer, lr, think_gap, batch_size,
                         train_table, pad_id, seed, log)
        self.examples = _require(examples, 'examples')
        self.eval_examples = list(eval_examples or [])

    @torch.no_grad()
    def evaluate(self, split='eval', batch_size=32):
        """
        Answer-token NLL, perplexity and top-1 accuracy on `eval_examples` (or
        `split='train'`), each example from a cold state, in eval mode.
        """
        examples = self.examples if split == 'train' else self.eval_examples
        if not examples:
            raise ValueError("no eval_examples were given")
        was = self.model.training
        self.model.eval()
        nll = hit = n = 0.0
        try:
            for s in range(0, len(examples), batch_size):
                part = examples[s:s + batch_size]
                x, nxt, mask = pack([p for p, _ in part], [a for _, a in part], self.pad_id)
                self.model.reset_state(x.shape[0])
                logits, _ = self.model(x.to(self.model.device),
                                       steps=x.shape[1] * (self.think_gap + 1))
                nxt, mask = nxt.to(logits.device), mask.to(logits.device)
                nll -= float((token_logprobs(logits, nxt) * mask).sum())
                hit += float(((logits.argmax(-1) == nxt).float() * mask).sum())
                n += float(mask.sum())
        finally:
            self.model.train(was)
        n = max(n, 1.0)
        return {'nll': nll / n, 'ppl': math.exp(min(nll / n, 30.0)), 'acc': hit / n,
                'tokens': int(n)}

    def train(self, steps, log_every=50):
        it = self._batches(len(self.examples))
        run = []
        with self._table():
            for _ in range(int(steps)):
                idx = next(it)
                x, nxt, mask = pack([self.examples[i][0] for i in idx],
                                    [self.examples[i][1] for i in idx], self.pad_id)
                run.append(self._fit(x, torch.stack((nxt.float(), mask), -1)))
                if log_every and self.step % log_every == 0:
                    self.log(f"sft step {self.step:5d}  nll {sum(run) / len(run):.4f}")
                    self.history.append({'step': self.step, 'nll': sum(run) / len(run)})
                    run = []
        return self.history


class DPOTrainer(_Tuner):
    """
    Direct Preference Optimization on `(prompt, chosen, rejected)` triples.

    The reference is the model as it stands when the trainer is built (or
    `reference`, another model on the same vocabulary): its log-probability
    of every answer is computed once, up front, so training holds a single
    model in memory. See `DPOLoss` for `beta`, `kind`, `label_smoothing`,
    `normalize` and `sft_weight`.
    """

    def __init__(self, model, pairs, beta=0.1, kind='sigmoid', label_smoothing=0.0,
                 normalize=False, sft_weight=1.0, batch_size=8, think_gap=0, lr=None, trainer=None,
                 reference=None, eval_pairs=None, train_table=False, pad_id=0, seed=0,
                 log=print):
        super().__init__(model, DPOLoss(beta, kind, label_smoothing, normalize, sft_weight), trainer,
                         lr, think_gap, batch_size, train_table, pad_id, seed, log)
        self.pairs = _require(pairs, 'pairs')
        self.eval_pairs = list(eval_pairs or [])
        ref = reference or model
        self.ref = self.reference_logprobs(self.pairs, ref)
        self.eval_ref = self.reference_logprobs(self.eval_pairs, ref)

    def _score(self, pairs, model):
        prompts = [p for p, _, _ in pairs]
        x, nxt, mask = pack(prompts + prompts, [c for _, c, _ in pairs] +
                            [r for _, _, r in pairs], self.pad_id)
        lp = sequence_logprobs(model, x, nxt, mask, self.think_gap)
        return lp.sum(1), mask.sum(1)

    def reference_logprobs(self, pairs, model):
        """Summed log-probability of `(chosen, rejected)` per pair, `(N, 2)`."""
        out = []
        for s in range(0, len(pairs), 64):
            seq, _ = self._score(pairs[s:s + 64], model)
            b = seq.shape[0] // 2
            out.append(torch.stack((seq[:b], seq[b:]), 1))
        return torch.cat(out) if out else torch.empty(0, 2)

    def train(self, steps, log_every=50):
        it = self._batches(len(self.pairs))
        run, margin, acc = [], 0.0, 0.0
        with self._table():
            for _ in range(int(steps)):
                idx = next(it)
                prompts = [self.pairs[i][0] for i in idx]
                x, nxt, mask = pack(prompts + prompts,
                                    [self.pairs[i][1] for i in idx] +
                                    [self.pairs[i][2] for i in idx], self.pad_id)
                ref = torch.cat((self.ref[idx, 0], self.ref[idx, 1]))
                target = torch.stack((nxt.float(), mask,
                                      ref.unsqueeze(1).expand_as(mask)), -1)
                run.append(self._fit(x, target))
                margin = margin + self.loss_fn.last['margin']   # summed on device,
                acc = acc + self.loss_fn.last['acc']            # read at log time
                if log_every and self.step % log_every == 0:
                    n = len(run)
                    rec = {'step': self.step, 'loss': sum(run) / n,
                           'margin': float(margin) / n, 'acc': float(acc) / n}
                    self.history.append(rec)
                    self.log(f"dpo step {self.step:5d}  loss {rec['loss']:.4f}  "
                             f"margin {rec['margin']:+.3f}  acc {rec['acc']:.2f}")
                    run, margin, acc = [], 0.0, 0.0
        return self.history

    def evaluate(self, split='eval'):
        """
        On `eval_pairs` (or `split='train'`): preference accuracy (the chosen
        answer gained log-probability on the rejected one, relative to the
        reference), the mean implicit reward margin, and how often the chosen
        answer is simply the likelier one.
        """
        if split == 'train':
            return self.compare(self.pairs, self.ref)
        if not self.eval_pairs:
            raise ValueError("no eval_pairs were given")
        return self.compare(self.eval_pairs, self.eval_ref)

    def compare(self, pairs, ref):
        """`evaluate` for any pairs, given their reference scores."""
        if not pairs:
            return {'pref_acc': float('nan'), 'margin': float('nan'), 'likelier': float('nan')}
        cur = self.reference_logprobs(pairs, self.model)
        gap = (cur[:, 0] - ref[:, 0]) - (cur[:, 1] - ref[:, 1])
        # A tie (as before any training, when the policy is the reference)
        # counts half: neither answer was preferred.
        won = (gap > 0).float() + 0.5 * (gap == 0).float()
        return {'pref_acc': float(won.mean()),
                'margin': float(self.loss_fn.beta * gap.mean()),
                'likelier': float((cur[:, 0] > cur[:, 1]).float().mean())}


class GRPOTrainer(_Tuner):
    """
    Group Relative Policy Optimization: for each prompt draw `group` answers,
    score them with `reward_fn(prompt, answer) -> float`, and push up the
    answers that beat their group's mean (advantage = reward minus the group
    mean, over the group's standard deviation). No value network; the group
    is the baseline.

    `beta` weighs a KL penalty to `reference` (a frozen copy of the model as
    it stands when the trainer is built, sharing the knowledge table, which
    is why the table stays frozen by default). `beta=0` skips the reference.
    """

    def __init__(self, model, prompts, reward_fn, group=8, prompts_per_step=4,
                 max_new=32, temperature=1.0, top_k=0, eos_id=None, beta=0.04,
                 think_gap=0, lr=None, trainer=None, reference=None, train_table=False,
                 pad_id=0, seed=0, log=print):
        super().__init__(model, GRPOLoss(beta), trainer, lr, think_gap,
                         prompts_per_step, train_table, pad_id, seed, log)
        self.prompts = _require((list(p) for p in prompts), 'prompts')
        if any(not p for p in self.prompts):
            raise ValueError("every GRPO prompt needs at least one token")
        if int(group) < 2:
            raise ValueError("group needs at least 2 answers: the group mean is the baseline")
        self.reward_fn = reward_fn
        self.group, self.max_new = int(group), int(max_new)
        self.temperature, self.top_k, self.eos_id = float(temperature), int(top_k), eos_id
        self.generator = torch.Generator().manual_seed(int(seed))
        self.reference = None
        if beta > 0:
            self.reference = reference if reference is not None else self._snapshot()

    def _snapshot(self):
        m = self.model
        if self.knowledge and self.kw is not m:
            raise ValueError("GRPO's reference shares the table with a copy of the "
                             "knowledge wrapper; align it unwrapped, without the vault")
        if self.knowledge:
            ref = KnowledgeOdyssWrapper(copy.deepcopy(m.model), m.table, m.hasher,
                                        reader=copy.deepcopy(m.reader),
                                        token_map=m.token_map)
        else:
            ref = copy.deepcopy(m)
        for p in ref.parameters():
            p.requires_grad_(False)
        return ref.eval()

    def rollout(self, prompts):
        """Sample, score and pack one step's worth of answers."""
        ps, ans, adv, rewards = [], [], [], []
        for p in prompts:
            group = sample(self.model, p, self.group, self.max_new, self.think_gap,
                           self.temperature, self.top_k, self.eos_id, self.generator)
            r = torch.tensor([float(self.reward_fn(p, a)) for a in group])
            a_ = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
            ps += [p] * len(group)
            ans += group
            adv.append(a_)
            rewards.append(r)
        x, nxt, mask = pack(ps, ans, self.pad_id)
        adv = torch.cat(adv)
        ref = (sequence_logprobs(self.reference, x, nxt, mask, self.think_gap)
               if self.reference is not None else torch.zeros_like(mask))
        target = torch.stack((nxt.float(), mask, adv.unsqueeze(1).expand_as(mask), ref), -1)
        return x, target, torch.cat(rewards)

    def train(self, steps, log_every=10):
        run, rew, kl = [], [], 0.0
        with self._table():
            for _ in range(int(steps)):
                prompts = [self.prompts[self.rng.randrange(len(self.prompts))]
                           for _ in range(self.batch_size)]
                x, target, r = self.rollout(prompts)
                run.append(self._fit(x, target))
                rew.append(float(r.mean()))
                kl = kl + self.loss_fn.last['kl']
                if log_every and self.step % log_every == 0:
                    n = len(run)
                    rec = {'step': self.step, 'reward': sum(rew) / n, 'kl': float(kl) / n}
                    self.history.append(rec)
                    self.log(f"grpo step {self.step:5d}  reward {rec['reward']:.3f}  "
                             f"kl {rec['kl']:.4f}")
                    run, rew, kl = [], [], 0.0
        return self.history

    def evaluate(self, prompts=None, samples=8):
        """Mean reward over `samples` draws per prompt, at the sampling settings."""
        prompts = self.prompts if prompts is None else [list(p) for p in prompts]
        tot, n = 0.0, 0
        for p in prompts:
            for a in sample(self.model, p, samples, self.max_new, self.think_gap,
                            self.temperature, self.top_k, self.eos_id, self.generator):
                tot += float(self.reward_fn(p, a))
                n += 1
        return tot / max(1, n)


class TeacherReward:
    """
    A judge from a distillation teacher (`HFTeacher`, `FunctionTeacher`): the
    reward of an answer is the teacher's mean log-probability of its tokens
    given the prompt, for GRPO against the model the student came from.
    Tokens outside the teacher's top-`k` (or the student's unknown id) score
    `floor`. `vocab` maps student ids to the teacher's (a `VocabMap`).
    """

    def __init__(self, teacher, vocab=None, k=64, floor=-20.0):
        self.teacher, self.vocab = teacher, vocab
        self.k, self.floor = int(k), float(floor)

    @torch.no_grad()
    def __call__(self, prompt, answer):
        if not answer:
            return self.floor
        seq = torch.tensor([list(prompt) + list(answer)], dtype=torch.long)
        if self.vocab is not None:
            seq = self.vocab.to_teacher(seq)
        ids, top, _ = self.teacher(seq[:, :-1].clamp_min(0), self.k)
        tgt = seq[:, 1:].to(ids.device)
        hit = ids == tgt.unsqueeze(-1)
        lp = torch.where(hit, top, torch.full_like(top, -math.inf)).max(-1).values
        lp = torch.where(torch.isfinite(lp) & (tgt >= 0), lp,
                         torch.full_like(lp, self.floor))
        start = max(0, len(prompt) - 1)
        return float(lp[0, start:].float().mean())
