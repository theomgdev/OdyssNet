import math
import os

import pytest
import torch

from odyssnet import OdyssNet, set_seed
from odyssnet.align import (DPOLoss, DPOTrainer, GRPOLoss, GRPOTrainer, SFTLoss,
                            SFTTrainer, TeacherReward, pack, sample, sequence_logprobs,
                            token_logprobs)
from odyssnet.distill import FunctionTeacher, VocabMap
from odyssnet.state_memory import ContextHasher, KnowledgeOdyssWrapper, KnowledgeTable

V = 12


def core(n=32):
    set_seed(42)
    return OdyssNet(n, input_ids=list(range(n // 4)),
                    output_ids=list(range(n // 4, n // 4 + n // 2)), vocab_size=V,
                    activation=['none', 'gelu_tanh', 'tanh'],
                    weight_init=['quiet', 'resonant', 'quiet', 'zero'],
                    gate=['none', 'none', 'identity'])


def wrapped():
    table = KnowledgeTable(256, 8, l1_bytes=256 * 9 * 4)
    return KnowledgeOdyssWrapper(core(), table, ContextHasher(256, orders=(2,), heads=1))


def test_pack_masks_answer_tokens_only():
    x, nxt, mask = pack([[1, 2], [3]], [[4, 5], [6, 7, 8]], pad_id=0)
    assert x.tolist() == [[1, 2, 4], [3, 6, 7]]
    assert nxt.tolist() == [[2, 4, 5], [6, 7, 8]]
    assert mask.tolist() == [[0, 1, 1], [1, 1, 1]]


@pytest.mark.parametrize('gap', [0, 1])
def test_sampling_matches_one_pass_scoring(gap):
    m = core()
    g = torch.Generator().manual_seed(0)
    answers = sample(m, [3, 4, 5], n=4, max_new=5, think_gap=gap, generator=g)
    x, nxt, mask = pack([[3, 4, 5]] * 4, answers)
    full = sequence_logprobs(m, x, nxt, mask, gap).sum(1)
    m.eval()
    m.reset_state(4)
    a = torch.tensor(answers)
    logits, _ = m(x[:, :3], steps=3 * (gap + 1))
    inc = token_logprobs(logits[:, -1:], a[:, :1])[:, 0]
    for t in range(1, a.shape[1]):
        logits, _ = m(a[:, t - 1:t], steps=gap + 1)
        inc += token_logprobs(logits[:, -1:], a[:, t:t + 1])[:, 0]
    assert torch.allclose(full, inc, atol=1e-5)


def test_sample_stops_after_eos():
    m = core()
    for a in sample(m, [1, 2], n=6, max_new=8, eos_id=0, temperature=1.0,
                    generator=torch.Generator().manual_seed(3)):
        assert 0 not in a[:-1]
        assert len(a) <= 8


def test_sample_needs_a_prompt():
    with pytest.raises(ValueError):
        sample(core(), [], n=2, max_new=4)


def _dpo_target(pairs, ref, pad=0):
    prompts = [p for p, _, _ in pairs]
    x, nxt, mask = pack(prompts + prompts, [c for _, c, _ in pairs] +
                        [r for _, _, r in pairs], pad)
    return x, torch.stack((nxt.float(), mask, ref.unsqueeze(1).expand_as(mask)), -1)


def test_dpo_loss_is_log2_against_itself():
    m = core()
    pairs = [([1, 2, 3], [3, 2, 1], [1, 2, 3])] * 4
    d = DPOTrainer(m, pairs, sft_weight=0.0, log=None)
    x, target = _dpo_target(pairs, torch.cat((d.ref[:, 0], d.ref[:, 1])))
    m.reset_state(x.shape[0])
    logits, _ = m(x, steps=x.shape[1])
    assert d.loss_fn(logits, target).item() == pytest.approx(math.log(2), abs=1e-5)


def test_dpo_loss_matches_the_formula():
    torch.manual_seed(0)
    logits = torch.randn(4, 3, V)
    nxt = torch.randint(0, V, (4, 3))
    mask = torch.tensor([[0., 1, 1]] * 4)
    ref = torch.randn(4)
    target = torch.stack((nxt.float(), mask, ref.unsqueeze(1).expand_as(mask)), -1)
    seq = (token_logprobs(logits, nxt) * mask).sum(1)
    d = 0.3 * ((seq[:2] - ref[:2]) - (seq[2:] - ref[2:]))
    want = -torch.nn.functional.logsigmoid(d).mean()
    assert DPOLoss(beta=0.3)(logits, target).item() == pytest.approx(want.item(), abs=1e-6)
    nll = -(token_logprobs(logits, nxt) * mask)[:2].sum() / mask[:2].sum()
    got = DPOLoss(beta=0.3, sft_weight=0.5)(logits, target)
    assert got.item() == pytest.approx((want + 0.5 * nll).item(), abs=1e-6)


def test_grpo_loss_gradient_follows_advantage():
    logits = torch.zeros(2, 1, V, requires_grad=True)
    target = torch.tensor([[[3., 1., 1., 0.]], [[3., 1., -1., 0.]]])
    target[..., 3] = token_logprobs(logits.detach(), torch.tensor([[3], [3]]))
    GRPOLoss(beta=0.0)(logits, target).backward()
    # Positive advantage raises token 3's logit, negative lowers it.
    assert logits.grad[0, 0, 3] < 0 < logits.grad[1, 0, 3]


def test_sft_then_dpo_learn():
    m = core(48)
    ex = [([1, 2 + i % 5], [7 + i % 5, 0]) for i in range(20)]
    s = SFTTrainer(m, ex, batch_size=10, log=None)
    s.train(80, log_every=40)
    assert s.history[-1]['nll'] < s.history[0]['nll']
    pairs = [([1, 2 + i % 5], [7 + i % 5, 0], [2 + i % 5, 0]) for i in range(20)]
    d = DPOTrainer(m, pairs, batch_size=10, eval_pairs=pairs[:5], log=None)
    r = d.evaluate()
    assert r['pref_acc'] == 0.5 and r['margin'] == 0   # policy == reference: all ties
    d.train(40, log_every=0)
    r = d.evaluate()
    assert r['pref_acc'] == 1.0 and r['margin'] > 0


def test_grpo_raises_reward():
    m = core(48)
    reward = lambda p, a: float(sum(t == 5 for t in a))     # say "5"
    g = GRPOTrainer(m, [[1, 2], [1, 3]], reward, group=8, prompts_per_step=2,
                    max_new=3, log=None, seed=1)
    before = g.evaluate(samples=16)
    g.train(60, log_every=0)
    assert g.evaluate(samples=16) > before + 0.5


def test_table_is_frozen_and_reference_shares_it():
    m = wrapped()
    m.table.write(torch.arange(256), torch.randn(256, 8))
    before = m.table.read(torch.arange(256)).clone()
    g = GRPOTrainer(m, [[1, 2]], lambda p, a: float(a.count(4)), group=4,
                    prompts_per_step=1, max_new=3, log=None)
    assert g.reference.table is m.table
    assert g.reference.model is not m.model
    g.train(3, log_every=0)
    m.table.drain()
    assert torch.equal(m.table.read(torch.arange(256)), before)
    assert m.table.trainable


def test_table_trains_when_asked():
    m = wrapped()
    before = m.table.read(torch.arange(256)).clone()
    s = SFTTrainer(m, [([1, 2], [3, 4])] * 4, batch_size=4, train_table=True, log=None)
    s.train(3, log_every=0)
    m.table.drain()
    assert not torch.equal(m.table.read(torch.arange(256)), before)


def test_teacher_reward_scores_answer_tokens():
    def fn(x):   # the teacher always predicts token 4
        logits = torch.full(x.shape + (V,), -10.0)
        logits[..., 4] = 10.0
        return logits, torch.zeros(x.shape + (2,))
    r = TeacherReward(FunctionTeacher(fn, V, 2), k=2, floor=-30.0)
    assert r([1, 2], [4, 4]) == pytest.approx(0.0, abs=1e-6)
    assert r([1, 2], [5]) < r([1, 2], [4])
    unk = TeacherReward(FunctionTeacher(fn, V, 2), vocab=VocabMap.identity(V), k=2, floor=-30.0)
    assert unk([1], [4]) == pytest.approx(0.0, abs=1e-6)


def _copy_examples(n=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        p = torch.randint(1, V, (3,), generator=g).tolist()
        out.append((p, p[::-1]))
    return out


def test_sft_evaluate_reports_held_out_nll_and_improves():
    m = core()
    ex = _copy_examples(64)
    sft = SFTTrainer(m, ex[8:], batch_size=8, eval_examples=ex[:8], log=None)
    before = sft.evaluate()
    assert set(before) == {'nll', 'ppl', 'acc', 'tokens'}
    assert before['tokens'] == 8 * 3
    assert before['ppl'] == pytest.approx(math.exp(before['nll']), rel=1e-6)
    assert 0.0 <= before['acc'] <= 1.0
    m.train()
    sft.train(150, log_every=0)
    assert m.training   # evaluate leaves the mode as it found it
    assert sft.evaluate()['nll'] < before['nll']
    assert sft.evaluate('train')['tokens'] == 56 * 3


def test_sft_evaluate_without_held_out_examples_raises():
    with pytest.raises(ValueError):
        SFTTrainer(core(), _copy_examples(4), log=None).evaluate()


def test_save_round_trips_the_weights(tmp_path):
    m = core()
    sft = SFTTrainer(m, _copy_examples(8), batch_size=4, log=None)
    sft.train(5, log_every=0)
    path = str(tmp_path / 'sub' / 'aligned.pt')
    sft.save(path)
    fresh = core()
    fresh.load_state_dict(torch.load(path))
    for k, v in m.state_dict().items():
        assert torch.equal(v, fresh.state_dict()[k]), k
    assert not os.path.exists(path + '.tmp')


def test_save_writes_a_trained_table_to_its_root(tmp_path):
    table = KnowledgeTable(256, 8, root=str(tmp_path / 't'), l1_bytes=256 * 9 * 4)
    m = KnowledgeOdyssWrapper(core(), table, ContextHasher(256, orders=(2,), heads=1))
    sft = SFTTrainer(m, _copy_examples(8), batch_size=4, train_table=True, log=None)
    sft.train(3, log_every=0)
    sft.save(str(tmp_path / 'w.pt'))
    again = KnowledgeTable.open(str(tmp_path / 't'))
    ids = torch.arange(256)
    assert torch.allclose(again.read(ids), table.read(ids))


@pytest.mark.parametrize('make', [
    lambda m: SFTTrainer(m, [], log=None),
    lambda m: DPOTrainer(m, [], log=None),
    lambda m: GRPOTrainer(m, [], lambda p, a: 0.0, log=None),
    lambda m: GRPOTrainer(m, [[1, 2]], lambda p, a: 0.0, group=1, log=None),
    lambda m: GRPOTrainer(m, [[1, 2], []], lambda p, a: 0.0, log=None),
])
def test_empty_or_degenerate_inputs_raise(make):
    with pytest.raises(ValueError):
        make(core())


def test_grpo_kl_stays_finite_when_the_policy_rules_a_token_out():
    logits = torch.zeros(1, 2, V)
    logits[0, :, 5] = -1e4   # the policy has all but ruled out token 5
    target = torch.tensor([[[5, 1, 1.0, 0.0], [5, 1, 1.0, 0.0]]])
    loss = GRPOLoss(beta=0.04)(logits, target)
    assert torch.isfinite(loss)
