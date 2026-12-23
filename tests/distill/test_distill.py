"""
The distillation path: what the teacher pass records, what harvesting puts in
the table, the sparse KD loss against its dense definition, and a student that
learns from the cache.
"""

import os

import numpy as np
import pytest
import torch

from odyssnet import OdyssNet, set_seed
from odyssnet.distill import (Distiller, FunctionTeacher, HFTeacher,
                              KnowledgeProjector, SparseKDLoss, TeacherCache,
                              VocabMap, pack_targets, run_teacher)
from odyssnet.state_memory import (ContextHasher, KnowledgeOdyssWrapper,
                                   KnowledgeTable)

V, H = 40, 24


def world(n=6000, seed=1):
    """A corpus whose next token is a fixed function of the last two, and an
    oracle teacher whose hidden state encodes that answer."""
    g = torch.Generator().manual_seed(seed)
    fact = torch.randint(0, V, (V, V), generator=g)
    toks = torch.randint(0, V, (n,), generator=g)
    for i in range(2, n):
        toks[i] = fact[toks[i - 2], toks[i - 1]]
    emb = torch.randn(V, H, generator=g)

    def fn(x):
        ans = fact[torch.cat((x[:, :1], x[:, :-1]), 1), x]
        logits = torch.full(x.shape + (V,), -2.0).scatter_(-1, ans.unsqueeze(-1), 3.0)
        return logits, emb[ans]
    return toks, FunctionTeacher(fn, V, H), fact


def test_cache_appends_and_maps(tmp_path):
    c = TeacherCache(str(tmp_path), k=3, meta={'teacher_vocab': 10})
    c.append([1, 2], [[1, 2, 3], [4, 5, 6]], [[-0.1, -1, -2], [-0.5, -1, -3]])
    c.append([7], [[7, 8, 9]], [[0, -1, -2]])
    again = TeacherCache(str(tmp_path))
    tok, ids, logp = again.arrays()
    assert len(again) == 3 and again.k == 3
    assert tok.tolist() == [1, 2, 7] and ids[2].tolist() == [7, 8, 9]
    assert np.allclose(logp[0], [-0.1, -1, -2], atol=1e-3)


def test_vocab_map_keeps_the_frequent_ids():
    counts = np.zeros(100)
    counts[[5, 9, 50, 70]] = [10, 3, 7, 1]
    v = VocabMap.from_counts(counts, 4)
    assert v.size == 4 and v.unk == 3
    assert v(torch.tensor([5, 50, 9, 70, 0])).tolist() == [0, 2, 1, 3, 3]
    assert v.to_teacher(torch.tensor([0, 1, 2, 3])).tolist() == [5, 9, 50, -1]


def test_unknown_cost_is_a_share_of_the_dropped_ids():
    counts = np.zeros(100)
    counts[[5, 9, 50, 70]] = [10, 3, 7, 1]
    v = VocabMap.from_counts(counts, 4)
    cost = v.unknown_cost(counts)
    assert cost[[5, 9, 50]].tolist() == [0, 0, 0]
    assert np.exp(-cost[(v.lut == v.unk).numpy()]).sum() == pytest.approx(1)
    assert cost[70] == pytest.approx(np.log(98 / 2))


def test_full_nll_prices_the_ids_the_student_drops(tmp_path):
    """Every held-out target is teacher id 7, which the student drops: the
    full NLL adds id 7's share of the dropped ids in the training stretch."""
    train = np.random.default_rng(0).integers(0, 10, 600)
    toks = np.concatenate((train, np.full(200, 7)))
    cache = TeacherCache(str(tmp_path), k=2, meta={'teacher_vocab': 10})
    cache.append(toks, np.stack((toks, (toks + 1) % 10), 1), np.full((len(toks), 2), -0.7))
    set_seed(0)
    small = OdyssNet(8, input_ids=[0, 1], output_ids=[2, 3], vocab_size=5)
    rec = Distiller(small, cache, vocab=VocabMap(torch.arange(4), 10), seq_len=8,
                    batch_size=2, eval_tokens=200, bytes_per_token=4.0, log=None).evaluate()
    dropped = np.bincount(train, minlength=10)[4:]
    assert rec['nll_full'] - rec['nll'] == pytest.approx(
        -np.log((dropped[3] + 1) / (dropped.sum() + 6)))
    assert rec['bpb'] == pytest.approx(rec['nll_full'] / np.log(2) / 4.0)
    full = OdyssNet(8, input_ids=[0, 1], output_ids=[2, 3], vocab_size=10)
    rec = Distiller(full, cache, seq_len=8, batch_size=2, eval_tokens=200, log=None).evaluate()
    assert rec['nll_full'] == pytest.approx(rec['nll']) and 'bpb' not in rec


def test_sparse_kd_matches_dense_cross_entropy_on_the_support():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 5, 12, generator=g)
    teacher = torch.randn(2, 5, 12, generator=g)
    logp, ids = torch.log_softmax(teacher, -1).topk(12, -1)
    target = pack_targets(torch.randint(0, 12, (2, 5), generator=g), ids, logp)
    got = SparseKDLoss()(logits, target)
    ref = -(torch.softmax(teacher, -1) * torch.log_softmax(logits, -1)).sum(-1).mean()
    assert torch.allclose(got, ref, atol=1e-5)
    target[0, 0, 0] = -1
    masked = SparseKDLoss(hard_weight=0.5)(logits, target)
    assert torch.isfinite(masked)


def test_projector_whitens():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5000, 6, generator=g) @ torch.randn(6, 6, generator=g) + 3
    p = KnowledgeProjector.fit(x, 4)
    y = p(x)
    assert torch.allclose(y.mean(0), torch.zeros(4), atol=1e-4)
    assert torch.allclose(y.var(0), torch.ones(4), atol=1e-2)


def test_teacher_pass_records_and_harvests(tmp_path):
    toks, teacher, fact = world(3000)
    t = KnowledgeTable(1 << 12, 8, root=str(tmp_path / 't'))
    h = ContextHasher(t.rows, orders=(2,), heads=1)
    cache, proj = run_teacher(teacher, toks[:1500], str(tmp_path / 'c'), k=4,
                              window=100, overlap=10, batch_size=3,
                              table=t, hasher=h, fit_rows=500, log_every=0)
    # Resuming continues where the cache stopped.
    cache, proj = run_teacher(teacher, toks, str(tmp_path / 'c'), k=4, window=100,
                              overlap=10, batch_size=3, table=t, hasher=h,
                              projector=proj, log_every=0)
    tok, ids, _ = cache.arrays()
    assert np.array_equal(tok, toks.numpy())
    assert np.array_equal(ids[1:-1, 0], toks[2:].numpy())   # overlap bridges windows
    # Contexts that share an address share an answer; their rows are that
    # answer's projected embedding.
    addr = h(toks.view(1, -1))[0, 50, 0]
    ans = fact[toks[49], toks[50]]
    _, _, emb = teacher(torch.tensor([[toks[49], toks[50]]]), 1)
    assert torch.allclose(t.read(addr.view(1))[0], proj(emb[0, 1]), atol=1e-4)
    assert int(np.load(str(tmp_path / 'c' / 'counts.npy')).sum()) == len(toks)


def test_harvest_tokens_leave_the_tail_unread(tmp_path):
    toks, teacher, _ = world(3000)
    t = KnowledgeTable(1 << 12, 8, root=str(tmp_path / 't'))
    h = ContextHasher(t.rows, orders=(2,), heads=1)
    cache, _ = run_teacher(teacher, toks, str(tmp_path / 'c'), k=4, window=128,
                           table=t, hasher=h, fit_rows=500, harvest_tokens=2000,
                           log_every=0)
    assert len(cache) == len(toks)
    head = KnowledgeTable(1 << 12, 8, root=str(tmp_path / 'h'))
    run_teacher(teacher, toks[:2000], str(tmp_path / 'hc'), k=4, window=128,
                table=head, hasher=h, fit_rows=500, log_every=0)
    assert torch.equal(t.counts, head.counts)
    ids = torch.arange(t.rows)
    assert torch.allclose(t.read(ids), head.read(ids), atol=1e-6)


@pytest.mark.parametrize('with_table', [False, True])
def test_student_learns_from_the_cache(tmp_path, with_table):
    toks, teacher, _ = world(8000)
    t = KnowledgeTable(1 << 12, 8, root=str(tmp_path / 't'), l1_bytes=500 * 36)
    h = ContextHasher(t.rows, orders=(2,), heads=1)
    cache, _ = run_teacher(teacher, toks, str(tmp_path / 'c'), k=4, window=200,
                           table=t if with_table else None, hasher=h, log_every=0)
    set_seed(0)
    student = OdyssNet(24, input_ids=list(range(6)), output_ids=list(range(6, 12)),
                       vocab_size=V)
    if with_table:
        student = KnowledgeOdyssWrapper(student, t, h)
    d = Distiller(student, cache, seq_len=16, batch_size=4, lr=3e-3,
                  eval_tokens=800, log=None)
    before = d.evaluate(max_chunks=4)
    d.train(steps=60, log_every=0)
    after = d.evaluate(max_chunks=4)
    assert after['kl'] < before['kl']
    d.save(str(tmp_path / 'run'))
    assert os.path.exists(tmp_path / 'run' / 'student.pt')
    d.load(str(tmp_path / 'run'))
    assert d.step == 60
    seen = t.counts.clone()
    assert len(d.generate(toks[:4].tolist(), length=5)) == 5
    assert torch.equal(t.counts, seen)


def _tiny_qwen():
    transformers = pytest.importorskip('transformers')
    cfg_cls = getattr(transformers, 'Qwen3_5TextConfig', None) or \
        getattr(transformers, 'Qwen3Config', None)
    if cfg_cls is None:
        pytest.skip('no Qwen config in this transformers')
    cfg = cfg_cls(vocab_size=120, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=8, max_position_embeddings=128)
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(cfg).eval()


def test_hf_teacher_top_k_matches_the_full_logits():
    model = _tiny_qwen()
    t = HFTeacher(model, device='cpu', dtype=torch.float32, slice_tokens=5)
    x = torch.randint(0, 120, (2, 9))
    ids, logp, hidden = t(x, 6)
    full = torch.log_softmax(model(input_ids=x).logits.float(), -1)
    ref, ref_ids = full.topk(6, -1)
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(logp, ref, atol=1e-5)
    assert hidden.shape == (2, 9, t.hidden_size) and t.vocab_size == 120


def test_generate_skips_the_unknown_id_and_restores_mode(tmp_path):
    toks, teacher, _ = world(2000)
    cache, _ = run_teacher(teacher, toks, str(tmp_path / 'c'), k=4, window=200, log_every=0)
    vocab = VocabMap.from_counts(np.load(str(tmp_path / 'c' / 'counts.npy')), 6)
    set_seed(0)
    student = OdyssNet(24, input_ids=list(range(6)), output_ids=list(range(6, 12)),
                       vocab_size=vocab.size)
    d = Distiller(student, cache, vocab=vocab, seq_len=16, batch_size=4, log=None)
    plain = student.forward

    def unknown_first(*a, **kw):   # make the unknown id the likeliest output
        logits, state = plain(*a, **kw)
        logits = logits.clone()
        logits[..., vocab.unk] += 100.0
        return logits, state
    student.forward = unknown_first
    student.train()
    out = d.generate(toks[:4].tolist(), length=8, temperature=0)
    assert -1 not in out and len(out) == 8
    assert student.training
    assert d.generate(toks[:4].tolist(), length=3, temperature=0, allow_unknown=True) == [-1] * 3
    with pytest.raises(ValueError):
        d.generate([], length=3)


def test_evaluate_without_held_out_chunks_raises(tmp_path):
    toks, teacher, _ = world(2000)
    cache, _ = run_teacher(teacher, toks, str(tmp_path / 'c'), k=4, window=200, log_every=0)
    set_seed(0)
    student = OdyssNet(24, input_ids=list(range(6)), output_ids=list(range(6, 12)),
                       vocab_size=V)
    d = Distiller(student, cache, seq_len=16, batch_size=4, eval_tokens=10, log=None)
    with pytest.raises(ValueError):
        d.evaluate()


def test_read_learns_a_text_into_the_table_alone(tmp_path):
    """A student that reads harvested rows meets a text whose rows are empty:
    one read with no teacher puts back most of what the harvest gave."""
    toks, teacher, _ = world(8000)
    t = KnowledgeTable(1 << 12, 8, lr=0.3)
    h = ContextHasher(t.rows, orders=(2,), heads=1)
    cache, _ = run_teacher(teacher, toks, str(tmp_path / 'c'), k=4, window=200,
                           table=t, hasher=h, log_every=0)
    set_seed(0)
    student = KnowledgeOdyssWrapper(
        OdyssNet(24, input_ids=list(range(6)), output_ids=list(range(6, 12)), vocab_size=V),
        t, h)
    d = Distiller(student, cache, seq_len=16, batch_size=4, lr=3e-3, eval_tokens=800,
                  log=None)
    d.train(steps=60, log_every=0)
    text = toks[-400:]
    harvested = d.read(text, learn=False)['nll']
    rows = torch.unique(h(text.view(1, -1)))
    t.write(rows, torch.zeros(len(rows), t.dim))
    weights = {k: v.clone() for k, v in student.state_dict().items()}
    seen = t.counts.clone()
    empty = d.read(text, learn=False)
    assert torch.equal(t.counts, seen) and empty['tokens'] == 399
    assert d.read(text, learn=False)['nll'] == pytest.approx(empty['nll'])
    d.read(text)
    learned = d.read(text, learn=False)['nll']
    assert empty['nll'] > harvested + 1.0 and learned < harvested + 0.2
    assert all(torch.equal(v, student.state_dict()[k]) for k, v in weights.items())
    assert all(p.requires_grad for p in student.parameters()) and student.training
