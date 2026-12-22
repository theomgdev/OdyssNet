"""
Knowledge tables: addressing, tier placement, the prefetch pipeline's
exactness against a serial table, persistence, and the core's knowledge
channel staying a no-op until a table holds something.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from odyssnet import ChaosGrad, OdyssNet, OdyssNetTrainer, set_seed
from odyssnet.state_memory import (ContextHasher, KnowledgeOdyssWrapper,
                                   KnowledgeTable, plan_memory)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DIM = 8


def table(tmp_path=None, rows=1000, **kw):
    root = None if tmp_path is None else str(tmp_path / 'k')
    kw.setdefault('l1_bytes', 100 * (DIM + 1) * 4)
    kw.setdefault('l2_bytes', 300 * (DIM + 1) * 4)
    return KnowledgeTable(rows, DIM, root=root, **kw)


def core(n=24, vocab=30):
    set_seed(0)
    return OdyssNet(n, input_ids=list(range(6)), output_ids=list(range(6, 12)),
                    vocab_size=vocab)


# -- addressing --------------------------------------------------------------- #

def test_hasher_chunks_address_like_the_whole_sequence():
    h = ContextHasher(4096, orders=(1, 2, 3), heads=2)
    x = torch.randint(0, 500, (3, 40))
    whole = h(x)
    parts, prefix = [], None
    for s in range(0, 40, 7):
        parts.append(h(x[:, s:s + 7], prefix=prefix))
        prefix = x[:, max(0, s + 7 - h.context):s + 7]
        if prefix.shape[1] < h.context:
            prefix = torch.cat((torch.full((3, h.context - prefix.shape[1]), -1), prefix), 1)
    assert torch.equal(torch.cat(parts, 1), whole)
    assert whole.shape == (3, 40, h.width) and whole.min() >= 0 and whole.max() < 4096
    assert torch.equal(ContextHasher.from_config(h.config())(x), whole)


def test_hasher_depends_only_on_its_context():
    h = ContextHasher(1 << 20, orders=(2,), heads=1)
    a = h(torch.tensor([[5, 1, 2, 9]]))
    b = h(torch.tensor([[7, 1, 2, 3]]))
    assert a[0, 2] == b[0, 2]
    assert a[0, 1] != b[0, 1]
    assert a[0, 3] != b[0, 3]


# -- tiers and pipeline ------------------------------------------------------- #

def test_placement_puts_the_most_counted_rows_in_l1():
    t = table()
    counts = torch.zeros(1000)
    counts[torch.arange(0, 1000, 7)] = torch.arange(143, 0, -1).float()
    t.place(counts)
    assert torch.equal(t._l1_ids, torch.arange(0, 700, 7))
    assert t.l1_rows == 100 and t.l2_rows == 300


@pytest.mark.parametrize('io_workers', [0, 1])
@pytest.mark.parametrize('on_disk', [False, True])
@pytest.mark.parametrize('replace', [False, True])
def test_pipelined_steps_match_a_serial_table(tmp_path, io_workers, on_disk, replace):
    """Prefetching the next batch before stepping the current one must give
    exactly what a table with one batch in flight gives, also when the table
    is re-placed while that batch is in flight."""
    g = torch.Generator().manual_seed(0)
    init = torch.randn(1000, DIM, generator=g)
    a = table(tmp_path if on_disk else None, io_workers=io_workers)
    b = table(None, io_workers=0, l1_bytes=0, l2_bytes=0)
    for t in (a, b):
        t.write(torch.arange(1000), init)
    a.place(torch.rand(1000, generator=g))
    addrs = [torch.randint(0, 1000, (4, 6, 2), generator=g) for _ in range(20)]
    grads = [torch.randn(4, 6, 2, DIM, generator=g) for _ in range(20)]

    nxt = a.prefetch(addrs[0])
    for i in range(20):
        cur = a.resolve(nxt)
        if i + 1 < 20:
            nxt = a.prefetch(addrs[i + 1])
        rows = a.assemble(cur)
        ref = b.resolve(b.prefetch(addrs[i]))
        ref_rows = b.assemble(ref)
        assert torch.equal(a.values(cur, rows), b.values(ref, ref_rows))
        for t, batch, r in ((a, cur, rows), (b, ref, ref_rows)):
            u = torch.zeros(len(batch.uniq), DIM).index_add_(
                0, batch.inverse.reshape(-1), grads[i].reshape(-1, DIM))
            t.step(batch, r, u)
        if replace and i % 3 == 1:
            a.resize(l1_bytes=(50 + 40 * (i % 2)) * (DIM + 1) * 4,
                     l2_bytes=(400 - 100 * (i % 2)) * (DIM + 1) * 4)
    a.flush()
    assert torch.allclose(a.read(torch.arange(1000)), b.read(torch.arange(1000)))


def test_a_step_served_from_l1_alone_leaves_the_next_batch_intact():
    t = table()
    t.place(torch.arange(1000, 0, -1).float())        # rows 0..99 in L1
    hot = t.resolve(t.prefetch(torch.randint(0, 100, (2, 4, 2))))
    addr = torch.randint(500, 1000, (2, 4, 2))
    nxt = t.prefetch(addr)
    t.step(hot, t.assemble(hot), torch.ones(len(hot.uniq), DIM))
    nxt = t.resolve(nxt)
    assert torch.equal(t.values(nxt, t.assemble(nxt)), t.lookup(addr))


def test_accumulate_is_a_count_weighted_mean(tmp_path):
    t = table(tmp_path)
    t.accumulate(torch.tensor([3, 3, 5]), torch.tensor([[1.0] * DIM, [3.0] * DIM, [4.0] * DIM]))
    t.accumulate(torch.tensor([3]), torch.tensor([[8.0] * DIM]))
    got = t.read(torch.tensor([3, 5]))
    assert torch.allclose(got[0], torch.full((DIM,), 4.0))
    assert torch.allclose(got[1], torch.full((DIM,), 4.0))
    assert t.counts[3] == 3 and t.counts[5] == 1


def test_save_open_export_merge(tmp_path):
    a = table(tmp_path)
    a.accumulate(torch.arange(10), torch.ones(10, DIM))
    a.save({'note': 1})
    a.close()
    b = KnowledgeTable.open(str(tmp_path / 'k'))
    assert b.manifest['extra'] == {'note': 1}
    assert torch.equal(b.read(torch.arange(10)), torch.ones(10, DIM))
    b.export(str(tmp_path / 'frozen'))
    f = KnowledgeTable.open(str(tmp_path / 'frozen'))
    assert not f.trainable and f.dtype == torch.float16
    assert torch.equal(f.read(torch.arange(3)).float(), torch.ones(3, DIM))

    c = table(None)
    c.accumulate(torch.arange(5, 15), torch.full((10, DIM), 4.0))
    b.merge(c)
    got = b.read(torch.tensor([0, 7, 12]))
    assert torch.allclose(got[:, 0], torch.tensor([1.0, 2.5, 4.0]))


def test_non_finite_gradients_leave_rows_alone():
    t = table()
    t.write(torch.arange(4), torch.ones(4, DIM))
    batch = t.resolve(t.prefetch(torch.arange(4).view(1, 4, 1)))
    grad = torch.ones(4, DIM)
    grad[1, 0] = float('inf')
    t.step(batch, t.assemble(batch), grad)
    got = t.read(torch.arange(4))
    assert torch.equal(got[1], torch.ones(DIM))
    assert (got[0] < 1).all()


def test_plan_fills_vram_then_ram_then_disk():
    hw = {'vram': 10 << 30, 'ram': 32 << 30, 'disk': 1 << 40}
    p = plan_memory(1 << 27, 63, device='cuda', root='x', hardware=hw,
                    reserve_vram=2 << 30)
    assert p.row_bytes == 256
    assert p.l1_bytes == (10 << 30) - (2 << 30)
    assert p.l2_bytes == 16 << 30
    assert p.l3_rows > 0 and p.l1_rows + p.l2_rows + p.l3_rows == 1 << 27
    assert 'L3 disk' in str(p)


def test_a_plan_that_follows_the_device_hands_the_share_to_the_table():
    hw = {'vram': 8 << 30, 'ram': 4 << 30, 'disk': 1 << 40}
    p = plan_memory(1 << 23, 63, device='cuda', root='x', hardware=hw, vram='30%', ram='1G')
    kw = p.table_kwargs()
    # L1 starts empty, so L2 is the whole RAM budget rather than what an
    # estimate of L1 would leave of the table.
    assert kw == {'l1_bytes': '30%', 'l2_bytes': 1 << 30}
    fixed = plan_memory(1 << 23, 63, device='cuda', root='x', hardware=hw, vram='1G')
    assert fixed.table_kwargs()['l1_bytes'] == 1 << 30


# -- the core's knowledge channel --------------------------------------------- #

def test_empty_table_changes_nothing():
    base = core()
    w0 = base.W.detach().clone()
    model = KnowledgeOdyssWrapper(core(), table(rows=512), ContextHasher(512))
    assert torch.equal(model.W, w0)
    x = torch.randint(0, 30, (3, 9))
    with torch.no_grad():
        a, _ = base(x, steps=9)
        model.reset_state(3)
        b, _ = model(x, steps=9)
    assert torch.allclose(a, b)


def test_streaming_addresses_like_one_call():
    model = KnowledgeOdyssWrapper(core(), table(rows=512), ContextHasher(512, orders=(2, 3)))
    x = torch.randint(0, 30, (2, 12))
    whole = model.hasher(x)
    model.reset_state(2)
    parts = [model.addresses(x[:, s:s + 1]) for s in range(12)]
    assert torch.equal(torch.cat(parts, 1), whole)



def test_save_keeps_the_manifest_extra(tmp_path):
    a = table(tmp_path)
    a.save({'teacher': 'qwen'})
    a.close()
    b = KnowledgeTable.open(str(tmp_path / 'k'))
    b.write(torch.tensor([1]), torch.ones(1, DIM))
    b.save()                       # no extra: the old one stays
    b.close()
    assert KnowledgeTable.open(str(tmp_path / 'k')).manifest['extra'] == {'teacher': 'qwen'}


def test_merge_survives_a_later_placement():
    a = table(None)                # rows 0..99 resident in L1
    a.accumulate(torch.arange(5), torch.zeros(5, DIM))
    other = table(None)
    other.accumulate(torch.arange(5), torch.full((5, DIM), 3.0))
    a.merge(other)
    a.place()                      # must not write stale L1 rows back
    assert torch.allclose(a.read(torch.arange(5)), torch.full((5, DIM), 1.5))

def test_table_rows_learn_through_the_trainer():
    t = table(rows=4096, l1_bytes=500 * 36, lr=0.1)
    model = KnowledgeOdyssWrapper(core(), t, ContextHasher(4096))
    trainer = OdyssNetTrainer(model, loss_fn=lambda p, y: nn.functional.cross_entropy(
        p.reshape(-1, 30), y.reshape(-1).long()))
    data = torch.randint(0, 30, (4, 11))
    first = None
    for _ in range(60):
        loss = trainer.train_batch(data[:, :10], data[:, 1:], thinking_steps=10,
                                   full_sequence=True)   # steps the rows too
        first = loss if first is None else first
    assert loss < first * 0.6
    assert t.read(torch.unique(model.hasher(data[:, :10]))).abs().sum() > 0
    assert trainer.loss_scale == 1.0 and not model._pending


def test_train_batch_divides_the_loss_scale_out_of_row_steps():
    t = table(rows=256, lr=0.1)
    model = KnowledgeOdyssWrapper(core(), t, ContextHasher(256))
    trainer = OdyssNetTrainer(model, loss_fn=lambda p, y: nn.functional.cross_entropy(
        p.reshape(-1, 30), y.reshape(-1).long()))
    seen = []
    step = model.knowledge_step
    model.knowledge_step = lambda grad_scale=1.0: (seen.append(grad_scale), step(grad_scale))
    trainer._ensure_scaler()
    trainer.scaler.get_scale = lambda: 1024.0   # what CUDA AMP reports
    trainer.scaler.is_enabled = lambda: True
    data = torch.randint(0, 30, (2, 6))
    trainer.train_batch(data[:, :5], data[:, 1:], thinking_steps=5, full_sequence=True)
    assert seen == [1024.0]


def test_optimizer_groups_include_the_reader():
    model = KnowledgeOdyssWrapper(core(), table(rows=256), ContextHasher(256))
    opt = ChaosGrad.from_model(model)
    params = {id(p) for g in opt.param_groups for p in g['params']}
    assert id(model.reader.proj.weight) in params


@CUDA
def test_cuda_pipeline_matches_cpu():
    g = torch.Generator().manual_seed(0)
    init = torch.randn(1000, DIM, generator=g)
    a = table(device='cuda')
    b = table()
    for t in (a, b):
        t.write(torch.arange(1000), init)
        t.place(torch.arange(1000).flip(0).float())
    for _ in range(10):
        addr = torch.randint(0, 1000, (2, 5, 2), generator=g)
        grad = torch.randn(2, 5, 2, DIM, generator=g)
        for t in (a, b):
            batch = t.resolve(t.prefetch(addr))
            rows = t.assemble(batch)
            u = torch.zeros(len(batch.uniq), DIM, device=rows.device).index_add_(
                0, batch.inverse.reshape(-1), grad.reshape(-1, DIM).to(rows.device))
            t.step(batch, rows, u)
    a.flush()
    assert torch.allclose(a.read(torch.arange(1000)).cpu(), b.read(torch.arange(1000)), atol=1e-6)


@CUDA
def test_cuda_accumulate_matches_cpu():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 100, (400,), generator=g)
    vals = torch.randn(400, DIM, generator=g)
    a, b = table(device='cuda'), table()
    for t in (a, b):
        t.place(torch.arange(1000).flip(0).float())
        t.accumulate(ids, vals)
        t.accumulate(ids, vals)
    assert torch.allclose(a.read(torch.arange(100)).cpu(), b.read(torch.arange(100)), atol=1e-5)


@CUDA
def test_cuda_resize_needs_one_l1_and_keeps_rows():
    rows = 1 << 16
    init = torch.randn(rows, DIM, generator=torch.Generator().manual_seed(2))
    t = table(rows=rows, l1_bytes=rows * (DIM + 1) * 4, device='cuda')
    t.write(torch.arange(rows), init)
    l1 = t.l1_rows * t.row_bytes
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t.resize(l1_bytes=l1 - 1000 * t.row_bytes, l2_bytes=1000 * t.row_bytes)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base < l1 // 2
    assert torch.equal(t.read(torch.arange(rows)).cpu(), init)


def test_budgets_parse_as_bytes_or_shares():
    from odyssnet.state_memory import budget_bytes, parse_bytes, share_of
    assert parse_bytes('12G') == 12 << 30 and parse_bytes('512MiB') == 512 << 20
    assert parse_bytes('1.5T') == int(1.5 * (1 << 40)) and parse_bytes(4096) == 4096
    assert share_of('max') == 1.0 and share_of('80%') == 0.8 and share_of('2G') is None
    assert budget_bytes('max', 1000, headroom=0.1) == 900
    assert budget_bytes('25%', 1000, headroom=0.1) == 250
    assert budget_bytes('1K', 1000) == 1024


@CUDA
def test_cuda_l1_follows_the_device(tmp_path):
    rows = 1 << 16
    init = torch.randn(rows, DIM, generator=torch.Generator().manual_seed(3))
    t = table(tmp_path, rows=rows, l1_bytes='max', l2_bytes=0, device='cuda')
    t.write(torch.arange(rows), init)
    assert t.l1_rows == 0
    t.after_step()
    assert t.l1_rows == rows                  # the card holds all of it
    assert torch.equal(t.read(torch.arange(rows)).cpu(), init)
    small = table(rows=rows, l1_bytes='0.001%', device='cuda')
    small.after_step()
    assert small.l1_rows == 0                 # a share that leaves nothing


@CUDA
def test_cuda_l2_pins_the_bytes_it_holds():
    psutil = pytest.importorskip('psutil')
    proc = psutil.Process()
    rows = (65 << 20) // ((DIM + 1) * 4)
    t = table(rows=rows, l1_bytes=0, l2_bytes=(DIM + 1) * 4, device='cuda')
    before = proc.memory_info().rss
    t.resize(l2_bytes=rows * t.row_bytes)
    assert t._l2.is_pinned()
    # A power-of-two caching allocator would pin 128 MiB for these 65.
    assert proc.memory_info().rss - before < 100 << 20


def test_hit_rates_of_a_table_held_in_l1_are_one():
    t = table(rows=100, l1_bytes=100 * (DIM + 1) * 4)
    t.resolve(t.prefetch(torch.randint(0, 100, (4, 8, 2))))
    s = t.stats()
    assert (s['hit_l1'], s['hit_l2'], s['hit_l3']) == (1.0, 0.0, 0.0)


def test_expand_grows_the_core_inside_a_wrapper():
    model = KnowledgeOdyssWrapper(core(), table(rows=256), ContextHasher(256))
    trainer = OdyssNetTrainer(model, loss_fn=lambda p, y: nn.functional.cross_entropy(
        p.reshape(-1, 30), y.reshape(-1).long()))
    data = torch.randint(0, 30, (2, 6))
    trainer.train_batch(data[:, :5], data[:, 1:], thinking_steps=5, full_sequence=True)
    reader_state = trainer.optimizer.state[model.reader.proj.weight]
    trainer.expand(4, verbose=False)
    assert model.num_neurons == 28 and model.model.W.shape == (28, 28)
    params = {id(p) for g in trainer.optimizer.param_groups for p in g['params']}
    assert id(model.reader.proj.weight) in params and id(model.model.W) in params
    assert trainer.optimizer.state[model.reader.proj.weight] is reader_state
    loss = trainer.train_batch(data[:, :5], data[:, 1:], thinking_steps=5, full_sequence=True)
    assert np.isfinite(loss)
