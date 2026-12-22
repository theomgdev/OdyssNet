"""
One memory budget for a knowledge table and a StateVault: the plan that
splits it, resizing either side without losing what it holds, the rebalance
that moves bytes to whoever reads more per byte, the two wrappers
stacked on one core, and a text read into both at inference time.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from odyssnet import OdyssNet, OdyssNetTrainer, set_seed
from odyssnet.distill import Distiller, FunctionTeacher, run_teacher
from odyssnet.state_memory import (ContextHasher, KnowledgeOdyssWrapper,
                                   KnowledgeTable, StatefulOdyssWrapper,
                                   StateVault, TieredStateStore, TierBudget,
                                   knowledge_of, plan_memory, read_tokens,
                                   rebalance, stateful_of)

HW = {'vram': 1 << 30, 'ram': 4 << 30, 'disk': 100 << 30}
V = 30


def core(n=24):
    set_seed(0)
    return OdyssNet(n, input_ids=list(range(6)), output_ids=list(range(6, 12)),
                    vocab_size=V)


def unit(rows, dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    return nn.functional.normalize(torch.randn(rows, dim, generator=g), dim=1) * 3.0


# -- the plan ------------------------------------------------------------------ #

def test_plan_without_a_vault_is_the_table_plan():
    p = plan_memory(1 << 20, 64, hardware=HW)
    assert p.vault is None and p.vault_l1_bytes == 0
    assert p.l1_bytes == min(HW['vram'], (1 << 20) * 65 * 4)


@pytest.mark.parametrize('rows', [1 << 16, 1 << 24])
def test_table_and_vault_share_one_budget(rows, tmp_path):
    p = plan_memory(rows, 64, root=str(tmp_path), hardware=HW, vault_dim=256)
    l1_all, l2_all = HW['vram'], int(HW['ram'] * 0.5)
    assert p.l1_bytes + p.vault_l1_bytes <= l1_all
    assert p.l2_bytes + p.vault_l2_bytes <= l2_all
    table = rows * 65 * 4
    # An open-ended vault gets the store's defaults within its share, since a
    # slab is allocated whole; the table gets the rest it can use.
    assert p.vault_l1_bytes == min(int(l1_all * 0.25), 64 << 20)
    assert p.vault_l2_bytes == min(int(l2_all * 0.25), 512 << 20)
    assert p.l1_bytes == min(table, l1_all - p.vault_l1_bytes)


def test_a_vault_that_expects_many_states_takes_what_the_table_leaves():
    p = plan_memory(1 << 16, 64, hardware=HW, vault_dim=256, vault_states=10 ** 7)
    l1_all = HW['vram']
    assert p.l1_bytes == (1 << 16) * 65 * 4
    assert p.vault_l1_bytes == l1_all - p.l1_bytes


def test_a_vault_takes_only_the_states_it_expects():
    p = plan_memory(1 << 24, 64, hardware=HW, vault_dim=256, vault_states=1000)
    b = p.vault_budget()
    assert isinstance(b, TierBudget) and b.l1_slots == 1000
    assert p.l1_bytes == HW['vram'] - 1000 * b.row_bytes
    assert 'vault' in str(p) and 'table' in str(p)


@pytest.mark.parametrize('disk,budget', [('1G', 1 << 30), ('50%', 50 << 30),
                                         ('max', 90 << 30)])
def test_the_vault_disk_tier_gets_what_the_table_file_leaves(disk, budget, tmp_path):
    p = plan_memory(1 << 20, 64, root=str(tmp_path), hardware=HW, vault_dim=256, disk=disk)
    table = (1 << 20) * (65 * 4 + 4)
    assert (p.disk_bytes, p.table_disk_bytes) == (budget, table)
    assert p.vault_budget().l3_bytes == budget - table
    assert not p.notes


def test_a_table_larger_than_its_disk_budget_says_how_many_rows_fit(tmp_path):
    p = plan_memory(1 << 20, 64, root=str(tmp_path), hardware=HW, disk='100M')
    assert p.rows == 1 << 20
    assert any(f"{(100 << 20) // 264:,} rows fit" in n for n in p.notes)


def test_a_table_already_on_disk_is_not_counted_against_the_free_space(tmp_path):
    rows = 4096
    for name, size in (('rows.bin', rows * 65 * 4), ('counts.bin', rows * 4)):
        with open(tmp_path / name, 'wb') as f:
            f.truncate(size)
    p = plan_memory(rows, 64, root=str(tmp_path), hardware={**HW, 'disk': rows * 264})
    assert not p.notes


def test_a_table_without_a_root_takes_no_disk():
    p = plan_memory(1 << 20, 64, hardware=HW, vault_dim=256, disk='1G')
    assert p.table_disk_bytes == 0 and p.vault_budget().l3_bytes == 1 << 30


# -- resizing ------------------------------------------------------------------ #

def test_store_shrinks_l1_into_l2_and_keeps_the_useful_rows():
    store = TieredStateStore(16, 8, budget=TierBudget(dim=16, key_dim=8, l1_slots=8,
                                                      l2_slots=32))
    vals = unit(8, 16)
    store.insert(vals, unit(8, 8, seed=1))
    store.l1.hits[:2] = 50                       # two rows that recalls used
    hot = set(store.l1.uid[:2].tolist())
    store.resize(l1_slots=3)
    assert store.l1.slots == 3 and store.l1.fill == 3 and store.l2.fill == 5
    assert hot <= set(store.l1.uid[store.l1.live()].tolist())
    assert store.distinct == 8 and store.l1.high == 3
    store.resize(l1_slots=12, l2_slots=64)
    assert store.l1.slots == 12 and store.l2.slots == 64 and store.distinct == 8
    assert store.budget.l1_slots == 12


def test_l2_without_a_disk_tier_refuses_to_drop_states():
    store = TieredStateStore(16, 8, budget=TierBudget(dim=16, key_dim=8, l1_slots=2,
                                                      l2_slots=16))
    store.insert(unit(10, 16), unit(10, 8, seed=1))
    with pytest.raises(ValueError):
        store.resize(l2_slots=4)


def test_vault_resize_spills_to_disk_and_recalls_the_same(tmp_path):
    vault = StateVault(16, root=str(tmp_path / 'v'), budget=TierBudget(
        dim=16, l1_slots=64, l2_slots=64), write_threshold=0.0, merge_threshold=0.0)
    x = unit(40, 16)
    vault.commit(x)
    before, _ = vault.recall(x[:5], k=1)
    vault.resize(l1_bytes=4 * vault.budget.row_bytes, l2_bytes=4 * vault.budget.l2_row_bytes)
    assert vault.store.l1.slots == 4 and vault.store.distinct == 40
    after, _ = vault.recall(x[:5], k=1)
    assert torch.allclose(before, after, atol=1e-5)
    assert len(vault.read_counts()) == 40


def test_table_resize_keeps_trained_rows(tmp_path):
    t = KnowledgeTable(1000, 8, root=str(tmp_path / 't'), l1_bytes=100 * 9 * 4)
    t.write(torch.arange(5), torch.full((5, 8), 2.0))
    t.counts[500:510] = 9.0                      # rows reads asked for most
    t.resize(l1_bytes=10 * 9 * 4, l2_bytes=20 * 9 * 4)
    assert (t.l1_rows, t.l2_rows) == (10, 20)
    assert set(t._l1_ids.tolist()) == set(range(500, 510))
    assert torch.equal(t.read(torch.arange(5)), torch.full((5, 8), 2.0))


# -- rebalance ----------------------------------------------------------------- #

def _pair(tmp_path, table_reads, vault_hits):
    t = KnowledgeTable(2000, 8, l1_bytes=200 * 36, l2_bytes=200 * 36)
    t.counts[:len(table_reads)] = torch.as_tensor(table_reads, dtype=torch.float32)
    vault = StateVault(16, root=str(tmp_path / 'v'), budget=TierBudget(
        dim=16, l1_slots=100, l2_slots=100), write_threshold=0.0, merge_threshold=0.0)
    vault.commit(unit(len(vault_hits), 16))
    live = vault.store.l1.live()
    vault.store.l1.hits[live] = torch.as_tensor(vault_hits, dtype=torch.int32)
    return t, vault


def test_rebalance_moves_vram_to_whoever_reads_more_per_byte(tmp_path):
    t, vault = _pair(tmp_path, [1.0] * 2000, [500] * 60)
    total = t.l1_rows * t.row_bytes + vault.budget.l1_slots * vault.budget.row_bytes
    split = rebalance(t, vault)
    assert sum(split['l1']) == total
    # The vault's 60 states are read far more per byte: they all stay hot.
    assert vault.store.l1.slots >= 60 and vault.store.distinct == 60

    t, vault = _pair(tmp_path / 'b', [1000.0] * 2000, [0] * 60)
    split = rebalance(t, vault, vault_floor=0.1)
    # Nothing recalled: the vault keeps its floor for new writes, the table
    # takes the rest.
    total = 200 * 36 + 100 * vault.budget.row_bytes
    assert split['l1'] == (total - int(0.1 * total), int(0.1 * total))
    assert t.l1_rows > 200


def test_rebalance_dry_run_moves_nothing(tmp_path):
    t, vault = _pair(tmp_path, [1.0] * 2000, [500] * 60)
    rows, slots = t.l1_rows, vault.store.l1.slots
    rebalance(t, vault, apply=False)
    assert (t.l1_rows, vault.store.l1.slots) == (rows, slots)


# -- the two wrappers on one core ------------------------------------------------ #

def stacked(tmp_path):
    t = KnowledgeTable(4096, 8, l1_bytes=500 * 36, lr=0.1)
    know = KnowledgeOdyssWrapper(core(), t, ContextHasher(4096))
    vault = StateVault(24, root=str(tmp_path / 'v'), budget=TierBudget(
        dim=24, l1_slots=64, l2_slots=64))
    return StatefulOdyssWrapper(know, vault), know, vault, t


def test_knowledge_of_finds_the_table_inside_a_vault_wrapper(tmp_path):
    model, know, _, _ = stacked(tmp_path)
    assert knowledge_of(model) is know and knowledge_of(know) is know
    assert knowledge_of(core()) is None


def test_trainer_steps_rows_and_vault_commits_through_both_wrappers(tmp_path):
    model, know, vault, t = stacked(tmp_path)
    trainer = OdyssNetTrainer(model, loss_fn=lambda p, y: nn.functional.cross_entropy(
        p.reshape(-1, V), y.reshape(-1).long()))
    data = torch.randint(0, V, (4, 11))
    first = None
    for _ in range(30):
        loss = trainer.train_batch(data[:, :10], data[:, 1:], thinking_steps=10,
                                   full_sequence=True)
        first = loss if first is None else first
    assert loss < first
    assert t.read(torch.unique(know.hasher(data[:, :10]))).abs().sum() > 0
    assert not know._pending
    assert vault.store.distinct > 0


def test_expanding_a_core_under_a_vault_is_refused(tmp_path):
    model, _, _, _ = stacked(tmp_path)
    trainer = OdyssNetTrainer(model, loss_fn=lambda p, y: p.sum())
    with pytest.raises(ValueError):
        trainer.expand(2, verbose=False)


def test_distiller_runs_table_and_vault_and_rebalances(tmp_path):
    g = torch.Generator().manual_seed(1)
    fact = torch.randint(0, V, (V, V), generator=g)
    toks = torch.randint(0, V, (4000,), generator=g)
    for i in range(2, len(toks)):
        toks[i] = fact[toks[i - 2], toks[i - 1]]
    emb = torch.randn(V, 8, generator=g)

    def fn(x):
        ans = fact[torch.cat((x[:, :1], x[:, :-1]), 1), x]
        logits = torch.full(x.shape + (V,), -2.0).scatter_(-1, ans.unsqueeze(-1), 3.0)
        return logits, emb[ans]
    t = KnowledgeTable(1 << 12, 8, root=str(tmp_path / 't'), l1_bytes=300 * 36,
                       l2_bytes=300 * 36)
    h = ContextHasher(t.rows, orders=(2,), heads=1)
    cache, _ = run_teacher(FunctionTeacher(fn, V, 8), toks, str(tmp_path / 'c'), k=4,
                           window=200, table=t, hasher=h, log_every=0)
    vault = StateVault(24, root=str(tmp_path / 'v'), budget=TierBudget(
        dim=24, l1_slots=256, l2_slots=256))
    model = StatefulOdyssWrapper(KnowledgeOdyssWrapper(core(), t, h), vault)
    d = Distiller(model, cache, seq_len=16, batch_size=4, lr=3e-3, eval_tokens=600,
                  log=None)
    assert d.knowledge and d.vault is vault
    before = d.evaluate(max_chunks=3)
    d.train(steps=40, log_every=0, rebalance_every=20)
    stored = vault.store.distinct
    after = d.evaluate(max_chunks=3)
    assert vault.store.distinct == stored            # evaluation does not commit
    assert after['kl'] < before['kl']
    assert stored > 0 and model.commit_on


# -- a vault at token granularity ---------------------------------------------- #

def vault():
    return StateVault(24, top_k=4, write_threshold=0.0, merge_threshold=0.0,
                      io_workers=0, budget=TierBudget(dim=24, l1_slots=256, l2_slots=16))


def test_a_strided_call_reads_each_token_and_its_rows_once():
    x = torch.randint(0, V, (2, 5))
    t = KnowledgeTable(512, 8)
    h = ContextHasher(512)
    t.write(torch.arange(512), torch.randn(512, 8))

    def run(model, steps=10):
        model.reset_state(2)
        with torch.no_grad():
            return model(x, steps=steps)[0]

    def strided():
        return StatefulOdyssWrapper(core(), vault(), stride=2, recall_on=False,
                                    commit_on=False)

    assert torch.allclose(run(strided()), run(core()), atol=1e-6)
    read = run(KnowledgeOdyssWrapper(core(), t, h))
    assert torch.allclose(run(KnowledgeOdyssWrapper(strided(), t, h)), read, atol=1e-6)
    assert not torch.allclose(read, run(core()))
    with pytest.raises(ValueError):
        run(strided(), steps=15)                # three steps a token, two a stride


def test_a_strided_call_commits_every_chunk_under_where_it_started():
    model = StatefulOdyssWrapper(core(), vault(), stride=2, recall_on=False,
                                 commit_key='start')
    x = torch.randint(0, V, (2, 3))
    h0 = torch.randn(2, 24)
    model(x, steps=6, current_state=h0)
    assert model.vault.store.distinct == 6      # three tokens, two rows
    with torch.no_grad():
        _, h1 = core()(x[:, :1], steps=2, current_state=h0)
    recalled, _ = model.vault.recall(h0)
    assert torch.allclose(recalled[:, 0], h1, atol=1e-5)


def test_next_files_where_the_core_was_a_token_past_the_one_it_reads():
    model = StatefulOdyssWrapper(core(), vault(), stride=2, recall_on=False,
                                 commit_key='next')
    x = torch.randint(0, V, (2, 3))
    h0 = torch.randn(2, 24)
    model(x, steps=6, current_state=h0)
    assert model.vault.store.distinct == 4      # no chunk before the first
    with torch.no_grad():
        _, h2 = core()(x[:, :2], steps=4, current_state=h0)
    recalled, _ = model.vault.recall(h0)
    assert torch.allclose(recalled[:, 0], h2, atol=1e-5)
    model.reset_state(2)
    model(x[:, :1], steps=2, current_state=h0)
    assert model.vault.store.distinct == 4


# -- reading at inference time ------------------------------------------------- #

def test_reading_keeps_a_text_in_the_table_and_the_vault_alone():
    t = KnowledgeTable(512, 8, lr=0.3)
    model = KnowledgeOdyssWrapper(StatefulOdyssWrapper(core(), vault(), stride=1), t,
                                  ContextHasher(512))
    holder = stateful_of(model)
    assert holder is model.model and stateful_of(core()) is None
    text = torch.randint(0, V, (2, 12))
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    cold = read_tokens(model, text, seq_len=5, learn=False)
    assert holder.vault.store.distinct == 0 and t.counts.sum() == 0
    assert cold['tokens'] == 22
    read_tokens(model, text, seq_len=5)
    assert holder.vault.store.distinct > 0 and holder.commit_on and model.training
    assert t.read(torch.unique(model.hasher(text))).abs().sum() > 0
    assert read_tokens(model, text, seq_len=5, learn=False)['nll'] < cold['nll']
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in weights.items())
    assert all(p.requires_grad for p in model.parameters())

    alone = StatefulOdyssWrapper(core(), vault(), commit_on=False)
    read_tokens(alone, text)
    assert alone.vault.store.distinct == 0      # a vault told not to commit does not
    alone.commit_on = True
    read_tokens(alone, text, seq_len=4)
    assert alone.vault.store.distinct > 0
