"""
StateTranslator: an affine map fitted on paired states, a residual net for
what it leaves over, and knowledge tables from two teachers made to agree
through the rows both have filled.
"""

import pytest
import torch

from odyssnet.state_memory import KnowledgeTable, StateTranslator, StateVault, TierBudget

ROWS = 4000


def teachers(seed=0, noise=0.05):
    """One latent per row, seen through two different linear views."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(ROWS, 12, generator=g)
    a = z @ torch.randn(12, 16, generator=g) + 1.0
    b = z @ torch.randn(12, 24, generator=g) - 2.0
    return a, b + noise * torch.randn(ROWS, 24, generator=g)


def bent(n, seed=0):
    """One latent seen through a linear view and a saturating one."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 6, generator=g)
    return z @ torch.randn(6, 6, generator=g), torch.tanh(1.5 * z) @ torch.randn(6, 4, generator=g)


def filled(values, ids, rows=ROWS):
    t = KnowledgeTable(rows, values.shape[1])
    t.accumulate(ids, values[ids])
    return t


def test_fit_recovers_an_affine_map():
    a, b = teachers(noise=0.0)
    tr = StateTranslator.fit(b[:3000], a[:3000], ridge=1e-9)
    s = tr.evaluate(b[3000:], a[3000:])
    assert s['r2'] > 0.9999 and s['cosine'] > 0.9999


def test_refined_carries_what_the_affine_map_cannot():
    src, dst = bent(4000)
    flat = StateTranslator.fit(src[:3000], dst[:3000])
    deep = flat.refined(src[:3000], dst[:3000], hidden=64, steps=500)
    r2 = [t.evaluate(src[3000:], dst[3000:])['r2'] for t in (flat, deep)]
    assert r2[1] > r2[0] + 0.02


def test_between_keeps_a_net_that_carries_unseen_rows_better():
    src, dst = bent(6000)
    tr = StateTranslator.between(filled(src, torch.arange(6000), rows=6000),
                                 filled(dst, torch.arange(5000), rows=6000), hidden=64, steps=800)
    flat = StateTranslator.fit(src[:5000], dst[:5000])
    unseen = [t.evaluate(src[5000:], dst[5000:])['r2'] for t in (flat, tr)]
    assert unseen[1] > unseen[0] + 0.02


def test_tables_from_two_teachers_agree_after_translation(tmp_path):
    a, b = teachers()
    ta = filled(a, torch.arange(0, 3000))           # the student's own teacher
    tb = filled(b, torch.arange(1000, ROWS))        # another, overlapping it
    tr = StateTranslator.between(tb, ta)
    assert tr.score['r2'] > 0.99
    copy = KnowledgeTable(ROWS, 16)
    copy.merge(tb, translator=tr)
    only_b = torch.arange(3000, ROWS)                # rows `ta` never saw
    got = copy.read(only_b)
    assert torch.nn.functional.cosine_similarity(got, a[only_b], dim=1).mean() > 0.99
    assert torch.equal(copy.read(torch.arange(1000)), torch.zeros(1000, 16))
    assert torch.equal(copy.counts, tb.counts)


def test_merge_across_widths_needs_a_translator():
    a, b = teachers()
    with pytest.raises(ValueError, match='translator'):
        filled(a, torch.arange(10)).merge(filled(b, torch.arange(10)))


def test_between_refuses_tables_with_too_few_shared_rows():
    a, b = teachers()
    with pytest.raises(ValueError, match='filled in both'):
        StateTranslator.between(filled(b, torch.arange(10)), filled(a, torch.arange(5, 30)))


def test_save_load_roundtrip(tmp_path):
    src, dst = bent(1000)
    flat = StateTranslator.fit(src, dst)
    for tr in (flat, flat.refined(src, dst, hidden=32, steps=200)):
        tr.save(tmp_path / 'tr.npz')
        back = StateTranslator.load(tmp_path / 'tr.npz')
        assert torch.allclose(back(src[:5]), tr(src[:5]))


def vault(dim, root=None, l1=8, l2=8):
    # Keys as wide as the state, so random states are never near-duplicates.
    return StateVault(dim, root=root, key_dim=dim,
                      budget=TierBudget(dim=dim, key_dim=dim, l1_slots=l1, l2_slots=l2),
                      write_threshold=0.2, merge_threshold=0.05)


def spread(n, dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(n, dim, generator=g), dim=1) * 3.0


def test_absorb_moves_every_tier_once_and_merges_what_is_known(tmp_path):
    a = vault(32, root=str(tmp_path / 'a'))
    a.commit(spread(40, 32))                        # 8 in L1, 8 in L2, the rest on disk
    assert a.store.l3.count > 0
    b = vault(32, root=str(tmp_path / 'b'), l1=64, l2=64)
    assert b.absorb(a) == (a.store.distinct, 0)
    assert b.store.distinct == a.store.distinct == 40
    assert b.absorb(a)[0] == 0                      # already held: nothing new is written
    got = torch.cat([v for v, _ in b.states()])
    want = torch.cat([v for v, _ in a.states()])
    assert torch.allclose(got.sort(0).values, want.sort(0).values, atol=1e-5)


def test_absorb_carries_states_into_another_core():
    a, b = teachers(noise=0.0)                      # paired states of two cores
    tr = StateTranslator.fit(b[:3000], a[:3000], ridge=1e-9)
    src = vault(24, l1=64, l2=64)
    src.commit(b[3000:3020])
    dst = vault(16, l1=64, l2=64)
    with pytest.raises(ValueError, match='translator'):
        dst.absorb(src)
    written, _ = dst.absorb(src, translator=tr)
    assert written == 20
    v, _ = dst.recall(a[3000:3020], k=1)
    cos = torch.nn.functional.cosine_similarity(v[:, 0], a[3000:3020], dim=1)
    assert cos.min() > 0.999
