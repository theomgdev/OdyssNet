"""
MemoryPack: a table and a vault's states packed with their hasher, basis and
checksums, then checked and folded into another run's memory.
"""

import pytest
import torch

from odyssnet.distill import FunctionTeacher, run_teacher
from odyssnet.state_memory import (ContextHasher, KnowledgeTable, MemoryPack,
                                   StateVault, TierBudget)

ROWS = 4000


def filled(values, ids):
    t = KnowledgeTable(ROWS, values.shape[1])
    t.accumulate(ids, values[ids])
    return t


def known(seed=0):
    g = torch.Generator().manual_seed(seed)
    return filled(torch.randn(ROWS, 8, generator=g), torch.randint(0, ROWS, (6000,), generator=g))


def vault(dim, root=None, l1=8, l2=8):
    return StateVault(dim, root=root, key_dim=dim,
                      budget=TierBudget(dim=dim, key_dim=dim, l1_slots=l1, l2_slots=l2),
                      write_threshold=0.2, merge_threshold=0.05)


def spread(n, dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(n, dim, generator=g), dim=1) * 3.0


def everything(source):
    return [torch.cat(c) for c in zip(*source.states())]


def test_roundtrip_equals_the_source(tmp_path):
    src, hasher = known(), ContextHasher(ROWS)
    MemoryPack.write(str(tmp_path / 'p'), src, hasher, basis='b', provenance={'tokens': 6000})
    pack = MemoryPack.open(str(tmp_path / 'p'))
    assert pack.hasher.config() == hasher.config()
    assert pack.basis == 'b' and pack.provenance == {'tokens': 6000}
    assert pack.manifest['filled'] == int((src.counts > 0).sum()) and not list(pack.states())
    copy = KnowledgeTable(ROWS, 8)
    assert pack.merge_into(copy, hasher) is None        # an empty table takes them as they are
    ids = torch.arange(ROWS)
    assert torch.equal(copy.counts, src.counts)
    assert torch.allclose(copy.read(ids), src.read(ids).half().float(), rtol=1e-6, atol=0)


@pytest.mark.parametrize('name', ['table/rows.bin', 'table/counts.bin', 'tags.bin'])
def test_a_corrupted_file_is_refused(tmp_path, name):
    v = vault(16)
    v.commit(spread(4, 16))
    MemoryPack.write(str(tmp_path / 'p'), known(), ContextHasher(ROWS), vault=v)
    with open(tmp_path / 'p' / name, 'r+b') as f:
        first = f.read(1)[0]
        f.seek(0)
        f.write(bytes([first ^ 1]))
    with pytest.raises(ValueError, match='checksum'):
        MemoryPack.open(str(tmp_path / 'p'))


@pytest.mark.parametrize('other', [{'seed': 1}, {'orders': (2,)}])
def test_another_hasher_is_refused(tmp_path, other):
    MemoryPack.write(str(tmp_path / 'p'), known(), ContextHasher(ROWS))
    with pytest.raises(ValueError, match='addressed'):
        MemoryPack.open(str(tmp_path / 'p')).merge_into(KnowledgeTable(ROWS, 8),
                                                        ContextHasher(ROWS, **other))


def test_two_halves_packed_apart_merge_into_the_whole_harvest(tmp_path):
    """Two peers harvest halves of a corpus through one projector; their packs,
    merged, are the table one harvest of both halves fills."""
    g = torch.Generator().manual_seed(1)
    toks = torch.randint(0, 40, (6000,), generator=g)
    emb = torch.randn(40, 40, 24, generator=g)
    teacher = FunctionTeacher(
        lambda x: (torch.zeros(x.shape + (40,)), emb[torch.cat((x[:, :1], x[:, :-1]), 1), x]),
        40, 24)
    hasher = ContextHasher(1 << 12, orders=(2,), heads=1)

    def harvest(name, texts, projector=None):
        t = KnowledgeTable(hasher.rows, 8)
        for i, text in enumerate(texts):
            _, projector = run_teacher(teacher, text, str(tmp_path / f'{name}{i}'), k=4,
                                       window=200, table=t, hasher=hasher,
                                       projector=projector, log_every=0)
        return t, projector

    halves = toks[:3000], toks[3000:]
    whole, projector = harvest('whole', halves)
    basis = MemoryPack.digest(str(tmp_path / 'whole0' / 'projector.npz'))
    parts = [harvest(f'half{i}', [h], projector)[0] for i, h in enumerate(halves)]
    assert ((parts[0].counts > 0) & (parts[1].counts > 0)).sum() > 500   # weights matter
    merged = KnowledgeTable(hasher.rows, 8)
    for i, part in enumerate(parts):
        MemoryPack.write(str(tmp_path / f'pack{i}'), part, hasher, basis=basis,
                         dtype=torch.float32)
        pack = MemoryPack.open(str(tmp_path / f'pack{i}'))
        assert pack.merge_into(merged, hasher, basis=basis) is None
    ids = torch.arange(hasher.rows)
    assert torch.equal(merged.counts, whole.counts)
    assert torch.allclose(merged.read(ids), whole.read(ids), atol=1e-5)


def test_a_pack_in_another_basis_is_translated_on_the_rows_both_filled(tmp_path):
    g = torch.Generator().manual_seed(0)
    z = torch.randn(ROWS, 12, generator=g)
    a = z @ torch.randn(12, 16, generator=g) + 1.0            # this run's teacher
    b = z @ torch.randn(12, 24, generator=g) - 2.0            # the pack's
    hasher = ContextHasher(ROWS)
    mine = filled(a, torch.arange(0, 3000))
    MemoryPack.write(str(tmp_path / 'p'), filled(b, torch.arange(1000, ROWS)), hasher, basis='b')
    pack = MemoryPack.open(str(tmp_path / 'p'))
    with pytest.raises(ValueError, match='filled in both'):     # nothing to fit on
        pack.merge_into(KnowledgeTable(ROWS, 16), hasher, basis='a')
    tr = pack.merge_into(mine, hasher, basis='a')
    assert tr.score['r2'] > 0.99
    only_b = torch.arange(3000, ROWS)
    cos = torch.nn.functional.cosine_similarity(mine.read(only_b), a[only_b], dim=1)
    assert cos.mean() > 0.99


def test_vault_states_travel_in_a_pack(tmp_path):
    v = vault(32, root=str(tmp_path / 'v'))
    v.commit(spread(30, 32), tag=3)
    v.commit(spread(10, 32, seed=1))
    assert v.store.l3.count > 0                               # every tier holds some
    MemoryPack.write(str(tmp_path / 'p'), KnowledgeTable(ROWS, 8), ContextHasher(ROWS), vault=v)
    pack = MemoryPack.open(str(tmp_path / 'p'))
    got, got_tags = everything(pack)
    want, want_tags = everything(v)
    assert len(want) == 40 and torch.equal(got_tags, want_tags)
    assert torch.allclose(got, want, atol=2e-3)                # float16 on disk
    assert vault(32, l1=64, l2=64).absorb(pack) == (40, 0)
