import time
"""
The lifecycle the tiers exist for, and the things that silently break it.

Each test here corresponds to a failure that was live and invisible: a tier
that answered nothing, a merge that never reached disk, promoted rows that
arrived with their metadata wiped, a bridge that could not learn, a padded
recall slot that stole softmax mass, and an index that rebuilt itself from
disk on every interleaved commit.
"""

import time

import numpy as np
import pytest
import torch

from odyssnet import ChaosGrad, OdyssNet, set_seed
from odyssnet.state_memory import (AttentionSegmentBridge, GatedResidualBridge,
                                   StatefulOdyssWrapper, StateVault, TierBudget)

DIM = 32
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def states(n, seed=0, dim=DIM):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, dim, generator=g)


def tiny_vault(root, **kw):
    """A vault whose tiers are small enough that a spill is a few commits."""
    kw.setdefault('budget', TierBudget(dim=DIM, l1_slots=8, l2_slots=8))
    return StateVault(dim=DIM, root=str(root), top_k=4, **kw)


class TestL2IsReachable:
    def test_a_state_evicted_from_l1_still_answers(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        first = states(4, seed=1)
        vault.commit(first)
        # Push the first batch out of L1 without letting it reach disk.
        vault.commit(states(6, seed=2))
        assert vault.store.l2.fill > 0, "nothing reached L2; widen the push"

        # Read the counter through `stats()`: the per-tier counts accumulate
        # on device and are only drained when a summary is asked for.
        before = vault.stats()['l2_hits']
        recalled, scores = vault.recall(first)
        assert vault.stats()['l2_hits'] > before, \
            "L2 answered nothing — the tier is a hole, not a cache"
        # The state itself comes back, not merely a hit count.
        best = recalled[:, 0]
        assert float(torch.cdist(best, first).min(dim=1).values.max()) < 1e-4
        vault.close()

    def test_telemetry_reports_l2(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        vault.commit(states(4, seed=1))
        vault.commit(states(6, seed=2))
        vault.recall(states(4, seed=1))
        assert vault.telemetry.summary()['l2_hits'] > 0
        assert 'L2' in vault.telemetry.report()
        vault.close()


class TestDirtyMergesReachDisk:
    def test_a_merge_survives_flush_and_reopen(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.3, merge_threshold=0.0)
        anchors = states(2, seed=5)
        vault.commit(anchors)
        vault.flush()                      # anchors now have an L3 home
        assert vault.store.l3.count == 2

        # Pull them back and merge something into them.
        recalled, _ = vault.recall(anchors)
        nudged = anchors + 0.4 * states(2, seed=6)
        novelty = 1.0 - (vault.query_keys(anchors)
                         * vault.query_keys(nudged)).sum(-1)
        vault.merge_threshold = float(novelty.min()) * 0.5
        vault.write_threshold = float(novelty.max()) * 2.0
        written, merged = vault.commit(nudged)
        assert (written, merged) == (0, 2), "the nudge was not a merge"

        merged_values = vault.store.l1.values[vault.store.l1.dirty].clone()
        assert merged_values.shape[0] == 2
        vault.flush()
        # The store did not grow: a merge updates its record rather than
        # appending a near-duplicate beside it.
        assert vault.store.l3.count == 2
        root = vault.store.l3.root
        vault.close()

        reopened = StateVault(dim=DIM, root=root, top_k=4,
                              budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=8))
        on_disk, _ = reopened.store.l3.keys_matrix()
        values = reopened.store.l3.read(
            np.array([[0, 0], [0, 1]], dtype=np.int64))
        # Each merged value is on disk somewhere in the two records.
        for row in merged_values:
            gap = (values - row.cpu()).abs().max(dim=1).values.min()
            assert float(gap) < 1e-5, "the merge was lost on eviction"
        reopened.close()


class TestCommitSearchServesTheNextRecall:
    """
    The wrapper commits `h_t` and next recalls `model.state`, a detached view
    of the same storage; the commit's cold search is reused for that recall,
    with rows spilled in between searched and merged.
    """

    def _vault(self, root):
        # Every commit writes, so a batch wider than L1 + L2 spills.
        vault = StateVault(dim=DIM, root=str(root), top_k=4,
                           write_threshold=0.0, merge_threshold=0.0,
                           budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=4))
        vault.commit(states(64, seed=40))
        vault.flush()
        return vault

    def test_the_reused_answer_equals_a_fresh_one(self, tmp_path):
        answers = []
        for reuse in (False, True):
            vault = self._vault(tmp_path / str(reuse))
            h = states(20, seed=41)
            vault.commit(h)
            # The commit's own insert spilled rows after its search.
            assert len(vault.index.backend) > vault.index._memo['count']
            view = h.detach()
            if not reuse:
                vault.index._memo = None
            answers.append(vault.recall(view))
            assert vault.index._memo is None
            vault.close()
        (v0, s0), (v1, s1) = answers
        assert torch.equal(s0, s1) and torch.equal(v0, v1)

    def test_an_in_place_change_invalidates_it(self, tmp_path):
        vault = self._vault(tmp_path)
        h = states(2, seed=42)
        vault.commit(h)
        h.mul_(-1.0)
        assert vault.index._recall_memo(h, 4, None) is None
        vault.close()


class TestOneResidentCopyPerRecord:
    def test_a_promoted_record_is_resident_once_and_recalled_once(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(2, seed=5)
        vault.commit(stored)
        vault.flush()
        # Two queries, top_k=4, two records: every record is a candidate for
        # both rows.
        recalled, scores = vault.recall(stored)
        homes = np.concatenate([
            slab.home[slab.live().cpu().numpy()]
            for slab in (vault.store.l1, vault.store.l2)])
        assert len({tuple(h) for h in homes}) == len(homes) == 2
        recalled, scores = vault.recall(stored)
        for row in range(2):
            live = recalled[row][torch.isfinite(scores[row])]
            assert torch.cdist(live, live).fill_diagonal_(1.0).min() > 1e-4, \
                "one record filled two of a row's top-k slots"
        vault.close()


class TestPromotionCarriesMetadata:
    def test_an_l3_hit_is_admitted_into_l1_with_its_metadata(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(4, seed=7)
        vault.commit(stored, tag=3)
        vault.flush()
        assert vault.store.l1.fill == 0 and vault.store.l3.count == 4

        vault.recall(stored, tag=3)
        assert vault.store.l1.fill > 0, \
            "an L3 hit was not admitted; the next identical query re-reads disk"
        live = vault.store.l1.live()
        # Tag survived the trip, so a tag-filtered query still finds the row.
        assert set(vault.store.l1.tag[live].tolist()) == {3}
        # And the home came along, so re-eviction does not append a duplicate.
        assert (vault.store.l1.home[live.cpu().numpy()][:, 0] >= 0).all()
        vault.close()

    def test_a_second_identical_query_is_served_from_l1(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(3, seed=8)
        vault.commit(stored)
        vault.flush()
        vault.recall(stored)                     # cold: comes from L3
        before = vault.stats()['cold_rows']
        vault.recall(stored)                     # warm: should not touch L3
        after = vault.stats()
        assert after['l1_hits'] > 0
        assert after['cold_rows'] == before, \
            "the admitted rows did not satisfy the repeat query"
        vault.close()


class TestIndexIsThreadSafe:
    """
    A prefetch searches the cold index on the I/O worker while the caller may
    be refreshing or spilling into it. Both mutate the same buffers, so an
    unserialized index reallocates under a write in progress.
    """

    def test_a_prefetch_racing_a_refresh_does_not_corrupt_the_index(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        # Many attempts: the race needs the worker's search to land inside the
        # caller's rebuild, which only happens on some interleavings.
        for attempt in range(40):
            batch = states(6, seed=100 + attempt)
            vault.commit(batch)
            vault.flush()                    # marks the index dirty
            vault.prefetch_async(batch[:2])  # worker searches -> refresh
            vault.commit(states(6, seed=200 + attempt))   # caller spills
            vault.recall(batch[:2])          # caller searches -> refresh
        assert len(vault.index.backend) > 0
        vault.close()

    def test_concurrent_searches_agree_with_a_serial_one(self, tmp_path):
        import concurrent.futures as cf
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(8, seed=31)
        vault.commit(stored)
        vault.flush()
        query = stored[:3]
        expected = vault.index.search_cold(vault.query_keys(query), 2)[0]

        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            got = [f.result() for f in [
                pool.submit(vault.index.search_cold, vault.query_keys(query), 2)
                for _ in range(16)]]
        for scores, *_ in got:
            assert torch.allclose(scores, expected),                 "a concurrent search ranked against a different matrix"
        vault.close()


class TestCountersDeferWithoutSyncing:
    """
    The per-tier hit counts accumulate on device and drain on `summary()`.

    That is only correct if the drain is exact and idempotent: a counter read
    twice must not double, and a counter never read must not be lost.
    """

    def test_a_drained_count_is_not_counted_twice(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(4, seed=11)
        vault.commit(stored)
        vault.recall(stored)
        first = vault.stats()['l1_hits']
        assert first > 0, "L1 answered nothing, so there is no drain to test"
        assert vault.stats()['l1_hits'] == first,             "the device accumulator was added to the total twice"
        vault.close()

    def test_counts_survive_many_recalls_without_a_read(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(4, seed=12)
        vault.commit(stored)
        for _ in range(7):
            vault.recall(stored)
        # Never read until now; every recall must still be in the total.
        assert vault.stats()['l1_hits'] >= 7,             "recalls were dropped while the accumulator went unread"
        vault.close()

    def test_a_recall_does_not_sync_for_its_counters(self, tmp_path):
        # The point of deferring is that no counter reduction is read back, so
        # assert the absence of the read rather than a timing.
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(4, seed=13)
        vault.commit(stored)
        vault.recall(stored)
        acc = vault.telemetry._hit_acc
        assert any(v is not None for v in acc.values()),             "no counter was left on device; the recall read it back instead"
        assert all(torch.is_tensor(v) for v in acc.values() if v is not None)
        vault.close()


class TestColdIndexCost:
    def test_an_interleaved_commit_does_not_rebuild_the_index(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        vault.commit(states(32, seed=9))
        vault.flush()
        vault.recall(states(2, seed=10))         # first refresh builds it
        assert not vault.index._dirty

        rebuilds = []
        original = vault.index.backend.rebuild

        def counting_rebuild(*a, **kw):
            rebuilds.append(1)
            return original(*a, **kw)

        vault.index.backend.rebuild = counting_rebuild
        for seed in range(20, 40):
            vault.commit(states(4, seed=seed))
            vault.recall(states(2, seed=seed))
        assert not rebuilds, \
            f"{len(rebuilds)} full index rebuilds during interleaved work"
        vault.close()

    def test_a_spill_grows_the_index_incrementally(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        vault.commit(states(8, seed=11))
        vault.flush()
        vault.recall(states(1, seed=12))
        start = len(vault.index.backend)
        # Enough commits to push rows through L1 and L2 onto disk.
        for seed in range(50, 60):
            vault.commit(states(4, seed=seed))
        grown = len(vault.index.backend)
        assert grown > start, "spilled rows never entered the index"
        assert grown == vault.store.l3.count, \
            "the index and the disk disagree on what is stored"
        vault.close()

    def test_the_cold_index_stays_out_of_vram(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        vault.commit(states(16, seed=13))
        vault.flush()
        vault.recall(states(1, seed=14))
        assert vault.index.backend.keys.device.type == 'cpu', \
            "the cold key matrix is in VRAM, outside TierBudget"
        vault.close()


class TestGatedBridgeLearns:
    def test_the_gate_has_a_gradient_at_step_one(self):
        # No manual re-init: the default construction has to be trainable, or
        # the bridge is decoration.
        bridge = GatedResidualBridge(DIM)
        state = states(2, seed=15).requires_grad_(True)
        recalled = states(8, seed=16).reshape(2, 4, DIM)
        scores = torch.zeros(2, 4)
        out = bridge.inject(state, recalled, scores)
        out.pow(2).sum().backward()
        assert bridge.gate.grad is not None
        assert float(bridge.gate.grad.abs().max()) > 0, \
            "zero gradient on the gate: the bridge can never learn"

    def test_the_bridge_is_inert_before_training(self):
        bridge = GatedResidualBridge(DIM)
        state = states(2, seed=17)
        recalled = states(8, seed=18).reshape(2, 4, DIM)
        out = bridge.inject(state, recalled, torch.zeros(2, 4))
        assert torch.equal(out, state), \
            "a zero gate must leave the state untouched at step 0"

    def test_construction_does_not_disturb_the_cpu_generator(self):
        torch.manual_seed(42)
        baseline = torch.randn(4)
        torch.manual_seed(42)
        GatedResidualBridge(DIM)
        assert torch.equal(torch.randn(4), baseline)

    @CUDA
    def test_construction_does_not_disturb_the_cuda_generator(self):
        torch.cuda.manual_seed_all(42)
        baseline = torch.randn(4, device='cuda')
        torch.cuda.manual_seed_all(42)
        GatedResidualBridge(DIM, device='cuda')
        assert torch.equal(torch.randn(4, device='cuda'), baseline)


class TestPaddedRecallSlots:
    def _core(self, seed=123):
        set_seed(seed)
        return OdyssNet(num_neurons=DIM, input_ids=list(range(DIM)),
                        output_ids=list(range(DIM)), attn_heads=2,
                        attn_head_dim=8, device='cpu')

    def test_an_all_empty_recall_leaves_the_core_output_unchanged(self):
        model = self._core()
        x = states(2, seed=19)
        model.reset_state(2)
        plain, _ = model(x, steps=4)

        # Every slot empty: exactly the shape `recall` returns on a miss.
        bridge = AttentionSegmentBridge(model.attn)
        recalled = torch.zeros(2, 4, DIM)
        scores = torch.full((2, 4), float('-inf'))
        segment = bridge.segment(recalled, scores)
        model.reset_state(2)
        model.attn.seed_segment(segment)
        seeded, _ = model(x, steps=4)
        model.attn.seed_segment(None)
        assert torch.allclose(plain, seeded, atol=1e-6), \
            "padded slots perturbed the softmax"

    def test_a_padded_slot_does_not_dilute_a_real_one(self):
        model = self._core()
        bridge = AttentionSegmentBridge(model.attn)
        real = states(2, seed=20)

        # One real entry alone.
        one = real.unsqueeze(1)
        seg_one = bridge.segment(one, torch.zeros(2, 1))
        model.reset_state(2)
        model.attn.seed_segment(seg_one)
        out_one, _ = model(states(2, seed=21), steps=3)
        model.attn.seed_segment(None)

        # The same entry with three padded slots beside it.
        padded = torch.cat((one, torch.zeros(2, 3, DIM)), dim=1)
        scores = torch.cat((torch.zeros(2, 1),
                            torch.full((2, 3), float('-inf'))), dim=1)
        seg_padded = bridge.segment(padded, scores)
        model.reset_state(2)
        model.attn.seed_segment(seg_padded)
        out_padded, _ = model(states(2, seed=21), steps=3)
        model.attn.seed_segment(None)

        assert torch.allclose(out_one, out_padded, atol=1e-6), \
            "the padded slots stole softmax mass from the real entry"


class TestWrapperErgonomics:
    def _wrapped(self, tmp_path, **kw):
        set_seed(123)
        model = OdyssNet(num_neurons=DIM, input_ids=list(range(DIM)),
                         output_ids=list(range(DIM)), attn_heads=2,
                         attn_head_dim=8, device='cpu')
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=4,
                           attention=model.attn, bridge='attention',
                           budget=TierBudget(dim=DIM, l1_slots=16, l2_slots=16))
        return StatefulOdyssWrapper(model, vault, **kw), model, vault

    def test_core_attributes_are_proxied(self, tmp_path):
        wrapped, model, vault = self._wrapped(tmp_path)
        assert wrapped.num_neurons == model.num_neurons
        assert wrapped.input_ids == model.input_ids
        assert wrapped.W is model.W
        assert wrapped.state is model.state
        assert wrapped.get_num_params() == model.get_num_params()
        vault.close()

    def test_chaosgrad_builds_from_a_wrapped_model(self, tmp_path):
        wrapped, _model, vault = self._wrapped(tmp_path)
        optimizer = ChaosGrad.from_model(wrapped)
        families = {g['group_name'] for g in optimizer.param_groups}
        assert 'chaos_core' in families
        vault.close()

    def test_a_stride_splits_the_call_without_changing_its_shape(self, tmp_path):
        wrapped, _model, vault = self._wrapped(tmp_path, stride=2,
                                               recall_on=False, commit_on=False)
        out, h = wrapped(states(2, seed=22), steps=6)
        assert out.shape == (2, 6, DIM)
        assert h.shape == (2, DIM)
        vault.close()

    def test_an_exception_does_not_leave_a_seeded_segment(self, tmp_path):
        wrapped, model, vault = self._wrapped(tmp_path)
        vault.commit(states(4, seed=23))
        with pytest.raises(Exception):
            # A width the core cannot accept: the failure happens inside the
            # model call, after the segment has been seeded.
            wrapped(torch.randn(2, DIM + 5), steps=2)
        assert model.attn._extern is None, \
            "a stale recall stayed attached to the cache"
        vault.close()


class TestColdStartGuard:
    def test_a_zero_state_recalls_nothing(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        vault.commit(states(6, seed=24))
        # Exactly the state the core holds after `reset_state()`.
        recalled, scores = vault.recall(torch.zeros(2, DIM))
        assert torch.isinf(scores).all(), \
            "a zero key pulled arbitrary entries ranked by nothing"
        assert float(recalled.abs().max()) == 0.0
        vault.close()

    def test_a_warm_row_beside_a_cold_one_still_recalls(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        stored = states(4, seed=25)
        vault.commit(stored)
        query = torch.cat((torch.zeros(1, DIM), stored[:1]), dim=0)
        _recalled, scores = vault.recall(query)
        assert torch.isinf(scores[0]).all()
        assert torch.isfinite(scores[1]).any(), \
            "the guard masked a row that had a real query"
        vault.close()


class TestBudgetAccounting:
    def test_the_footprint_counts_every_per_slot_array(self, tmp_path):
        vault = tiny_vault(tmp_path)
        budget = vault.store.budget
        slab = vault.store.l1
        # Whatever the slab allocates has to be inside the declared ceiling,
        # or an assertion on the ceiling is measuring the wrong number.
        assert slab.bytes <= budget.l1_bytes
        per_slot = (slab.bytes - slab.values.numel() * slab.values.element_size()
                    - slab.keys.numel() * slab.keys.element_size()) / slab.slots
        assert per_slot == budget.META_BYTES_PER_SLOT
        vault.close()

    def test_a_half_precision_l1_buys_more_slots(self):
        fp32 = TierBudget(dim=256, key_dim=32, l1_bytes=8 << 20)
        bf16 = TierBudget(dim=256, key_dim=32, l1_bytes=8 << 20,
                          l1_dtype=torch.bfloat16)
        assert bf16.l1_slots > fp32.l1_slots
        assert bf16.l1_bytes <= (8 << 20)

    def test_an_l1_dtype_reaches_the_slab(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path),
                           l1_dtype=torch.bfloat16,
                           budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=8,
                                             l1_dtype=torch.bfloat16))
        assert vault.store.l1.values.dtype == torch.bfloat16
        # L2 stays fp32: it is the staging arena for disk, and a pinned buffer
        # has no reason to lose precision.
        assert vault.store.l2.values.dtype == torch.float32
        vault.commit(states(4, seed=26))
        recalled, _ = vault.recall(states(4, seed=26))
        assert recalled.dtype == torch.float32
        vault.close()


@CUDA
class TestPinnedTransfers:
    def test_staging_is_pinned(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), device='cuda',
                           budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=16))
        assert vault.store._staging.is_pinned(), \
            "an unpinned staging buffer makes every H2D copy synchronous"
        assert vault.store.l2.values.is_pinned()
        vault.commit(states(8, seed=27).cuda())
        vault.flush()
        vault.recall(states(8, seed=27).cuda())
        vault.close()

    def test_a_promotion_lands_on_the_device(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), device='cuda',
                           budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=16))
        stored = states(6, seed=28).cuda()
        vault.commit(stored)
        vault.flush()
        recalled, scores = vault.recall(stored)
        assert recalled.device.type == 'cuda'
        assert torch.isfinite(scores).any()
        vault.close()


class TestSearchWidth:
    def test_a_slab_search_covers_only_the_written_prefix(self, tmp_path):
        # A 256 MiB L2 is ~228k slots; a live promotion occupies a few
        # hundred. Scoring the whole arena cost 20 ms of a 24 ms recall to
        # rank rows that were all invalid, so the search width is the
        # high-water mark rather than the slot count.
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=4,
                           write_threshold=0.0, merge_threshold=0.0,
                           budget=TierBudget(dim=DIM, l1_slots=4096,
                                             l2_slots=4096))
        assert vault.store.l1.high == 0
        vault.commit(states(6, seed=29))
        assert vault.store.l1.high == 6, \
            "the search would score 4096 slots to rank 6 rows"
        scores, slots = vault.index.search_l1(vault.query_keys(states(2, 29)), 4)
        assert slots.shape == (2, 4)
        assert torch.isfinite(scores).all()
        vault.close()

    def test_an_empty_slab_searches_nothing(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=4,
                           budget=TierBudget(dim=DIM, l1_slots=64, l2_slots=64))
        scores, slots = vault.index.search_l1(vault.query_keys(states(2, 30)), 4)
        assert scores.shape[1] == 0 and slots.shape[1] == 0
        vault.close()

    def test_the_mark_retreats_when_the_top_empties(self, tmp_path):
        # Left to only grow, a slab that cycles rows through a wide arena
        # searches every slot it ever touched: a 32 MiB L1 holding 503 live
        # rows was scoring 20,480, which is most of a recall.
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=2,
                           write_threshold=0.0, merge_threshold=0.0,
                           budget=TierBudget(dim=DIM, l1_slots=4096,
                                             l2_slots=4096))
        vault.commit(states(64, seed=33))
        assert vault.store.l1.high == 64
        vault.store.l1.drop(vault.store.l1.live())
        assert vault.store.l1.high == 0, "the mark did not retreat"
        assert vault.store.l1.fill == 0
        vault.close()

    def test_the_mark_survives_eviction(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=2,
                           write_threshold=0.0, merge_threshold=0.0,
                           budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=4))
        vault.commit(states(4, seed=31))
        vault.commit(states(4, seed=32))
        # A reused slot is still below the mark, so a dropped-then-rewritten
        # region stays searchable.
        assert vault.store.l1.high == 4
        assert vault.store.l1.fill == 4
        vault.close()


class TestOverlapTimer:
    def test_a_host_timer_separates_compute_from_the_join(self):
        from odyssnet.state_memory.telemetry import OverlapTimer
        t_el = OverlapTimer(_Tel())
        with t_el as t:
            time.sleep(0.02)
            t.joined()
            time.sleep(0.01)
        s = t_el.telemetry.summary()
        assert s['overlap_compute'] >= 0.015
        assert s['overlap_wait'] >= 0.005

    @CUDA
    def test_a_cuda_timer_brackets_kernels_not_dispatch(self):
        # The device path must actually run: a host clock on a CUDA step
        # measures Python dispatch, and reporting that as overlap is the bug.
        from odyssnet.state_memory.telemetry import OverlapTimer
        tel = _Tel(device='cuda')
        w = torch.randn(256, 256, device='cuda')
        h = torch.randn(64, 256, device='cuda')
        with OverlapTimer(tel, 'cuda') as t:
            x = h
            for _ in range(64):
                x = torch.nn.functional.rms_norm(torch.tanh(x @ w), (256,))
            t.joined()
            torch.cuda.synchronize()
        s = tel.summary()
        assert s['overlap_compute'] > 0, "the device events recorded nothing"

    def test_the_vault_builds_its_timer_on_its_device(self, tmp_path):
        vault = tiny_vault(tmp_path)
        assert vault.telemetry.device is not None
        assert vault.telemetry.overlap().device.type == 'cpu'
        vault.close()


class _Tel:
    """The counters OverlapTimer writes to, without a vault behind it."""

    def __init__(self, device=None):
        self.device = device
        self.overlap_compute = 0.0
        self.overlap_wait = 0.0

    def record_overlap(self, wait, compute):
        self.overlap_wait += wait
        self.overlap_compute += compute

    def summary(self):
        return {'overlap_compute': self.overlap_compute,
                'overlap_wait': self.overlap_wait}


class TestTransitions:
    """A commit filed under another state's key: recall answers what came next."""

    def test_a_recall_from_the_key_returns_the_stored_successor(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        here, there = states(4, seed=60), states(4, seed=61)
        vault.commit(there, key_states=here)
        recalled, scores = vault.recall(here)
        assert torch.allclose(recalled[:, 0], there, atol=1e-5)
        assert torch.allclose(scores[:, 0], torch.ones(4), atol=1e-5)
        vault.close()

    def test_without_key_states_a_commit_is_unchanged(self, tmp_path):
        a = tiny_vault(tmp_path / 'a', write_threshold=0.2, merge_threshold=0.05)
        b = tiny_vault(tmp_path / 'b', write_threshold=0.2, merge_threshold=0.05)
        for seed in range(5):
            batch = states(6, seed=70 + seed)
            assert a.commit(batch) == b.commit(batch, key_states=batch)
        query = states(3, seed=80)
        ra, sa = a.recall(query)
        rb, sb = b.recall(query)
        assert torch.equal(ra, rb) and torch.equal(sa, sb)
        a.close()
        b.close()

    def test_a_zero_key_files_nothing(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        written, merged = vault.commit(states(3, seed=62),
                                       key_states=torch.zeros(3, DIM))
        assert (written, merged) == (0, 0)
        vault.close()

    def test_mismatched_key_states_are_refused(self, tmp_path):
        vault = tiny_vault(tmp_path)
        with pytest.raises(ValueError):
            vault.commit(states(3, seed=63), key_states=states(2, seed=64))
        vault.close()

    def test_a_transition_survives_the_trip_to_disk(self, tmp_path):
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        here, there = states(4, seed=65), states(4, seed=66)
        vault.commit(there, key_states=here)
        vault.flush()
        root = vault.store.l3.root
        vault.close()
        reopened = StateVault(dim=DIM, root=root, top_k=4,
                              budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=8))
        recalled, _ = reopened.recall(here)
        assert torch.allclose(recalled[:, 0], there, atol=1e-5)
        reopened.close()

    def test_the_wrapper_files_a_call_under_where_it_started(self, tmp_path):
        set_seed(3)
        model = OdyssNet(DIM, input_ids=list(range(4)), output_ids=[4, 5],
                         device='cpu')
        vault = tiny_vault(tmp_path, write_threshold=0.0, merge_threshold=0.0)
        wrapped = StatefulOdyssWrapper(model, vault, recall_on=False,
                                       commit_key='start')
        wrapped.reset_state(2)
        # From the zero state there is nothing to file under.
        wrapped(torch.randn(2, DIM), steps=3)
        assert vault.store.l1.fill == 0
        start = model.state.clone()
        _out, end = wrapped(torch.randn(2, DIM), steps=3)
        recalled, _ = vault.recall(start)
        assert torch.allclose(recalled[:, 0], end.detach(), atol=1e-5)
        vault.close()

    def test_the_wrapper_refuses_an_unknown_commit_key(self, tmp_path):
        model = OdyssNet(DIM, input_ids=[0], output_ids=[1], device='cpu')
        vault = tiny_vault(tmp_path)
        with pytest.raises(ValueError):
            StatefulOdyssWrapper(model, vault, commit_key='middle')
        vault.close()
