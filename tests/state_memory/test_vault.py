"""
Tests for the router, the index, the bridges and the vault contract.

The invariant worth most here is the seed one: a vault-on and a vault-off
model at the same seed must share a core, or every later ablation has two
variables instead of one.
"""

import numpy as np
import pytest
import torch

from odyssnet import OdyssNet, set_seed
from odyssnet.state_memory import (AttentionSegmentBridge, ExactCosineIndex,
                                   GatedResidualBridge, StatefulOdyssWrapper,
                                   StateRouter, StateVault, TierBudget,
                                   build_bridge)
from odyssnet.state_memory.shard import HEADER_BYTES, META_BYTES

DIM = 32


def core(attn=None, neurons=DIM, seed=42):
    set_seed(seed)
    return OdyssNet(num_neurons=neurons, input_ids=list(range(4)),
                    output_ids=list(range(4)), attn_heads=attn,
                    attn_head_dim=8 if attn else None, device='cpu')


def states(rows, dim=DIM, seed=0, scale=4.0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(
        torch.randn(rows, dim, generator=g), dim=1) * scale


# --------------------------------------------------------------------------- #
# Router and index                                                             #
# --------------------------------------------------------------------------- #

class TestStateRouter:
    def test_keys_are_unit_norm(self):
        router = StateRouter(DIM, 8)
        keys = router(states(16))
        assert torch.allclose(keys.norm(dim=1), torch.ones(16), atol=1e-5)

    def test_projection_is_frozen(self):
        # A learned key would invalidate every key already on disk at every
        # optimizer step, so the projection must not be a parameter.
        router = StateRouter(DIM, 8)
        assert list(router.parameters()) == []
        assert 'projection' in dict(router.named_buffers())

    def test_same_seed_gives_the_same_projection(self):
        a, b = StateRouter(DIM, 8, seed=5), StateRouter(DIM, 8, seed=5)
        assert torch.equal(a.projection, b.projection)
        assert not torch.equal(a.projection, StateRouter(DIM, 8, seed=6).projection)

    def test_construction_consumes_no_model_rng(self):
        # The router draws from its own generator, so a vault-on and a
        # vault-off model at one seed share a core.
        set_seed(3)
        before = torch.randn(4)
        set_seed(3)
        StateRouter(DIM, 8)
        assert torch.equal(torch.randn(4), before)

    def test_similar_states_get_similar_keys(self):
        router = StateRouter(DIM, 16)
        base = states(1, seed=1)
        near = base + 0.01 * torch.randn(1, DIM, generator=torch.Generator().manual_seed(2))
        far = states(1, seed=99)
        k = router(torch.cat((base, near, far)))
        assert float(k[0] @ k[1]) > float(k[0] @ k[2])


class TestExactCosineIndex:
    def test_search_ranks_by_cosine(self):
        index = ExactCosineIndex(8)
        keys = torch.nn.functional.normalize(torch.eye(8), dim=1)
        index.rebuild(keys, np.stack([np.zeros(8), np.arange(8)], axis=1))
        query = keys[3:4]
        scores, rows = index.search(query, 2)
        assert int(rows[0, 0]) == 3
        assert float(scores[0, 0]) == pytest.approx(1.0, abs=1e-5)

    def test_empty_index_returns_unfilled_slots(self):
        scores, rows = ExactCosineIndex(8).search(torch.zeros(2, 8), 4)
        assert rows.shape == (2, 4)
        assert int(rows.min()) == -1

    def test_fewer_keys_than_k_pads_with_minus_one(self):
        index = ExactCosineIndex(8)
        keys = torch.nn.functional.normalize(torch.randn(3, 8), dim=1)
        index.rebuild(keys, np.stack([np.zeros(3), np.arange(3)], axis=1))
        _, rows = index.search(keys[:1], 5)
        assert int((rows == -1).sum()) == 2

    def test_tag_filter_excludes_other_labels(self):
        index = ExactCosineIndex(8)
        keys = torch.nn.functional.normalize(torch.eye(8), dim=1)
        tags = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        index.rebuild(keys, np.stack([np.zeros(8), np.arange(8)], axis=1), tags)
        _, rows = index.search(keys[0:1], 3, tag=1)
        found = [r for r in rows[0].tolist() if r >= 0]
        assert found and all(tags[r] == 1 for r in found)

    def test_locations_drops_unfilled_rows(self):
        index = ExactCosineIndex(8)
        keys = torch.nn.functional.normalize(torch.randn(2, 8), dim=1)
        index.rebuild(keys, np.stack([np.zeros(2), np.arange(2)], axis=1))
        _, rows = index.search(keys[:1], 4)
        locations, keep = index.locations(rows)
        assert locations.shape[0] == int(keep.sum()) == 2


# --------------------------------------------------------------------------- #
# Bridges                                                                      #
# --------------------------------------------------------------------------- #

class TestGatedResidualBridge:
    def test_gate_starts_closed(self):
        # Zero gate = the branch is inert at construction, which is what makes
        # the vault ablation one variable.
        bridge = GatedResidualBridge(DIM)
        assert float(bridge.gate.abs().max()) == 0.0

    def test_inert_bridge_returns_the_state_unchanged(self):
        bridge = GatedResidualBridge(DIM)
        h = states(4)
        recalled = states(4 * 3).reshape(4, 3, DIM)
        scores = torch.zeros(4, 3)
        assert torch.equal(bridge.inject(h, recalled, scores), h)

    def test_an_open_gate_changes_the_state(self):
        bridge = GatedResidualBridge(DIM)
        with torch.no_grad():
            bridge.gate.fill_(1.0)
            bridge.up_proj.weight.normal_(0.0, 0.1)
        h = states(4)
        recalled = states(12, seed=3).reshape(4, 3, DIM)
        out = bridge.inject(h, recalled, torch.zeros(4, 3))
        assert float((out - h).abs().max()) > 0

    def test_an_all_miss_recall_is_a_noop(self):
        # Softmax over all -inf is NaN, not zero, so a miss has to short out.
        bridge = GatedResidualBridge(DIM)
        with torch.no_grad():
            bridge.gate.fill_(1.0)
            bridge.up_proj.weight.normal_(0.0, 0.1)
        h = states(4)
        recalled = torch.zeros(4, 3, DIM)
        scores = torch.full((4, 3), float('-inf'))
        out = bridge.inject(h, recalled, scores)
        assert torch.equal(out, h)
        assert bool(torch.isfinite(out).all())

    def test_construction_consumes_no_rng(self):
        set_seed(11)
        before = torch.randn(4)
        set_seed(11)
        GatedResidualBridge(DIM)
        assert torch.equal(torch.randn(4), before)

    def test_projection_names_land_in_the_optimizer_projections_family(self):
        from odyssnet import ChaosGrad
        bridge = GatedResidualBridge(DIM)
        names = [n for n, _ in bridge.named_parameters()]
        assert any('_proj' in n for n in names)
        # `_proj` is what ChaosGrad's classifier keys on for decayed structure.
        model = core()
        model.add_module('vault_fusion', bridge)
        groups = {g['group_name'] for g in ChaosGrad.classify_params(model)}
        assert 'projections' in groups

    def test_bad_temperature_is_rejected(self):
        with pytest.raises(ValueError, match='temperature'):
            GatedResidualBridge(DIM, temperature=0.0)


class TestBridgeSelection:
    def test_auto_picks_attention_when_the_core_has_it(self):
        model = core(attn=2)
        assert isinstance(build_bridge('auto', DIM, attention=model.attn),
                          AttentionSegmentBridge)

    def test_auto_falls_back_to_gated(self):
        assert isinstance(build_bridge('auto', DIM, attention=None),
                          GatedResidualBridge)

    def test_attention_bridge_without_attention_raises(self):
        with pytest.raises(ValueError, match='attn_heads'):
            build_bridge('attention', DIM, attention=None)

    def test_unknown_strategy_is_rejected(self):
        with pytest.raises(ValueError, match="'auto', 'attention' or 'gated'"):
            build_bridge('telepathy', DIM)


class TestAttentionSegmentBridge:
    def test_segment_has_the_layout_attend_expects(self):
        model = core(attn=2)
        bridge = AttentionSegmentBridge(model.attn)
        recalled = states(8, seed=4).reshape(2, 4, DIM)
        keys, values, mask = bridge.segment(recalled)
        assert keys.shape == (2, model.attn.kv_heads, 4, model.attn.head_dim)
        assert values.shape == keys.shape
        assert mask is None

    def test_segment_masks_the_slots_a_recall_could_not_fill(self):
        model = core(attn=2)
        bridge = AttentionSegmentBridge(model.attn)
        recalled = states(8, seed=4).reshape(2, 4, DIM)
        scores = torch.zeros(2, 4)
        scores[:, 2:] = float('-inf')
        _k, _v, mask = bridge.segment(recalled, scores)
        # (B, 1, 1, L): broadcast over heads and the query's group axis.
        assert mask.shape == (2, 1, 1, 4)
        assert mask[:, 0, 0].tolist() == [[True, True, False, False]] * 2

    def test_empty_recall_yields_no_segment(self):
        model = core(attn=2)
        bridge = AttentionSegmentBridge(model.attn)
        assert bridge.segment(torch.zeros(2, 0, DIM)) is None

    def test_adds_no_parameters(self):
        model = core(attn=2)
        before = sum(p.numel() for p in model.parameters())
        AttentionSegmentBridge(model.attn)
        assert sum(p.numel() for p in model.parameters()) == before


class TestSeededSegment:
    def test_a_seeded_segment_is_attended(self):
        model = core(attn=2)
        h = states(2)
        model.attn.write(h)
        segments, _ = model.attn.cache_view()
        base = len(segments)
        bridge = AttentionSegmentBridge(model.attn)
        model.attn.seed_segment(bridge.segment(states(6, seed=2).reshape(2, 3, DIM)))
        segments, _ = model.attn.cache_view()
        assert len(segments) == base + 1

    def test_a_seeded_segment_is_never_folded_into_the_cache(self):
        # Folding it in would make a recall a cache entry, and then recall it
        # again next call — the memory would echo itself.
        model = core(attn=2)
        h = states(2)
        model.attn.write(h)
        before = model.attn.cache_len
        bridge = AttentionSegmentBridge(model.attn)
        model.attn.seed_segment(bridge.segment(states(6, seed=2).reshape(2, 3, DIM)))
        model.attn.detach_cache()
        assert model.attn.cache_len == before
        assert model.attn._extern is None

    def test_clearing_is_explicit(self):
        model = core(attn=2)
        bridge = AttentionSegmentBridge(model.attn)
        model.attn.seed_segment(bridge.segment(states(4, seed=1).reshape(2, 2, DIM)))
        model.attn.seed_segment(None)
        assert model.attn._extern is None

    def test_a_wrongly_shaped_segment_is_rejected(self):
        model = core(attn=2)
        with pytest.raises(ValueError, match='seeded segment must be'):
            model.attn.seed_segment((torch.zeros(2, 99, 3, 4),
                                     torch.zeros(2, 99, 3, 4)))

    def test_reset_clears_it(self):
        model = core(attn=2)
        bridge = AttentionSegmentBridge(model.attn)
        model.attn.seed_segment(bridge.segment(states(4, seed=1).reshape(2, 2, DIM)))
        model.attn.reset()
        assert model.attn._extern is None


# --------------------------------------------------------------------------- #
# Vault                                                                        #
# --------------------------------------------------------------------------- #

class TestStateVault:
    def test_construction_leaves_the_core_bit_identical(self):
        # The invariant the whole ablation rests on.
        a, b = core(attn=2), core(attn=2)
        vault = StateVault(dim=DIM, root=None, attention=b.attn)
        assert torch.equal(a.W, b.W)
        assert torch.equal(a.attn.q_proj.weight, b.attn.q_proj.weight)
        vault.close()

    def test_recall_on_an_empty_vault_is_a_clean_miss(self):
        vault = StateVault(dim=DIM, root=None, top_k=4)
        recalled, scores = vault.recall(states(3))
        assert recalled.shape == (3, 4, DIM)
        assert bool(torch.isinf(scores).all())
        vault.close()

    def test_commit_then_recall_returns_the_committed_state(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=2,
                           budget=TierBudget(dim=DIM, l1_slots=64, l2_slots=64))
        stored = states(8, seed=1)
        vault.commit(stored)
        recalled, scores = vault.recall(stored[:3])
        # Each query's own state is its nearest neighbour.
        assert torch.allclose(recalled[:, 0], stored[:3], atol=1e-5)
        assert float(scores[:, 0].min()) > 0.99
        vault.close()

    def test_novelty_gate_merges_a_revisit_and_writes_a_new_region(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), write_threshold=0.3,
                           budget=TierBudget(dim=DIM, l1_slots=64, l2_slots=64))
        anchors = states(4, seed=2)
        written, merged = vault.commit(anchors)
        assert (written, merged) == (4, 0)
        # A near-identical revisit is band three: counted as neither a write
        # nor a merge, because blurring the entry with a copy of itself buys
        # a dirty write-back for no information.
        written, merged = vault.commit(anchors + 0.01 * torch.randn(4, DIM))
        assert (written, merged) == (0, 0)
        # A different region does get stored.
        written, merged = vault.commit(states(4, seed=77))
        assert written > 0
        vault.close()

    def test_a_related_but_distinct_state_merges(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), write_threshold=0.3,
                           merge_threshold=0.02,
                           budget=TierBudget(dim=DIM, l1_slots=64, l2_slots=64))
        anchors = states(4, seed=2)
        vault.commit(anchors)
        # The band between merge_threshold and write_threshold is where a
        # merge lives, so the nudge is measured and the thresholds are set
        # around it — picking a perturbation scale and hoping every row lands
        # in the band makes the test a coin flip on the generator.
        nudged = anchors + 0.4 * states(4, seed=91)
        novelty = 1.0 - (vault.query_keys(anchors)
                         * vault.query_keys(nudged)).sum(-1)
        vault.merge_threshold = float(novelty.min()) * 0.5
        vault.write_threshold = float(novelty.max()) * 2.0
        written, merged = vault.commit(nudged)
        assert (written, merged) == (0, 4)
        vault.close()

    def test_a_merge_marks_the_slot_for_write_back(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), write_threshold=0.3,
                           merge_threshold=0.02,
                           budget=TierBudget(dim=DIM, l1_slots=64, l2_slots=64))
        anchors = states(2, seed=11)
        vault.commit(anchors)
        assert not bool(vault.store.l1.dirty.any())
        nudged = anchors + 0.4 * states(2, seed=12)
        novelty = 1.0 - (vault.query_keys(anchors)
                         * vault.query_keys(nudged)).sum(-1)
        vault.merge_threshold = float(novelty.min()) * 0.5
        vault.write_threshold = float(novelty.max()) * 2.0
        vault.commit(nudged)
        # Dirty is what carries the merged value to disk on eviction.
        assert int(vault.store.l1.dirty.sum()) == 2
        # And the merged key stays unit-norm, which is what lets a search be
        # one matmul with no per-query normalize.
        live = vault.store.l1.live()
        norms = vault.store.l1.keys[live].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        vault.close()

    def test_a_repeated_region_does_not_grow_the_store(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), write_threshold=0.3,
                           budget=TierBudget(dim=DIM, l1_slots=64, l2_slots=64))
        anchors = states(6, seed=3)
        for _ in range(10):
            vault.commit(anchors + 0.01 * torch.randn(6, DIM))
        assert vault.store.distinct == 6
        vault.close()

    def test_tag_filter_separates_domains(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=2,
                           budget=TierBudget(dim=DIM, l1_slots=64, l2_slots=64))
        a, b = states(4, seed=4), states(4, seed=5)
        vault.commit(a, tag=1)
        vault.commit(b, tag=2)
        recalled, scores = vault.recall(a[:2], tag=2)
        # Nothing from tag 1 may come back, so the best match is a tag-2 state.
        best = recalled[:, 0]
        assert float(torch.cdist(best, b).min(dim=1).values.max()) < 1e-4
        vault.close()

    def test_persistence_across_a_restart(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=2,
                           budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=8))
        stored = states(24, seed=6)
        vault.commit(stored)
        vault.flush()
        count = vault.store.l3.count
        vault.close()

        reopened = StateVault(dim=DIM, root=str(tmp_path), top_k=2,
                              budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=8))
        assert reopened.store.l3.count == count > 0
        recalled, scores = reopened.recall(stored[:2])
        assert float(scores[:, 0].min()) > 0.9
        reopened.close()

    def test_prefetch_is_consumed_by_a_matching_recall(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=4,
                           budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=64))
        stored = states(32, seed=7)
        vault.commit(stored)
        vault.flush()
        query = stored[:2]
        assert vault.prefetch_async(query) is not None
        vault.recall(query)
        assert vault.telemetry.prefetch_hits == 1
        vault.close()

    def test_a_zero_state_is_never_stored(self, tmp_path):
        # After reset_state() the core's h is all zeros. Committing it must not
        # write, merge or touch anything, or the vault fills with zero vectors.
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=4,
                           budget=TierBudget(dim=DIM, l1_slots=8, l2_slots=8))
        vault.commit(states(4, seed=3))
        before = vault.stats()['rows_written']
        assert vault.commit(torch.zeros(5, DIM)) == (0, 0)
        assert vault.stats()['rows_written'] == before
        assert vault.commit(torch.cat((torch.zeros(3, DIM), states(1, seed=21))))[0] == 1
        vault.close()

    def test_a_stale_prefetch_does_not_change_the_answer(self, tmp_path):
        # A prefetch is issued for a guessed query. Whatever it guessed, the
        # recall that follows must rank with its own key and return what a
        # recall without any prefetch would.
        def answer(prefetch_query, root):
            vault = StateVault(dim=DIM, root=str(root), top_k=4,
                               budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=64))
            vault.commit(states(64, seed=8))
            vault.flush()
            if prefetch_query is not None:
                vault.prefetch_async(prefetch_query)
            got = vault.recall(states(2, seed=11))
            vault.close()
            return got

        plain_v, plain_s = answer(None, tmp_path / "plain")
        for guess in (states(2, seed=11), states(2, seed=12), states(3, seed=13)):
            v, s = answer(guess, tmp_path / f"guess{guess.shape[0]}{float(guess[0, 0]):.3f}")
            assert torch.allclose(s, plain_s, atol=1e-6)
            assert torch.allclose(v, plain_v, atol=1e-6)

    def test_compaction_prunes_what_nothing_recalled(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path),
                           budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=4))
        vault.commit(states(32, seed=9))
        vault.flush()
        before = vault.store.l3.count
        dropped = vault.compact(min_hits=1, keep_recent=0)
        assert dropped > 0
        assert vault.store.l3.count == before - dropped
        vault.close()

    def test_compaction_moves_resident_rows_with_their_records(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=1, shard_capacity=8,
                           write_threshold=0.0, merge_threshold=0.0,
                           budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=4))
        x = states(40, seed=5)
        vault.commit(x)
        vault.recall(x[30:31])
        assert vault.compact(min_hits=1, keep_recent=0) > 0
        store, stride, homed = vault.store, vault.store.l3.shard_capacity, 0
        for slab in (store.l1, store.l2):
            live = np.flatnonzero(slab.home[:slab.high, 0] >= 0)
            home = slab.home[live]
            assert (home[:, 0] * stride + home[:, 1] < store.l3.count).all()
            assert np.array_equal(store.l3.meta_at(home)['uid'].astype(np.int64),
                                  slab.uid[torch.from_numpy(live)].cpu().numpy())
            homed += live.size
        assert homed
        vault.close()

    def test_keep_recent_spares_the_newest(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path),
                           budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=4))
        vault.commit(states(32, seed=10))
        vault.flush()
        vault.compact(min_hits=1, keep_recent=5)
        assert vault.store.l3.count >= 5
        vault.close()

    def test_a_capped_disk_tier_keeps_what_is_recalled(self, tmp_path):
        shard = HEADER_BYTES + 8 * (8 * 4 + DIM * 4 + META_BYTES)
        # Every commit is a new entry, so a hot state is never merged away.
        vault = StateVault(dim=DIM, root=str(tmp_path), top_k=1, shard_capacity=8,
                           write_threshold=0.0, merge_threshold=0.0,
                           budget=TierBudget(dim=DIM, l1_slots=4, l2_slots=4,
                                             l3_bytes=2 * shard))
        hot = states(2, seed=3)
        vault.commit(hot)
        for seed in range(20):
            vault.commit(states(4, seed=100 + seed))
            vault.recall(hot)
        assert vault.store.footprint()['l3_bytes'] <= 2 * shard
        assert vault.store.stats['dropped'] > 0
        recalled, _ = vault.recall(hot)
        assert torch.allclose(recalled[:, 0], hot, atol=1e-5)
        # Followed in place, the cold index is what a rebuild from disk gives.
        backend = vault.index.backend
        kept = backend.keys.clone(), backend.payload.clone()
        vault.index.refresh(force=True)
        assert torch.equal(kept[0], backend.keys) and torch.equal(kept[1], backend.payload)
        vault.close()

    def test_stats_carry_tiers_and_telemetry(self, tmp_path):
        vault = StateVault(dim=DIM, root=str(tmp_path))
        vault.commit(states(4))
        stats = vault.stats()
        for key in ('resident', 'footprint', 'merge_ratio', 'hit_rate_l1',
                    'rows_written'):
            assert key in stats
        vault.close()

    @pytest.mark.parametrize('bad,match', [
        ({'write_threshold': 3.0}, 'cosine distance'),
        ({'merge_alpha': 0.0}, 'merge_alpha'),
        ({'top_k': 0}, 'top_k'),
    ])
    def test_invalid_configuration_is_rejected(self, bad, match):
        with pytest.raises(ValueError, match=match):
            StateVault(dim=DIM, root=None, **bad)


class TestStatefulOdyssWrapper:
    def test_forward_matches_the_core_shapes(self, tmp_path):
        model = core(attn=2)
        vault = StateVault(dim=DIM, root=str(tmp_path), attention=model.attn,
                           top_k=2)
        wrapped = StatefulOdyssWrapper(model, vault)
        x = torch.randn(3, DIM)
        out, h = wrapped(x, steps=4)
        assert out.shape == (3, 4, DIM)
        assert h.shape == (3, DIM)
        assert bool(torch.isfinite(h).all())
        vault.close()

    def test_a_dimension_mismatch_is_rejected(self):
        model = core(attn=2, neurons=DIM)
        vault = StateVault(dim=DIM * 2, root=None)
        with pytest.raises(ValueError, match='neurons'):
            StatefulOdyssWrapper(model, vault)
        vault.close()

    def test_gradients_reach_the_core_through_a_recall(self, tmp_path):
        model = core(attn=2)
        vault = StateVault(dim=DIM, root=str(tmp_path), attention=model.attn,
                           top_k=2)
        wrapped = StatefulOdyssWrapper(model, vault)
        x = torch.randn(2, DIM)
        for _ in range(3):
            wrapped(x, steps=3)
        model.zero_grad()
        out, _ = wrapped(x, steps=3)
        out.pow(2).mean().backward()
        assert model.W.grad is not None and float(model.W.grad.norm()) > 0
        vault.close()

    def test_recall_and_commit_can_be_switched_off(self, tmp_path):
        model = core(attn=2)
        vault = StateVault(dim=DIM, root=str(tmp_path), attention=model.attn)
        wrapped = StatefulOdyssWrapper(model, vault, recall_on=False,
                                       commit_on=False)
        wrapped(torch.randn(2, DIM), steps=3)
        assert vault.stats()['rows_written'] == 0
        assert vault.telemetry.recalls == 0
        vault.close()

    def test_the_gated_path_runs_on_an_attention_free_core(self, tmp_path):
        model = core(attn=None)
        vault = StateVault(dim=DIM, root=str(tmp_path), bridge='gated', top_k=2)
        wrapped = StatefulOdyssWrapper(model, vault)
        out, h = wrapped(torch.randn(2, DIM), steps=3)
        assert bool(torch.isfinite(h).all())
        assert vault.bridge_kind == 'gated'
        vault.close()

    def test_the_vault_is_inert_at_construction(self, tmp_path):
        # Wrapping must not change what the core computes before anything is
        # stored, or the ablation's zero point is not the baseline.
        model = core(attn=2)
        vault = StateVault(dim=DIM, root=str(tmp_path), attention=model.attn)
        x = torch.randn(2, DIM)
        model.reset_state(2)
        plain, _ = model(x, steps=3)

        model_b = core(attn=2)
        vault_b = StateVault(dim=DIM, root=str(tmp_path / 'b'),
                             attention=model_b.attn)
        wrapped = StatefulOdyssWrapper(model_b, vault_b)
        model_b.reset_state(2)
        first, _ = wrapped(x, steps=3)
        assert torch.allclose(plain, first, atol=1e-6)
        vault.close()
        vault_b.close()
