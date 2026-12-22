"""
Tests for the tiered store, the shard format and the codecs.

CPU-only and seconds-long: the tiers are real but a `_Slab` on CPU is just a
tensor, and the shards are small files in `tmp_path`.
"""

import os

import numpy as np
import pytest
import torch

from odyssnet.state_memory import (FloatCodec, Int8AffineCodec,
                                   ShardedStateStore, StateShard, TierBudget,
                                   TieredStateStore, build_codec, codec_from_id)
from odyssnet.state_memory.shard import HEADER_BYTES, MAGIC, META_BYTES, META_DTYPE

DIM, KEY = 32, 8


def meta_for(rows, store):
    return {
        'uid': store.allocate_uids(rows),
        'hits': np.zeros(rows, np.uint32),
        'last_access': np.zeros(rows, np.uint32),
        'energy': np.ones(rows, np.float32),
        'tag': np.zeros(rows, np.uint32),
    }


def make_rows(rows, dim=DIM, key_dim=KEY, seed=0):
    g = torch.Generator().manual_seed(seed)
    states = torch.randn(rows, dim, generator=g)
    keys = torch.nn.functional.normalize(
        torch.randn(rows, key_dim, generator=g), dim=1)
    return states, keys


# --------------------------------------------------------------------------- #
# Codecs                                                                       #
# --------------------------------------------------------------------------- #

class TestCodecs:
    @pytest.mark.parametrize('name', ['fp32', 'fp16', 'bf16', 'int8'])
    def test_round_trip_preserves_direction(self, name):
        codec = build_codec(name)
        states, _ = make_rows(64)
        back = codec.decode(codec.encode(states), DIM)
        assert back.shape == states.shape
        cos = torch.nn.functional.cosine_similarity(states, back, dim=1)
        assert float(cos.min()) > 0.99

    def test_fp32_is_exact(self):
        codec = build_codec('fp32')
        states, _ = make_rows(16)
        assert torch.equal(codec.decode(codec.encode(states), DIM), states)

    def test_int8_is_denser_than_fp32(self):
        assert Int8AffineCodec().payload_bytes(DIM) < FloatCodec('fp32').payload_bytes(DIM)

    def test_int8_handles_a_constant_state(self):
        # Zero range would divide by zero without the scale clamp.
        codec = Int8AffineCodec()
        flat = torch.full((3, DIM), 2.5)
        back = codec.decode(codec.encode(flat), DIM)
        assert torch.allclose(back, flat, atol=1e-5)

    def test_codec_ids_are_distinct_and_resolvable(self):
        ids = {build_codec(n).codec_id for n in ('fp32', 'fp16', 'bf16', 'int8')}
        assert len(ids) == 4
        for codec_id in ids:
            assert codec_from_id(codec_id).codec_id == codec_id

    def test_unknown_codec_is_rejected(self):
        with pytest.raises(ValueError, match='unknown codec'):
            build_codec('fp8_imaginary')
        with pytest.raises(ValueError, match='unknown codec id'):
            codec_from_id(999)


# --------------------------------------------------------------------------- #
# Shards                                                                       #
# --------------------------------------------------------------------------- #

class TestStateShard:
    def test_header_is_self_describing(self, tmp_path):
        path = tmp_path / 's.ostate'
        StateShard(str(path), dim=DIM, key_dim=KEY, capacity=8).close()
        with open(path, 'rb') as fh:
            assert fh.read(8) == MAGIC

    def test_append_and_read_round_trip(self, tmp_path):
        shard = StateShard(str(tmp_path / 's.ostate'), dim=DIM, key_dim=KEY,
                           capacity=16)
        states, keys = make_rows(10)
        meta = {'uid': np.arange(10, dtype=np.uint64),
                'hits': np.zeros(10, np.uint32),
                'last_access': np.zeros(10, np.uint32),
                'energy': np.ones(10, np.float32),
                'tag': np.zeros(10, np.uint32)}
        slots = shard.append(states, keys, meta)
        assert slots.tolist() == list(range(10))
        assert shard.count == 10
        assert torch.allclose(shard.read(slots), states)
        shard.close()

    def test_append_past_capacity_raises(self, tmp_path):
        shard = StateShard(str(tmp_path / 's.ostate'), dim=DIM, key_dim=KEY,
                           capacity=4)
        states, keys = make_rows(5)
        with pytest.raises(ValueError, match='free slots'):
            shard.append(states, keys, {'uid': np.arange(5, dtype=np.uint64)})
        shard.close()

    def test_crc_detects_a_corrupted_payload(self, tmp_path):
        shard = StateShard(str(tmp_path / 's.ostate'), dim=DIM, key_dim=KEY,
                           capacity=4)
        states, keys = make_rows(2)
        shard.append(states, keys, {'uid': np.arange(2, dtype=np.uint64)})
        shard.read(np.array([0]), verify=True)          # clean
        shard._payload[0, 3] ^= 0xFF
        with pytest.raises(ValueError, match='CRC mismatch'):
            shard.read(np.array([0]), verify=True)
        shard.close()

    def test_torn_append_leaves_count_behind_the_junk(self, tmp_path):
        # The header's count is written last, so a payload written without it
        # is unreachable rather than readable as data.
        path = str(tmp_path / 's.ostate')
        shard = StateShard(path, dim=DIM, key_dim=KEY, capacity=16)
        states, keys = make_rows(4)
        shard.append(states, keys, {'uid': np.arange(4, dtype=np.uint64)})
        shard._payload[4:8] = 77
        shard.flush()
        shard.close()
        assert StateShard(path).count == 4

    def test_version_mismatch_is_rejected(self, tmp_path):
        path = str(tmp_path / 's.ostate')
        StateShard(path, dim=DIM, key_dim=KEY, capacity=4).close()
        with open(path, 'r+b') as fh:
            fh.seek(8)
            fh.write((99).to_bytes(2, 'little'))
        with pytest.raises(ValueError, match='shard version'):
            StateShard(path)

    def test_non_shard_file_is_rejected(self, tmp_path):
        path = tmp_path / 'not.ostate'
        path.write_bytes(b'x' * 256)
        with pytest.raises(ValueError, match='not an .ostate shard'):
            StateShard(str(path))

    def test_meta_record_is_exactly_32_bytes(self):
        # The layout arithmetic depends on it, so a field added without
        # resizing the record would silently misalign every later region.
        assert META_DTYPE.itemsize == 32

    def test_read_goes_through_a_gil_releasing_gather(self, tmp_path):
        # `numpy`'s fancy index holds the GIL for its whole duration, which
        # starves the Python loop that issues an OdyssNet step's kernels — a
        # measured 32.1 ms -> 36.8 ms regression when a worker used it. The
        # torch view is what keeps the prefetch from costing more than it
        # saves, so its presence is pinned here rather than left to a comment.
        shard = StateShard(str(tmp_path / 's.ostate'), dim=DIM, key_dim=KEY,
                           capacity=16)
        states, keys = make_rows(8)
        slots = shard.append(states, keys, {'uid': np.arange(8, dtype=np.uint64)})
        assert torch.is_tensor(shard._payload_t)
        # And it must agree with the numpy view bit for bit.
        through_numpy = shard.codec.decode(
            np.ascontiguousarray(shard._payload[slots]), DIM)
        assert torch.equal(shard.read(slots), through_numpy)
        shard.close()


class TestShardedStateStore:
    def test_spills_across_shards(self, tmp_path):
        store = ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY,
                                  shard_capacity=10)
        states, keys = make_rows(25)
        locations = store.append(states, keys, meta_for(25, store))
        assert len(store.shards) == 3
        assert store.count == 25
        assert torch.allclose(store.read(locations), states)
        store.close()

    def test_reopens_across_processes(self, tmp_path):
        store = ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY,
                                  shard_capacity=8)
        states, keys = make_rows(20)
        store.append(states, keys, meta_for(20, store))
        store.close()
        # A fresh object is what a second process gets; nothing is carried in
        # memory between them.
        reopened = ShardedStateStore(str(tmp_path))
        assert reopened.count == 20
        assert reopened.dim == DIM and reopened.key_dim == KEY
        back_keys, locations = reopened.keys_matrix()
        assert back_keys.shape == (20, KEY)
        assert torch.allclose(reopened.read(locations), states)
        reopened.close()

    def test_manifest_holds_basenames_only(self, tmp_path):
        # An absolute path makes the store unmovable and unreadable on another
        # OS, which is exactly what a portable shard must not be.
        import json
        store = ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY,
                                  shard_capacity=4)
        store.append(*make_rows(4), meta_for(4, store))
        store.close()
        manifest = json.loads((tmp_path / 'manifest.json').read_text())
        assert all(os.sep not in name and '/' not in name
                   for name in manifest['shards'])

    def test_dim_mismatch_on_reopen_raises(self, tmp_path):
        ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY).close()
        with pytest.raises(ValueError, match='holds dim'):
            ShardedStateStore(str(tmp_path), dim=DIM * 2, key_dim=KEY)

    def test_uids_continue_after_reopen(self, tmp_path):
        store = ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY)
        store.append(*make_rows(6), meta_for(6, store))
        store.close()
        reopened = ShardedStateStore(str(tmp_path))
        assert int(reopened.allocate_uids(1)[0]) > 6
        reopened.close()

    def test_compaction_keeps_selected_rows_exactly(self, tmp_path):
        store = ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY,
                                  shard_capacity=8)
        states, keys = make_rows(20)
        store.append(states, keys, meta_for(20, store))
        mask = np.zeros(20, bool)
        mask[::2] = True
        assert store.compact(mask) == 10
        assert store.count == 10
        _, locations = store.keys_matrix()
        assert torch.equal(store.read(locations), states[::2])
        store.close()

    def test_compaction_of_nothing_is_a_noop(self, tmp_path):
        store = ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY)
        store.append(*make_rows(5), meta_for(5, store))
        assert store.compact(np.ones(5, bool)) == 0
        assert store.count == 5
        store.close()

    def test_merge_blends_toward_the_new_state(self, tmp_path):
        store = ShardedStateStore(str(tmp_path), dim=DIM, key_dim=KEY)
        states, keys = make_rows(2)
        locations = store.append(states, keys, meta_for(2, store))
        fresh, fresh_key = make_rows(1, seed=9)
        blended = store.merge(locations[0], fresh[0], fresh_key[0], alpha=0.5)
        assert torch.allclose(blended, 0.5 * states[0] + 0.5 * fresh[0], atol=1e-6)
        store.close()


# --------------------------------------------------------------------------- #
# Tiers                                                                        #
# --------------------------------------------------------------------------- #

class TestTierBudget:
    def test_slot_count_follows_the_byte_ceiling(self):
        budget = TierBudget(dim=DIM, key_dim=KEY, l1_bytes=1 << 16)
        assert budget.l1_slots * budget.row_bytes <= (1 << 16)

    def test_explicit_slots_define_the_ceiling(self):
        budget = TierBudget(dim=DIM, key_dim=KEY, l1_slots=17)
        assert budget.l1_slots == 17
        assert budget.l1_bytes == 17 * budget.row_bytes

    def test_re_deriving_for_a_wider_key_keeps_the_byte_ceiling(self):
        budget = TierBudget(dim=DIM, l1_bytes=1 << 16).for_key_dim(KEY * 4)
        assert budget.l1_slots * budget.row_bytes <= (1 << 16)

    def test_re_deriving_preserves_an_explicit_slot_count(self):
        # A caller who asked for 8 slots gets 8, whatever the key width.
        budget = TierBudget(dim=DIM, l1_slots=8).for_key_dim(KEY * 4)
        assert budget.l1_slots == 8

    def test_dim_is_required(self):
        with pytest.raises(ValueError, match='needs the state width'):
            TierBudget()


class TestTieredStateStore:
    def test_allocation_respects_both_byte_ceilings(self, tmp_path):
        budget = TierBudget(dim=DIM, key_dim=KEY, l1_bytes=1 << 16,
                            l2_bytes=1 << 18)
        store = TieredStateStore(DIM, KEY, root=str(tmp_path), budget=budget)
        footprint = store.footprint()
        assert footprint['l1_bytes'] <= budget.l1_bytes
        assert footprint['l2_bytes'] <= budget.l2_bytes
        store.close()

    def test_insert_cascades_without_losing_a_state(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=8, l2_slots=16),
                                 shard_capacity=16)
        rows = 8 + 16 + 40
        store.insert(*make_rows(rows))
        resident = store.resident
        assert resident['l1'] <= 8 and resident['l2'] <= 16
        assert sum(resident.values()) == rows
        assert store.distinct == rows
        store.close()

    def test_a_read_only_workload_does_not_grow_the_store(self, tmp_path):
        # A promoted row is a copy of an L3 record, so counting it as a new
        # state would make reads look like writes.
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=8, l2_slots=16))
        store.insert(*make_rows(64))
        store.flush()
        before = store.distinct
        _, locations = store.l3.keys_matrix()
        for start in range(0, 48, 8):
            store.promote(locations[start:start + 8]).wait()
        assert store.distinct == before
        assert store.stats['writes'] == 64
        store.close()

    def test_a_reused_slot_does_not_inherit_a_home(self, tmp_path):
        # Otherwise a fresh insert landing on an evicted slot reads as already
        # persisted and is dropped instead of written to disk.
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=4, l2_slots=4))
        store.insert(*make_rows(8))
        store.flush()
        store.insert(*make_rows(4, seed=3))
        live = store.l1.live().cpu().numpy()
        assert (store.l1.home[live, 0] < 0).all()
        store.close()

    def test_a_batch_wider_than_l1_is_admitted_in_runs(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=4, l2_slots=8))
        uids = store.insert(*make_rows(30))
        assert len(uids) == 30
        assert len(set(uids.tolist())) == 30
        assert sum(store.resident.values()) == 30
        store.close()

    def test_eviction_keeps_the_hot_rows(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=None,
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=8, l2_slots=8))
        uids = store.insert(*make_rows(8))
        hot = torch.tensor([0, 1])
        for _ in range(20):
            store.l1.touch(hot, store.tick())
        store.insert(*make_rows(4, seed=5))
        survivors = store.l1.uid[store.l1.valid].tolist()
        assert uids[0].item() in survivors and uids[1].item() in survivors
        store.close()

    def test_without_l3_eviction_discards(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=None,
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=4, l2_slots=4))
        store.insert(*make_rows(20))
        assert sum(store.resident.values()) == 8
        assert store.stats['evictions_l2'] > 0
        store.close()

    def test_flush_then_reopen_finds_every_state(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=16, l2_slots=16),
                                 shard_capacity=32)
        states, keys = make_rows(40)
        store.insert(states, keys)
        store.flush()
        assert store.resident['l1'] == 0 and store.resident['l2'] == 0
        assert store.resident['l3'] == 40
        store.close()
        reopened = TieredStateStore(DIM, KEY, root=str(tmp_path))
        assert reopened.resident['l3'] == 40
        reopened.close()

    def test_promote_reads_the_stored_values_back(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=8, l2_slots=64))
        states, keys = make_rows(32)
        store.insert(states, keys)
        store.flush()
        _, locations = store.l3.keys_matrix()
        handle = store.promote(locations[:8])
        values = handle.wait()
        assert values.shape == (8, DIM)
        assert torch.allclose(values.cpu(), store.l3.read(locations[:8]), atol=1e-5)
        store.close()

    def test_promote_past_l2_capacity_cascades(self, tmp_path):
        # `B * k` rows is the natural width of one recall, so a request wider
        # than a small L2 runs in runs rather than being refused — the rule
        # `insert` and the demotions already follow.
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=4, l2_slots=4))
        values, keys = make_rows(20)
        store.insert(values, keys)
        store.flush()
        _, locations = store.l3.keys_matrix()
        got = store.promote(locations).wait()
        assert got.shape == (20, DIM)
        # Row order follows `locations`, so the caller never learns it arrived
        # in pieces.
        expected = store.l3.read(locations)
        assert torch.allclose(got.cpu(), expected, atol=1e-5)
        store.close()

    def test_async_promote_resolves_through_the_handle(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=8, l2_slots=64))
        store.insert(*make_rows(16))
        store.flush()
        _, locations = store.l3.keys_matrix()
        handle = store.promote(locations[:8], async_=True)
        assert handle.wait().shape == (8, DIM)
        assert handle.ready
        store.close()

    def test_empty_promote_returns_an_empty_handle(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path))
        handle = store.promote(np.zeros((0, 2), dtype=np.int64))
        assert handle.wait().shape == (0, DIM)
        store.close()

    def test_tags_reach_disk(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path),
                                 budget=TierBudget(dim=DIM, key_dim=KEY,
                                                   l1_slots=4, l2_slots=4))
        states, keys = make_rows(4)
        store.insert(states, keys, tags=torch.full((4,), 7, dtype=torch.int32))
        store.flush()
        assert set(store.l3.meta_matrix()['tag'].tolist()) == {7}
        store.close()

    def test_close_is_idempotent(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=str(tmp_path))
        store.close()
        store.close()

    def test_width_mismatch_is_rejected(self, tmp_path):
        store = TieredStateStore(DIM, KEY, root=None)
        with pytest.raises(ValueError, match='store dim'):
            store.insert(torch.zeros(2, DIM + 1), torch.zeros(2, KEY))
        store.close()


def shard_file(capacity):
    return HEADER_BYTES + capacity * (KEY * 4 + DIM * 4 + META_BYTES)


def capped(tmp_path, shards, capacity, l1=4, l2=4):
    return TieredStateStore(DIM, KEY, root=str(tmp_path), shard_capacity=capacity,
                            budget=TierBudget(dim=DIM, key_dim=KEY, l1_slots=l1, l2_slots=l2,
                                              l3_bytes=shards * shard_file(capacity)))


class TestCappedDiskTier:
    def test_the_disk_tier_stays_inside_its_bytes(self, tmp_path):
        store = capped(tmp_path, shards=2, capacity=8)
        store.insert(*make_rows(100))
        assert store.footprint()['l3_bytes'] <= 2 * shard_file(8)
        assert store.resident['l3'] == 16
        assert store.distinct == 4 + 4 + 16
        assert store.stats['dropped'] == 100 - store.distinct
        store.close()

    def test_a_full_disk_tier_drops_its_least_useful_records(self, tmp_path):
        store = capped(tmp_path, shards=2, capacity=8)
        store.insert(*make_rows(24))
        _, locations = store.l3.keys_matrix()
        for _ in range(5):
            store.l3.touch(locations[:4], store.tick())
        before = store.l3.meta_matrix()['uid'].tolist()
        hot = before[:4]
        values = store.l3.read(locations[:4])
        store.insert(*make_rows(12, seed=1))
        after = set(store.l3.meta_matrix()['uid'].tolist())
        assert set(hot) <= after and after.isdisjoint(before[4:])
        # Overwrites around them left the hot records as they were.
        assert torch.equal(store.l3.read(locations[:4]), values)
        store.close()

    def test_a_reopened_store_still_overwrites(self, tmp_path):
        store = capped(tmp_path, shards=1, capacity=8)
        store.insert(*make_rows(16))
        store.flush()
        store.close()
        store = capped(tmp_path, shards=1, capacity=8)
        # The first four spill to disk, over records from the last session.
        uids = store.insert(*make_rows(12, seed=2))
        assert set(uids[:4].tolist()) <= set(store.l3.meta_matrix()['uid'].tolist())
        store.close()

    def test_a_record_overwritten_after_its_read_is_not_admitted(self, tmp_path):
        store = capped(tmp_path, shards=1, capacity=4)
        store.insert(*make_rows(12))
        _, locations = store.l3.keys_matrix()
        handle = store.promote(locations[:1])
        values = handle.wait()
        other, other_key = make_rows(1, seed=9)
        store.l3.replace(locations[:1], other, other_key, meta_for(1, store.l3))
        store.admit(values, handle.keys, locations[:1], meta=handle.meta)
        # Admitted, it would claim a home that holds another state now.
        assert not store.resident_homes().size
        assert int(handle.meta['uid'][0]) not in store.l1.uid[store.l1.live()].tolist()
        store.close()

    def test_a_record_being_admitted_is_not_dropped_to_make_room(self, tmp_path):
        # Admitting it displaces a row down to disk, and the only record there
        # to overwrite is the one coming up.
        store = capped(tmp_path, shards=1, capacity=1, l1=1, l2=1)
        states, keys = make_rows(3)
        store.insert(states, keys)
        location = np.zeros((1, 2), dtype=np.int64)
        handle = store.promote(location)
        uid = int(handle.meta['uid'][0])
        store.admit(handle.wait(), handle.keys, location, meta=handle.meta)
        assert int(store.l3.meta_at(location)['uid'][0]) == uid
        assert torch.equal(store.l3.read(location), states[:1])
        assert store.l1.uid[store.l1.live()].tolist() == [uid]
        assert store.stats['dropped'] == 1
        store.close()
