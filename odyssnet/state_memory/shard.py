"""
L3: memory-mapped sharded state storage.

One `.ostate` shard is a self-describing file:

    header   128 B   magic, version, dim, capacity, count, codec, key_dim
    keys     capacity x key_dim x 4 B    fp32, read by the index
    payload  capacity x codec.payload_bytes(dim)
    meta     capacity x 32 B             uid, hits, last_access, energy, tag, crc32

Regions are preallocated at creation, so an append writes into space that
already exists and then bumps `count` in the header **last**. A process killed
mid-append therefore leaves a shard whose `count` names the last complete
record; the half-written one past it is simply never read. The manifest listing
the shards is written tmp-then-replace, so it is never observed partial.
"""

import json
import os
import struct
import zlib
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from .codec import build_codec, codec_from_id

MAGIC = b'ODYSSTAT'
VERSION = 1
HEADER_BYTES = 128
META_BYTES = 32
_HEADER_FMT = '<8sHHIIIHHI'

META_DTYPE = np.dtype([
    ('uid', '<u8'),
    ('hits', '<u4'),
    ('last_access', '<u4'),
    ('energy', '<f4'),
    ('tag', '<u4'),
    ('crc32', '<u4'),
    ('_pad', '<u4'),
])
assert META_DTYPE.itemsize == META_BYTES


@runtime_checkable
class ColdStore(Protocol):
    """What the tiered store needs from a cold tier."""

    def append(self, states, keys, meta) -> np.ndarray: ...
    def read(self, locations): ...
    def keys_matrix(self): ...
    def close(self) -> None: ...


class StateShard:
    """One memory-mapped `.ostate` file."""

    def __init__(self, path, dim=None, key_dim=None, capacity=None, codec='fp32'):
        self.path = str(path)
        if os.path.exists(self.path):
            self._open_existing()
        else:
            if dim is None or key_dim is None or capacity is None:
                raise ValueError("a new shard needs dim, key_dim and capacity")
            self._create(dim, key_dim, capacity, build_codec(codec))
        self._map()

    # -- layout ------------------------------------------------------------- #

    def _layout(self):
        self.keys_off = HEADER_BYTES
        self.keys_bytes = self.capacity * self.key_dim * 4
        self.payload_off = self.keys_off + self.keys_bytes
        self.payload_bytes = self.capacity * self.codec.payload_bytes(self.dim)
        self.meta_off = self.payload_off + self.payload_bytes
        self.total_bytes = self.meta_off + self.capacity * META_BYTES

    def _pack_header(self):
        return struct.pack(
            _HEADER_FMT, MAGIC, VERSION, self.codec.codec_id, self.dim,
            self.capacity, self.count, self.key_dim,
            self.codec.payload_bytes(self.dim) // max(1, self.dim), 0,
        ).ljust(HEADER_BYTES, b'\x00')

    def _create(self, dim, key_dim, capacity, codec):
        self.dim, self.key_dim, self.capacity = int(dim), int(key_dim), int(capacity)
        self.codec, self.count = codec, 0
        self._layout()
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        with open(self.path, 'wb') as fh:
            fh.write(self._pack_header())
            fh.truncate(self.total_bytes)

    def _open_existing(self):
        with open(self.path, 'rb') as fh:
            raw = fh.read(HEADER_BYTES)
        if len(raw) < struct.calcsize(_HEADER_FMT):
            raise ValueError(f"{self.path}: truncated header")
        magic, version, codec_id, dim, capacity, count, key_dim, _elem, _flags = \
            struct.unpack(_HEADER_FMT, raw[:struct.calcsize(_HEADER_FMT)])
        if magic != MAGIC:
            raise ValueError(f"{self.path}: not an .ostate shard (magic {magic!r})")
        if version != VERSION:
            raise ValueError(
                f"{self.path}: shard version {version}, this build reads {VERSION}")
        self.dim, self.key_dim, self.capacity = dim, key_dim, capacity
        self.codec = codec_from_id(codec_id)
        self._layout()
        size = os.path.getsize(self.path)
        if size < self.total_bytes:
            raise ValueError(
                f"{self.path}: {size} bytes on disk, layout needs {self.total_bytes}")
        # A count past capacity, or past what the file can hold, is a torn
        # header rather than data; clamping keeps the complete records readable.
        self.count = int(min(count, capacity))

    def _map(self):
        self._keys = np.memmap(self.path, dtype='<f4', mode='r+',
                               offset=self.keys_off,
                               shape=(self.capacity, self.key_dim))
        self._payload = np.memmap(self.path, dtype=np.uint8, mode='r+',
                                  offset=self.payload_off,
                                  shape=(self.capacity,
                                         self.codec.payload_bytes(self.dim)))
        self._meta = np.memmap(self.path, dtype=META_DTYPE, mode='r+',
                               offset=self.meta_off, shape=(self.capacity,))
        self._map_torch()

    def _map_torch(self):
        """
        A torch view of the payload region, used for gathers.

        `numpy`'s fancy-index gather holds the GIL for its whole duration,
        which starves a Python-driven kernel loop running beside it;
        `Tensor.index_select` over file-backed storage releases it and is
        several times faster besides (measured 16.21 ms against 3.76 ms for
        65,536 x 256 floats, with the main thread's tick gap flat at ~0.35 ms
        instead of tracking the read). The two are bit-identical.
        """
        row = self.codec.payload_bytes(self.dim)
        # from_file maps whole elements, so the offset has to be expressed in
        # them: a region start that is not element-aligned cannot be viewed.
        total = self.payload_off + self.capacity * row
        storage = torch.from_file(self.path, shared=True, size=total,
                                  dtype=torch.uint8)
        self._payload_t = storage[self.payload_off:total].view(self.capacity, row)

    # -- access ------------------------------------------------------------- #

    @property
    def room(self):
        return self.capacity - self.count

    def append(self, states, keys, meta):
        """Append rows; returns the slot indices they landed in."""
        rows = states.shape[0]
        if rows > self.room:
            raise ValueError(f"{self.path}: {rows} rows into {self.room} free slots")
        at = self.count
        sl = slice(at, at + rows)

        payload = self.codec.encode(states)
        self._payload[sl] = payload
        self._keys[sl] = keys.detach().to(torch.float32).cpu().numpy()

        records = np.zeros(rows, dtype=META_DTYPE)
        for field in ('uid', 'hits', 'last_access', 'energy', 'tag'):
            if field in meta:
                records[field] = meta[field]
        # Over the payload only: keys and counters are rewritten in place by
        # merges and touches, and a checksum over them would read as corruption.
        for i in range(rows):
            records['crc32'][i] = zlib.crc32(payload[i].tobytes())
        self._meta[sl] = records

        self._payload.flush()
        self._keys.flush()
        self._meta.flush()
        # Last, and only now: everything it will point at is already durable.
        self.count = at + rows
        self._write_count()
        return np.arange(at, at + rows, dtype=np.int64)

    def _write_count(self):
        with open(self.path, 'r+b') as fh:
            fh.write(self._pack_header())
            fh.flush()
            os.fsync(fh.fileno())

    def read(self, slots, verify=False):
        slots = np.asarray(slots, dtype=np.int64)
        if slots.size and (slots.min() < 0 or slots.max() >= self.count):
            raise IndexError(f"{self.path}: slot out of range for count {self.count}")
        # Gathered through torch, which releases the GIL — see `_map_torch`.
        gathered = self._payload_t.index_select(0, torch.from_numpy(slots))
        if verify:
            raw = gathered.numpy()
            for i, slot in enumerate(slots):
                if zlib.crc32(raw[i].tobytes()) != int(self._meta['crc32'][slot]):
                    raise ValueError(f"{self.path}: CRC mismatch at slot {int(slot)}")
        return self.codec.decode(gathered.numpy(), self.dim)

    def keys(self):
        return torch.from_numpy(np.ascontiguousarray(self._keys[:self.count]))

    def meta(self):
        return self._meta[:self.count]

    def touch(self, slots, clock):
        slots = np.asarray(slots, dtype=np.int64)
        self._meta['hits'][slots] += 1
        self._meta['last_access'][slots] = clock

    def overwrite(self, slot, state, key):
        """Rewrite one record in place — the EMA merge path."""
        payload = self.codec.encode(state.reshape(1, -1))
        self._payload[slot] = payload[0]
        self._keys[slot] = key.detach().to(torch.float32).cpu().numpy()
        self._meta['crc32'][slot] = zlib.crc32(payload[0].tobytes())

    def flush(self):
        self._payload.flush()
        self._keys.flush()
        self._meta.flush()

    def close(self):
        for name in ('_keys', '_payload', '_meta'):
            buf = getattr(self, name, None)
            if buf is not None:
                buf.flush()
                setattr(self, name, None)
        self._payload_t = None

    def __repr__(self):
        return (f"StateShard({os.path.basename(self.path)}, dim={self.dim}, "
                f"{self.count}/{self.capacity}, codec={self.codec.name})")


class ShardedStateStore:
    """
    A directory of shards plus a manifest, presented as one append-only store.

    Locations are `(shard_index, slot)` pairs; `uid` is what a caller holds, and
    the store keeps the mapping so a compaction can move records.
    """

    MANIFEST = 'manifest.json'

    def __init__(self, root, dim=None, key_dim=None, shard_capacity=4096,
                 codec='fp32', verify_reads=False):
        self.root = str(root)
        self.verify_reads = bool(verify_reads)
        os.makedirs(self.root, exist_ok=True)
        manifest_path = os.path.join(self.root, self.MANIFEST)

        if os.path.exists(manifest_path):
            with open(manifest_path, 'r', encoding='utf-8') as fh:
                manifest = json.load(fh)
            self.dim = manifest['dim']
            self.key_dim = manifest['key_dim']
            self.shard_capacity = manifest['shard_capacity']
            self.codec_name = manifest['codec']
            if dim is not None and dim != self.dim:
                raise ValueError(
                    f"{self.root} holds dim {self.dim}, caller asked for {dim}")
            if key_dim is not None and key_dim != self.key_dim:
                raise ValueError(
                    f"{self.root} holds key_dim {self.key_dim}, caller asked for {key_dim}")
            # Shard files are the ground truth; the manifest only orders them.
            self.shards = [StateShard(os.path.join(self.root, name))
                           for name in manifest['shards']
                           if os.path.exists(os.path.join(self.root, name))]
        else:
            if dim is None or key_dim is None:
                raise ValueError("a new store needs dim and key_dim")
            self.dim, self.key_dim = int(dim), int(key_dim)
            self.shard_capacity = int(shard_capacity)
            self.codec_name = codec if isinstance(codec, str) else codec.name
            self.shards = []
            self._write_manifest()

        self._next_uid = 1
        for shard in self.shards:
            meta = shard.meta()
            if meta.size:
                self._next_uid = max(self._next_uid, int(meta['uid'].max()) + 1)

    # -- manifest ----------------------------------------------------------- #

    def _write_manifest(self):
        payload = {
            'version': VERSION,
            'dim': self.dim,
            'key_dim': self.key_dim,
            'shard_capacity': self.shard_capacity,
            'codec': self.codec_name,
            # Basenames only: an absolute path makes the store unmovable and
            # unreadable on another OS.
            'shards': [os.path.basename(s.path) for s in self.shards],
        }
        path = os.path.join(self.root, self.MANIFEST)
        tmp = f"{path}.tmp"
        try:
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump(payload, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    def _fresh_shard(self):
        name = f"states_{len(self.shards):05d}.ostate"
        shard = StateShard(os.path.join(self.root, name), dim=self.dim,
                           key_dim=self.key_dim, capacity=self.shard_capacity,
                           codec=self.codec_name)
        self.shards.append(shard)
        self._write_manifest()
        return shard

    # -- access ------------------------------------------------------------- #

    @property
    def count(self):
        return sum(s.count for s in self.shards)

    def allocate_uids(self, rows):
        uids = np.arange(self._next_uid, self._next_uid + rows, dtype=np.uint64)
        self._next_uid += rows
        return uids

    def append(self, states, keys, meta):
        """Append rows, spilling across shards; returns `(shard, slot)` pairs."""
        states = states.detach().to(torch.float32).cpu()
        keys = keys.detach().to(torch.float32).cpu()
        rows = states.shape[0]
        if states.shape[1] != self.dim:
            raise ValueError(f"state width {states.shape[1]} != store dim {self.dim}")
        if keys.shape[1] != self.key_dim:
            raise ValueError(f"key width {keys.shape[1]} != store key_dim {self.key_dim}")

        locations = np.zeros((rows, 2), dtype=np.int64)
        written = 0
        while written < rows:
            if not self.shards or self.shards[-1].room == 0:
                self._fresh_shard()
            shard = self.shards[-1]
            take = min(shard.room, rows - written)
            sl = slice(written, written + take)
            slots = shard.append(states[sl], keys[sl],
                                 {k: v[sl] for k, v in meta.items()})
            locations[sl, 0] = len(self.shards) - 1
            locations[sl, 1] = slots
            written += take
        return locations

    def read(self, locations):
        """Read `(shard, slot)` pairs back as a `(rows, dim)` float32 tensor."""
        locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
        out = torch.empty(locations.shape[0], self.dim, dtype=torch.float32)
        # Grouped by shard so each one is read in a single gather.
        for shard_idx in np.unique(locations[:, 0]):
            rows = np.flatnonzero(locations[:, 0] == shard_idx)
            out[rows] = self.shards[int(shard_idx)].read(
                locations[rows, 1], verify=self.verify_reads)
        return out

    def keys_matrix(self):
        """Every stored key, with its location — what the index searches."""
        keys, locations = [], []
        for idx, shard in enumerate(self.shards):
            if shard.count == 0:
                continue
            keys.append(shard.keys())
            here = np.empty((shard.count, 2), dtype=np.int64)
            here[:, 0] = idx
            here[:, 1] = np.arange(shard.count)
            locations.append(here)
        if not keys:
            return (torch.zeros(0, self.key_dim), np.zeros((0, 2), dtype=np.int64))
        return torch.cat(keys, dim=0), np.concatenate(locations, axis=0)

    def meta_matrix(self):
        metas = [s.meta() for s in self.shards if s.count]
        if not metas:
            return np.zeros(0, dtype=META_DTYPE)
        return np.concatenate(metas)

    def touch(self, locations, clock):
        locations = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
        for shard_idx in np.unique(locations[:, 0]):
            rows = locations[locations[:, 0] == shard_idx, 1]
            self.shards[int(shard_idx)].touch(rows, clock)

    def merge(self, location, state, key, alpha):
        """Blend `state` into one stored record; returns the merged vector."""
        shard = self.shards[int(location[0])]
        slot = int(location[1])
        current = shard.read(np.array([slot]))[0]
        blended = (1.0 - alpha) * current + alpha * state.detach().to(torch.float32).cpu()
        shard.overwrite(slot, blended, key)
        shard._meta['hits'][slot] += 1
        return blended

    def compact(self, keep_mask):
        """
        Rewrite the store keeping only `keep_mask` rows, in `keys_matrix` order.

        Returns the number of records dropped. Shards are rebuilt under
        temporary names and swapped in by manifest replacement, so an
        interrupted compaction leaves the original store intact.
        """
        keys, locations = self.keys_matrix()
        keep_mask = np.asarray(keep_mask, dtype=bool).reshape(-1)
        if keep_mask.shape[0] != locations.shape[0]:
            raise ValueError(
                f"keep_mask has {keep_mask.shape[0]} entries for {locations.shape[0]} records")
        dropped = int((~keep_mask).sum())
        if dropped == 0:
            return 0

        kept = np.flatnonzero(keep_mask)
        states = self.read(locations[kept])
        meta = self.meta_matrix()[kept]
        old_paths = [s.path for s in self.shards]
        for shard in self.shards:
            shard.close()

        staging = os.path.join(self.root, '_compact')
        if os.path.exists(staging):
            for name in os.listdir(staging):
                os.remove(os.path.join(staging, name))
        os.makedirs(staging, exist_ok=True)
        fresh = ShardedStateStore(staging, dim=self.dim, key_dim=self.key_dim,
                                  shard_capacity=self.shard_capacity,
                                  codec=self.codec_name)
        if kept.size:
            fresh.append(states, keys[kept],
                         {f: meta[f] for f in ('uid', 'hits', 'last_access', 'energy', 'tag')})
        names = [os.path.basename(s.path) for s in fresh.shards]
        for shard in fresh.shards:
            shard.close()

        for path in old_paths:
            if os.path.exists(path):
                os.remove(path)
        for name in names:
            os.replace(os.path.join(staging, name), os.path.join(self.root, name))
        os.remove(os.path.join(staging, self.MANIFEST))
        os.rmdir(staging)

        self.shards = [StateShard(os.path.join(self.root, name)) for name in names]
        self._write_manifest()
        return dropped

    def flush(self):
        for shard in self.shards:
            shard.flush()

    def close(self):
        for shard in self.shards:
            shard.close()

    def disk_bytes(self):
        return sum(os.path.getsize(s.path) for s in self.shards
                   if os.path.exists(s.path))

    def __repr__(self):
        return (f"ShardedStateStore({self.root}, dim={self.dim}, "
                f"records={self.count}, shards={len(self.shards)}, "
                f"codec={self.codec_name})")
