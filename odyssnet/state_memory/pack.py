"""
A memory pack: what a run knows, in one directory that another run can check
and fold into its own.

    MemoryPack.write('pack/', table, hasher, vault=vault,
                     basis=MemoryPack.digest('cache/projector.npz'),
                     provenance={'teacher': 'Qwen/Qwen3.5-0.8B', 'tokens': 4_000_000})

    pack = MemoryPack.open('pack/')                 # every file against its SHA-256
    pack.merge_into(table, hasher, basis=mine)      # as they are, or translated
    vault.absorb(pack)

A row means something only under the hasher that addressed it, so a pack
refuses any other. Its value means something only in the basis it was
written in — a harvest's is its projector — so rows from another basis are
carried across by a `StateTranslator` before they are merged.
"""

import hashlib
import json
import os

import numpy as np
import torch

from .context import ContextHasher
from .knowledge import _NAMES, KnowledgeTable
from .translate import StateTranslator

_TABLE = ('table/manifest.json', 'table/rows.bin', 'table/counts.bin')
_STATES = ('states.bin', 'tags.bin')


class MemoryPack:
    """
    A frozen knowledge table and, optionally, a vault's states, with the
    hasher, basis and provenance needed to use them elsewhere.

    On disk: the table as `KnowledgeTable.export` writes it under `table/`,
    the states as raw rows in `states.bin` with their tags in `tags.bin`, and
    `pack.json`, which describes them and holds a SHA-256 of each file.
    """

    def __init__(self, root, manifest, table):
        if manifest['format'] != 1:
            raise ValueError(f"{root}: pack format {manifest['format']}, this build reads 1")
        self.root, self.manifest, self.table = root, manifest, table
        self.hasher = ContextHasher.from_config(manifest['hasher'])
        self.basis, self.provenance = manifest['basis'], manifest['provenance']

    @staticmethod
    def digest(path):
        """SHA-256 of a file as hex: what a pack checks each of its files by,
        and a basis name for the projector file a harvest went through."""
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 24), b''):
                h.update(block)
        return h.hexdigest()

    @classmethod
    def write(cls, root, table, hasher, basis=None, vault=None, provenance=None,
              dtype=torch.float16):
        """
        Pack `table`, which `hasher` addresses, and with `vault` its states,
        at `root`, both stored in `dtype`.

        `basis` names the space the rows live in, so a reader in the same one
        merges them as they are; `None` claims none. `provenance` is any JSON
        a reader should see: which teacher, which corpus, how many tokens.
        """
        if hasher.rows != table.rows:
            raise ValueError(f"hasher addresses {hasher.rows} rows, table has {table.rows}")
        out = table.export(os.path.join(root, 'table'), dtype=dtype)
        files, states = list(_TABLE), None
        if vault is not None:
            count = 0
            with open(os.path.join(root, 'states.bin'), 'wb') as fv, \
                    open(os.path.join(root, 'tags.bin'), 'wb') as ft:
                for values, tags in vault.states():
                    values.to(dtype).contiguous().view(torch.uint8).numpy().tofile(fv)
                    tags.to(torch.int32).numpy().tofile(ft)
                    count += len(values)
            files, states = files + list(_STATES), {'count': count, 'dim': vault.dim}
        manifest = {'format': 1, 'hasher': hasher.config(), 'rows': table.rows,
                    'dim': table.dim, 'dtype': _NAMES[dtype],
                    'filled': int((table.counts > 0).sum()), 'basis': basis,
                    'states': states, 'provenance': provenance or {},
                    'files': {f: cls.digest(os.path.join(root, f)) for f in files}}
        tmp = os.path.join(root, 'pack.json.tmp')
        with open(tmp, 'w') as f:
            json.dump(manifest, f, indent=1)
        os.replace(tmp, os.path.join(root, 'pack.json'))
        return cls(root, manifest, out)

    @classmethod
    def open(cls, root):
        """The pack at `root`, refused if any file differs from its checksum."""
        with open(os.path.join(root, 'pack.json')) as f:
            manifest = json.load(f)
        for name, want in manifest['files'].items():
            if cls.digest(os.path.join(root, name)) != want:
                raise ValueError(f"{root}: {name} does not match its checksum")
        return cls(root, manifest, KnowledgeTable.open(os.path.join(root, 'table'),
                                                       io_workers=0))

    def merge_into(self, table, hasher, basis=None, translator=None):
        """
        Fold the pack's rows into `table`, which `hasher` addresses. It must be
        the pack's own hasher: under another, a row is another context.

        The rows merge as they are when the pack is in `basis`, the receiving
        table's, or when no basis is given and `table` holds nothing yet.
        Otherwise `translator` carries them across, or one fitted on the rows
        both tables filled (`StateTranslator.between`), which is returned:
        its `.score` says how well it carries rows it was not fitted on.
        """
        if hasher.config() != self.hasher.config():
            raise ValueError(f"the pack is addressed by {self.hasher.config()}, "
                             f"not {hasher.config()}")
        direct = basis == self.basis if basis is not None else not table.counts.any()
        if translator is None and not direct:
            translator = StateTranslator.between(self.table, table)
        table.merge(self.table, translator=translator)
        return translator

    def states(self, chunk=1 << 16):
        """The packed states as `(values, tags)` host chunks, as
        `StateVault.states` yields them, so `vault.absorb(pack)` reads a pack."""
        s = self.manifest['states']
        if not s:
            return
        dtype = {v: k for k, v in _NAMES.items()}[self.manifest['dtype']]
        width = s['dim'] * torch.empty(0, dtype=dtype).element_size()
        with open(os.path.join(self.root, 'states.bin'), 'rb') as fv, \
                open(os.path.join(self.root, 'tags.bin'), 'rb') as ft:
            for at in range(0, s['count'], chunk):
                n = min(chunk, s['count'] - at)
                raw = torch.from_numpy(np.fromfile(fv, np.uint8, n * width))
                yield (raw.view(dtype).view(n, s['dim']).float(),
                       torch.from_numpy(np.fromfile(ft, np.int32, n)))
