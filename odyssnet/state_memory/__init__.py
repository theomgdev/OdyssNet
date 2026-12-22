"""
StateVault: hierarchical tiered state memory for OdyssNet.

Decouples reasoning from knowledge storage. The core stays compact; an
external, addressable, dynamically evolving store holds state vectors across
VRAM (L1), pinned host RAM (L2) and memory-mapped NVMe shards (L3), with
content-addressable retrieval, surprise-gated consolidation and an
asynchronous prefetch for callers that know their next query.

    from odyssnet import OdyssNet
    from odyssnet.state_memory import StateVault, StatefulOdyssWrapper

    model = OdyssNet(num_neurons=256, input_ids=[0], output_ids=[255],
                     attn_heads=4, device='cuda')
    vault = StateVault(dim=model.num_neurons, root='vault/',
                       attention=model.attn, device='cuda')
    stateful = StatefulOdyssWrapper(model, vault)

    out, h = stateful(x, steps=32)     # recall -> step -> commit

Knowledge tables are the other half: rows addressed by a hash of the last few
tokens rather than by content, so a chunk's rows are known before it runs and
are fetched from RAM or disk while the previous chunk computes. They are where
distillation puts a teacher's knowledge (`odyssnet.distill`).

    table = KnowledgeTable(rows=1 << 24, dim=64, root='know/',
                           **plan_memory(1 << 24, 64, 'cuda', 'know/').table_kwargs())
    model = KnowledgeOdyssWrapper(core, table, ContextHasher(table.rows))

Both at once share one budget: `plan_memory(..., vault_dim=core.num_neurons)`
sizes the table and the vault together, `StatefulOdyssWrapper(model, vault)`
wraps the knowledge wrapper, and `rebalance(table, vault)` moves bytes to
whichever reads more per byte.

What a run knows travels as a `MemoryPack`: the table, the vault's states and
the hasher and basis they were written under, each file checksummed, so
another run can check it and fold it in (`pack.merge_into`, `vault.absorb`).

See `docs/STATE_VAULT.md` and `docs/KNOWLEDGE.md` for the state contract, the `.ostate` shard layout
and what the machinery does and does not claim.
"""

from .context import ContextHasher
from .knowledge import (KnowledgeBatch, KnowledgeOdyssWrapper, KnowledgeReader,
                        KnowledgeTable, knowledge_of)
from .pack import MemoryPack
from .planner import (MemoryPlan, budget_bytes, parse_bytes, plan_memory,
                      probe_hardware, rebalance, share_of)
from .bridge import (AttentionSegmentBridge, BridgeStrategy,
                     GatedResidualBridge, build_bridge)
from .codec import (FloatCodec, Int8AffineCodec, StateCodec, build_codec,
                    codec_from_id)
from .index import ExactCosineIndex, IndexBackend, StateIndex, StateRouter
from .shard import ColdStore, ShardedStateStore, StateShard
from .telemetry import OverlapTimer, VaultTelemetry
from .tiers import TierBudget, TieredStateStore, TransferHandle
from .translate import StateTranslator
from .vault import StatefulOdyssWrapper, StateVault, stateful_of
from .reading import read_tokens

__all__ = [
    'StateVault',
    'StatefulOdyssWrapper',
    'TieredStateStore',
    'TierBudget',
    'TransferHandle',
    'StateIndex',
    'StateRouter',
    'ExactCosineIndex',
    'IndexBackend',
    'ShardedStateStore',
    'StateShard',
    'ColdStore',
    'GatedResidualBridge',
    'AttentionSegmentBridge',
    'BridgeStrategy',
    'build_bridge',
    'StateCodec',
    'FloatCodec',
    'Int8AffineCodec',
    'build_codec',
    'codec_from_id',
    'VaultTelemetry',
    'OverlapTimer',
    'ContextHasher',
    'KnowledgeTable',
    'KnowledgeBatch',
    'KnowledgeReader',
    'KnowledgeOdyssWrapper',
    'plan_memory',
    'MemoryPlan',
    'probe_hardware',
    'rebalance',
    'parse_bytes',
    'share_of',
    'budget_bytes',
    'knowledge_of',
    'stateful_of',
    'read_tokens',
    'StateTranslator',
    'MemoryPack',
]
