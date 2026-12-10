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

See `docs/STATE_VAULT.md` for the state contract, the `.ostate` shard layout
and what the machinery does and does not claim.
"""

from .bridge import (AttentionSegmentBridge, BridgeStrategy,
                     GatedResidualBridge, build_bridge)
from .codec import (FloatCodec, Int8AffineCodec, StateCodec, build_codec,
                    codec_from_id)
from .index import ExactCosineIndex, IndexBackend, StateIndex, StateRouter
from .shard import ColdStore, ShardedStateStore, StateShard
from .telemetry import OverlapTimer, VaultTelemetry
from .tiers import TierBudget, TieredStateStore, TransferHandle
from .vault import StatefulOdyssWrapper, StateVault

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
]
