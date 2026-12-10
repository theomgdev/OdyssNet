"""
The bridge between stored states and the core's live dynamics.

Two strategies, picked by what the model already has.

`attention` is the one worth reading for. `TemporalAttention.attend` already
takes `segments` — a tuple of `(K, V)` pairs joined at the *scores* under one
exact softmax, with keys never copied and order carrying no information. So
recalled states enter as one more segment and need no new fusion mathematics
and no new parameters at all. Two details follow from the geometry: recalled
entries get **no RoPE**, because their absolute positions are meaningless once
content addressing has replaced positional addressing, and they go through the
same `k_proj`/`v_proj` as any other entry, so the branch's learned geometry
applies to recalled and recent states alike.

`gated` is for a core with `attn_heads=None`: a resonance-weighted read through
a low-rank projection and a per-neuron gate. The gate is zero-initialized and
the module draws no RNG, so a vault-on and a vault-off model at the same seed
share a core — the same invariant `o_proj` and `hebb_norm` carry, for the same
reason: an ablation has to have one variable.
"""

import math
from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn


@runtime_checkable
class BridgeStrategy(Protocol):
    """How recalled states reach the live state."""

    def inject(self, state: torch.Tensor, recalled: torch.Tensor,
               scores: torch.Tensor) -> torch.Tensor: ...


class GatedResidualBridge(nn.Module):
    """
    Resonance-weighted recall through a low-rank projection and a gate.

        r  = Σ_i softmax(scores/τ)_i · recalled_i
        h' = h + g ⊙ U(V(r))

    Args:
        dim (int): State width.
        rank (int): Width of the bottleneck. Defaults to `max(4, dim // 16)`,
            so the bridge stays small against the core it feeds.
        temperature (float): Softmax temperature over resonance scores. Lower
            is sharper; 1.0 reads the whole neighbourhood.
        device: Where the parameters live.
    """

    def __init__(self, dim, rank=None, temperature=1.0, device=None):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank) if rank is not None else max(4, self.dim // 16)
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")

        # `nn.Linear` draws a Kaiming init we immediately overwrite, so the
        # generator is restored to where it stood: without this a vault-on and
        # a vault-off model at one seed get different cores, and every later
        # ablation has two variables instead of one.
        rng_state = torch.get_rng_state()
        self.down_proj = nn.Linear(self.dim, self.rank, bias=False, device=device)
        self.up_proj = nn.Linear(self.rank, self.dim, bias=False, device=device)
        self.gate = nn.Parameter(torch.zeros(self.dim, device=device))
        with torch.no_grad():
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.down_proj.weight)
            width = min(self.rank, self.dim)
            self.down_proj.weight[:width, :width] = torch.eye(width, device=device)
        torch.set_rng_state(rng_state)

    def inject(self, state, recalled, scores):
        """
        `state` is `(B, N)`; `recalled` is `(B, k, N)`; `scores` is `(B, k)`.

        An all-empty row (every score masked to -inf) contributes nothing, so a
        miss is a no-op rather than a NaN.
        """
        if recalled.numel() == 0:
            return state
        valid = torch.isfinite(scores)
        if not bool(valid.any()):
            return state
        weights = torch.softmax(
            scores.masked_fill(~valid, float('-inf')) / self.temperature, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        resonance = torch.einsum('bk,bkn->bn', weights.to(recalled.dtype), recalled)
        delta = self.up_proj(self.down_proj(resonance))
        return state + torch.tanh(self.gate) * delta.to(state.dtype)

    def extra_repr(self):
        return f"dim={self.dim}, rank={self.rank}, temperature={self.temperature}"


class AttentionSegmentBridge:
    """
    Recalled states as one more attention segment.

    Adds no parameters: the keys and values are built by the attention
    module's own `k_proj`/`v_proj`, and the scores join the recent cache's
    under one softmax. RoPE is deliberately skipped — see the module docstring.
    """

    def __init__(self, attention):
        if attention is None:
            raise ValueError(
                "the attention bridge needs a model built with attn_heads set")
        self.attn = attention

    def segment(self, recalled):
        """
        `(B, k, N)` recalled states -> one `(K, V)` segment.

        Returns None for an empty recall, which `attend` already treats as a
        cache with nothing in it.
        """
        if recalled.numel() == 0:
            return None
        b, k, n = recalled.shape
        flat = recalled.reshape(b * k, n).float()
        with torch.amp.autocast(device_type=flat.device.type, enabled=False):
            keys = self.attn.k_proj(flat).view(b, k, self.attn.kv_heads,
                                               self.attn.head_dim)
            values = self.attn.v_proj(flat).view(b, k, self.attn.kv_heads,
                                                 self.attn.head_dim)
            if self.attn.k_norm is not None:
                keys = self.attn.k_norm(keys)
        # `(B, H_kv, k, D)`, the layout `attend` expects of a segment.
        return (keys.permute(0, 2, 1, 3).contiguous(),
                values.permute(0, 2, 1, 3).contiguous())

    def inject(self, state, recalled, scores):
        """
        The attention bridge injects through the core's own step, not here.

        `StatefulOdyssWrapper` hands the segment to `forward` so the recall is
        read at every step of the call rather than added once in front of it;
        this method exists so the two strategies share one protocol.
        """
        raise NotImplementedError(
            "AttentionSegmentBridge contributes via segment(); the wrapper "
            "passes it to the attention cache")


def build_bridge(strategy, dim, attention=None, rank=None, temperature=1.0,
                 device=None):
    """
    The bridge a model can actually carry.

    `'auto'` takes the attention path when the model has attention, since it
    costs no parameters, and the gated path otherwise.
    """
    if strategy == 'auto':
        strategy = 'attention' if attention is not None else 'gated'
    if strategy == 'attention':
        return AttentionSegmentBridge(attention)
    if strategy == 'gated':
        return GatedResidualBridge(dim, rank=rank, temperature=temperature,
                                   device=device)
    raise ValueError(
        f"bridge must be 'auto', 'attention' or 'gated', got {strategy!r}")
