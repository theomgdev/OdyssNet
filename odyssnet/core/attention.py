"""
Temporal attention for the chaos core.

OdyssNet has no layers to stack attention between; depth here is time. So
attention is attached along the state's own past. At every step the current
state queries a cache of earlier states:

    q_t = h_t W_q                      one query, always
    k_i = h_i W_k , v_i = h_i W_v      one entry per *written* step
    a_t = softmax(q_t K^T / sqrt(d)) V
    h_t += a_t W_o                      (added to the pre-activation signal)

Two structural facts shape the implementation.

**The query length is always 1.** The core cannot be unrolled in parallel, so a
forward pass is a sequence of single-query attentions. The score matrix is
`(B, H, 1, L)`, one row per key, so the cache is held in segments that are
never concatenated — only their score blocks are, under one exact softmax.

**Order carries no information.** Softmax over keys is permutation-invariant
and every cached entry is strictly in the past, so no causal mask is needed and
a ring buffer never has to be reordered. Position is carried by RoPE, applied
to each key at write time against its absolute position.

Cache representations
---------------------
The cache exists in two forms and switches between them automatically, at the
first write after the mode changes:

* **Ring** (grad disabled — inference, validation, generation): a preallocated
  `(B, H_kv, window, D)` buffer written in place through a narrowed view, with
  no allocation per token.
* **Segmented** (grad enabled — training): in-place writes are illegal under
  autograd, so the carry from previous calls is one frozen tensor and this
  call's writes accumulate in a list. Reads join the two at the scores.

Memory
------
Training retains, per read, the keys and values it attended. The frozen segment
costs `2·B·H_kv·window·D` floats once; the growing segment costs
`2·B·H_kv·D·(1+2+...+n)` for n writes in the call. That quadratic is in
writes-per-forward — tokens per truncated-BPTT window — not in run length, and
it is why `kv_heads` defaults to 1: the cache, not the projections, decides
whether a batch fits. `training_cache_bytes()` returns the number.
"""

import math

import torch
import torch.nn as nn


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class TemporalAttention(nn.Module):
    """
    Multi-head attention over the chaos core's own state history.

    Args:
        num_neurons (int): Width of the state — attention reads and writes the
            full `(B, N)` vector, since OdyssNet has no other representation.
        heads (int): Query heads. Default 4.
        head_dim (int, optional): Per-head width. Defaults to
            `min(64, num_neurons // heads)`, rounded down to an even number
            (RoPE rotates coordinate pairs).
        kv_heads (int, optional): Key/value heads, shared across query heads
            (grouped-query attention). Must divide `heads`. Default 1
            (multi-query): the cache is the dominant memory term in a
            step-sequential model, and this divides it by `heads`.
        window (int): How many entries the cache holds. Attention never sees
            more than this many steps back; the oldest are evicted first, in
            both cache representations. Default 256.
        rope (bool): Rotary position embedding, applied at write time against
            the entry's absolute write index. Default True.
        rope_theta (float): RoPE base frequency. Default 10000.0.
        qk_norm (bool): RMSNorm on queries and keys before the dot product.
            Default True. The state norm is only controlled at the end of a
            step, so unnormalized logits here are the first thing to overflow.
        dropout (float): Dropout on the attention weights during training.
            Applied to the joined score block. Default 0.0.
        device: Torch device for the projections.

    The output projection is zero-initialized and the branch is divided by
    `sqrt(heads * head_dim)`, so switching attention on — or widening it — does
    not change the scale of what reaches the recurrence.
    """

    def __init__(self, num_neurons, heads=4, head_dim=None, kv_heads=1,
                 window=256, rope=True, rope_theta=10000.0, qk_norm=True,
                 dropout=0.0, device=None):
        super().__init__()

        if num_neurons <= 0:
            raise ValueError(f"attention needs a positive num_neurons, got {num_neurons}")
        if heads < 1:
            raise ValueError(f"attn_heads must be >= 1, got {heads}")
        if kv_heads < 1:
            raise ValueError(f"attn_kv_heads must be >= 1, got {kv_heads}")
        if heads % kv_heads:
            raise ValueError(
                f"attn_heads ({heads}) must be divisible by attn_kv_heads ({kv_heads})"
            )
        if window < 1:
            raise ValueError(f"attn_window must be >= 1, got {window}")

        if head_dim is None:
            # Even, so the default is always RoPE-compatible. An explicit
            # odd value is rejected only when RoPE is on.
            head_dim = min(64, max(2, num_neurons // heads))
            head_dim -= head_dim % 2
        head_dim = int(head_dim)
        if head_dim < 2:
            raise ValueError(f"attn_head_dim must be >= 2, got {head_dim}")
        if head_dim % 2:
            # RoPE rotates (x_i, x_{i+D/2}) pairs; an odd width has no pairing.
            if rope:
                raise ValueError(
                    f"attn_head_dim must be even when RoPE is on, got {head_dim}"
                )

        self.num_neurons = num_neurons
        self.heads = heads
        self.kv_heads = kv_heads
        self.group = heads // kv_heads
        self.head_dim = head_dim
        self.window = int(window)
        self.rope = bool(rope)
        self.rope_theta = float(rope_theta)
        self.scale = 1.0 / math.sqrt(head_dim)

        # Keeps the branch's reachable contribution width-independent:
        # `o_proj` grows as k*lr under Adam whatever the width, so without this
        # the contribution would scale with sqrt(heads*head_dim).
        self.out_scale = 1.0 / math.sqrt(heads * head_dim)

        self.q_proj = nn.Linear(num_neurons, heads * head_dim, bias=False, device=device)
        self.k_proj = nn.Linear(num_neurons, kv_heads * head_dim, bias=False, device=device)
        self.v_proj = nn.Linear(num_neurons, kv_heads * head_dim, bias=False, device=device)
        # Zero-initialized: the branch contributes nothing at step zero.
        self.o_proj = nn.Linear(heads * head_dim, num_neurons, bias=False, device=device)
        nn.init.zeros_(self.o_proj.weight)

        self.q_norm = nn.RMSNorm(head_dim, device=device) if qk_norm else None
        self.k_norm = nn.RMSNorm(head_dim, device=device) if qk_norm else None
        self.attn_drop = nn.Dropout(p=dropout)

        if self.rope:
            inv = 1.0 / (self.rope_theta ** (
                torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
            ))
            # Non-persistent: derived from config, so checkpoints stay
            # comparable across models differing only in `rope_theta`.
            self.register_buffer('inv_freq', inv, persistent=False)
        else:
            self.inv_freq = None

        self._rope_memo = None
        self._reset_cache_storage()

    # ------------------------------------------------------------------ #
    # Cache storage                                                       #
    # ------------------------------------------------------------------ #

    def _reset_cache_storage(self):
        # Segmented (grad-enabled) representation.
        self._mem_k = None            # frozen carry, (B, H_kv, L, D)
        self._mem_v = None
        self._pend_k = []             # this call's writes, differentiable
        self._pend_v = []
        self._pend_cat = None         # memoized concat of the pending list
        # Ring (grad-disabled) representation.
        self._ring_k = None           # (B, H_kv, window, D)
        self._ring_v = None
        self._ring_fill = 0
        self._ring_cursor = 0
        # An externally supplied segment, attended alongside the cache and
        # never written into it. Order carries no information here, so a
        # recalled segment needs no position and no mask.
        self._extern = None
        # Absolute write index, shared by both representations. Keys are
        # rotated against it; the query uses the count itself, so a query is
        # always one position ahead of the newest key. A traced graph reads a
        # scalar tensor on the module's device: Dynamo specializes every
        # integer attribute of an nn.Module, so a growing int would recompile
        # on every call, and a host tensor would make Inductor emit a C++
        # kernel for the increment. Eager code reads `_count`, a host mirror,
        # so it never syncs; None means a traced write moved the clock past it.
        self._clock = torch.zeros((), dtype=torch.int64,
                                  device=self.q_proj.weight.device)
        self._count = 0

    def reset(self):
        """Forget everything. Called by `OdyssNet.reset_state()`."""
        self._reset_cache_storage()

    @property
    def cache_len(self):
        """Entries currently attendable."""
        if self._ring_k is not None:
            return self._ring_fill
        n = 0 if self._mem_k is None else self._mem_k.shape[2]
        return min(n + len(self._pend_k), self.window)

    @property
    def _writes(self):
        if torch.compiler.is_compiling():
            return self._clock
        if self._count is None:
            self._count = int(self._clock)
        return self._count

    @_writes.setter
    def _writes(self, value):
        if torch.is_tensor(value) and value is self._clock:
            return
        self._clock.fill_(value)
        self._count = None if torch.is_tensor(value) else int(value)

    @property
    def position(self):
        """Absolute index the next write will take (also the query position)."""
        return self._writes

    # ------------------------------------------------------------------ #
    # Rotary embedding                                                    #
    # ------------------------------------------------------------------ #

    def _rope_pair(self, pos, dtype, device):
        """
        cos/sin for a single absolute position.

        Computed on demand rather than from a table, since positions grow
        with the run. The angle is formed in float64: past ~1e6 the
        fastest-rotating dimension exceeds float32's resolution.
        """
        # One-entry memo: within a token group the query repeats its position
        # for every echo step, and the following write takes the same index.
        if torch.compiler.is_compiling():
            # Inside a graph the position may be symbolic, and the compiler
            # shares the factors on its own; the memo would only add guards.
            angle = self.inv_freq.to(torch.float64) * pos
            return (torch.cos(angle).to(dtype).repeat(2),
                    torch.sin(angle).to(dtype).repeat(2))
        cached = self._rope_memo
        if cached is not None and cached[0] == pos and cached[1] == dtype and cached[2] == device:
            return cached[3], cached[4]
        angle = self.inv_freq.to(torch.float64) * float(pos)
        cos = torch.cos(angle).to(dtype).repeat(2)
        sin = torch.sin(angle).to(dtype).repeat(2)
        self._rope_memo = (pos, dtype, device, cos, sin)
        return cos, sin

    def _apply_rope(self, x, pos):
        cos, sin = self._rope_pair(pos, x.dtype, x.device)
        return x * cos + _rotate_half(x) * sin

    # ------------------------------------------------------------------ #
    # Read                                                                #
    # ------------------------------------------------------------------ #

    # `attend` and `write` are traced like any other code, so a compiled run
    # fuses them into the echo loop, autocast or not. The inference ring
    # stays eager (`_ring_view`, `_write_ring_eager`), since its indices are
    # integers that change on every write.

    def seed_segment(self, segment):
        """
        Attend an external `(K, V)` pair alongside the cache for this call.

        The pair joins the cache's own segments at the scores, like any other,
        and is never written into the ring or the carry — so it influences the
        steps of this call and leaves nothing behind. `None` clears it.

        A third element may carry a boolean validity mask broadcastable to the
        pair's score block, `(B, 1, 1, L)`. A padded entry is usually a zero
        vector, and a zero key scores exactly 0 whose `exp` is 1.0 — so
        without a mask every padded slot steals softmax mass from the real
        entries (measured: five padded slots took 27% of it from three real
        ones). Masked logits go to -inf instead.
        """
        if segment is None:
            self._extern = None
            return
        keys, values, mask = (segment if len(segment) == 3
                              else (segment[0], segment[1], None))
        if keys.shape[1] != self.kv_heads or keys.shape[-1] != self.head_dim:
            raise ValueError(
                f"seeded segment must be (B, {self.kv_heads}, L, {self.head_dim}), "
                f"got {tuple(keys.shape)}")
        self._extern = (keys, values, mask)

    def cache_view(self):
        """
        The attendable cache as `(segments, position)`.

        `segments` is a tuple of `(K, V)` pairs — handed to `attend()` as
        explicit arguments rather than read from `self` so that gradient
        checkpointing recomputes a step against the same cache it originally
        saw. A seeded external segment is included and comes first; `window`
        bounds the cache's own entries and not the seeded ones, which are the
        caller's budget to set.
        """
        if self._ring_k is not None:
            return self._ring_view()
        extern = () if self._extern is None else (self._extern,)
        return extern + self._own_segments(), self._writes

    @torch._dynamo.disable
    def _ring_view(self):
        # The inference ring is indexed by a fill count and a cursor that
        # change on every write; traced, each value would be a new graph.
        # Kept eager, the graph sees only the segment's shape, which the
        # compiler makes dynamic after its first change.
        extern = () if self._extern is None else (self._extern,)
        return extern + self._own_segments(), self._writes

    def _own_segments(self):
        """
        Just this module's own cache, with no seeded segment.

        Every path that *persists* the cache — ring flattening, detaching,
        row dropping, snapshots — reads this rather than `cache_view`: a
        seeded segment influences the steps of one call and must never be
        folded into the history, or a recall would become a cache entry and
        then be recalled again next call.
        """
        if self._ring_k is not None:
            if self._ring_fill == 0:
                return ()
            if self._ring_fill < self.window:
                return ((self._ring_k[:, :, :self._ring_fill],
                         self._ring_v[:, :, :self._ring_fill]),)
            return ((self._ring_k, self._ring_v),)

        pending = None
        if self._pend_k:
            if self._pend_cat is None:
                self._pend_cat = (torch.cat(self._pend_k, dim=2),
                                  torch.cat(self._pend_v, dim=2))
            pending = self._pend_cat

        # Eviction by slicing, never copying: a narrowed tensor shares
        # storage, so both representations enforce `window` as a total.
        segments = []
        room = self.window
        if pending is not None:
            n = pending[0].shape[2]
            if n > room:
                pending = (pending[0][:, :, -room:], pending[1][:, :, -room:])
                n = room
            room -= n
        if self._mem_k is not None and room > 0:
            if self._mem_k.shape[2] > room:
                segments.append((self._mem_k[:, :, -room:], self._mem_v[:, :, -room:]))
            else:
                segments.append((self._mem_k, self._mem_v))
        if pending is not None:
            segments.append(pending)
        return tuple(segments)

    def attend(self, h, segments, pos):
        """
        Attention contribution for state `h`, shaped `(B, N)`.

        Returns None when the cache is empty — the first step of a cold state
        has nothing to look back at, and a softmax over zero keys is NaN, not
        zero.

        Segments are joined at the *scores*, not at the keys: one softmax over
        the concatenated `(B, H, g, L_i)` score blocks, then each block's
        probabilities against its own values. Keys and values are never copied,
        and the result is a single exact softmax with no rescaling step.
        """
        if not segments:
            return None
        if torch.is_autocast_enabled(h.device.type):
            return self._attend_fp32(h, segments, pos)
        return self._attend(h.float(), segments, pos)

    def _attend_fp32(self, h, segments, pos):
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            return self._attend(h.float(), segments, pos)

    def _attend(self, h, segments, pos):
        b = h.shape[0]
        q = self.q_proj(h).view(b, self.kv_heads, self.group, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.rope:
            q = self._apply_rope(q, pos)
        q = q * self.scale

        # No key repetition for grouped-query: the query's `group` axis takes
        # the place of a query-length axis and broadcasts over the shared head.
        blocks = []
        masked = False
        for seg in segments:
            k = seg[0]
            block = torch.matmul(q, k.transpose(-1, -2))
            mask = seg[2] if len(seg) == 3 else None
            if mask is not None:
                block = block.masked_fill(~mask.to(block.device), float('-inf'))
                masked = True
            blocks.append(block)
        scores = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=-1)
        weights = torch.softmax(scores, dim=-1)
        if masked:
            # A row every one of whose keys is masked softmaxes to NaN; it has
            # nothing to attend and must contribute exactly zero. Only a mask
            # can produce one, so an unmasked step skips the extra kernel.
            weights = torch.nan_to_num(weights, nan=0.0)
        weights = self.attn_drop(weights)

        out = None
        start = 0
        for block, seg in zip(blocks, segments):
            width = block.shape[-1]
            part = torch.matmul(weights.narrow(-1, start, width), seg[1])
            out = part if out is None else out + part
            start += width

        out = self.o_proj(out.reshape(b, self.heads * self.head_dim))
        return out * self.out_scale

    # ------------------------------------------------------------------ #
    # Write                                                               #
    # ------------------------------------------------------------------ #

    def write(self, h):
        """Append one cache entry built from state `h`, shaped `(B, N)`."""
        if self._clock.device != h.device:
            self._clock = self._clock.to(h.device)
        if torch.is_autocast_enabled(h.device.type):
            self._write_fp32(h)
        else:
            self._write(h.float())
        self._clock.add_(1)
        if torch.compiler.is_compiling():
            self._count = None
        elif self._count is not None:
            self._count += 1

    def _write_fp32(self, h):
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            self._write(h.float())

    def _write(self, h):
        b = h.shape[0]
        k = self.k_proj(h).view(b, self.kv_heads, 1, self.head_dim)
        v = self.v_proj(h).view(b, self.kv_heads, 1, self.head_dim)
        if self.k_norm is not None:
            k = self.k_norm(k)
        if self.rope:
            k = self._apply_rope(k, self._writes)
        k, v = k.contiguous(), v.contiguous()

        if torch.is_grad_enabled():
            self._write_segmented(k, v)
        else:
            self._write_ring_eager(k, v)

    @torch._dynamo.disable
    def _write_ring_eager(self, k, v):
        # Same reason as `_ring_view`: the cursor is an int that moves.
        self._write_ring(k, v)

    def _write_segmented(self, k, v):
        if self._ring_k is not None:
            # Leaving inference: adopt the ring as the frozen carry. Its
            # rotated order is harmless — softmax is permutation-invariant and
            # RoPE already sits inside each key.
            if self._ring_fill:
                fill = min(self._ring_fill, self.window)
                self._mem_k = self._ring_k[:, :, :fill].clone()
                self._mem_v = self._ring_v[:, :, :fill].clone()
            self._ring_k = self._ring_v = None
            self._ring_fill = self._ring_cursor = 0
        if self._mem_k is not None and self._mem_k.shape[0] != k.shape[0]:
            self._drop_all()
        self._pend_k.append(k)
        self._pend_v.append(v)
        self._pend_cat = None

    def _write_ring(self, k, v):
        if self._mem_k is not None or self._pend_k:
            # Leaving training: flatten the segmented cache into a ring so the
            # generation loop that follows is allocation-free.
            segments = self._own_segments()
            keys = torch.cat([s[0] for s in segments], dim=2).detach()
            values = torch.cat([s[1] for s in segments], dim=2).detach()
            self._mem_k = self._mem_v = None
            self._pend_k, self._pend_v, self._pend_cat = [], [], None
            self._allocate_ring(keys.shape[0], keys.dtype, keys.device)
            self._seed_ring(keys, values)

        if (self._ring_k is None
                or self._ring_k.shape[0] != k.shape[0]
                or self._ring_k.dtype != k.dtype
                or self._ring_k.device != k.device):
            self._allocate_ring(k.shape[0], k.dtype, k.device)

        # A narrowed view, not index_copy_: an index tensor would mean a
        # host-to-device copy per decoded token.
        at = self._ring_cursor
        self._ring_k.narrow(2, at, 1).copy_(k)
        self._ring_v.narrow(2, at, 1).copy_(v)
        self._ring_cursor = (at + 1) % self.window
        self._ring_fill = min(self._ring_fill + 1, self.window)

    def _allocate_ring(self, batch, dtype, device):
        shape = (batch, self.kv_heads, self.window, self.head_dim)
        self._ring_k = torch.zeros(shape, dtype=dtype, device=device)
        self._ring_v = torch.zeros(shape, dtype=dtype, device=device)
        self._ring_fill = 0
        self._ring_cursor = 0

    def _seed_ring(self, keys, values):
        take = min(keys.shape[2], self.window)
        self._ring_k[:, :, :take] = keys[:, :, -take:]
        self._ring_v[:, :, :take] = values[:, :, -take:]
        self._ring_fill = take
        self._ring_cursor = take % self.window

    def _drop_all(self):
        self._mem_k = self._mem_v = None
        self._pend_k, self._pend_v, self._pend_cat = [], [], None
        self._ring_k = self._ring_v = None
        self._ring_fill = self._ring_cursor = 0
        self._extern = None

    # ------------------------------------------------------------------ #
    # Between forward passes                                              #
    # ------------------------------------------------------------------ #

    def detach_cache(self):
        """
        Fold this call's writes into the frozen carry and cut the graph.

        The mirror of `OdyssNet.detach_state()`: attention over the current
        call is differentiable, everything carried in from earlier calls is a
        constant. Truncation happens here too — `window` bounds what survives
        into the next call.

        A seeded external segment is dropped here rather than carried: it was
        supplied for one call, and leaving it attached would let the next call
        attend a recall nobody asked for.
        """
        self._extern = None
        if self._ring_k is not None:
            return                    # inference path is already graph-free
        if not self._pend_k and self._mem_k is None:
            return
        segments = self._own_segments()
        if not segments:
            return
        keys = torch.cat([s[0] for s in segments], dim=2).detach()
        values = torch.cat([s[1] for s in segments], dim=2).detach()
        if keys.shape[2] > self.window:
            keys = keys[:, :, -self.window:]
            values = values[:, :, -self.window:]
        self._mem_k = keys.contiguous()
        self._mem_v = values.contiguous()
        self._pend_k, self._pend_v, self._pend_cat = [], [], None

    def drop_rows(self, mask):
        """
        Forget the history of the batch rows selected by `mask` (a bool `(B,)`).

        Zeroing suffices, so the ring needs no per-row bookkeeping: all-zero
        keys spread the softmax uniformly over all-zero values, giving exactly
        the zero an empty cache would.
        """
        if not mask.any():
            return
        self.detach_cache()
        sel = mask.view(-1, 1, 1, 1)
        for name in ('_mem_k', '_mem_v', '_ring_k', '_ring_v'):
            buf = getattr(self, name)
            if buf is not None:
                setattr(self, name, buf.masked_fill(sel.to(buf.device), 0.0))

    def snapshot(self):
        """Capture the cache so an evaluation pass cannot disturb training."""
        self.detach_cache()
        return {
            'mem_k': None if self._mem_k is None else self._mem_k.clone(),
            'mem_v': None if self._mem_v is None else self._mem_v.clone(),
            'ring_k': None if self._ring_k is None else self._ring_k.clone(),
            'ring_v': None if self._ring_v is None else self._ring_v.clone(),
            'ring_fill': self._ring_fill,
            'ring_cursor': self._ring_cursor,
            'writes': self._writes,
        }

    def restore(self, snap):
        self._reset_cache_storage()
        self._mem_k = snap['mem_k']
        self._mem_v = snap['mem_v']
        self._ring_k = snap['ring_k']
        self._ring_v = snap['ring_v']
        self._ring_fill = snap['ring_fill']
        self._ring_cursor = snap['ring_cursor']
        self._writes = snap['writes']

    # ------------------------------------------------------------------ #
    # Cost model                                                          #
    # ------------------------------------------------------------------ #

    def cache_bytes(self, batch, element_size=4):
        """Bytes held by a full KV cache at this batch size (inference)."""
        return 2 * batch * self.kv_heads * self.window * self.head_dim * element_size

    def training_cache_bytes(self, batch, writes, element_size=4):
        """
        Bytes of keys and values retained for the backward pass of one call
        that performs `writes` cache writes.

        The frozen carry is a single tensor however many steps read it; the
        growing segment is re-concatenated on every write and each version is
        held until backward, which is the `writes²/2` term.
        """
        per_entry = 2 * batch * self.kv_heads * self.head_dim * element_size
        frozen = self.window * per_entry
        growing = per_entry * writes * (writes + 1) // 2
        return frozen + growing

    def extra_repr(self):
        return (f"neurons={self.num_neurons}, heads={self.heads}, "
                f"kv_heads={self.kv_heads}, head_dim={self.head_dim}, "
                f"window={self.window}, rope={self.rope}, "
                f"qk_norm={self.q_norm is not None}")


