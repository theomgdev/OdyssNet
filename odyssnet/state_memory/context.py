"""
Deterministic addresses from token context.

A knowledge row is found by what was just read, not by where the core is: the
last `n` tokens hash to a row. That makes every address of a chunk known before
a single step runs, so the rows a chunk needs can be on their way from RAM or
disk while the previous chunk computes — the property content-addressed recall
lacks, since its query is a state the steps have not produced yet.

Each `(order, head)` pair hashes with its own multiplier into one shared table.
Two heads per order make a collision on one head a minority vote rather than
a wrong answer.
"""

import torch

_MASK = (1 << 40) - 1


class ContextHasher:
    """
    Token ids `(B, T)` -> row addresses `(B, T, M)` with `M = len(orders) * heads`.

    Args:
        rows (int): Table size; addresses fall in `[0, rows)`.
        orders (tuple): N-gram orders. The context of order `n` at `t` is
            tokens `t-n+1 .. t`.
        heads (int): Independent hashes per order.
        seed (int): Picks the multipliers, so two hashers with the same seed
            address the same rows — a table is only readable by its own hasher.
    """

    def __init__(self, rows, orders=(2, 3), heads=2, seed=0):
        if rows < 1:
            raise ValueError(f"rows must be >= 1, got {rows}")
        if not orders or min(orders) < 1:
            raise ValueError(f"orders must be positive, got {orders}")
        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        self.rows = int(rows)
        self.orders = tuple(int(o) for o in orders)
        self.heads = int(heads)
        self.seed = int(seed)
        g = torch.Generator().manual_seed(self.seed)
        # A 40-bit state times a 20-bit constant, XOR a token id below 2^31 times
        # a 31-bit multiplier, stays inside int64, so no product overflows and
        # the hash is the same on every device.
        n = len(self.orders) * self.heads
        self._mult = (torch.randint(1 << 20, 1 << 31, (n, max(self.orders)),
                                    generator=g) | 1)
        self._salt = torch.randint(0, 1 << 31, (n,), generator=g)

    @property
    def width(self):
        """Addresses per token, `M`."""
        return len(self.orders) * self.heads

    @property
    def context(self):
        """Tokens of history an address can reach back over, beyond `t`."""
        return max(self.orders) - 1

    def __call__(self, tokens, prefix=None):
        """
        Addresses for `tokens` `(B, T)`.

        `prefix` `(B, context)` is what came before the chunk, so a stream split
        into chunks hashes exactly as it would whole. Without it, positions
        whose context reaches before the chunk see `-1`, the same as the start
        of a stream.
        """
        tokens = tokens.long()
        b, t = tokens.shape
        c = self.context
        if prefix is None:
            prefix = tokens.new_full((b, c), -1)
        full = torch.cat((prefix.long().to(tokens.device), tokens), dim=1)
        mult = self._mult.to(tokens.device)
        salt = self._salt.to(tokens.device)
        out = torch.empty(b, t, self.width, dtype=torch.long, device=tokens.device)
        col = 0
        for order in self.orders:
            for _ in range(self.heads):
                h = salt[col].expand(b, t).clone()
                for i in range(order):
                    tok = full[:, c - i:c - i + t] + 2
                    h = ((h * 1000003) ^ (tok * mult[col, i])) & _MASK
                out[..., col] = h % self.rows
                col += 1
        return out

    def config(self):
        return {'rows': self.rows, 'orders': list(self.orders),
                'heads': self.heads, 'seed': self.seed}

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg['rows'], tuple(cfg['orders']), cfg['heads'], cfg['seed'])
