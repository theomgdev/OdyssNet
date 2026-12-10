"""
Vault telemetry.

Counters only — no sampling, no timers on the hot path. What a tiered memory
needs watched is where the answers came from, how much of the transfer hid
behind compute, and whether the codec is losing the states it stores; all three
are cheap to accumulate and useless to estimate.
"""

import time

import torch


class VaultTelemetry:
    """Running counters over recalls, commits, transfers and codec drift."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.recalls = 0
        self.recall_rows = 0
        self.hits_l1 = 0
        self.hits_l2 = 0
        self.hits_l3 = 0
        self.empty_recalls = 0
        self.commits = 0
        self.written = 0
        self.merged = 0
        self.novelty_sum = 0.0
        # Device-side accumulator, drained lazily by `summary()`.
        self._novelty_acc = None
        self.prefetch_issued = 0
        self.prefetch_hits = 0
        self.transfer_seconds = 0.0
        self.compute_seconds = 0.0
        self.drift_samples = 0
        self.drift_cos_sum = 0.0
        self.drift_mse_sum = 0.0

    # -- recording ---------------------------------------------------------- #

    def record_recall(self, rows, l1, l2, l3):
        self.recalls += 1
        self.recall_rows += rows
        self.hits_l1 += l1
        self.hits_l2 += l2
        self.hits_l3 += l3
        if l1 + l2 + l3 == 0:
            self.empty_recalls += 1

    def record_commit(self, written, merged, novelty):
        """
        `novelty` may be a per-row tensor or a scalar.

        A tensor is accumulated on device and only read when a summary is
        asked for, so a commit does not pay a GPU->CPU sync just to keep a
        running mean nobody has looked at yet.
        """
        self.commits += 1
        self.written += written
        self.merged += merged
        if torch.is_tensor(novelty):
            mean = novelty.detach().float().mean()
            self._novelty_acc = (mean if self._novelty_acc is None
                                 else self._novelty_acc + mean)
        else:
            self.novelty_sum += float(novelty)

    def record_prefetch_issued(self):
        self.prefetch_issued += 1

    def record_prefetch_hit(self):
        self.prefetch_hits += 1

    def record_overlap(self, transfer_seconds, compute_seconds):
        self.transfer_seconds += float(transfer_seconds)
        self.compute_seconds += float(compute_seconds)

    def record_drift(self, original, reconstructed):
        """Codec reconstruction error, as cosine similarity and MSE."""
        with torch.no_grad():
            a = original.detach().float().reshape(original.shape[0], -1)
            b = reconstructed.detach().float().reshape(a.shape).to(a.device)
            cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
            self.drift_samples += a.shape[0]
            self.drift_cos_sum += float(cos.sum())
            self.drift_mse_sum += float((a - b).pow(2).mean(dim=1).sum())

    # -- reporting ---------------------------------------------------------- #

    def summary(self):
        if self._novelty_acc is not None:
            self.novelty_sum += float(self._novelty_acc)
            self._novelty_acc = None
        recalled = max(1, self.hits_l1 + self.hits_l2 + self.hits_l3)
        return {
            'recalls': self.recalls,
            'recall_rows': self.recall_rows,
            'empty_recalls': self.empty_recalls,
            'hit_rate_l1': self.hits_l1 / recalled,
            'hit_rate_l2': self.hits_l2 / recalled,
            'hit_rate_l3': self.hits_l3 / recalled,
            'commits': self.commits,
            'rows_written': self.written,
            'rows_merged': self.merged,
            # How often a commit sharpened an entry instead of adding one. A
            # ratio near zero means the novelty gate is never firing, which is
            # what unbounded L3 growth looks like before it shows up as bytes.
            'merge_ratio': self.merged / max(1, self.written + self.merged),
            'mean_novelty': self.novelty_sum / max(1, self.commits),
            'prefetch_issued': self.prefetch_issued,
            'prefetch_hit_rate': self.prefetch_hits / max(1, self.prefetch_issued),
            'overlap_ratio': (self.transfer_seconds
                              / max(1e-12, self.compute_seconds)),
            'drift_cosine': (self.drift_cos_sum / self.drift_samples
                             if self.drift_samples else None),
            'drift_mse': (self.drift_mse_sum / self.drift_samples
                          if self.drift_samples else None),
        }

    def report(self):
        s = self.summary()
        drift = ('n/a' if s['drift_cosine'] is None
                 else f"cos {s['drift_cosine']:.6f} / mse {s['drift_mse']:.2e}")
        return (f"recalls={s['recalls']} (empty {s['empty_recalls']}) "
                f"hits L1/L2/L3={s['hit_rate_l1']:.2f}/"
                f"{s['hit_rate_l2']:.2f}/{s['hit_rate_l3']:.2f} | "
                f"commits={s['commits']} write/merge="
                f"{s['rows_written']}/{s['rows_merged']} "
                f"novelty={s['mean_novelty']:.3f} | "
                f"prefetch {s['prefetch_issued']} hit "
                f"{s['prefetch_hit_rate']:.2f} | drift {drift}")

    def overlap(self):
        """An `OverlapTimer` bound to these counters."""
        return OverlapTimer(self)


class OverlapTimer:
    """
    Measures how much of a transfer hid behind the compute beside it.

        with vault.telemetry.overlap() as t:
            handle = vault.prefetch_async(state)
            out, h = model(x, steps=32)
            t.joined()
            handle.wait()

    The ratio only means anything against a real step, so this is a context
    manager a caller opts into rather than something on the recall path.
    """

    def __init__(self, telemetry):
        self.telemetry = telemetry
        self._start = None
        self._joined = None

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def joined(self):
        self._joined = time.perf_counter()

    def __exit__(self, *exc):
        end = time.perf_counter()
        compute = (self._joined or end) - self._start
        self.telemetry.record_overlap(end - (self._joined or end), compute)
        return False
