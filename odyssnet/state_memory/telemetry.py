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

    def __init__(self, device=None):
        self.device = device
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
        # Device-side accumulators, drained lazily by `summary()`.
        self._novelty_acc = None
        self._hit_acc = {'hits_l1': None, 'hits_l2': None, 'hits_l3': None}
        self._empty_acc = None
        self.prefetch_issued = 0
        self.prefetch_hits = 0
        self.cold_rows = 0
        self.transfer_seconds = 0.0
        self.compute_seconds = 0.0
        self.drift_samples = 0
        self.drift_cos_sum = 0.0
        self.drift_mse_sum = 0.0

    # -- recording ---------------------------------------------------------- #

    def record_recall(self, rows, l1, l2, l3):
        """
        Per-tier hit counts, each a tensor or an int.

        A tensor is accumulated on device and drained by `summary()`, for the
        same reason the novelty mean is: a hit count is a reduction over the
        score matrix, and reading it per recall spends a kernel launch and a
        sync on a figure nobody has asked for yet. `empty_recalls` follows the
        counts, so it is only exact once a summary has drained them.
        """
        self.recalls += 1
        self.recall_rows += rows
        total = 0
        for name, value in (('hits_l1', l1), ('hits_l2', l2), ('hits_l3', l3)):
            total = total + value
            if torch.is_tensor(value):
                acc = self._hit_acc[name]
                self._hit_acc[name] = value if acc is None else acc + value
            else:
                setattr(self, name, getattr(self, name) + value)
        # Whether a recall came back empty follows the counts: a device-side
        # total makes it a device-side question too.
        if torch.is_tensor(total):
            empty = (total == 0).to(torch.int64)
            self._empty_acc = (empty if self._empty_acc is None
                               else self._empty_acc + empty)
        elif total == 0:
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

    def record_cold_rows(self, rows):
        """Rows a cold promotion brought back, known from shapes without a sync."""
        self.cold_rows += int(rows)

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
        for field, acc in self._hit_acc.items():
            if acc is not None:
                setattr(self, field, getattr(self, field) + int(acc))
                self._hit_acc[field] = None
        if self._empty_acc is not None:
            self.empty_recalls += int(self._empty_acc)
            self._empty_acc = None
        recalled = max(1, self.hits_l1 + self.hits_l2 + self.hits_l3)
        return {
            'recalls': self.recalls,
            'recall_rows': self.recall_rows,
            'empty_recalls': self.empty_recalls,
            'l1_hits': self.hits_l1,
            'l2_hits': self.hits_l2,
            'l3_hits': self.hits_l3,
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
            'cold_rows': self.cold_rows,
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
        """An `OverlapTimer` bound to these counters, on the telemetry's device."""
        return OverlapTimer(self, self.device)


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

    On CUDA the window is timed with `cuda.Event(enable_timing=True)`, not
    `perf_counter`. A host clock measures how long Python took to *dispatch*
    the step, and an OdyssNet step is a Python loop issuing kernels — so the
    host figure reports dispatch latency and calls the overlap ratio something
    it is not. Device events bracket the kernels themselves.
    """

    def __init__(self, telemetry, device=None):
        self.telemetry = telemetry
        self.device = torch.device(device) if device is not None else None
        self._cuda = (self.device is not None and self.device.type == 'cuda'
                      and torch.cuda.is_available())
        self._start = None
        self._joined = None

    def _mark(self):
        if not self._cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    @staticmethod
    def _elapsed(earlier, later):
        if not isinstance(earlier, float):
            return earlier.elapsed_time(later) / 1e3
        return later - earlier

    def __enter__(self):
        self._start = self._mark()
        return self

    def joined(self):
        self._joined = self._mark()

    def __exit__(self, *exc):
        end = self._mark()
        joined = self._joined or end
        if self._cuda:
            # Reading elapsed_time requires both events to have fired.
            end.synchronize()
        compute = self._elapsed(self._start, joined)
        self.telemetry.record_overlap(self._elapsed(joined, end), compute)
        return False
