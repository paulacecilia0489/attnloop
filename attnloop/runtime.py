"""Closed-loop runtime.

per chunk:   pull -> causal filter bank -> ring buffers
every hop:   artifact check -> band covariances -> p(drop) -> EMA -> hysteresis
             -> push to LSL (continuous + markers) -> feedback callbacks

Latency is measured on every decision as
    e2e = local_clock() after the outputs are pushed - LSL stamp of the newest sample in the window
which covers source -> LSL -> reader -> DSP -> classifier -> output.

Real-time hygiene: the garbage collector is frozen/disabled during the loop and
gen-0 collections run right after a decision is pushed. Feedback callbacks run
on a worker thread so a slow actuator (audio, serial, network) never stalls the
loop.
"""
from __future__ import annotations

import gc
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from mne_lsl.lsl import StreamInfo, StreamOutlet, local_clock

from . import riemann as rm
from .config import PipelineConfig
from .dsp import FilterBank, RingBuffer

Feedback = Callable[[str, float, float], None]  # (event, p_smooth, lsl_time)


class _FeedbackWorker(threading.Thread):
    def __init__(self, callbacks: list[Feedback]):
        super().__init__(daemon=True, name="feedback")
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.callbacks = callbacks

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            for cb in self.callbacks:
                try:
                    cb(*item)
                except Exception as e:  # never let an actuator kill the loop
                    print(f"[feedback] {cb!r} failed: {e!r}")


def console_feedback(event: str, p: float, t: float):
    print(f"  >> {event:<20s} p={p:.2f}  t={t:.3f}", flush=True)


def beep_feedback(event: str, p: float, t: float):
    if event == "attention_drop":
        try:
            import winsound
            winsound.Beep(880, 120)
        except Exception:
            print("\a", end="", flush=True)


@dataclass
class RunStats:
    e2e_ms: list = field(default_factory=list)
    compute_ms: list = field(default_factory=list)
    rejected: dict = field(default_factory=dict)
    n_decisions: int = 0
    truth: list = field(default_factory=list)
    pred: list = field(default_factory=list)
    t_dec: list = field(default_factory=list)
    p_raw: list = field(default_factory=list)

    def report(self, budget_ms: float = 50.0) -> str:
        e = np.asarray(self.e2e_ms)
        c = np.asarray(self.compute_ms)
        lines = [f"decisions: {self.n_decisions}"]
        if len(e):
            pct = np.percentile
            lines += [
                "latency (ms)          p50     p95     p99     max",
                f"  end-to-end      {pct(e, 50):7.2f} {pct(e, 95):7.2f} {pct(e, 99):7.2f} {e.max():7.2f}",
                f"  compute only    {pct(c, 50):7.2f} {pct(c, 95):7.2f} {pct(c, 99):7.2f} {c.max():7.2f}",
                f"  within {budget_ms:.0f} ms budget: {100 * np.mean(e < budget_ms):.2f}% of decisions",
            ]
        tot = sum(self.rejected.values())
        if self.n_decisions:
            detail = ", ".join(f"{k}={v}" for k, v in sorted(self.rejected.items())) or "none"
            lines.append(f"artifact-rejected windows: {tot} "
                         f"({100 * tot / self.n_decisions:.1f}%)  [{detail}]")
        if self.truth:
            lines += self._accuracy()
        return "\n".join(lines)

    def _accuracy(self):
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score

        y, s, t, p = map(np.asarray, (self.truth, self.pred, self.t_dec, self.p_raw))
        out = [f"state accuracy vs ground truth: balanced acc = {balanced_accuracy_score(y, s):.3f}"]
        ok = ~np.isnan(p)
        if len(np.unique(y[ok])) == 2:
            out.append(f"per-window p(drop) AUC vs ground truth: {roc_auc_score(y[ok], p[ok]):.3f}")
        # detection delay: truth onset -> first decision in drop state
        onsets = np.flatnonzero(np.diff(y) == 1) + 1
        delays, missed = [], 0
        for i in onsets:
            if s[i]:  # already in "drop" before the onset: a false alarm, not a detection
                missed += 1
                continue
            j = i
            while j < len(y) and y[j] == 1 and s[j] == 0:
                j += 1
            if j < len(y) and y[j] == 1:
                delays.append(t[j] - t[i])
            else:
                missed += 1
        if delays:
            out.append(f"drop-onset detection delay: median {np.median(delays):.2f} s "
                       f"(n={len(delays)}, missed={missed})")
        return out


class ClosedLoop:
    def __init__(self, bundle: dict, reader, feedback: list[Feedback] | None = None,
                 out_name: str = "AttentionDecoder"):
        self.cfg = PipelineConfig.from_dict(bundle["cfg"])
        self.rej = bundle["rejector"]
        self.dec = bundle["decoder"]
        self.reader = reader
        if abs(reader.sfreq - bundle["sfreq"]) > 1e-6:
            raise ValueError(f"stream sfreq {reader.sfreq} != model sfreq {bundle['sfreq']}")
        if len(reader.ch_names) != len(bundle["ch_names"]):
            raise ValueError(f"stream has {len(reader.ch_names)} channels, model expects "
                             f"{len(bundle['ch_names'])}")
        self.sfreq = reader.sfreq
        n_ch = len(reader.ch_names)
        self.fb = FilterBank(self.sfreq, self.cfg)
        self.n_win = int(round(self.cfg.window_s * self.sfreq))
        self.hop = max(1, int(round(self.cfg.hop_s * self.sfreq)))
        self.ema_k = 1.0 - np.exp(-(self.hop / self.sfreq) / self.cfg.ema_tau_s)
        self.rb_broad = RingBuffer(self.n_win, n_ch)
        self.rb_bands = [RingBuffer(self.n_win, n_ch) for _ in self.cfg.bands]

        info = StreamInfo(out_name, "Control", 4, 0.0, "float32", f"{out_name}-cont")
        info.set_channel_names(["p_drop", "p_drop_smooth", "state", "latency_ms"])
        self.out_cont = StreamOutlet(info, chunk_size=1)
        minfo = StreamInfo(f"{out_name}-Markers", "Markers", 1, 0.0, "string", f"{out_name}-mk")
        self.out_mark = StreamOutlet(minfo, chunk_size=1)

        self.worker = _FeedbackWorker(feedback or [console_feedback])
        self.worker.start()
        self.p_s = 0.5
        self.state = 0
        self.t_state = -np.inf
        self.last_p = np.nan
        self.since_hop = 0

    def _decide(self, t_newest: float, stats: RunStats):
        cfg = self.cfg
        t0 = time.perf_counter()
        ok, reason, _ = self.rej.check(self.rb_broad.view())
        p = np.nan
        event = None
        if ok:
            C = np.stack([rm.oas_cov(rb.view()) for rb in self.rb_bands])
            p = self.dec.proba(C)
            self.dec.adapt(C)
            self.p_s += self.ema_k * (p - self.p_s)
            dwell_ok = (t_newest - self.t_state) >= cfg.min_dwell_s
            if self.state == 0 and self.p_s >= cfg.on_threshold and dwell_ok:
                self.state, self.t_state, event = 1, t_newest, "attention_drop"
            elif self.state == 1 and self.p_s <= cfg.off_threshold and dwell_ok:
                self.state, self.t_state, event = 0, t_newest, "attention_recovered"
        else:
            stats.rejected[reason] = stats.rejected.get(reason, 0) + 1
        self.last_p = p
        compute = time.perf_counter() - t0
        lat_ms = (local_clock() - t_newest) * 1e3
        self.out_cont.push_sample(
            np.array([p, self.p_s, self.state, lat_ms], dtype=np.float32), timestamp=t_newest)
        if event:
            self.out_mark.push_sample([event], timestamp=t_newest)
            self.worker.q.put((event, self.p_s, t_newest))
        e2e = (local_clock() - t_newest) * 1e3  # includes the pushes
        stats.e2e_ms.append(e2e)
        stats.compute_ms.append(compute * 1e3)
        stats.n_decisions += 1

    def step(self, x: np.ndarray, ts: np.ndarray, stats: RunStats,
             truth_fn: Callable[[float], int] | None = None, t_warm: float = -np.inf) -> bool:
        """Process one chunk of new samples. Returns True if a decision was made."""
        broad, bands = self.fb.process(x)
        self.rb_broad.extend(broad)
        for rb, bd in zip(self.rb_bands, bands, strict=True):
            rb.extend(bd)
        self.since_hop += len(ts)
        if not self.rb_broad.full or self.since_hop < self.hop:
            return False
        self.since_hop = 0
        t = float(ts[-1])
        if t < t_warm:  # still decide while IIR transients settle, but do not score
            self._decide(t, RunStats())
            return True
        self._decide(t, stats)
        if truth_fn is not None:
            stats.truth.append(truth_fn(t))
            stats.pred.append(self.state)
            stats.t_dec.append(t)
            stats.p_raw.append(self.last_p)
        return True

    def close(self):
        self.worker.q.put(None)

    def run(self, duration_s: float, truth_fn: Callable[[float], int] | None = None,
            warmup_s: float = 2.0) -> RunStats:
        stats = RunStats()
        t_start = local_clock()
        gc.collect()
        gc.freeze()
        gc.disable()
        try:
            while local_clock() < t_start + duration_s:
                x, ts = self.reader.pull()
                if x is None:
                    continue
                if self.step(x, ts, stats, truth_fn, t_start + warmup_s):
                    gc.collect(0)  # off the critical path: the decision is already out
        finally:
            gc.enable()
            gc.unfreeze()
            self.close()
        return stats
