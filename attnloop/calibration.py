"""Calibration: block protocol, recording, windowing, fitting, honest CV."""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field

import numpy as np
from mne_lsl.lsl import local_clock

from .artifacts import ArtifactRejector
from .config import PipelineConfig
from .dsp import FilterBank
from .model import AttentionDecoder

CUES = {
    0: "FOCUS  - count backwards from 1000 in steps of 7, eyes on the cross",
    1: "DRIFT  - stop the task, let your mind wander, eyes open on the cross",
}


@dataclass
class BlockSchedule:
    """Alternating FOCUS(0) / DRIFT(1) blocks. labels[i] is the label of block i."""
    labels: list
    block_s: float
    t0: float | None = None

    @classmethod
    def alternating(cls, n_blocks: int, block_s: float, seed: int = 0):
        start = int(np.random.default_rng(seed).integers(2))
        return cls([(start + i) % 2 for i in range(n_blocks)], block_s)

    def block_of(self, t: float) -> int | None:
        if self.t0 is None:
            return None
        i = int(np.floor((t - self.t0) / self.block_s))
        return i if 0 <= i < len(self.labels) else None

    def state_at(self, t: float) -> int:
        i = self.block_of(t)
        return 0 if i is None else self.labels[i]

    @property
    def duration(self) -> float:
        return len(self.labels) * self.block_s


@dataclass
class RandomSchedule:
    """Ground truth for online simulation: random-length attentive / drop epochs."""
    t0: float
    total_s: float
    seed: int = 1
    min_s: float = 6.0
    max_s: float = 15.0
    edges: list = field(default_factory=list)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        t, s = 0.0, 0
        while t < self.total_s + self.max_s:
            self.edges.append((self.t0 + t, s))
            t += rng.uniform(self.min_s, self.max_s)
            s ^= 1

    def state_at(self, t: float) -> int:
        s = 0
        for te, se in self.edges:
            if t >= te:
                s = se
            else:
                break
        return s


def record(reader, schedule: BlockSchedule, verbose: bool = True):
    """Pull samples for the whole schedule, printing a cue at each block change."""
    chunks, stamps = [], []
    schedule.t0 = local_clock()
    end = schedule.t0 + schedule.duration
    last_block = -1
    while True:
        now = local_clock()
        if now >= end:
            break
        b = schedule.block_of(now)
        if b is not None and b != last_block and verbose:
            print(f"  block {b + 1}/{len(schedule.labels)}  {CUES[schedule.labels[b]]}", flush=True)
            last_block = b
        data, ts = reader.pull()
        if data is not None:
            chunks.append(data)
            stamps.append(ts)
    return np.vstack(chunks), np.concatenate(stamps)


def make_windows(X, ts, sfreq, cfg: PipelineConfig, schedule: BlockSchedule,
                 step_s: float = 0.25, settle_s: float = 1.5):
    """Causally filter the continuous recording (same code as online) and cut
    windows that lie entirely inside one block, at least settle_s after its start."""
    fb = FilterBank(sfreq, cfg)
    broad, bands = fb.process(X)
    n_win = int(round(cfg.window_s * sfreq))
    step = max(1, int(round(step_s * sfreq)))
    W_b, W_bands, y, groups = [], [], [], []
    for end in range(n_win, len(X) + 1, step):
        t_first, t_last = ts[end - n_win], ts[end - 1]
        b = schedule.block_of(t_last)
        if b is None or schedule.block_of(t_first) != b:
            continue
        if t_first - (schedule.t0 + b * schedule.block_s) < settle_s:
            continue
        sl = slice(end - n_win, end)
        W_b.append(broad[sl])
        W_bands.append([bd[sl] for bd in bands])
        y.append(schedule.labels[b])
        groups.append(b // 2)  # each pair of consecutive blocks holds both classes
    return np.array(W_b), W_bands, np.array(y), np.array(groups)


def _cv(C, y, groups, cfg):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    z = np.full(len(y), np.nan)  # out-of-fold decision values
    for g in np.unique(groups):
        te, tr = groups == g, groups != g
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        z[te] = AttentionDecoder(cfg).fit(C[tr], y[tr]).logit_batch(C[te])
    ok = ~np.isnan(z)
    if ok.sum() == 0:
        return {"auc": np.nan, "bacc": np.nan}, z
    return {"auc": float(roc_auc_score(y[ok], z[ok])),
            "bacc": float(balanced_accuracy_score(y[ok], z[ok] > 0))}, z


def fit_bundle(X, ts, sfreq, ch_names, cfg: PipelineConfig, schedule: BlockSchedule,
               verbose: bool = True) -> dict:
    W_b, W_bands, y, groups = make_windows(X, ts, sfreq, cfg, schedule)
    if len(y) < 20:
        raise RuntimeError(f"Only {len(y)} usable calibration windows; record longer.")
    rej = ArtifactRejector(cfg)
    clean = rej.fit(W_b)
    C = np.stack([AttentionDecoder.band_covs(wb) for wb in W_bands])
    C, y, groups = C[clean], y[clean], groups[clean]

    cv, oof = {}, {}
    for clf in ("tslr", "mdm"):
        c2 = PipelineConfig.from_dict({**cfg.to_dict(), "classifier": clf})
        cv[clf], oof[clf] = _cv(C, y, groups, c2)
    dec = AttentionDecoder(cfg).fit(C, y)
    z = oof[cfg.classifier]
    ok = ~np.isnan(z)
    if ok.sum() >= 20:
        dec.calibrate(z[ok], y[ok])

    if verbose:
        print(f"\nwindows: {len(clean)} total, {clean.sum()} clean "
              f"({100 * (1 - clean.mean()):.1f}% rejected), "
              f"class balance drop={y.mean():.2f}")
        print("leave-one-block-pair-out CV:")
        for k, v in cv.items():
            mark = " <- selected" if k == cfg.classifier else ""
            print(f"  {k:5s} AUC={v['auc']:.3f}  balanced acc={v['bacc']:.3f}{mark}")

    return {"cfg": cfg.to_dict(), "sfreq": sfreq, "ch_names": list(ch_names),
            "rejector": rej, "decoder": dec, "cv": cv, "created": time.time()}


def save_bundle(bundle: dict, path: str):
    with open(path, "wb") as f:
        pickle.dump(bundle, f)


def load_bundle(path: str) -> dict:
    # NOTE: pickle runs code on load; only load model files you created yourself.
    with open(path, "rb") as f:
        return pickle.load(f)
