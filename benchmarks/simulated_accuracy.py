"""Faster-than-real-time accuracy benchmark over several simulated heads.

Each head is calibrated on one session and scored on a second session with a
different noise realisation and a random attention schedule. Samples go through
the same fit_bundle() / ClosedLoop.step() code as the live system, but bypass
LSL input, so latency figures from this script are meaningless and not printed.

    python benchmarks/simulated_accuracy.py --heads 10
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # parallelism is per process

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attnloop.calibration import BlockSchedule, RandomSchedule, fit_bundle
from attnloop.config import PipelineConfig
from attnloop.runtime import ClosedLoop, RunStats
from attnloop.sources import SimulatedEEGSource


def simulate(state_fn, seconds, seed, noise_seed):
    src = SimulatedEEGSource(state_fn, seed=seed, noise_seed=noise_seed)
    ts = np.arange(int(seconds * src.sfreq)) / src.sfreq
    x = np.vstack([src._gen(c) for c in np.array_split(ts, len(ts) // 10)])
    return x.astype(float), ts, src


def evaluate(head, blocks, block_s, test_s, classifier="tslr"):
    cfg = PipelineConfig(classifier=classifier)
    sched = BlockSchedule.alternating(blocks, block_s, seed=head)
    sched.t0 = 0.0
    x, ts, src = simulate(sched.state_at, sched.duration, head, 0)
    bundle = fit_bundle(x, ts, src.sfreq, src.ch_names, cfg, sched, verbose=False)

    truth = RandomSchedule(t0=0.0, total_s=test_s, seed=1000 + head)
    x, ts, src = simulate(truth.state_at, test_s, head, 1)
    loop = ClosedLoop(bundle, SimpleNamespace(sfreq=src.sfreq, ch_names=src.ch_names),
                      feedback=[lambda *a: None], out_name=f"bench-{head}")
    stats = RunStats()
    for i in range(0, len(ts), 5):
        loop.step(x[i:i + 5], ts[i:i + 5], stats, truth.state_at, t_warm=3.0)
    loop.close()

    y, s, t, p = map(np.asarray, (stats.truth, stats.pred, stats.t_dec, stats.p_raw))
    ok = ~np.isnan(p)
    delays, n = [], 0
    for i in np.flatnonzero(np.diff(y) == 1) + 1:
        n += 1
        if s[i]:  # state was already "drop" at onset: a stale alarm, not a detection
            continue
        j = i
        while j < len(y) and y[j] == 1 and s[j] == 0:
            j += 1
        if j < len(y) and y[j] == 1:
            delays.append(t[j] - t[i])
    return dict(auc=roc_auc_score(y[ok], p[ok]), bacc=balanced_accuracy_score(y, s),
                delays=delays, onsets=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--heads", type=int, default=10)
    ap.add_argument("--test-s", type=float, default=300)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    configs = [(b, s, c) for b, s in ((6, 15), (10, 40)) for c in ("tslr", "mdm")]
    print("calibration  classifier  window AUC (mean, range)   state bal.acc (mean, range)  "
          "onsets detected  median delay")
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {cfg: [ex.submit(evaluate, h, cfg[0], cfg[1], a.test_s, cfg[2])
                      for h in range(a.heads)] for cfg in configs}
        for (blocks, block_s, clf), fs in futs.items():
            r = [f.result() for f in fs]
            auc, ba = (np.array([q[k] for q in r]) for k in ("auc", "bacc"))
            d = np.concatenate([q["delays"] for q in r])
            print(f"{blocks}x{block_s}s".ljust(13) + clf.ljust(12) +
                  f"{auc.mean():.2f}  {auc.min():.2f}-{auc.max():.2f}".ljust(27) +
                  f"{ba.mean():.2f}  {ba.min():.2f}-{ba.max():.2f}".ljust(29) +
                  f"{len(d)}/{sum(q['onsets'] for q in r)}".ljust(17) +
                  f"{np.median(d):.1f} s", flush=True)


if __name__ == "__main__":
    main()
