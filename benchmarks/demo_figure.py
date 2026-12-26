"""Draws docs/demo.png from one live run on the simulator (needs matplotlib).

  attnloop calibrate --source sim --blocks 6 --block-s 15 --out model.pkl
  python benchmarks/demo_figure.py --model model.pkl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mne_lsl.lsl import local_clock

from attnloop.calibration import RandomSchedule, load_bundle
from attnloop.readers import make_reader
from attnloop.runtime import ClosedLoop, console_feedback
from attnloop.sources import SimulatedEEGSource, start_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.pkl")
    ap.add_argument("--duration", type=float, default=90.0)
    ap.add_argument("--out", default="docs/demo.png")
    args = ap.parse_args()

    # Same simulated head, noise and schedule as `attnloop run --source sim`
    truth = RandomSchedule(t0=local_clock() + 1.0, total_s=args.duration + 5, seed=1)
    src = SimulatedEEGSource(state_fn=truth.state_at, seed=0, noise_seed=1, line_hz=60.0)
    start_source(src)
    reader = make_reader("inlet", src.stream_name)
    try:
        stats = ClosedLoop(load_bundle(args.model), reader, feedback=[console_feedback]).run(
            args.duration, truth_fn=truth.state_at)
    finally:
        reader.close()
        src.stop()
    print(stats.report())

    t = np.asarray(stats.t_dec) - stats.t_dec[0]
    fig, (ax, bar) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, height_ratios=[3, 1.2])
    ax.plot(t, stats.p_raw, color="#4269d0", lw=0.8)
    ax.set(ylabel="p(attention drop)", ylim=(0, 1), xlim=(0, t[-1]),
           title="attnloop on simulated EEG: one live run")
    for row, (label, y, color) in enumerate([("True state", stats.truth, "#9aa0a6"),
                                             ("Decoded state", stats.pred, "#e8590c")]):
        bar.fill_between(t, 1 - row + 0.12, 1 - row + 0.88, where=np.asarray(y) == 1,
                         step="post", color=color, lw=0)
        bar.text(-0.01, 1 - row + 0.5, label, transform=bar.get_yaxis_transform(), ha="right", va="center")
    bar.set(yticks=[], ylim=(0, 2), xlabel="Time (s). Colored blocks: attention drop")
    for a in (ax, bar):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved figure -> {args.out}")


if __name__ == "__main__":
    main()
