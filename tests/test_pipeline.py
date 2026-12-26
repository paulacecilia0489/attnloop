"""Calibrate and run the full decoder on simulated EEG, faster than real time."""
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from attnloop.calibration import (
    BlockSchedule,
    RandomSchedule,
    fit_bundle,
    load_bundle,
    make_windows,
    save_bundle,
)
from attnloop.config import PipelineConfig
from attnloop.runtime import ClosedLoop, RunStats
from attnloop.sources import SimulatedEEGSource


def simulate(state_fn, seconds, noise_seed, **kw):
    src = SimulatedEEGSource(state_fn, seed=0, noise_seed=noise_seed, **kw)
    ts = np.arange(int(seconds * src.sfreq)) / src.sfreq
    return np.vstack([src._gen(c) for c in np.array_split(ts, len(ts) // 10)]).astype(float), ts, src


@pytest.fixture(scope="module")
def calibrated():
    sched = BlockSchedule.alternating(6, 15)
    sched.t0 = 0.0
    x, ts, src = simulate(sched.state_at, sched.duration, 0)
    cfg = PipelineConfig()
    return fit_bundle(x, ts, src.sfreq, src.ch_names, cfg, sched, verbose=False), x, ts, sched, src


def test_windows_stay_inside_one_block(calibrated):
    _, x, ts, sched, src = calibrated
    windows, _, y, groups = make_windows(x, ts, src.sfreq, PipelineConfig(), sched)
    assert windows.shape[1:] == (250, 8)
    for g in np.unique(groups):  # every CV fold must hold both classes
        assert set(y[groups == g]) == {0, 1}


def test_decodes_an_independent_session(calibrated, tmp_path):
    path = str(tmp_path / "model.pkl")
    save_bundle(calibrated[0], path)
    truth = RandomSchedule(t0=0.0, total_s=120)
    x, ts, src = simulate(truth.state_at, 120, 1)
    loop = ClosedLoop(load_bundle(path), SimpleNamespace(sfreq=src.sfreq, ch_names=src.ch_names),
                      feedback=[lambda *a: None], out_name="pytest")
    stats = RunStats()
    for i in range(0, len(ts), 5):
        loop.step(x[i:i + 5], ts[i:i + 5], stats, truth.state_at, t_warm=3.0)
    loop.close()
    y, p = np.array(stats.truth), np.array(stats.p_raw)
    ok = ~np.isnan(p)
    assert roc_auc_score(y[ok], p[ok]) > 0.7
    assert stats.rejected.get("amplitude", 0) > 0  # the simulator blinks


def test_rejector_flags_blink_and_dead_channel(calibrated):
    rej = calibrated[0]["rejector"]
    clean = np.random.default_rng(0).standard_normal((250, 8)) * 10
    blink = clean.copy()
    blink[100:150, 0] += 300
    dead = clean.copy()
    dead[:, 3] = 0
    assert rej.check(blink)[1] == "amplitude"
    assert rej.check(dead)[1] == "flat"


def test_channel_mismatch_is_refused(calibrated):
    with pytest.raises(ValueError, match="channels"):
        ClosedLoop(calibrated[0], SimpleNamespace(sfreq=250.0, ch_names=["a", "b"]))
