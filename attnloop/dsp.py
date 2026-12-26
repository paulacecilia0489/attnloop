"""Causal streaming DSP: stateful IIR filters and contiguous ring buffers.

All filtering is causal (sosfilt with carried state), so the exact same code path
produces the calibration data and the online data: there is no filtfilt/online
mismatch.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

from .config import PipelineConfig


class StreamingSOS:
    """Second-order-sections filter that keeps its state between chunks."""

    def __init__(self, sos: np.ndarray):
        self.sos = np.asarray(sos, dtype=np.float64)
        self._zi_unit = sosfilt_zi(self.sos)[:, :, None]  # (n_sec, 2, 1)
        self.zi: np.ndarray | None = None

    def reset(self):
        self.zi = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (n_samples, n_channels)."""
        if self.zi is None:
            # steady-state init for a constant input equal to the first sample:
            # kills the big DC-offset transient typical of dry/active electrodes.
            self.zi = self._zi_unit * x[0][None, None, :]
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


class FilterBank:
    """pre (high-pass + notch) -> broadband low-pass and N band-passes."""

    def __init__(self, sfreq: float, cfg: PipelineConfig):
        nyq = sfreq / 2.0
        pre = [butter(2, cfg.highpass_hz, "highpass", fs=sfreq, output="sos")]
        if cfg.notch_hz and cfg.notch_hz < nyq:
            b, a = iirnotch(cfg.notch_hz, Q=30.0, fs=sfreq)
            pre.append(tf2sos(b, a))
        self.pre = StreamingSOS(np.vstack(pre))
        lp = min(cfg.lowpass_hz, 0.9 * nyq)
        self.broad = StreamingSOS(butter(cfg.filter_order, lp, "lowpass", fs=sfreq, output="sos"))
        self.bands = [
            StreamingSOS(butter(cfg.filter_order, (lo, min(hi, 0.9 * nyq)), "bandpass",
                                fs=sfreq, output="sos"))
            for lo, hi in cfg.bands
        ]

    def process(self, x: np.ndarray):
        p = self.pre(x)
        return self.broad(p), [f(p) for f in self.bands]


class RingBuffer:
    """Fixed-length buffer whose view() is always contiguous, oldest -> newest.

    Each sample is written twice (at i and i+n), so the last n samples are the
    slice buf[i:i+n] with no copy or np.roll.
    """

    def __init__(self, n: int, n_ch: int):
        self.n = n
        self.buf = np.zeros((2 * n, n_ch))
        self.i = 0
        self.count = 0

    def extend(self, x: np.ndarray):
        m = len(x)
        if m >= self.n:
            x, m = x[-self.n:], self.n
        idx = (self.i + np.arange(m)) % self.n
        self.buf[idx] = x
        self.buf[idx + self.n] = x
        self.i = (self.i + m) % self.n
        self.count = min(self.count + m, self.n)

    @property
    def full(self) -> bool:
        return self.count >= self.n

    def view(self) -> np.ndarray:
        return self.buf[self.i:self.i + self.n]
