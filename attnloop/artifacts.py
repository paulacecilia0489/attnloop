"""Online artifact rejection.

Three cheap tests per window, in order of cost:
  1. amplitude: any channel peak-to-peak > ptp_max_uv  (blinks, movement, pops)
  2. flat:      any channel std < flat_min_uv           (lost contact)
  3. Riemannian potato: z-scored log Riemannian distance of the broadband
     covariance to a reference mean (Barachant et al., 2013). Catches
     multichannel artifacts that stay under the amplitude limit (EMG bursts,
     jaw clench, cable sway). The reference follows clean windows along the
     geodesic so it tracks slow drift without absorbing artifacts.
"""
from __future__ import annotations

import numpy as np

from . import riemann as rm
from .config import PipelineConfig


class ArtifactRejector:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.M: np.ndarray | None = None
        self.mu = 0.0
        self.var = 1.0

    # ------------------------------------------------------------------ fit
    def _hard_checks(self, win: np.ndarray) -> str:
        if (np.ptp(win, axis=0) > self.cfg.ptp_max_uv).any():
            return "amplitude"
        if (win.std(axis=0) < self.cfg.flat_min_uv).any():
            return "flat"
        return ""

    def fit(self, broad_windows: np.ndarray) -> np.ndarray:
        """broad_windows: (n_win, n_samples, n_ch). Returns boolean clean mask."""
        hard_ok = np.array([self._hard_checks(w) == "" for w in broad_windows])
        if hard_ok.sum() < 10:
            raise RuntimeError(
                f"Only {hard_ok.sum()} of {len(broad_windows)} calibration windows pass the "
                "amplitude/flat checks: check electrode contact or raise ptp_max_uv."
            )
        covs = np.array([rm.oas_cov(w) for w in broad_windows])
        keep = hard_ok.copy()
        for _ in range(3):  # iterative outlier trimming of the reference
            self.M = rm.mean_riemann(covs[keep])
            logd = np.log([rm.distance(C, self.M) for C in covs])
            self.mu = float(logd[keep].mean())
            self.var = float(logd[keep].var() + 1e-12)
            keep = hard_ok & ((logd - self.mu) / np.sqrt(self.var) < self.cfg.potato_z)
        return keep

    # --------------------------------------------------------------- online
    def check(self, win: np.ndarray) -> tuple[bool, str, float]:
        """win: (n_samples, n_ch) broadband window. Returns (ok, reason, z)."""
        reason = self._hard_checks(win)
        if reason:
            return False, reason, np.nan
        C = rm.oas_cov(win)
        logd = np.log(rm.distance(C, self.M))
        z = (logd - self.mu) / np.sqrt(self.var)
        if z > self.cfg.potato_z:
            return False, "potato", float(z)
        a = self.cfg.potato_adapt
        if a > 0:
            self.M = rm.geodesic(self.M, C, a)
            d = logd - self.mu
            self.mu += a * d
            self.var = (1 - a) * (self.var + a * d * d)
        return True, "", float(z)
