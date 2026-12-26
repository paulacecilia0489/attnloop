"""Riemannian attention-drop decoder.

Features: one OAS-shrunk covariance per frequency band (theta / alpha / beta by
default). Attention drops show up mostly as a rise in posterior alpha and
frontal theta power plus changes in their spatial structure, and covariance
matrices capture both.

Classifiers
  tslr - re-centered tangent-space vectors of every band, concatenated, then
         standardised L2 logistic regression (Barachant 2012). Default; gives
         calibrated probabilities.
  mdm  - minimum distance to Riemannian class means, summed over bands
         (softmax of -d^2).

Re-centering (Zanini et al., 2018): each band's covariances are whitened by
that band's session mean, M^-1/2 C M^-1/2, so the decoder sees the data
relative to the current session's resting point. Online, M follows clean
windows with a small geodesic step, which handles electrode impedance drift
and cross-session shifts without labels.

The online predict path uses NumPy/SciPy only, with no scikit-learn calls.
"""
from __future__ import annotations

import numpy as np

from . import riemann as rm
from .config import PipelineConfig


class AttentionDecoder:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.refs: list[np.ndarray] = []
        self.ref_isqrt: list[np.ndarray] = []
        # tslr
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        # mdm
        self.class_means: list[list[np.ndarray]] = []
        # Platt scaling of the decision value (set by calibrate())
        self.platt: tuple[float, float] = (1.0, 0.0)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def band_covs(band_windows) -> np.ndarray:
        """list of (n_samples, n_ch) per band -> (n_bands, n_ch, n_ch)."""
        return np.stack([rm.oas_cov(w) for w in band_windows])

    def _set_refs(self, refs):
        self.refs = [r.copy() for r in refs]
        self.ref_isqrt = [rm.invsqrtm(r) for r in self.refs]

    def _features(self, C: np.ndarray) -> np.ndarray:
        """C: (..., n_bands, ch, ch) -> (..., n_feat)."""
        return np.concatenate(
            [rm.tangent(C[..., b, :, :], self.ref_isqrt[b]) for b in range(C.shape[-3])], axis=-1)

    # ----------------------------------------------------------------- fit
    def fit(self, C: np.ndarray, y: np.ndarray) -> AttentionDecoder:
        """C: (n_win, n_bands, ch, ch); y: 1 = attention drop, 0 = attentive."""
        n_bands, n_ch = C.shape[1], C.shape[2]
        if self.cfg.recenter:
            self._set_refs([rm.mean_riemann(C[:, b]) for b in range(n_bands)])
        else:
            self._set_refs([np.eye(n_ch)] * n_bands)

        if self.cfg.classifier == "tslr":
            from sklearn.linear_model import LogisticRegressionCV

            X = self._features(C)
            self.mean_, self.scale_ = X.mean(0), X.std(0) + 1e-12
            lr = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=4, max_iter=2000,
                                      class_weight="balanced", scoring="roc_auc")
            lr.fit((X - self.mean_) / self.scale_, y)
            self.w_, self.b_ = lr.coef_.ravel().copy(), float(lr.intercept_[0])
        elif self.cfg.classifier == "mdm":
            self.class_means = []
            for b in range(n_bands):
                P = self.ref_isqrt[b]
                Cw = P @ C[:, b] @ P
                self.class_means.append([rm.mean_riemann(Cw[y == k]) for k in (0, 1)])
        else:
            raise ValueError(self.cfg.classifier)
        return self

    # ------------------------------------------------------------- predict
    def logit(self, C: np.ndarray) -> float:
        """C: (n_bands, ch, ch) for one window -> uncalibrated decision value."""
        if self.cfg.classifier == "tslr":
            return float(((self._features(C) - self.mean_) / self.scale_) @ self.w_ + self.b_)
        z = 0.0
        for b, P in enumerate(self.ref_isqrt):
            Cw = P @ C[b] @ P
            d0 = rm.distance(Cw, self.class_means[b][0])
            d1 = rm.distance(Cw, self.class_means[b][1])
            z += d0 * d0 - d1 * d1
        return z

    def calibrate(self, oof_logits: np.ndarray, y: np.ndarray):
        """Platt scaling fitted on out-of-fold decision values, so p(drop) is a
        calibrated probability and the decision thresholds mean something."""
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e3).fit(oof_logits[:, None], y)
        self.platt = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))

    def proba(self, C: np.ndarray) -> float:
        a, b = self.platt
        return float(1.0 / (1.0 + np.exp(-(a * self.logit(C) + b))))

    def logit_batch(self, C: np.ndarray) -> np.ndarray:
        return np.array([self.logit(c) for c in C])

    def adapt(self, C: np.ndarray):
        """Unsupervised re-centering step on a clean window."""
        a = self.cfg.recenter_adapt
        if not self.cfg.recenter or a <= 0:
            return
        for b in range(len(self.refs)):
            self.refs[b] = rm.geodesic(self.refs[b], C[b], a)
            self.ref_isqrt[b] = rm.invsqrtm(self.refs[b])
