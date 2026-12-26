"""Pipeline configuration. One dataclass, shared by calibration and online runtime
so that filtering / windowing are guaranteed identical in both."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class PipelineConfig:
    # --- windowing -------------------------------------------------------
    window_s: float = 1.0          # covariance window length
    hop_s: float = 0.05            # a decision every 50 ms

    # --- causal filtering (IIR, state carried across chunks) -------------
    highpass_hz: float = 1.0
    lowpass_hz: float = 40.0       # broadband path, used for artifact checks
    notch_hz: float | None = 60.0  # 50.0 in EU/Asia, None to disable
    bands: tuple = ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0))  # theta, alpha, beta
    filter_order: int = 4

    # --- online artifact rejection ---------------------------------------
    ptp_max_uv: float = 150.0      # peak-to-peak per channel in window
    flat_min_uv: float = 0.5       # std below this = disconnected electrode
    potato_z: float = 2.5          # Riemannian potato z-score threshold
    potato_adapt: float = 0.002    # geodesic step towards each clean window

    # --- classifier --------------------------------------------------------
    classifier: str = "tslr"       # "tslr" (tangent space + logreg) or "mdm"
    recenter: bool = True          # Riemannian re-centering (session transfer)
    recenter_adapt: float = 0.0005 # online unsupervised re-centering step (0 = off)

    # --- decision layer ----------------------------------------------------
    ema_tau_s: float = 1.5         # time constant of p(drop) smoothing
    on_threshold: float = 0.65     # enter "drop" state above this (calibrated p)
    off_threshold: float = 0.35    # leave "drop" state below this
    min_dwell_s: float = 0.5       # minimum time in a state before switching

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> PipelineConfig:
        d = dict(d)
        if "bands" in d:
            d["bands"] = tuple(tuple(b) for b in d["bands"])
        return cls(**d)


DEFAULT_CH_NAMES = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "Oz", "O2"]
