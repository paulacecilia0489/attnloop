"""EEG sources that publish to LSL.

BrainFlowSource  - any BrainFlow board (OpenBCI, Muse, Unicorn, ... or the
                   built-in SYNTHETIC_BOARD) bridged onto an LSL outlet.
SimulatedEEGSource - realistic-ish synthetic EEG whose alpha/theta power follows
                   a known attention state, plus random blinks. Used for
                   end-to-end testing because the ground truth is known.

Each source runs in its own thread and stamps samples with the LSL clock. The
newest sample in each chunk is stamped "now", earlier ones are back-dated by
the sample period, so downstream latency = decision time - newest-sample stamp
measures everything from the moment the host received the sample.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np
from mne_lsl.lsl import StreamInfo, StreamOutlet, local_clock
from scipy.signal import butter, lfilter, lfilter_zi, sosfilt, sosfilt_zi

from .config import DEFAULT_CH_NAMES


def _make_outlet(name: str, ch_names: list[str], sfreq: float, source_id: str) -> StreamOutlet:
    info = StreamInfo(name, "EEG", len(ch_names), sfreq, "float32", source_id)
    info.set_channel_names(list(ch_names))
    info.set_channel_types("eeg")
    # chunk_size=1: hand every sample to liblsl immediately, no outlet-side batching
    return StreamOutlet(info, chunk_size=1)


class _LSLSource(threading.Thread):
    def __init__(self, name: str):
        super().__init__(daemon=True, name=f"src-{name}")
        self.stream_name = name
        self._stop_evt = threading.Event()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.ch_names: list[str] = []
        self.sfreq: float = 0.0

    def stop(self):
        self._stop_evt.set()


# ---------------------------------------------------------------------------
class BrainFlowSource(_LSLSource):
    def __init__(self, board_id: int, serial_port: str = "", mac_address: str = "",
                 ip_address: str = "", ip_port: int = 0, other_info: str = "",
                 name: str = "BrainFlowEEG", poll_s: float = 0.001):
        super().__init__(name)
        from brainflow.board_shim import BoardShim, BrainFlowInputParams

        BoardShim.disable_board_logger()
        p = BrainFlowInputParams()
        p.serial_port, p.mac_address = serial_port, mac_address
        p.ip_address, p.ip_port, p.other_info = ip_address, ip_port, other_info
        self.board_id = board_id
        self.board = BoardShim(board_id, p)
        self.poll_s = poll_s
        self.eeg_rows = BoardShim.get_eeg_channels(board_id)
        self.sfreq = float(BoardShim.get_sampling_rate(board_id))
        try:
            self.ch_names = list(BoardShim.get_eeg_names(board_id))
        except Exception:
            self.ch_names = [f"EEG{i + 1}" for i in range(len(self.eeg_rows))]
        if len(self.ch_names) != len(self.eeg_rows):
            self.ch_names = [f"EEG{i + 1}" for i in range(len(self.eeg_rows))]

    def run(self):
        try:
            self.board.prepare_session()
            self.board.start_stream(45000)
            outlet = _make_outlet(self.stream_name, self.ch_names, self.sfreq, f"bf-{self.board_id}")
            dt = 1.0 / self.sfreq
            self.ready.set()
            while not self._stop_evt.is_set():
                n = self.board.get_board_data_count()
                if n == 0:
                    time.sleep(self.poll_s)
                    continue
                data = self.board.get_board_data(n)
                eeg = np.ascontiguousarray(data[self.eeg_rows].T, dtype=np.float32)
                now = local_clock()
                ts = now - (n - 1 - np.arange(n)) * dt
                outlet.push_chunk(eeg, ts)
        except BaseException as e:  # surfaced to the main thread
            self.error = e
            self.ready.set()
        finally:
            try:
                self.board.stop_stream()
            except Exception:
                pass
            try:
                self.board.release_session()
            except Exception:
                pass


# ---------------------------------------------------------------------------
class SimulatedEEGSource(_LSLSource):
    """8-channel EEG model.

    background: spatially mixed 1/f noise + sensor noise + line noise + DC drift
    alpha (8-12 Hz, parieto-occipital) and theta (4-7 Hz, fronto-central)
    narrow-band sources whose amplitude rises when state_fn(t) == 1
    ("attention drop"), with a ~0.3 s physiological time constant.
    blinks: Poisson, frontal, ~150 uV.
    """

    ALPHA_PAT = np.array([0.1, 0.1, 0.3, 0.5, 0.8, 1.0, 1.0, 1.0])
    THETA_PAT = np.array([0.4, 0.4, 1.0, 0.8, 0.5, 0.2, 0.2, 0.2])
    BLINK_PAT = np.array([1.0, 1.0, 0.4, 0.15, 0.05, 0.0, 0.0, 0.0])

    def __init__(self, state_fn: Callable[[float], int] | None = None, sfreq: float = 250.0,
                 name: str = "SimEEG", blink_rate_hz: float = 0.15, line_hz: float = 60.0,
                 alpha_gain: float = 0.6, theta_gain: float = 0.4, seed: int = 0,
                 noise_seed: int | None = None):
        super().__init__(name)
        self.state_fn = state_fn or (lambda t: 0)
        self.sfreq = sfreq
        self.ch_names = list(DEFAULT_CH_NAMES)
        self.blink_rate = blink_rate_hz
        self.line_hz = line_hz
        self.alpha_gain, self.theta_gain = alpha_gain, theta_gain
        self.rng = np.random.default_rng(seed)
        n = len(self.ch_names)
        # spatial mixing of background noise (volume conduction)
        A = np.eye(n) + 0.35 * self.rng.standard_normal((n, n)) / np.sqrt(n)
        self.mix = A
        # Kellet pink-noise filter
        self.pink_b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
        self.pink_a = np.array([1, -2.494956002, 2.017265875, -0.522189400])
        self.pink_zi = np.tile(lfilter_zi(self.pink_b, self.pink_a)[:, None] * 0, (1, n))
        self.a_sos = butter(4, (8.5, 11.5), "bandpass", fs=sfreq, output="sos")
        self.t_sos = butter(4, (4.5, 7.0), "bandpass", fs=sfreq, output="sos")
        self.a_zi = sosfilt_zi(self.a_sos) * 0
        self.t_zi = sosfilt_zi(self.t_sos) * 0
        # unit-variance normalisation of the narrow-band sources
        probe = self.rng.standard_normal(20000)
        self.a_norm = 1.0 / sosfilt(self.a_sos, probe)[2000:].std()
        self.t_norm = 1.0 / sosfilt(self.t_sos, probe)[2000:].std()
        self.p_norm = 1.0 / lfilter(self.pink_b, self.pink_a, probe)[2000:].std()
        tau = 0.3
        self.k = 1.0 - np.exp(-1.0 / (tau * sfreq))
        self.level = 0.0
        self.dc = self.rng.uniform(-300, 300, n)
        # `seed` fixes the simulated head (mixing, electrode offsets); `noise_seed`
        # picks the noise/blink realisation, so a test session can use the same
        # head as calibration without replaying the same random numbers.
        if noise_seed is not None:
            self.rng = np.random.default_rng([seed, noise_seed])
        self.blink_left = np.zeros(0)
        bt = np.arange(int(0.4 * sfreq)) / sfreq
        self.blink_wave = 150.0 * np.exp(-((bt - 0.15) / 0.06) ** 2)
        self.n_sent = 0

    def _gen(self, ts: np.ndarray) -> np.ndarray:
        m, n = len(ts), len(self.ch_names)
        rng = self.rng
        # amplitude envelope follows the hidden state with a first-order lag
        target = np.array([float(self.state_fn(t)) for t in ts])
        lvl = np.empty(m)
        L = self.level
        for i in range(m):
            L += self.k * (target[i] - L)
            lvl[i] = L
        self.level = L

        pink, self.pink_zi = lfilter(self.pink_b, self.pink_a, rng.standard_normal((m, n)),
                                     axis=0, zi=self.pink_zi)
        x = 8.0 * self.p_norm * pink @ self.mix.T
        a_src, self.a_zi = sosfilt(self.a_sos, rng.standard_normal(m), zi=self.a_zi)
        t_src, self.t_zi = sosfilt(self.t_sos, rng.standard_normal(m), zi=self.t_zi)
        x += np.outer(5.0 * self.a_norm * a_src * (1 + self.alpha_gain * lvl), self.ALPHA_PAT)
        x += np.outer(3.0 * self.t_norm * t_src * (1 + self.theta_gain * lvl), self.THETA_PAT)
        x += 1.5 * rng.standard_normal((m, n))
        x += 2.0 * np.sin(2 * np.pi * self.line_hz * ts)[:, None]
        self.dc += 0.05 * rng.standard_normal(n)  # slow electrode drift
        x += self.dc

        # blinks
        buf = np.zeros(m + len(self.blink_wave))
        buf[: len(self.blink_left)] += self.blink_left  # tail of earlier blinks
        for i in np.flatnonzero(rng.random(m) < self.blink_rate / self.sfreq):
            buf[i:i + len(self.blink_wave)] += self.blink_wave
        self.blink_left = buf[m:]
        x += np.outer(buf[:m], self.BLINK_PAT)
        return x.astype(np.float32)

    def run(self):
        try:
            outlet = _make_outlet(self.stream_name, self.ch_names, self.sfreq, "sim-eeg")
            t0 = local_clock()
            self.ready.set()
            while not self._stop_evt.is_set():
                due = int((local_clock() - t0) * self.sfreq) + 1 - self.n_sent
                if due <= 0:
                    time.sleep(0.0005)
                    continue
                ts = t0 + (self.n_sent + np.arange(due)) / self.sfreq
                outlet.push_chunk(self._gen(ts), ts)
                self.n_sent += due
        except BaseException as e:
            self.error = e
            self.ready.set()


def start_source(src: _LSLSource, timeout: float = 15.0) -> _LSLSource:
    src.start()
    if not src.ready.wait(timeout):
        raise TimeoutError("EEG source did not start")
    if src.error:
        raise RuntimeError(f"EEG source failed: {src.error!r}") from src.error
    return src
