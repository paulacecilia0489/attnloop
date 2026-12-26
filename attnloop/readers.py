"""LSL readers returning only *new* samples: (data (n, ch) float64, ts (n,)).

InletReader    - mne_lsl.lsl.StreamInlet; blocks on pull_sample so the loop wakes
                 as soon as a sample lands (lowest latency, no busy-wait).
StreamLSLReader - mne_lsl.stream.StreamLSL; its background acquisition thread
                 fills a ring buffer which we poll. Convenient (MNE Info,
                 montage, recording) but adds up to one acquisition_delay.
"""
from __future__ import annotations

import time

import numpy as np
from mne_lsl.lsl import StreamInlet, resolve_streams

_EMPTY = (None, None)


class InletReader:
    def __init__(self, name: str, timeout: float = 10.0, wait_s: float = 0.02):
        infos = resolve_streams(timeout=timeout, name=name)
        if not infos:
            raise RuntimeError(f"No LSL stream named {name!r} found")
        sinfo = infos[0]
        self.inlet = StreamInlet(sinfo, max_buffered=10, processing_flags=["clocksync"])
        self.inlet.open_stream(timeout=timeout)
        self.sfreq = float(sinfo.sfreq)
        self.ch_names = list(sinfo.get_channel_names() or [f"ch{i}" for i in range(sinfo.n_channels)])
        self.wait_s = wait_s

    def pull(self):
        first, t = self.inlet.pull_sample(timeout=self.wait_s)  # wakes on arrival
        if first is None or t is None or len(first) == 0:
            return _EMPTY
        rest, ts = self.inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if ts is not None and len(ts):
            data = np.vstack([np.asarray(first, dtype=np.float64)[None, :],
                              np.asarray(rest, dtype=np.float64)])
            return data, np.concatenate([[t], ts])
        return np.asarray(first, dtype=np.float64)[None, :], np.array([t])

    def close(self):
        self.inlet.close_stream()


class StreamLSLReader:
    def __init__(self, name: str, bufsize: float = 4.0, acquisition_delay: float = 0.001,
                 poll_s: float = 0.0005):
        from mne_lsl.stream import StreamLSL

        self.stream = StreamLSL(bufsize=bufsize, name=name).connect(
            acquisition_delay=acquisition_delay, processing_flags=["clocksync"], timeout=10)
        self.sfreq = float(self.stream.info["sfreq"])
        self.ch_names = list(self.stream.ch_names)
        self.bufsize = bufsize
        self.last_ts = -np.inf
        self.poll_s = poll_s

    def pull(self):
        n = self.stream.n_new_samples
        if n == 0:
            time.sleep(self.poll_s)
            return _EMPTY
        win = min((n + 4) / self.sfreq, self.bufsize)
        data, ts = self.stream.get_data(winsize=win)
        m = ts > self.last_ts
        if not m.any():
            return _EMPTY
        self.last_ts = ts[m][-1]
        return np.ascontiguousarray(data[:, m].T, dtype=np.float64), ts[m]

    def close(self):
        self.stream.disconnect()


def make_reader(kind: str, name: str):
    if kind == "inlet":
        return InletReader(name)
    if kind == "stream":
        return StreamLSLReader(name)
    raise ValueError(kind)
