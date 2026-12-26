# attnloop

[![CI](https://github.com/paulacecilia0489/attnloop/actions/workflows/ci.yml/badge.svg)](https://github.com/paulacecilia0489/attnloop/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Real-time, closed-loop EEG pipeline that estimates when attention drops and sends a signal your
stimulus, game or cue can react to. Built on [BrainFlow](https://brainflow.org),
[MNE-LSL](https://mne.tools/mne-lsl) and Riemannian covariance classifiers.

- **Fast:** a decision every 50 ms, a few milliseconds after the newest sample reaches the computer
  ([measurements](#latency)).
- **Artifact-aware:** blinks, dead electrodes and muscle bursts are rejected online.
- **No headset needed to try it:** includes an EEG simulator with a known attention state.
- **Works with your hardware:** any BrainFlow board, or any device that already streams over LSL.

> [!IMPORTANT]
> **Status: research prototype, tested on simulated signals only.** It has not been validated on
> recordings from people. It is not a medical or safety device; don't use it to monitor drivers,
> operators or patients.

> [!NOTE]
> **Built with AI assistance.** The initial code, tests and documentation were written by Claude (Anthropic),
> working from my prompts and direction.

![One live run on simulated EEG: the decoder's attention-drop probability over time, above bars showing the true and decoded states](docs/demo.png)

*One live run using the [quick start](#quick-start) settings on simulated EEG. The decoded state (orange) found all four drops,
but a few seconds late and with one false alarm. Gaps in the line are rejected windows. See [Results](#results) for scores across ten simulated heads.*

## Why it exists

Experiments and games that respond to attention need a decoder that uses only past data, ignores blinks and muscle
bursts, and measures its own delay. attnloop puts those pieces in one small, readable pipeline that anyone can try
without a headset.

## How it works

```mermaid
flowchart LR
    A[EEG board<br/>via BrainFlow] --> L((LSL))
    S[Simulator] --> L
    L --> R[MNE-LSL reader]
    R --> F[Causal filter bank<br/>theta · alpha · beta]
    F --> G{Artifact gate}
    G -- clean --> C[Covariance per band<br/>Riemannian classifier]
    G -- rejected --> H[Hold last state]
    C --> D[Smoothing<br/>+ hysteresis]
    D --> O((LSL outputs))
    D --> B[Your callback]
    B -. feedback .-> P[Participant]
```

| Stage | What it does |
|---|---|
| Filtering | Stateful causal IIR filters. Calibration and live use share the same code, so there is no `filtfilt` mismatch. |
| Artifact gate | Peak-to-peak amplitude, flat-line, and an adaptive *Riemannian potato* [1]. |
| Features | One shrinkage (OAS) covariance per band over a 1 s window, re-centred on the session mean [2]. |
| Classifier | `tslr`: tangent space + logistic regression [3]. `mdm`: minimum distance to Riemannian mean. |
| Decision | Platt-scaled probability → exponential smoothing (1.5 s) → hysteresis. |

## Quick start

Requires Python 3.12 or later.

```bash
git clone https://github.com/paulacecilia0489/attnloop.git
cd attnloop
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

Calibrate on the simulator (1.5 min), then run the closed loop:

```bash
attnloop calibrate --source sim --blocks 6 --block-s 15 --out model.pkl
attnloop run --source sim --model model.pkl --duration 90
```

The run prints each `attention_drop` / `attention_recovered` event, then a latency and accuracy report.

## Using a real headset

> [!NOTE]
> These commands use BrainFlow's standard board interface, but they have not been tried on a physical board yet.

```bash
# OpenBCI Cyton = board id 0. Default protocol: 10 blocks x 40 s, about 7 minutes.
attnloop calibrate --source brainflow --board-id 0 --serial-port COM3 --out me.pkl
attnloop run       --source brainflow --board-id 0 --serial-port COM3 --model me.pkl --duration 600 --beep

# A device that already publishes an LSL stream
attnloop calibrate --source lsl --stream-name "MyAmp" --out me.pkl
attnloop run       --source lsl --stream-name "MyAmp" --model me.pkl
```

- Calibration alternates **FOCUS** (count backwards in sevens) and **DRIFT** (let your mind wander)
  blocks, then prints cross-validated scores. If the AUC is near 0.5, the model learned nothing useful.
- Data must be in **microvolts**. Set `--notch 50` where mains power is 50 Hz.
- Other board ids are in the [BrainFlow docs](https://brainflow.readthedocs.io/en/stable/SupportedBoards.html).
- If too many windows are rejected, check electrode contact first, then raise `--ptp-max`.

## Closing the loop

From any program on the network, subscribe to the marker stream:

```python
from mne_lsl.lsl import StreamInlet, resolve_streams

inlet = StreamInlet(resolve_streams(timeout=10, name="AttentionDecoder-Markers")[0])
inlet.open_stream()
while True:
    marker, t = inlet.pull_sample(timeout=1.0)
    if t is not None:
        print(marker[0], t)  # "attention_drop" or "attention_recovered"
```

`AttentionDecoder` is a second stream carrying `[p_drop, p_drop_smooth, state, latency_ms]` for every
decision. In Python you can also pass callbacks, which run on their own thread so they can't stall the loop:

```python
ClosedLoop(bundle, reader, feedback=[lambda event, p, t: my_task.adapt(event)])
```

## Results

### Latency

Time from the newest sample's LSL timestamp to the decision being pushed, measured on every decision.
One Windows 11 PC, Python 3.12, about 1,200 decisions per run.

| Source | Reader | Median | p95 | p99 | Max | Under 50 ms |
|---|---|---|---|---|---|---|
| Simulator, 8 channels | `inlet` (default) | 4.6 ms | 11.6 ms | 15.7 ms | 33.9 ms | 100% |
| Simulator, 8 channels | `stream` | 7.4 ms | 16.8 ms | 23.5 ms | 52.1 ms | 99.92% |
| BrainFlow synthetic board, 16 channels | `inlet` (default) | 4.7 ms | 10.3 ms | 13.9 ms | 22.5 ms | 100% |

The PC was in light use during these runs. Tail latency varies with load: across all runs so far, p99 ranged
from 4 to 26 ms. This is ordinary desktop scheduling, not a hard real-time guarantee. `attnloop run` prints these figures for your own setup.

**Not included:** the time the headset takes to get a sample to the computer. That is invisible to
software, because samples are stamped on arrival, and Bluetooth or USB buffering can add tens of
milliseconds. To measure it, record a photodiode or trigger pulse on a spare channel.

### Accuracy (simulated)

Ten simulated heads. Each is calibrated on one session and tested on a separate 5-minute session with
different noise and a random schedule of 6–15 s attention changes.

| Calibration | Classifier | Per-window AUC (range) | State balanced accuracy (range) | Drops detected | Median delay |
|---|---|---|---|---|---|
| 6 × 15 s (quick start) | `tslr` | 0.83 (0.77–0.88) | 0.55 (0.49–0.66) | 78 / 145 | 4.5 s |
| 6 × 15 s (quick start) | `mdm` | 0.84 (0.78–0.88) | 0.59 (0.51–0.66) | 123 / 145 | 3.9 s |
| 10 × 40 s (default) | `tslr` | 0.85 (0.81–0.88) | 0.62 (0.55–0.67) | 130 / 145 | 3.6 s |
| 10 × 40 s (default) | `mdm` | 0.85 (0.79–0.87) | 0.61 (0.53–0.67) | 131 / 145 | 3.5 s |

How to read this:

- Single windows separate the two states well, but the **final on/off state is only modestly accurate**.
  Smoothing makes it lag each change by several seconds, which costs a lot when states last 6–15 s.
- **Low latency is not fast detection.** The loop answers within milliseconds, but noticing a lapse takes seconds.
- For short calibrations, use `--classifier mdm`.
- The simulator is a simplified model (alpha and theta power rise during a drop). Don't expect these
  numbers to carry over to people.

Reproduce with `python benchmarks/simulated_accuracy.py`, which takes several minutes. Use `--heads 3` for a quick look.
The figure at the top comes from `python benchmarks/demo_figure.py`, which needs matplotlib.

## Tuning

Settings live in [`attnloop/config.py`](attnloop/config.py) and are saved with each model, so recalibrate after changing them.

| Setting | Default | Effect |
|---|---|---|
| `ema_tau_s` | 1.5 s | Lower reacts sooner but gives more false alarms |
| `on_threshold` / `off_threshold` | 0.65 / 0.35 | Move closer together for more sensitive switching |
| `window_s` | 1.0 s | Shorter is quicker but gives noisier covariances |
| `recenter_adapt` | 0.0005 | How fast the model follows session drift; 0 disables it |

## Known limitations

- While windows are being rejected the last state is held, however long that lasts.
- A very long lapse slowly pulls the adaptive reference towards the "drop" state.
- Streams are matched to models by channel count and sampling rate, not by channel name or order.
- Models are Python pickles, which can run code when loaded. **Only open model files you made yourself.**

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

Tests check the Riemannian maths against pyRiemann and scikit-learn, and run a full calibrate-and-decode
session on simulated EEG.

`--source synthetic` streams BrainFlow's synthetic board for testing acquisition and latency. Its signal has
nothing to do with attention and exceeds the default amplitude limit, so calibrate it with `--ptp-max 5000`.

| Path | Contents |
|---|---|
| `attnloop/sources.py`, `readers.py` | BrainFlow bridge, simulator, LSL readers |
| `attnloop/dsp.py`, `artifacts.py` | Filter bank, ring buffer, artifact rejection |
| `attnloop/riemann.py`, `model.py` | Riemannian geometry, classifiers |
| `attnloop/calibration.py`, `runtime.py`, `cli.py` | Protocol and training, live loop, command line |

If pip fails on Windows with a "path too long" error, put the virtual environment in a short path such as `C:\venvs\attnloop`.

## References

1. Barachant, Andreev & Congedo (2013). The Riemannian Potato: an automatic and adaptive artifact detection
   method for online experiments using Riemannian geometry. *TOBI Workshop IV*.
2. Zanini et al. (2018). Transfer learning: a Riemannian geometry framework with applications to
   brain–computer interfaces. *IEEE Transactions on Biomedical Engineering*, 65(5).
3. Barachant et al. (2012). Multiclass brain–computer interface classification by Riemannian geometry.
   *IEEE Transactions on Biomedical Engineering*, 59(4).

## License

[MIT](LICENSE)
