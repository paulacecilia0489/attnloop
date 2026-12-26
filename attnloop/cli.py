"""Command-line entry points.

  python -m attnloop calibrate --source sim --out model.pkl
  python -m attnloop run       --source sim --model model.pkl --duration 120

Sources:
  sim               simulated EEG with known attention state (for testing)
  synthetic         BrainFlow SYNTHETIC_BOARD (plumbing/latency test only)
  brainflow         real board: --board-id N plus --serial-port / --mac / --ip
  lsl               an existing LSL stream (--stream-name), e.g. from a vendor app
"""
from __future__ import annotations

import argparse
import sys

from mne_lsl.lsl import local_clock

from .config import PipelineConfig


def _add_source_args(p: argparse.ArgumentParser):
    p.add_argument("--source", choices=["sim", "synthetic", "brainflow", "lsl"], default="sim")
    p.add_argument("--board-id", type=int, default=0, help="BrainFlow board id (0 = Cyton)")
    p.add_argument("--serial-port", default="")
    p.add_argument("--mac", default="")
    p.add_argument("--ip", default="")
    p.add_argument("--ip-port", type=int, default=0)
    p.add_argument("--stream-name", default=None, help="LSL stream to read (source=lsl)")
    p.add_argument("--reader", choices=["inlet", "stream"], default="inlet",
                   help="inlet: StreamInlet, lowest latency; stream: mne_lsl StreamLSL")
    p.add_argument("--notch", type=float, default=60.0, help="line frequency, 0 to disable")
    p.add_argument("--seed", type=int, default=0)


def _start_source(args, state_fn=None, noise_seed=0):
    from .sources import BrainFlowSource, SimulatedEEGSource, start_source

    if args.source == "lsl":
        if not args.stream_name:
            sys.exit("--stream-name is required with --source lsl")
        return None, args.stream_name
    if args.source == "sim":
        src = SimulatedEEGSource(state_fn=state_fn, seed=args.seed, noise_seed=noise_seed,
                                 line_hz=args.notch or 60.0)
    else:
        from brainflow.board_shim import BoardIds

        bid = BoardIds.SYNTHETIC_BOARD.value if args.source == "synthetic" else args.board_id
        src = BrainFlowSource(bid, serial_port=args.serial_port, mac_address=args.mac,
                              ip_address=args.ip, ip_port=args.ip_port)
    start_source(src)
    return src, src.stream_name


def cmd_calibrate(args):
    from .calibration import BlockSchedule, fit_bundle, record, save_bundle
    from .readers import make_reader

    cfg = PipelineConfig(classifier=args.classifier, notch_hz=args.notch or None,
                         ptp_max_uv=args.ptp_max)
    sched = BlockSchedule.alternating(args.blocks, args.block_s, seed=args.seed)
    src, name = _start_source(args, state_fn=sched.state_at)
    reader = make_reader(args.reader, name)
    if args.source == "synthetic":
        print("NOTE: SYNTHETIC_BOARD does not respond to attention; expect chance-level CV.")
    print(f"Recording {args.blocks} blocks x {args.block_s:.0f} s "
          f"({sched.duration / 60:.1f} min) from '{name}' @ {reader.sfreq:.0f} Hz, "
          f"{len(reader.ch_names)} ch")
    try:
        X, ts = record(reader, sched)
    finally:
        reader.close()
        if src:
            src.stop()
    bundle = fit_bundle(X, ts, reader.sfreq, reader.ch_names, cfg, sched)
    save_bundle(bundle, args.out)
    print(f"saved model -> {args.out}")


def cmd_run(args):
    from .calibration import RandomSchedule, load_bundle
    from .readers import make_reader
    from .runtime import ClosedLoop, beep_feedback, console_feedback

    bundle = load_bundle(args.model)
    truth = None
    if args.source == "sim":
        truth = RandomSchedule(t0=local_clock() + 1.0, total_s=args.duration + 5, seed=args.seed + 1)
    src, name = _start_source(args, state_fn=truth.state_at if truth else None, noise_seed=1)
    reader = make_reader(args.reader, name)
    fbs = [console_feedback] + ([beep_feedback] if args.beep else [])
    loop = ClosedLoop(bundle, reader, feedback=fbs)
    print(f"closed loop running for {args.duration:.0f} s on '{name}' "
          f"(reader={args.reader}); outputs: LSL 'AttentionDecoder' + 'AttentionDecoder-Markers'")
    try:
        stats = loop.run(args.duration, truth_fn=truth.state_at if truth else None)
    finally:
        reader.close()
        if src:
            src.stop()
    print("\n" + stats.report(budget_ms=args.budget_ms))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="attnloop", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="record labelled blocks and fit the decoder")
    _add_source_args(c)
    c.add_argument("--blocks", type=int, default=10)
    c.add_argument("--block-s", type=float, default=40.0)
    c.add_argument("--classifier", choices=["tslr", "mdm"], default="tslr")
    c.add_argument("--ptp-max", type=float, default=150.0,
                   help="amplitude rejection threshold in uV (peak-to-peak, after filtering)")
    c.add_argument("--out", default="model.pkl")
    c.set_defaults(func=cmd_calibrate)

    r = sub.add_parser("run", help="run the closed loop")
    _add_source_args(r)
    r.add_argument("--model", default="model.pkl")
    r.add_argument("--duration", type=float, default=120.0)
    r.add_argument("--budget-ms", type=float, default=50.0)
    r.add_argument("--beep", action="store_true", help="audible cue on attention drop")
    r.set_defaults(func=cmd_run)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
