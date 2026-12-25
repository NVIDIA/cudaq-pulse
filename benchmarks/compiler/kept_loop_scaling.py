# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""kept_loop_scaling.py [--rounds R ...] [--schedule] [--channels C] [--form F] D1 D2 ...: compile and
lower a kept loop of surface-code rounds at each distance, from this repository alone.

The chip: a rotated distance-d patch, d^2 data transmons and d^2 - 1 ancillas, each a plain PhysicalQudit
with a drive and a readout line, each ancilla coupled to its data qubits (4 MHz, with 100 kHz of residual
ZZ). The control system: controllers of --channels lines each (16 by default), 200 ns of feedback latency
and 300 ns between controllers, on one reference clock; --channels 0 keeps the quantum system's default.

A round: a half flip on every ancilla; four layers of two-qubit pulses, each a sync of every drive line
after it (with --form shift, the default, the control's tone moved by a float argument to the target's
frequency, a drive, and the tone moved back; with --form tone, a drive on the control with the target's
tone); a half flip; a readout of every ancilla; and on each outcome a flip back. The qudits are a
``list[pulse.Qudit]`` argument and the rounds run as ``for _ in range(rounds)`` with ``rounds`` an
argument, so the loop is kept.

Per distance and trip count, in a fresh child process: the seconds of ``pulse.compile`` and of
``lower`` with the compile's stages, the peak resident memory the lower adds, and with --schedule the
seconds and memory of reading ``len(schedule)`` and its last event. One JSON line per run on stdout.
"""

import argparse
import json
import resource
import subprocess
import sys
import time


def _peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


def rotated_patch(d: int) -> tuple[int, list[list[int]]]:
    """The data qubits' count and, per ancilla, the data qubits it touches, in the order of its four layers."""
    data = {(i, j): j * d + i for j in range(d) for i in range(d)}
    ancillas = []
    for x in range(-1, d):
        for y in range(-1, d):
            corners = [
                data[(x + a, y + b)]
                for b in (0, 1)
                for a in (0, 1)
                if 0 <= x + a < d and 0 <= y + b < d
            ]
            z_kind = (x + y) % 2 == 1
            edge = (not z_kind and y in (-1, d - 1)) or (z_kind and x in (-1, d - 1))
            if len(corners) == 4 or (len(corners) == 2 and edge):
                ancillas.append(corners)
    assert len(ancillas) == d * d - 1
    return d * d, ancillas


def control_system(n: int, channels: int, clock_ghz: float):
    """Controllers of *channels* lines each, a drive and a readout line per qudit, the lines in qudit order;
    200 ns of feedback latency and 300 ns between controllers."""
    import cudaq_pulse as pulse
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    lines = [line for q in range(n) for line in (DriveLine(q), ReadoutLine(q))]
    controllers = [
        pulse.Controller(
            drive_lines=[x for x in lines[k : k + channels] if isinstance(x, DriveLine)],
            readout_lines=[x for x in lines[k : k + channels] if isinstance(x, ReadoutLine)],
            feedback_latency_cycles=round(200 * clock_ghz),
            peer_latency_cycles=round(300 * clock_ghz),
        )
        for k in range(0, len(lines), channels)
    ]
    return pulse.ControlSystem(controllers=controllers, reference_clock_ghz=0.01)


def child(d: int, rounds: int, read_schedule: bool, channels: int, form: str) -> dict:
    import cudaq_pulse as pulse
    from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit, ResidualZZ

    n_data, ancillas = rotated_patch(d)
    n = n_data + len(ancillas)
    system = pulse.quantum_system(
        name=f"patch:{d}",
        qudits={
            i: PhysicalQudit(i, 4.5e9 + 1.0e7 * (i % 50), 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
        },
        couplings=[
            Coupling((n_data + a, q), 4.0e6) for a, corners in enumerate(ancillas) for q in corners
        ],
        residual_zz=[
            ResidualZZ((n_data + a, q), 1.0e5)
            for a, corners in enumerate(ancillas)
            for q in corners
        ],
    )
    if channels:
        system = system.replace(control_system=control_system(n, channels, system.clock_ghz))
    # Per layer, a flat list of (ancilla, data) pairs.
    layers: list[list[int]] = [[], [], [], []]
    for a, corners in enumerate(ancillas):
        for layer, q in enumerate(corners):
            layers[layer] += [n_data + a, q]

    SHIFT = form == "shift"  # noqa: N806
    # Each pair's offset: the data qubit's frequency less the ancilla's.
    f = system.physical_qudits
    offsets = [
        f[layer[2 * k + 1]].frequency_hz - f[layer[2 * k]].frequency_hz
        for layer in layers
        for k in range(len(layer) // 2)
    ]

    @pulse.kernel
    def rounds_of(
        qs: list[pulse.Qudit],
        n_data: int,
        layers: list[list[int]],
        offsets: list[float],
        rounds: int,
    ):
        drives = [get_drive_line(q) for q in qs]  # noqa: F821
        reads = [get_readout_line(q) for q in qs[n_data:]]  # noqa: F821
        for _ in range(rounds):
            for a in range(len(reads)):
                drive(drives[n_data + a], gaussian(40, 0.25, 10.0))  # noqa: F821
            pair = 0
            for i in range(len(layers)):
                layer = layers[i]
                for k in range(len(layer) // 2):
                    control = drives[layer[2 * k]]
                    if SHIFT:
                        # The control's own tone moved to the target's frequency, and back.
                        shift_frequency(control.tone, offsets[pair])  # noqa: F821
                        drive(control, gaussian_square(200, 0.1, 20.0, 100))  # noqa: F821
                        shift_frequency(control.tone, -offsets[pair])  # noqa: F821
                    else:
                        # The control driven with the target's tone.
                        target = drives[layer[2 * k + 1]]
                        drive(control, gaussian_square(200, 0.1, 20.0, 100), tone=target.tone)  # noqa: F821
                    pair += 1
                sync(*drives)  # noqa: F821
            for a in range(len(reads)):
                drive(drives[n_data + a], gaussian(40, 0.25, 10.0))  # noqa: F821
            sync(*drives, *reads)  # noqa: F821
            outcomes = [readout(line, square(1000, 0.1)) for line in reads]  # noqa: F821
            sync(*drives, *reads)  # noqa: F821
            for a in range(len(reads)):
                if outcomes[a]:
                    drive(drives[n_data + a], gaussian(40, 0.5, 10.0))  # noqa: F821

    qs = [system.qudits[i] for i in range(n)]
    before = _peak_mb()
    t = time.perf_counter()
    compiled = pulse.compile(rounds_of, quantum_system=system)
    t_compile = time.perf_counter() - t
    t = time.perf_counter()
    lowered = compiled.lower(qs, n_data, layers, offsets, rounds)
    t_lower = time.perf_counter() - t
    after_lower = _peak_mb()
    row = {
        "d": d,
        "qudits": n,
        "rounds": rounds,
        "channels": channels,
        "form": form,
        "compile_s": round(t_compile, 4),
        "lower_s": round(t_lower, 4),
        "lower_peak_mb": round(after_lower - before, 1),
        "duration_ns": float(lowered.duration),
        "stages_ms": {
            stage: round(getattr(lowered.metrics, f"{stage}_ms"), 1)
            for stage in ("trace", "ffi", "passes", "schedule")
        },
    }
    if read_schedule:
        t = time.perf_counter()
        schedule = lowered.schedule
        row["events"] = len(schedule)
        row["last_start"] = schedule[len(schedule) - 1].start_cycles
        row["schedule_s"] = round(time.perf_counter() - t, 4)
        row["schedule_peak_mb"] = round(_peak_mb() - after_lower, 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("distances", type=int, nargs="+")
    parser.add_argument("--rounds", type=int, nargs="+", default=[1])
    parser.add_argument("--schedule", action="store_true", help="read the schedule too")
    parser.add_argument(
        "--channels",
        type=int,
        default=16,
        help="lines per controller; 0: the default control system",
    )
    parser.add_argument(
        "--form",
        choices=("shift", "tone"),
        default="shift",
        help="a two-qubit pulse moves the control's tone (shift) or drives the target's tone (tone)",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(
            json.dumps(
                child(args.distances[0], args.rounds[0], args.schedule, args.channels, args.form)
            )
        )
        return
    for d in args.distances:
        for r in args.rounds:
            cmd = [
                sys.executable,
                __file__,
                "--child",
                str(d),
                "--rounds",
                str(r),
                "--channels",
                str(args.channels),
                "--form",
                args.form,
            ]
            if args.schedule:
                cmd.append("--schedule")
            out = subprocess.run(cmd, capture_output=True, text=True, check=False)
            print(out.stdout.strip() or out.stderr.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
