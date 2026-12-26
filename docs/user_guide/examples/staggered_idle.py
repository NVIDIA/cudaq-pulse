# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Place calibrated Walsh flips in coincident idle windows."""

import argparse
import json
from pathlib import Path

import cudaq_pulse as pulse

PARITY = Path(__file__).resolve().parents[3] / "tests/parity"
GOLDEN = PARITY / "idle_walsh.json"

# [docs:walsh]
# The sixteenths of the window where each colour's Walsh function changes sign.
WALSH = ((4, 12), (2, 6, 10, 14), (2, 4, 6, 10, 12, 14))


@pulse.kernel
def walsh(qudit, window, colour):
    line = get_drive_line(qudit)
    flip = line.get_calibration(pulse.gates.X)
    at = 0
    for k in WALSH[colour]:
        start = window * k // 16 - 40  # the X flip lasts 80 cycles
        wait(line, start - at)
        drive(line, flip)
        at = start + 80
    wait(line, window - at)


rule = pulse.IdleReplacement(walsh, threshold=800, stagger=True)
# [/docs:walsh]


@pulse.kernel
def coincident_windows(data, ancilla, clock):
    a, b = get_drive_line(data), get_drive_line(ancilla)
    hold = get_readout_line(clock)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))
    sync(a, b, hold)
    wait(hold, 3200)
    sync(a, b, hold)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))


def timed_events(program):
    return sorted(
        [event.kind, event.qudit, event.start_cycles, event.duration_cycles]
        for event in program.schedule
        if event.kind in {"drive", "wait"}
    )


def run():
    system = pulse.QuantumSystem.load(PARITY / "systems/surface17-inline.json")
    data, ancilla, clock = (system.qudits[index] for index in (0, 13, 1))
    compiled = pulse.compile(coincident_windows, quantum_system=system)
    plain = compiled.lower(data, ancilla, clock)
    filled = compiled.replace_idle(rule).lower(data, ancilla, clock)
    events = timed_events(filled)
    windows = []
    for window in filled.idle_windows:
        colour, count = window.result.split("colour ")[1].split(" of ")
        centres = [
            start + length // 2
            for kind, qudit, start, length in events
            if kind == "drive" and qudit == window.qudit and window.start <= start < window.end
        ]
        windows.append([window.qudit, window.start, window.end, int(colour), int(count), centres])
        print(f"qudit {window.qudit}, colour {colour} of {count}: flip centres {centres}")
    assert len(windows) == 2 and windows[0][1:3] == windows[1][1:3]
    start, end = windows[0][1:3]
    transitions = sorted(windows[0][-1] + windows[1][-1]) + [end]
    segments = zip([start, *transitions[:-1]], transitions, strict=True)
    signed_cycles = sum(
        (-1) ** index * (last - first) for index, (first, last) in enumerate(segments)
    )
    print(f"signed overlap: {signed_cycles} cycles")
    duration_cycles = round(float(filled.duration) * system.clock_ghz)
    assert plain.duration == filled.duration
    return {
        "original": timed_events(plain),
        "events": events,
        "windows": windows,
        "signed_cycles": signed_cycles,
        "duration_cycles": duration_cycles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    args = parser.parse_args()
    output = json.dumps(run(), indent=2, sort_keys=True) + "\n"
    if args.check and GOLDEN.read_text() != output:
        raise SystemExit(f"{GOLDEN.name} differs from Python's calibrated Walsh example")
    if args.record:
        GOLDEN.write_text(output)
