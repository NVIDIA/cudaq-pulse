# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python's staggered drive placement and pairwise ZZ rates."""

import argparse
import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._stagger import zz_rates
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit, ResidualZZ

GOLDEN = Path(__file__).with_name("idle_stagger.json")


@pulse.kernel
def host(a, b, c, d, clock, busy: int):
    la, lb = get_drive_line(a), get_drive_line(b)
    lc, ld = get_drive_line(c), get_drive_line(d)
    r = get_readout_line(clock)
    if busy:
        drive(get_drive_line(clock), square(400, 0.1))
    drive(la, square(40, 0.1))
    drive(lb, square(40, 0.1))
    drive(lc, square(40, 0.1))
    drive(ld, square(40, 0.1))
    sync(la, lb, lc, ld, r)
    wait(r, 320)
    sync(la, lb, lc, ld, r)
    drive(la, square(40, 0.1))
    drive(lb, square(40, 0.1))
    drive(lc, square(40, 0.1))
    drive(ld, square(40, 0.1))


@pulse.kernel
def coloured(qudit, window, colour):
    drive(get_drive_line(qudit), square(40 + 8 * colour, 0.2))


def system(name, exchange=(), residual=(), anharmonicity_hz=-2.0e8):
    frequencies = (4.8e9, 4.9e9, 5.055e9, 5.13e9, 5.28e9)
    return pulse.quantum_system(
        name=name,
        qudits={
            i: PhysicalQudit(i, hz, 50.0, 30.0, anharmonicity_hz=anharmonicity_hz)
            for i, hz in enumerate(frequencies)
        },
        couplings=[Coupling((a, b), strength_hz=strength) for a, b, strength in exchange],
        residual_zz=[ResidualZZ((a, b), rate, levels=levels) for a, b, rate, levels in residual],
    )


def fixture():
    path = system("stagger_path", [(0, 1, None), (1, 2, None), (2, 3, None)])
    weighted = system(
        "stagger_weighted",
        residual=[
            (0, 2, 5e3, None),
            (0, 3, 5e3, None),
            (1, 2, 50e3, None),
            (0, 4, 90e3, None),
            (2, 3, 5e-4, None),
        ],
    )
    mixed = system(
        "stagger_exchange",
        exchange=[(0, 1, 5e6), (1, 2, None), (2, 3, 0.0), (0, 3, 2.5e6)],
        residual=[(1, 0, 10e3, [1, 1]), (3, 0, 50e3, [2, 0])],
    )
    ambiguous = system(
        "stagger_ambiguous",
        exchange=[(0, 1, 100e6)],
        anharmonicity_hz=0.0,
    )
    for qs, selected, groups, busy in (
        (path, None, [], False),
        (path, None, [[1, 2]], False),
        (path, [0, 1], [[2, 3]], False),
        (weighted, None, [], False),
        (weighted, None, [], True),
        (mixed, None, [], False),
        (ambiguous, None, [], False),
    ):
        handles = qs.qudits
        rule = pulse.IdleReplacement(
            coloured,
            threshold=160,
            qudits=None if selected is None else [handles[q] for q in selected],
            stagger=[[handles[q] for q in group] for group in groups] or True,
        )
        compiled = pulse.compile(host, quantum_system=qs)
        program = compiled.replace_idle(rule).lower(*handles, int(busy))
        windows = []
        for window in program.idle_windows:
            colour, count = window.result.split("colour ")[1].split(" of ")
            windows.append([window.qudit, window.start, window.end, int(colour), int(count)])
        yield {
            "system": qs.as_dict(),
            "qudits": selected,
            "groups": groups,
            "busy": busy,
            "rates": [[a, b, rate] for (a, b), rate in sorted(zz_rates(qs).items())],
            "windows": windows,
            "pulses": sorted(
                [event.qudit, event.start_cycles, event.duration_cycles]
                for event in program.schedule
                if event.kind == "drive"
            ),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(list(fixture()), sort_keys=True, separators=(",", ":"), allow_nan=False)
    output += "\n"
    if args.check:
        if GOLDEN.read_text() != output:
            raise SystemExit(f"{GOLDEN.name} differs from Python's staggered idle replacement")
    else:
        GOLDEN.write_text(output)
