# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the words and source positions of Python's opt-in unit warnings."""

import argparse
import json
from pathlib import Path

import cudaq_pulse as pulse

from tests._handles import Q, ladder_target
from tests.test_unit_warnings import _bare, _calls_helper, _warned

GOLDEN = Path(__file__).with_name("unit_warnings.json")


def envelope(_time):
    return 0.1


@pulse.kernel
def shapes(qudit):
    line = get_drive_line(qudit)
    drive(line, cosine(16, 0.1))
    drive(line, tanh_ramp(40, 0.1, 4))
    drive(line, custom(12, envelope))


@pulse.kernel
def metric(qudit):
    line = get_drive_line(qudit)
    wait(line, 13)
    shift_frequency(line.tone, -1e-5)
    wait(line, 1_500_000)


@pulse.kernel
def carrier(qudit):
    line = get_drive_line(qudit)
    shift_frequency(line.tone, 5)


def fixture():
    slow = ladder_target(1, clock_ghz=0.5)
    transmon = pulse.quantum_system("transmon_surface17")
    return {
        name: [
            {"message": str(w.message), "file": Path(w.filename).name, "line": w.lineno}
            for w in _warned(kernel, qudit, unit_warnings=True)[1]
        ]
        for name, kernel, qudit in (
            ("bare", _bare, Q[0]),
            ("helper", _calls_helper, Q[0]),
            ("shapes", shapes, Q[0]),
            ("metric", metric, slow.qudits[0]),
            ("carrier", carrier, transmon.qudits[0]),
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(fixture(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if GOLDEN.read_text() != output:
            raise SystemExit(f"{GOLDEN.name} differs from Python's unit warnings")
    else:
        GOLDEN.write_text(output)
