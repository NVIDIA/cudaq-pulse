# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Ramsey populations from readout crosstalk declared in a system file."""

import argparse
import json
import math
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import canonical_bytes, export
from cudaq_pulse.runtime._attributes import _resonator

PARITY = Path(__file__).resolve().parent
SOURCE = PARITY / "systems/readout-crosstalk.json"
GOLDEN = PARITY / "system_crosstalk.json"


@pulse.kernel
def ramsey(data, sensed, flip: int, quarter: int):
    d, a = get_drive_line(data), get_drive_line(sensed)
    r = get_readout_line(sensed)
    if flip:
        drive(a, square(40, 1.0))
    sync(d, a, r)
    drive(d, square(40, 0.5))
    sync(d, r)
    shift_frequency(r.tone, 0.9e6)
    readout(r, square(200, 0.2))
    wait(r, 120)
    sync(d, r)
    if quarter:
        shift_phase(d.tone, math.pi / 2)
    drive(d, square(40, 0.5))


def fixture():
    crossed = pulse.QuantumSystem.load(SOURCE)
    plain = crossed.replace(readout_crosstalk=[])
    assert canonical_bytes(export(crossed)) == canonical_bytes(export(plain))
    for empty in (None, []):
        source = json.loads(SOURCE.read_bytes())
        source["readout_crosstalk"] = empty
        decoded = pulse.QuantumSystem.from_dict(source)
        assert not decoded.readout_crosstalk and "readout_crosstalk" not in decoded.as_dict()
    crossed_kernel = pulse.compile(ramsey, quantum_system=crossed)
    plain_kernel = pulse.compile(ramsey, quantum_system=plain)
    cases = []
    for resonator_of in (1, 2):
        for flip in (0, 1):
            for quarter in (0, 1):
                crossed_program = crossed_kernel.lower(
                    crossed.qudits[0], crossed.qudits[resonator_of], flip, quarter
                )
                plain_program = plain_kernel.lower(
                    plain.qudits[0], plain.qudits[resonator_of], flip, quarter
                )
                cases.append(
                    {
                        "resonator_of": resonator_of,
                        "flip": bool(flip),
                        "quarter": bool(quarter),
                        "crossed": pulse.simulate(
                            crossed_program, dt_ns=0.05, levels=2
                        ).level_population(1, qudit=0),
                        "plain": pulse.simulate(
                            plain_program, dt_ns=0.05, levels=2
                        ).level_population(1, qudit=0),
                    }
                )
    return {
        "resonators": [_resonator(crossed._description, index) for index in (2, 1)],
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(fixture(), indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.check:
        if GOLDEN.read_text() != output:
            raise SystemExit(f"{GOLDEN.name} differs from Python's system-file crosstalk")
    else:
        GOLDEN.write_text(output)
