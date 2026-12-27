# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the Python readout signal walk on both arms of a measured branch."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import (
    acquire,
    gaussian,
    get_readout_line,
    probe,
    readout,
    shift_frequency,
    square,
    wait,
)

GOLDEN = Path(__file__).with_name("readout_paths.json")


@pulse.kernel
def conditional_readout(q):
    line = get_readout_line(q)
    first = readout(line, square(16, 0.04))
    if first:
        shift_frequency(line.tone, 1e6)
    else:
        shift_frequency(line.tone, -2e6)
    posed = probe(line, gaussian(16, 0.06, 4))
    outcome = acquire(posed, 4, square(8, 0.6 + 0.8j))
    wait(line, 8)
    return first, outcome


def pairs(values):
    return [[value.real, value.imag] for value in values]


def finite(value):
    return value if math.isfinite(value) else None


def encode_signal(signal):
    index, iteration, frequency, amplitude, initial, envelope, offset, cycles, weights, acquire = (
        signal
    )
    return {
        "readout": index,
        "iteration": iteration,
        "frequency_hz": finite(frequency),
        "peak_amplitude": finite(amplitude),
        "initial_frequency_hz": finite(initial),
        "envelope": pairs(envelope),
        "offset_cycles": offset,
        "window_cycles": cycles,
        "weights": pairs(weights),
        "acquisition": acquire,
    }


def fixture():
    qs = pulse.quantum_system("transmon_surface17")
    program = conditional_readout.lower(qs.qudits[0])
    module = program._concrete()
    cases = []
    for first in (0, 1):
        path = [[0, first]]
        signals = [encode_signal(signal) for signal in module.readout_drives(path)]
        assert len(signals) == 2 and signals[1]["acquisition"]
        cases.append({"path": path, "signals": signals})
    assert cases[0]["signals"][1]["frequency_hz"] != cases[1]["signals"][1]["frequency_hz"]
    return {"mlir": program.mlir(), "cases": cases}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2, allow_nan=False) + "\n")
