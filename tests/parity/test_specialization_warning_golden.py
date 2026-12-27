# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the Rust specialization diagnostic fixture tied to Python's tracer."""

import json
import warnings
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._errors import _SpecializationWarning

GOLDEN = Path(__file__).with_name("specialization_warning.json")
SOURCE = """\
def warned_amplitude(q, amplitude: float):
    line = get_drive_line(q)
    drive(line, square(40, min(abs(amplitude), 0.5)))
"""


def fixture():
    namespace = {}
    exec(compile(SOURCE, GOLDEN.name, "exec"), namespace)
    kernel = pulse.kernel(namespace["warned_amplitude"])
    line = kernel.__wrapped__.__code__.co_firstlineno + 2
    compiled = pulse.compile(kernel)
    qudit = pulse.quantum_system("transmon_surface17").qudits[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled.lower(qudit, -0.25)
        compiled.lower(qudit, -0.375)
    (warning,) = [w for w in caught if issubclass(w.category, pulse.PulseWarning)]
    assert warning.category is _SpecializationWarning
    assert issubclass(warning.category, RuntimeWarning)
    assert kernel.runtime_parameters == ()
    assert f"at line {line}," in str(warning.message)
    return {"line": line, "message": str(warning.message)}


def test_specialization_warning_matches_python_tracer():
    assert fixture() == json.loads(GOLDEN.read_bytes())


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2) + "\n", encoding="utf-8")
