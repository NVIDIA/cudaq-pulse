# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture the controller programs checked by Python's toy backend validator.

From the checkout root, use the dev build's Python package and run
``CUDAQ_PULSE_UPDATE_GOLDENS=1 python -m tests.parity.make_toy_backend_validation``.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cudaq_pulse import _validation, backends
from cudaq_pulse.controller import Event

from examples.isa_lowering.toy_isa import ToyBackend, ToyProgram
from tests._tools import in_ci
from tests.export_v2.plugin import canonical
from tests.parity.make_goldens import UPDATE_VAR

GOLDEN = Path(__file__).with_name("toy_backend_validation.json")


class Recorder(ToyBackend):
    """Capture every validator input while running the real backend and its checks."""

    def __init__(self) -> None:
        self.cases: list[dict[str, Any]] = []

    def emit(self, program: Mapping[str, Any]) -> ToyProgram:
        case = {"program": copy.deepcopy(dict(program))}
        self.cases.append(case)
        try:
            artifact = super().emit(program)
        except backends.IncompatibleBackendError as error:
            case.update(status="refused", detail=str(error))
            raise

        count, by_line = _validation._expected(program)
        case.update(
            status="pass",
            expected_program_count=count,
            expected_events=[
                {
                    "kind": "drive" if kind == Event.PLAY else kind,
                    "line": line[1] if isinstance(line, tuple) else line,
                    "start_cycles": start,
                    "duration_cycles": duration,
                }
                for line, events in by_line.items()
                for kind, start, duration in events
            ],
        )
        return artifact


def payload() -> bytes:
    backend = Recorder()
    report = backends.validate(backend)
    assert report.ok, str(report)
    emitted = iter(backend.cases)
    cases = []
    for status, name, detail in report.lines:
        if status == "SKIP":
            cases.append({"name": name, "status": "skip", "detail": detail})
            continue
        assert status == "PASS", (status, name, detail)
        case = next(emitted)
        expected = "refused" if name in _validation._PROBES else "pass"
        assert case["status"] == expected, (name, case["status"])
        cases.append({"name": name, **case})
    assert next(emitted, None) is None
    return canonical({"cases": cases, "summary": str(report).splitlines()[-1]}) + b"\n"


def main() -> None:
    if in_ci() or os.environ.get(UPDATE_VAR) != "1":
        raise SystemExit(f"Set {UPDATE_VAR}=1 locally to record the toy backend fixture.")
    GOLDEN.write_bytes(payload())


if __name__ == "__main__":
    main()
