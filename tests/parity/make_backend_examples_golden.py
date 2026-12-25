# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the example backends' actual Python validation corpus and artifacts."""

from __future__ import annotations

import contextlib
import io
import json
import runpy
from pathlib import Path
from unittest.mock import patch

from cudaq_pulse import _validation

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/parity/backend_examples.json"


def artifact(backend, program):
    emitted = backend.emit(program)
    if backend.name == "text":
        return {"text": emitted}
    return {
        "text": emitted.text(),
        "events": backend.events(emitted)[0],
        "samples": [
            {"re": waveform.real.tolist(), "im": waveform.imag.tolist()}
            for waveform in emitted.waveforms
        ],
    }


def example(name):
    cases = {}
    emit = _validation._emit

    def capture(report, backend, case, program, *args, **kwargs):
        accepted = emit(report, backend, case, program, *args, **kwargs)
        cases[case] = {"program": program}
        if accepted:
            cases[case]["artifact"] = artifact(backend, program)
        return accepted

    script = ROOT / "examples/controller_backend" / f"{name}_backend.py"
    with patch.object(_validation, "_emit", capture), contextlib.redirect_stdout(io.StringIO()):
        namespace = runpy.run_path(str(script), run_name="__main__")
    report = namespace["report"]
    assert report.ok, str(report)
    first = next(iter(cases.values()))["program"]
    for case, (probe, _) in _validation._PROBES.items():
        cases[case] = {"program": probe(first), "probe": True}
    if name == "text":
        program = namespace["program"]
    else:
        program = namespace["scheduled"].export_to_controller()
    backend = namespace["backend"]
    return {
        "cases": [
            {"name": case, "status": status, "detail": detail, **cases.get(case, {})}
            for status, case, detail in report.lines
        ],
        "demo": artifact(backend, program),
        "report": str(report).splitlines()[-1],
    }


def fixture():
    fixtures = {name: example(name) for name in ("text", "sequencer")}
    script = ROOT / "docs/tutorials/scripts/control_electronics.py"
    with contextlib.redirect_stdout(io.StringIO()):
        tutorial = runpy.run_path(str(script))
    program = tutorial["waiting"].export_to_controller()
    fixtures["sequencer"]["register_wait"] = {
        "program": program,
        "artifact": artifact(tutorial["SequencerBackend"](), program),
    }
    return fixtures


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
