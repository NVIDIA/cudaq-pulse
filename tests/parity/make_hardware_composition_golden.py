# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture calibrated targets and output for the Rust hardware composition examples."""

import contextlib
import io
import json
import runpy
from pathlib import Path

from cudaq_pulse._target import export
from cudaq_pulse.electronics import (
    ADC,
    DAC,
    Cable,
    DigitalLink,
    Discriminator,
    FineDelay,
    Input,
    Line,
    Memory,
    Output,
    QuantumElement,
    Reference,
    Sequencer,
    System,
    Tones,
    Wire,
)

ROOT = Path(__file__).resolve().parents[2]
COPYRIGHT = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
    "All rights reserved.\n"
    "# SPDX-License-Identifier: Apache-2.0\n\n"
)


def target_file(relative, value):
    (ROOT / relative).write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")


def electronics_system(system):
    return {
        "control_system": system.control_system.as_dict(),
        "explain": system.explain(),
        "graph": system.graph(),
    }


def tutorial_fixture(variant):
    path = ROOT / f"docs/tutorials/scripts/compose_control_hardware-{variant}.py"
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        tutorial = runpy.run_path(str(path))
    chip = tutorial["chip"]
    target = {
        "early": export(chip, tutorial["rack"].control_system),
        "late": export(chip, tutorial["later"].control_system),
        "quarter_rate": tutorial.get("quarter_rate"),
    }
    systems = {
        key: electronics_system(tutorial[name])
        for key, name in (("early", "rack"), ("late", "later"))
    }
    return target, systems


def calibrated_paths():
    reference = Reference(0.1)
    drive_seq = Sequencer(0.5, reference=reference, issue_cycles=4)
    read_seq = Sequencer(0.5, reference=reference, issue_cycles=4)
    drive = Output(drive_seq, DAC(2.0), Tones(4), Memory(128), FineDelay(0.5, 4.0))
    tones = Tones(8)
    probe = Output(read_seq, DAC(2.0), tones, Memory(128), FineDelay(0.5, 4.0))
    read = Input(read_seq, ADC(2.0, pipeline_ns=60.0), Discriminator(140.0), tones)
    qudit = QuantumElement(0)
    wire = Wire(read, drive_seq, DigitalLink(10.0))
    initial = System(
        parts={"reference": reference, "drive": drive, "probe": probe, "read": read},
        lines=[
            Line(drive, qudit.drive),
            Line(probe, Cable(8.0), qudit.readout),
            Line(qudit.readout, Cable(16.0), read),
        ],
        wires=[wire],
    )
    measured = initial.with_measured({qudit.readout.probe: 10.2, qudit.readout: 31.0, wire: 245.0})
    return {"initial": electronics_system(initial), "measured": electronics_system(measured)}


def hardware_guide():
    blocks = runpy.run_path(str(ROOT / "tests/test_tutorials.py"))["code_blocks"]
    page = ROOT / "docs/user_guide/hardware_composition.rst"
    guide = {"__name__": "hardware_composition_guide"}
    with contextlib.redirect_stdout(io.StringIO()):
        for _, code, _ in blocks(page):
            exec(compile(code, str(page), "exec", dont_inherit=True), guide)
    target = export(guide["qs"], guide["system"].control_system)
    events = [[guide[name].start, guide[name].end] for name in ("first", "probe", "conditional")]
    target_file("docs/rust/targets/hardware_composition.json", {"target": target, "events": events})
    return {name: electronics_system(guide[name]) for name in ("system", "halves", "fine")}


def run():
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        example = runpy.run_path(str(ROOT / "examples/35_compose_control_hardware.py"))
    target_file(
        "examples/rust/targets/composed_hardware_example35.json",
        export(example["qs"], example["control_system"]),
    )
    Path(__file__).with_name("hardware_composition_example.txt").write_text(
        COPYRIGHT + output.getvalue()
    )
    targets = {}
    systems = {
        "example35": electronics_system(example["system"]),
        "calibrated_paths": calibrated_paths(),
        "hardware_guide": hardware_guide(),
    }
    for key in ("transmons", "cat-qubits"):
        targets[key], systems[key] = tutorial_fixture(key)
    target_file("docs/rust/targets/compose_control_hardware.json", targets)
    target_file("tests/parity/electronics_systems.json", systems)


if __name__ == "__main__":
    run()
