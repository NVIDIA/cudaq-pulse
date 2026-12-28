# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that a saved electronics composition reaches real Pulse compilation and simulation."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .engine_fixture import EngineFixture, read_profile

SYSTEM_PATH = "devices/composition-oscillator.system.json"
COMPOSITION_PATH = "devices/composition-rack.electronics.json"
SOURCE_PATH = "routines/composition_drive.py"
RUST_SOURCE_PATH = "routines/composition_drive.rs"
DURATION_NS = 20
AMPLITUDE = 0.08

SOURCE = """import cudaq_pulse as pulse

@pulse.kernel
def composition_drive(qudit, duration_ns: float):
    drive(get_drive_line(qudit), square(duration_ns * pulse.ns, 0.08))
"""

RUST_SOURCE = """use cudaq_pulse::{BuildError, Kernel, NS, Target, kernel};

#[kernel]
fn composition_drive() {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    drive(&mut line, square(NS.checked_scale(20.0)?, 0.08)?)?;
}

pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError> {
    composition_drive(target)
}
"""

RUST_FEEDBACK_SOURCE = """use cudaq_pulse::{BuildError, Kernel, NS, Target, kernel};

#[kernel]
fn drive_and_feedback() {
    let carrier = qudit(0)?;
    let mut drive_channel = drive_line(&carrier)?;
    let mut readout_channel = readout_line(&carrier)?;
    let pulse = square(NS.checked_scale(24.0)?, 0.08)?;
    drive(&mut drive_channel, pulse)?;
    sync(&mut drive_channel, &mut readout_channel)?;
    let measured = readout(&mut readout_channel, square(NS.checked_scale(32.0)?, 0.05)?)?;
    if measured {
        drive(&mut drive_channel, pulse)?;
    }
}

pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError> {
    drive_and_feedback(target)
}
"""

# Construct the same hardware with the public SDK in a separate Python process.
# This oracle never calls Pulse Lab's composition builder or worker.
SDK_ORACLE = """
import json
import sys
import cudaq_pulse as pulse
from cudaq_pulse.electronics import (
    DAC, Line, Memory, Output, QuantumElement, Sequencer, System, Tones,
)
from routines.composition_drive import composition_drive

device = pulse.QuantumSystem.load(sys.argv[1])
sequencer = Sequencer(2)
dac = DAC(4, grid_samples=4, min_samples=32)
tones = Tones(2)
memory = Memory(2048)
output = Output(sequencer, (dac,), tones, memory)
rack = System(
    parts={"sequencer": sequencer, "dac": dac, "tones": tones, "memory": memory, "output": output},
    lines=[Line(output, QuantumElement(0).drive)],
)
device = device.replace(control_system=rack.control_system)
program = composition_drive.lower(device.qudits[0], duration_ns=float(sys.argv[2]))
simulation = pulse.simulate(program, levels=4, dt_ns=0.025)
print(json.dumps({"controller": program.export_to_controller(version=1, controller=0),
                  "control_system": rack.control_system.as_dict(),
                  "population": float(simulation.level_population(1, 0))}))
"""


def device_profile():
    return {
        "format": "cudaq-pulse.system/1",
        "name": "composition-oscillator",
        "clock_ghz": 1,
        "layout": [0],
        "model": {"kind": "oscillator", "levels": {"0": 4}},
        "qudits": [
            {
                "index": 0,
                "frequency_hz": 5e9,
                "anharmonicity_hz": 0,
                "t1_us": 0,
                "t2_star_us": 0,
                "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 1},
            }
        ],
    }


def composition(min_samples=32):
    return {
        "version": 1,
        "parts": [
            {"id": "sequencer", "kind": "Sequencer", "fields": {"clock_ghz": 2}},
            {
                "id": "dac",
                "kind": "DAC",
                "fields": {"rate_ghz": 4, "grid_samples": 4, "min_samples": min_samples},
            },
            {"id": "tones", "kind": "Tones", "fields": {"count": 2}},
            {"id": "memory", "kind": "Memory", "fields": {"samples": 2048}},
            {
                "id": "output",
                "kind": "Output",
                "fields": {
                    "sequencer": "sequencer",
                    "dacs": ["dac"],
                    "tones": "tones",
                    "memory": "memory",
                },
            },
        ],
        "lines": [
            {"id": "drive-0", "kind": "drive", "carrier": 0, "terminal": "output", "stages": []}
        ],
        "wires": [],
        "measurements": [],
    }


def recipe(name, duration_ns=DURATION_NS, graph=None, language="python"):
    options = {"system_file": SYSTEM_PATH, "controller": {"version": 1, "controller": 0}}
    if language == "rust":
        options.update(modes=[0], level_counts=[4], dt_ns=0.025, drive_scale_rad_per_ns=[1])
        routine = {
            "kind": "rust",
            "source": RUST_SOURCE_PATH,
            "entry": "lab_kernel",
            "options": options,
        }
    else:
        options.update(qudits=[0], simulation={"levels": 4, "dt_ns": 0.025})
        routine = {
            "kind": "python",
            "source": SOURCE_PATH,
            "entry": "composition_drive",
            "options": options,
        }
    if graph is not None:
        routine = {"kind": "visual", "source": graph, "options": {**options, "language": language}}
    return {
        "version": 1,
        "name": name,
        "target": "composition-oscillator",
        "backend": "simulator",
        "shots": 1,
        "axes": [],
        "parameters": {"duration_ns": duration_ns}
        if graph is None and language == "python"
        else {},
        "routine": routine,
    }


def wait(engine, submitted, status):
    run = engine.service.runs.wait(submitted["id"], 45)
    if run["status"] != status:
        path = engine.state / "runs" / run["id"] / "worker.log"
        log = path.read_text(encoding="utf-8") if path.is_file() else ""
        raise AssertionError(
            f"Expected {status} for {run['recipe_path']}, got {run['status']}: "
            f"{run.get('error')}\n{log}"
        )
    return run


def submit(engine, saved, action, status="succeeded"):
    submitted = engine.call("submit", path=saved["path"], revision=saved["revision"], action=action)
    return wait(engine, submitted, status)


def attach(engine, saved, composition_path=COMPOSITION_PATH):
    updated = engine.call(
        "attach_control_composition",
        path=saved["path"],
        revision=saved["revision"],
        composition=composition_path,
    )
    assert updated["revision"] != saved["revision"]
    assert updated["recipe"]["routine"]["options"] == {
        **saved["recipe"]["routine"]["options"],
        "control_composition": composition_path,
    }
    return updated


def check_multicontroller(engine):
    system = device_profile()
    system["qudits"][0]["readout"] = {"kind": "dispersive", "frequency_hz": 6.7e9}
    rack_config = composition()
    rack_config["parts"].extend(
        [
            {"id": name, "kind": kind, "fields": fields}
            for name, kind, fields in (
                ("qa", "Sequencer", {"clock_ghz": 2}),
                ("probe_dac", "DAC", {"rate_ghz": 4}),
                ("probe_tones", "Tones", {"count": 2}),
                ("probe_memory", "Memory", {"samples": 2048}),
                (
                    "probe",
                    "Output",
                    {
                        "sequencer": "qa",
                        "dacs": ["probe_dac"],
                        "tones": "probe_tones",
                        "memory": "probe_memory",
                    },
                ),
                ("adc", "ADC", {"rate_ghz": 4, "pipeline_ns": 4}),
                ("discriminator", "Discriminator", {"latency_ns": 6}),
                (
                    "return",
                    "Input",
                    {
                        "sequencer": "qa",
                        "adc": "adc",
                        "discriminator": "discriminator",
                        "tones": "probe_tones",
                    },
                ),
                ("probe_cable", "Cable", {"delay_ns": 8}),
                ("return_cable", "Cable", {"delay_ns": 12}),
                ("feedback_link", "DigitalLink", {"latency_ns": 8}),
            )
        ]
    )
    rack_config["lines"].extend(
        [
            {
                "id": "probe-0",
                "kind": "probe",
                "carrier": 0,
                "terminal": "probe",
                "stages": ["probe_cable"],
            },
            {
                "id": "return-0",
                "kind": "return",
                "carrier": 0,
                "terminal": "return",
                "stages": ["return_cable"],
            },
        ]
    )
    rack_config["wires"] = [
        {"id": "feedback", "source": "return", "target": "sequencer", "via": "feedback_link"}
    ]
    rack_config["measurements"] = [{"kind": "wire", "wire": "feedback", "ns": 40}]
    system_path = "devices/feedback.system.json"
    source_path = "routines/feedback.rs"
    rack_path = "devices/feedback.electronics.json"
    engine.call("create_file", path=system_path, text=json.dumps(system))
    engine.call("create_file", path=source_path, text=RUST_FEEDBACK_SOURCE)
    rack = engine.call("create_file", path=rack_path, text=json.dumps(rack_config))
    experiment = recipe("Rust composed feedback", language="rust")
    experiment["routine"]["source"] = source_path
    experiment["routine"]["options"]["system_file"] = system_path
    saved = engine.call(
        "create_recipe", path="experiments/composition-rust-feedback.lab.json", recipe=experiment
    )
    run = submit(engine, attach(engine, saved, rack_path), "run")
    target = engine.artifact_json(run, "compile_target")
    owners = {
        (line["role"], line["qudit"]): line["controller"]
        for line in target["control_system"]["line_owners"]
    }
    assert owners == {("drive", 0): 0, ("readout", 0): 1}
    point = engine.point(run)
    events = point["schedule"]["events"]
    assert [event["operation"] for event in events] == ["drive", "readout", "drive"], events
    assert events[2]["start_ns"] > events[1]["start_ns"] + events[1]["duration_ns"], events
    branch_count = point["branch_count"]
    assert branch_count == 4, point
    assert run["files"][rack_path]["revision"] == rack["revision"]
    return {
        "owners": target["control_system"]["line_owners"],
        "branch_count": branch_count,
        "captured_composition": rack["revision"],
    }


def check(engine):
    rack = composition()
    engine.call("create_file", path=SYSTEM_PATH, text=json.dumps(device_profile()))
    engine.call("create_file", path=SOURCE_PATH, text=SOURCE)
    engine.call("create_file", path=RUST_SOURCE_PATH, text=RUST_SOURCE)
    fixture = engine.call("create_file", path=COMPOSITION_PATH, text=json.dumps(rack))
    plain = engine.call(
        "create_recipe",
        path="experiments/composition-python.lab.json",
        recipe=recipe("Attached Python kernel"),
    )
    short = engine.call(
        "create_recipe",
        path="experiments/composition-short.lab.json",
        recipe=recipe("Short drive", duration_ns=4),
    )

    baseline = submit(engine, short, "compile")
    assert engine.point(baseline)["schedule"]["clock_ghz"] == 1
    preview = engine.call("preview_control_composition", document=rack, recipe_path=plain["path"])
    assert preview["device"] == {
        "name": "composition-oscillator",
        "clock_ghz": 2,
        "carriers": [0],
    }, preview
    assert "pulse.control_system = #pulse.control_system<" in preview["mlir"], preview
    assert "output -> element 0 drive" in preview["graph"], preview["graph"]
    (limits,) = preview["control_system"]["controllers"]
    assert (limits["clock_ghz"], limits["sample_rate_ghz"], limits["min_pulse_cycles"]) == (
        2,
        4,
        16,
    ), limits

    oracle = subprocess.run(
        [engine.profile["python"], "-B", "-c", SDK_ORACLE, SYSTEM_PATH, str(DURATION_NS)],
        cwd=engine.project,
        env={**os.environ, **engine.profile.get("variables", {})},
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    expected = json.loads(oracle.stdout)
    assert preview["control_system"] == expected["control_system"]

    refused = submit(engine, attach(engine, short), "compile", status="failed")
    assert "lasts 8 cycles" in str(refused["error"]) and "shorter than 16" in str(
        refused["error"]
    ), refused["error"]

    graph = engine.call(
        "save_visual",
        path="visual/composition-drive.pulse.json",
        program={
            "version": 2,
            "name": "composition_graph",
            "profile": "cudaq-pulse-0.35",
            "channels": [{"id": "drive", "kind": "drive", "carrier": 0}],
            "operations": [
                {
                    "id": "pulse",
                    "kind": "square",
                    "channel": "drive",
                    "duration_ns": DURATION_NS,
                    "amplitude": AMPLITUDE,
                }
            ],
        },
    )
    visual = engine.call(
        "create_recipe",
        path="experiments/composition-visual.lab.json",
        recipe=recipe("Attached visual graph", graph=graph["path"]),
    )
    rust = engine.call(
        "create_recipe",
        path="experiments/composition-rust.lab.json",
        recipe=recipe("Attached Rust kernel", language="rust"),
    )
    rust_visual = engine.call(
        "create_recipe",
        path="experiments/composition-visual-rust.lab.json",
        recipe=recipe("Attached Rust visual graph", graph=graph["path"], language="rust"),
    )
    assert (
        engine.call("preview_control_composition", document=rack, recipe_path=rust["path"])
        == preview
    )
    authored = {
        key: attach(engine, saved)
        for key, saved in {
            "python": plain,
            "visual": visual,
            "rust": rust,
            "visual_rust": rust_visual,
        }.items()
    }
    runs = {}
    report = {}
    for kind, saved in authored.items():
        compiled = submit(engine, saved, "compile")
        run = runs[kind] = submit(engine, saved, "run")
        for result in (compiled, run):
            point = engine.point(result)
            (event,) = point["schedule"]["events"]
            assert point["schedule"]["clock_ghz"] == 2, point["schedule"]
            assert (
                event["operation"],
                event["qudit"],
                event["duration_ns"],
                event["duration_cycles"],
            ) == (
                "drive",
                0,
                DURATION_NS,
                DURATION_NS * 2,
            ), event
            actual = engine.artifact_json(result, "controller")
            assert actual == expected["controller"], actual
            if "rust" in kind:
                target = engine.artifact_json(result, "compile_target")
                assert target["clock_ghz"] == 2
                (limits,) = [row["limits"] for row in target["control_system"]["controllers"]]
                assert limits["min_pulse_cycles"] == 16
            captured = engine.call("read_snapshot_file", id=result["id"], path=COMPOSITION_PATH)
            assert (
                captured["revision"]
                == result["files"][COMPOSITION_PATH]["revision"]
                == fixture["revision"]
            )
            assert json.loads(captured["text"]) == rack
        population = engine.point(run)["metrics"]["population"]
        assert math.isclose(population, expected["population"], rel_tol=0, abs_tol=1e-12), (
            population
        )
        report[kind] = {
            "clock_ghz": 2,
            "duration_cycles": DURATION_NS * 2,
            "population": population,
            "captured_composition": fixture["revision"],
        }
    recorded_graph = engine.call("read_run_visual", id=runs["visual"]["id"])
    assert recorded_graph["revision"] == graph["revision"]

    changed = engine.call(
        "write_file",
        path=COMPOSITION_PATH,
        revision=fixture["revision"],
        text=json.dumps(composition(min_samples=100)),
    )
    assert changed["revision"] != fixture["revision"]
    now_refused = submit(engine, authored["python"], "compile", status="failed")
    assert now_refused["input_revision"] != runs["python"]["input_revision"]
    assert "shorter than 50" in str(now_refused["error"]), now_refused["error"]
    for kind, original in runs.items():
        replayed = wait(
            engine,
            engine.call(
                "reproduce_run", id=original["id"], input_revision=original["input_revision"]
            ),
            "succeeded",
        )
        assert replayed["reproduced_from"] == original["id"]
        assert replayed["input_revision"] == original["input_revision"]
        assert replayed["files"][COMPOSITION_PATH]["revision"] == fixture["revision"]
        assert engine.artifact_json(replayed, "controller") == expected["controller"]
        assert math.isclose(
            engine.point(replayed)["metrics"]["population"],
            expected["population"],
            rel_tol=0,
            abs_tol=1e-12,
        )
        if kind.startswith("visual"):
            assert (
                engine.call("read_run_visual", id=replayed["id"])["revision"] == graph["revision"]
            )
        report[kind].update(recorded_run=original["id"], reproduced_run=replayed["id"])
    report["new_compile_rejected"] = str(now_refused["error"])
    report["rust_multicontroller"] = check_multicontroller(engine)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="test-control-composition-", dir=args.scratch) as directory:
        with EngineFixture(directory, read_profile(args.profile)) as engine:
            print(json.dumps(check(engine), indent=2))


if __name__ == "__main__":
    main()
