# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise saved visual programs against the native Python Pulse runtime."""

import argparse
import copy
import json
import math
import os
import re
import subprocess
import tempfile
import traceback
from pathlib import Path

from pulselab.workspace import WorkspaceError

from .engine_fixture import EngineFixture, read_profile
from .visual_cases import CASES


def operation_kinds(program):
    def visit(operations):
        for operation in operations:
            yield operation["kind"]
            yield from visit(operation.get("body", ()))
            yield from visit(operation.get("else_body", ()))

    return sorted(set(visit(program["operations"])))


def timed_drives(run):
    return sorted(
        (event["qudit"], event["start_ns"], event["duration_ns"])
        for event in run["schedule"]["events"]
        if event["operation"] == "drive" and event.get("start_ns") is not None
    )


def controller_drives(engine, run):
    controller = engine.artifact_json(run, "controller")
    return [event for event in controller["events"] if event["kind"] == "drive"]


MEASURED_CASES = {
    "feedback",
    "compound_feedback",
    "early_exit",
    "classical_feedback",
    "reusable_block",
    "retained_measurement",
}
CLASSICAL_CASES = {"classical_feedback", "classical_numeric"}
LATEST_CASES = {"named_definition", "area_calibration"}
NAMED_READOUT_CASES = {"named_readout", "calibrated_named_readout"}


def checked_options(case):
    options = {"artifacts_per_point": True}
    if case in MEASURED_CASES:
        options["metric_level"] = 0
        options["simulation"] = {"levels": 3, "dt_ns": 0.025, "seed": 7}
    if case == "motion":
        options["system_factory"] = "routines:atom_row"
    if case in CLASSICAL_CASES:
        options["system_factory"] = "routines:classical_transmon"
    if case == "named_definition":
        options["system_factory"] = "routines:transmon_definitions"
    if case == "area_calibration":
        options["system_file"] = "routines/transmon-area-system.json"
    if case in NAMED_READOUT_CASES:
        options["system_file"] = "routines/named-readout-system.json"
    return options


def should_compile(case):
    return (
        case
        in {
            "timeline",
            "repeat",
            "acquire",
            "coupling",
            "motion",
            "named_definition",
            "area_calibration",
        }
        | NAMED_READOUT_CASES
    )


def materialize(engine, language, document):
    params = {"path": document["path"], "revision": document["revision"], "language": language}
    preview = engine.call("visual_diff", **params)
    assert preview["source_map"], "The materialized routine needs a source map"
    assert preview["diff"].startswith("--- "), "The preview must show a real source diff"
    result = engine.call(
        "materialize_visual", **params, source_revision=preview["current_revision"]
    )
    assert result["linked"] and result["text"] == preview["text"]
    return result


def check_pinned_program(engine, run, program, saved_revision, materialized):
    recorded = engine.call("read_run_visual", id=run["id"])
    assert recorded["revision"] == saved_revision, recorded
    assert recorded["program"] == materialized["program"]
    assert recorded["source_map"] == materialized["source_map"]
    source = engine.call("read_snapshot_file", id=run["id"], path=materialized["path"])
    assert source["text"] == materialized["text"]
    assert recorded["source"] == materialized["path"]
    assert recorded["program"]["name"] == program["name"]


def run_graph(engine, case, program):
    if case in NAMED_READOUT_CASES:
        export = subprocess.run(
            [engine.profile["python"], str(Path(__file__).with_name("named_readout_system.py"))],
            cwd=engine.project,
            env={**os.environ, **engine.profile.get("variables", {})},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert export.returncode == 0, export.stderr
        system = json.loads(export.stdout)["system"]
        engine.call(
            "create_file", path="routines/named-readout-system.json", text=json.dumps(system)
        )
    if case == "named_definition":
        definition = Path(__file__).with_name("named_square.mlir").read_text(encoding="utf-8")
        engine.call("create_file", path="routines/named_square.mlir", text=definition)
    if case == "area_calibration":
        system = subprocess.run(
            [
                engine.profile["python"],
                "-c",
                "import json, cudaq_pulse as pulse; "
                "print(json.dumps(pulse.quantum_system('transmon_surface17').as_dict()))",
            ],
            cwd=engine.project,
            env={**os.environ, **engine.profile.get("variables", {})},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert system.returncode == 0, system.stderr
        engine.call("create_file", path="routines/transmon-area-system.json", text=system.stdout)
    if case in {"motion", "named_definition"} or case in CLASSICAL_CASES:
        factory = Path(__file__).with_name("motion_system.py").read_text(encoding="utf-8")
        engine.call("create_file", path="routines/__init__.py", text=factory)
    if case == "reusable_block":
        block = program["blocks"]["prepare_read"]
        stored = engine.call(
            "save_visual", path="visual/prepare_read.pulse.json", program=block["program"]
        )
        block["origin"] = {"path": stored["path"], "revision": stored["revision"]}
    document = engine.call(
        "save_visual", path=f"visual/{program['name']}.pulse.json", program=program
    )
    materialized = materialize(engine, "python", document)
    axes = []
    if case == "frames":
        axes.append(
            {
                "name": "amplitude",
                "label": "Amplitude",
                "unit": "",
                "start": 0.06,
                "stop": 0.18,
                "count": 3,
            }
        )
    if case == "variable_timing":
        axes.append(
            {
                "name": "wait_ns",
                "label": "Wait",
                "unit": "ns",
                "start": 8,
                "stop": 24,
                "count": 3,
            }
        )
    if case == "classical_numeric":
        axes.append(
            {
                "name": "delay_command",
                "label": "Returned delay (ns)",
                "unit": "",
                "start": 4,
                "stop": 16,
                "count": 2,
            }
        )
    carriers = (0, 1) if case == "timeline" else (0,)
    dependencies = []
    if case in {"motion", "named_definition"} or case in CLASSICAL_CASES:
        dependencies.append("routines/__init__.py")
    if case == "named_definition":
        dependencies.append("routines/named_square.mlir")
    run = engine.run_source(
        "python",
        program["name"],
        materialized,
        axes=axes,
        carriers=carriers,
        shots=64 if case in MEASURED_CASES else 1,
        mode="compile" if should_compile(case) else "run",
        overrides=checked_options(case),
        dependencies=dependencies,
    )
    check_pinned_program(engine, run, program, document["revision"], materialized)

    # A newer graph revision may be edited without changing historical source or nodes.
    revised = copy.deepcopy(program)
    revised["label"] = "New experimenter draft"
    changed = engine.call(
        "save_visual", path=document["path"], program=revised, revision=document["revision"]
    )
    assert changed["revision"] != document["revision"]
    historical = engine.call("read_run_visual", id=run["id"])
    assert historical["revision"] == document["revision"] and "label" not in historical["program"]
    try:
        engine.call(
            "visual_diff", path=document["path"], revision=document["revision"], language="python"
        )
    except WorkspaceError as error:
        assert error.code == "conflict"
    else:
        raise AssertionError("Materialization accepted a stale visual revision")
    return run


def assert_case(engine, case, run):
    if case in NAMED_READOUT_CASES:
        calibrated = case == "calibrated_named_readout"
        artifact = engine.call("read_artifact", id=run["id"], index=0, name="scheduled_mlir")
        attrs = re.findall(r"pulse\.get_readout_line\b[^\n]*?\{([^}]*)\}", artifact["text"])
        addresses = []
        for row in attrs:
            line = re.search(r"\bline = (\d+)", row)
            transition = re.search(r"\btransition = array<i64: (\d+), (\d+)>", row)
            assert transition is not None, row
            addresses.append((int(line[1]) if line else 0, tuple(map(int, transition.groups()))))
        assert addresses == [(1, (0, 1)), (0, (1, 2))], (addresses, artifact["text"])
        controller = engine.artifact_json(run, "controller")
        readouts = [event for event in controller["events"] if event["kind"] == "readout"]
        assert len(readouts) == 2 and readouts[0]["line"] != readouts[1]["line"], (readouts,)
        assert all(
            event["qudit"] == 0 and event["frequency_hz"] == 6_769_000_000 for event in readouts
        ), readouts
        amplitudes = [0.025, 0.037] if calibrated else [0.05, 0.05]
        assert [event["amplitude"]["re"] for event in readouts] == amplitudes, (readouts,)
        events = [event for event in run["schedule"]["events"] if event["operation"] == "readout"]
        first_duration = 24 if calibrated else 40
        assert [(event["start_ns"], event["duration_ns"]) for event in events] == [
            (0, first_duration),
            (first_duration, 64),
        ], events
        if calibrated:
            return (
                "named lines on one carrier select their published default-transition calibrations "
                "and emit 24 ns and 64 ns readouts"
            )
        return (
            "two physical lines on the same carrier preserve reversed line ordinals, transitions, "
            "native frequency, and timed readouts"
        )
    if case == "timeline":
        expected = [(0, 16, 32), (0, 48, 24), (1, 16, 32)]
        assert timed_drives(run) == expected, timed_drives(run)
        assert run["schedule"]["duration_ns"] == 72
        return "72 ns; two physical drives overlap and the following pulse starts at the join"
    if case == "waveforms":
        durations = [64] * 5 + [8]
        events = controller_drives(engine, run)
        assert [event["duration_cycles"] for event in events] == durations, events
        assert [event["waveform"]["shape"] for event in events] == [
            "drag",
            "tanh_ramp",
            "gaussian_square",
            "add",
            "neg",
            "custom_samples",
        ]
        envelopes = [event["samples"] for event in events]
        for samples, duration in zip(envelopes, durations, strict=True):
            assert len(samples["re"]) == len(samples["im"]) == duration, samples
        assert envelopes[-1] == {
            "re": [0, 0.05, 0.08, 0.1, 0.1, 0.08, 0.05, 0],
            "im": [0] * 8,
        }
        assert max(map(abs, envelopes[3]["im"])) > 0
        return (
            "328 complex samples across six waveforms, "
            "including quadrature arithmetic and authored samples"
        )
    if case == "frames":
        persisted = engine.call("read_run_visual", id=run["id"])
        source_path = persisted["source"]
        head = engine.call("read_file", path=source_path)
        engine.call(
            "write_file",
            path=source_path,
            text=head["text"] + "\n# External source edit\n",
            revision=head["revision"],
        )
        assert (
            engine.call("read_snapshot_file", id=run["id"], path=source_path)["text"]
            == head["text"]
        )
        assert engine.call("read_run_visual", id=run["id"]) == persisted
        assert len(run["results"]) == 3
        (drive,) = controller_drives(engine, run)
        assert math.isclose(drive["frequency_hz"], 3_886_968_867.2938495, abs_tol=1e-6)
        assert math.isclose(drive["phase_rad"], 0.5, abs_tol=1e-8)
        (timed,) = [event for event in run["schedule"]["events"] if event["operation"] == "drive"]
        assert timed.get("operation_id") == "drive_after_frame", timed
        assert all(math.isfinite(row["metrics"]["population"]) for row in run["results"])
        return (
            "absolute and relative tone updates, three bound sweep points, and finite populations"
        )
    if case == "repeat":
        starts = [event["start_cycles"] for event in controller_drives(engine, run)]
        assert starts == [0, 128, 256, 336], starts
        assert run["schedule"]["duration_ns"] == 184
        return (
            "three rounds with 64 ns start-to-start periods, "
            "followed 40 ns after the final round begins"
        )
    if case == "feedback":
        point = engine.point(run)
        assert point["metrics"]["population"] > 0.99, point["metrics"]
        assert point["branch_count"] >= 2 and len(point["measurements"]) == 2
        assert point["record_count"] == 64
        records = engine.artifact_json(run, "shot_records")
        assert len(records["records"] if isinstance(records, dict) else records) == 64
        assert any(event["conditions"] for event in controller_drives(engine, run))
        return (
            "measurement-dependent feedback, both branches exported, "
            "two readouts and 64 stored shot records"
        )
    if case == "acquire":
        artifact = engine.call("read_artifact", id=run["id"], index=0, name="scheduled_mlir")
        ir = artifact["text"]
        assert "pulse.probe" in ir and "pulse.acquire" in ir
        assert run["schedule"]["duration_ns"] == 200
        (window,) = [
            event for event in run["schedule"]["events"] if event["operation"] == "acquire"
        ]
        assert window["operation_id"] == "window" and window["qudit"] == 0, window
        assert (window["start_ns"], window["duration_ns"], window["offset_cycles"]) == (
            32,
            160,
            64,
        )
        assert window["levels"] == [[0.0, -0.125, 0.275], [1.0, 0.0, 0.0]]
        return (
            "200 ns probe and a separate 160 ns discriminator window at 32 ns, "
            "shown on the acquisition lane"
        )
    if case == "coupling":
        assert run["schedule"]["duration_ns"] == 48
        artifact = engine.call("read_artifact", id=run["id"], index=0, name="scheduled_mlir")
        assert "pulse.coupling_line" in artifact["text"]
        return "physical tuning pulse and synchronized drive compiled on the Surface-17 target"
    if case == "variable_timing":
        assert len(run["results"]) == 3
        for index, wait in enumerate((8, 16, 24)):
            point = engine.point(run, index)
            assert timed_drives(point) == [(0, 0, 16), (0, 16 + wait, 16)], (point["schedule"],)
            assert point["schedule"]["duration_ns"] == 32 + wait
        return "16 ns pulses rescheduled across three bound physical delays"
    if case == "motion":
        assert run["schedule"]["duration_ns"] == 40_000
        (move,) = [event for event in run["schedule"]["events"] if event["operation"] == "move"]
        assert (
            move["start_ns"] == 0
            and move["duration_ns"] == 40_000
            and move["operation_id"] == "park_atom"
        ), move
        assert move["moves"] == [{"carrier": 0, "from": 0, "to": 4}], move
        artifact = engine.call("read_artifact", id=run["id"], index=0, name="scheduled_mlir")
        assert "pulse.move" in artifact["text"]
        return (
            "40 µs motion from row site 0 to parking site 4 compiled and shown on its motion lane"
        )
    if case == "compound_feedback":
        point = engine.point(run)
        assert len(point["measurements"]) == 3 and point["branch_count"] >= 2
        assert point["metrics"]["population"] > 0.98, point["metrics"]
        conditional = [event for event in controller_drives(engine, run) if event["conditions"]]
        assert len(conditional) == 1, conditional
        dependencies = {
            readout
            for condition in conditional[0]["conditions"]
            for readout in condition.get("readouts", ())
        }
        assert len(dependencies) >= 2, conditional
        return (
            "compound boolean feedback depends on two named readouts "
            "and recompiles into a conditional drive"
        )
    if case == "early_exit":
        point = engine.point(run)
        assert point["metrics"]["population"] > 0.98, point["metrics"]
        records = engine.artifact_json(run, "shot_records")
        rows = records["records"] if isinstance(records, dict) else records
        assert len(rows) == 64 and any(-1 in row for row in rows), rows
        return (
            "adaptive repeat skips subsequent readouts on early exit "
            "and retains the reserved timing"
        )
    if case == "classical_feedback":
        point = engine.point(run)
        assert len(point["measurements"]) == 2 and point["record_count"] == 64
        assert point["metrics"]["population"] > 0.98, point["metrics"]
        controller = engine.artifact_json(run, "controller")
        assert any("decode_bit" in json.dumps(call) for call in controller["calls"]), (
            controller["calls"],
        )
        assert any(event["conditions"] for event in controller_drives(engine, run))
        return (
            "typed classical submit and await over the configured link, "
            "with the callback decision driving reset"
        )
    if case == "reusable_block":
        child_path = "visual/prepare_read.pulse.json"
        saved = engine.call("read_visual", path=child_path)
        child = copy.deepcopy(saved["program"])
        child["label"] = "Changed block draft"
        engine.call("save_visual", path=child_path, program=child, revision=saved["revision"])
        point = engine.point(run)
        assert point["metrics"]["population"] > 0.98 and len(point["measurements"]) == 2, point
        assert point["record_count"] == 64
        snapshot = engine.call("read_run_visual", id=run["id"])["program"]["blocks"]["prepare_read"]
        assert snapshot["origin"] == {"path": child_path, "revision": saved["revision"]}
        assert "label" not in snapshot["program"]
        assert any(event["conditions"] for event in controller_drives(engine, run))
        return (
            "pinned reusable block with channel and parameter inputs "
            "and a typed exported measurement feeding reset"
        )
    if case == "classical_numeric":
        artifact = engine.call("read_artifact", id=run["id"], index=0, name="scheduled_mlir")
        code = artifact["text"]
        assert "provide_delay" in code and "pulse.wait" in code, code
        assert "scf.if" in code and "cmp" in code and "pulse.variable_wait" in code, (code,)
        early, late = [point["metrics"] for point in run["results"]]
        assert early["population"] < 0.05 and late["population"] > 0.5, (early, late)
        assert late["simulated_duration_ns"] > early["simulated_duration_ns"], (
            early,
            late,
        )
        return (
            "typed link results simulate bounded 4 and 16 ns waits, choose different branches, "
            "with different realized durations"
        )
    if case == "named_definition":
        exported = controller_drives(engine, run)
        starts = [(event["start_cycles"], event["duration_cycles"]) for event in exported]
        assert starts == [(0, 40), (40, 24)], starts
        assert math.isclose(exported[0]["amplitude"]["re"], 0.16)
        assert run["schedule"]["duration_ns"] == 32
        return (
            "same named target definition drives a 20 ns square pulse "
            "before the caller’s 12 ns pulse"
        )
    if case == "scalar_expression":
        assert run["schedule"]["duration_ns"] == 48
        (pulse,) = controller_drives(engine, run)
        assert pulse["duration_cycles"] == 64 and math.isclose(pulse["amplitude"]["re"], -0.05), (
            pulse
        )
        return (
            "typed multiply/add timing and signed division "
            "produce the same 32 ns negative-amplitude pulse"
        )
    if case == "scheduled_region":
        events = controller_drives(engine, run)
        starts = [(event["start_cycles"], event["duration_cycles"]) for event in events]
        assert starts == [(0, 32), (48, 16)] and run["schedule"]["duration_ns"] == 32, (starts,)
        return "explicit ASAP / 80-cycle capped region followed by a pulse at the 24 ns boundary"
    if case == "area_calibration":
        pulses = controller_drives(engine, run)
        assert len(pulses) == 3 and all(
            event["waveform"]["shape"] == "gaussian" for event in pulses
        ), pulses
        assert pulses[0]["duration_cycles"] == 64
        assert abs(pulses[1]["amplitude"]["re"]) <= 0.2 + 1e-10
        return "area-calibrated Gaussian uses fixed-duration, peak-ceiling, and automatic solutions"
    if case == "retained_measurement":
        point = engine.point(run)
        assert len(point["measurements"]) == 3 and point["record_count"] == 64, (point,)
        measurements = [
            (item["iteration"], item["start_ns"], item["end_ns"]) for item in point["measurements"]
        ]
        assert measurements == [([0], 32, 332), ([1], 364, 664), ([2], 696, 996)], (measurements,)
        records = engine.artifact_json(run, "shot_records")
        records = records["records"] if isinstance(records, dict) else records
        assert len(records) == 64 and all(len(shot) == 3 for shot in records), (records,)
        assert timed_drives(run) == [(0, 0, 32), (0, 332, 32), (0, 664, 32), (0, 996, 40)]
        assert all(
            event.get("visual_source_kind") != "unique-input-operation"
            for event in run["schedule"]["events"]
            if event["operation"] in {"drive", "readout"}
        )
        assert point["metrics"]["population"] > 0.99, point["metrics"]
        mlir = engine.call("read_artifact", id=run["id"], index=0, name="scheduled_mlir")["text"]
        assert "scf.for" in mlir and "iter_args" in mlir and "pulse.is_set" in mlir, (mlir,)
        assert math.isclose(
            math.fsum(branch["probability"] for branch in point["branches"]), 1, abs_tol=1e-7
        )
        return (
            "three timed readouts and 64 shots; final-round feedback resets the mode "
            "with normalized branch probabilities"
        )
    raise AssertionError(f"Missing acceptance assertions for {case}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="A project pulse-lab.json with a Python and C ABI environment",
    )
    parser.add_argument(
        "--case", action="append", choices=CASES, help="Run one or more named cases (default all)"
    )
    parser.add_argument(
        "--include-abi-035",
        action="store_true",
        help="Include operations requiring ABI 0.35 or later",
    )
    parser.add_argument(
        "--include-named-readout",
        action="store_true",
        help="Include named readout with a compatible Pulse SDK",
    )
    parser.add_argument("--report", type=Path, help="Write a machine-readable acceptance report")
    parser.add_argument("--scratch", type=Path, help="Parent directory for the temporary lab")
    args = parser.parse_args()
    report = {}
    cases = (
        name
        for name in CASES
        if (args.include_abi_035 or name not in LATEST_CASES)
        and (args.include_named_readout or name not in NAMED_READOUT_CASES)
    )
    for case in args.case or cases:
        with tempfile.TemporaryDirectory(
            prefix="test-visual-parity-", dir=args.scratch
        ) as directory:
            with EngineFixture(directory, read_profile(args.profile)) as engine:
                try:
                    graph = CASES[case]()
                    run = run_graph(engine, case, graph)
                    outcome = assert_case(engine, case, run)
                except (AssertionError, ValueError, KeyError, OSError) as error:
                    traceback.print_exc()
                    report[case] = {
                        "status": "failed",
                        "detail": str(error),
                        "operations": operation_kinds(graph),
                    }
                    print(f"FAIL {case}: {error}", flush=True)
                else:
                    report[case] = {
                        "status": "passed",
                        "detail": outcome,
                        "operations": operation_kinds(graph),
                    }
                    print(f"PASS {case}: {outcome}", flush=True)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(item["status"] == "failed" for item in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
