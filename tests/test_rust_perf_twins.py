# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Rust performance ledger covers the live Python case registry."""

import json
import math
from dataclasses import replace
from hashlib import sha256
from inspect import getclosurevars
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools" / "perf-gate-rust.py"
FIXTURES = ROOT / "rust" / "cudaq-pulse-bench" / "fixtures"
if not CHECKER.is_file():
    pytest.skip("the Rust performance ledger check needs the source tree", allow_module_level=True)


def test_the_python_performance_cases_have_rust_twin_entries():
    assert run_path(str(CHECKER))["main"](["--check-twins"]) == 0


def test_backend_tree_shapes_match_the_python_gate():
    from benchmarks.rust.capture_backend_trees import capture

    rows, sources = capture()
    assert rows == json.loads((FIXTURES / "backend_trees.json").read_bytes())
    for name, source in sources.items():
        assert (FIXTURES / f"{name}.mlir").read_text().split("\n\n", 1)[1].strip() == source


def test_a_new_python_case_without_a_rust_twin_entry_fails(monkeypatch, capsys):
    from benchmarks.perf_gate import cases

    extra = replace(cases.CASES[0], name="injected_python_gate_case")
    monkeypatch.setattr(cases, "CASES", (*cases.CASES, extra))

    assert run_path(str(CHECKER))["main"](["--check-twins"]) == 1
    assert "missing Rust twin entry for injected_python_gate_case" in capsys.readouterr().err


def _callgrind_artifact(path, commit, count):
    case = "compile_bell"
    module = "instructions::compilation::compile"
    profile = path / "callgrind/cudaq-pulse-bench/instructions/compilation/compile.compile_bell"
    profile.mkdir(parents=True, exist_ok=True)
    (path / "environment.txt").write_text(
        f"{commit}\nrustc 1.101.0\nhost: x86_64-unknown-linux-gnu\n"
        "valgrind-3.22.0\nModel name:  AMD EPYC\n"
    )
    (path / "shapes.log").write_text("test result: ok. 1 passed; 0 failed; 0 ignored\n")
    (path / "instructions.log").write_text(f"{module} {case}:Bell\n  Instructions: {count}|N/A\n")
    raw = profile / "callgrind.compile.compile_bell.out"
    raw.write_text(
        f"creator: callgrind-3.22.0\ncmd: runner --iai-run {module}\n"
        f"events: Ir Dr\nsummary: {count}\ntotals: {count}\n"
    )
    (profile / "summary.json").write_text(
        json.dumps(
            {
                "id": case,
                "module_path": module,
                "function_name": "compile",
                "kind": "LibraryBenchmark",
                "baselines": [None, None],
                "profiles": [
                    {
                        "tool": "Callgrind",
                        "out_paths": [f"/hosted/{raw.name}"],
                        "summaries": {
                            "total": {
                                "summary": {
                                    "Callgrind": {"Ir": {"metrics": {"Left": {"Int": count}}}}
                                }
                            }
                        },
                    }
                ],
            }
        )
    )
    return raw


def test_rust_artifact_comparison_checks_provenance_counts_and_threshold(
    tmp_path, monkeypatch, capsys
):
    baseline, candidate = tmp_path / "base", tmp_path / "head"
    base_commit, head_commit = "a" * 40, "b" * 40
    _callgrind_artifact(baseline, base_commit, 100_000)
    _callgrind_artifact(candidate, head_commit, 100_400)
    ledger = tmp_path / "twins.toml"
    ledger.write_text('[twins.compile_bell]\nstatus = "measured"\nrust_case = "compile_bell"\n')
    main = run_path(str(CHECKER))["main"]
    monkeypatch.setitem(main.__globals__, "LEDGER", ledger)
    compare = [
        "--compare",
        str(baseline),
        str(candidate),
        "--base-commit",
        base_commit,
        "--head-commit",
        head_commit,
    ]
    limit = ["--max-regression-percent", "0.4"]

    assert main([*compare, *limit, "--strict"]) == 0
    assert "(+400, +0.4000%)" in capsys.readouterr().out
    raw = _callgrind_artifact(candidate, head_commit, 100_401)
    assert main([*compare, *limit, "--strict"]) == 1
    assert "(+401, +0.4010%) regression" in capsys.readouterr().out
    assert main([*compare, "--strict"]) == 0

    raw.write_text(raw.read_text().replace("totals: 100401", "totals: 100402"))
    assert main([*compare, "--strict"]) == 1
    assert "inconsistent instruction totals" in capsys.readouterr().err
    assert main(compare) == 0
    assert "inconsistent instruction totals" in capsys.readouterr().err

    _callgrind_artifact(candidate, "c" * 40, 100_401)
    assert main([*compare, "--strict"]) == 1
    assert "does not identify commit" in capsys.readouterr().err

    raw = _callgrind_artifact(candidate, head_commit, 100_400)
    raw.write_text(raw.read_text().replace("instructions::compilation::compile", "other::compile"))
    assert main([*compare, "--strict"]) == 1
    assert "came from a different benchmark" in capsys.readouterr().err

    raw = _callgrind_artifact(candidate, head_commit, 100_400)
    raw.with_name("summary.json").unlink()
    assert main([*compare, "--strict"]) == 1
    assert "missing or inconsistent measurements for compile_bell" in capsys.readouterr().err


def test_the_rust_lowering_fixtures_match_the_python_performance_gate():
    from cudaq_pulse._target import canonical_bytes, export

    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    mlir_cases = {"specialize_amplitude", "specialize_length_and_amplitude"}
    names = {"bind_cached", "bind_new_value", "specialize_wait"} | mlir_cases
    expected = json.loads((FIXTURES / "lowering.json").read_bytes())
    assert set(expected) == names
    assert (FIXTURES / "target.json").read_bytes() == canonical_bytes(export(cases._DEVICE))
    observed = set()
    for case in cases.CASES:
        if case.name not in names:
            continue
        row = expected[case.name]
        assert case.sizes is not None
        operation = case.setup()
        result = operation(0)
        assert case.reps == row["repetitions"]
        assert case.sizes(result) == row["sizes"]
        if case.name in mlir_cases:
            assert row["mlir"] == [result, *(operation(i) for i in range(1, len(row["mlir"])))]
        if case.name == "bind_new_value":
            for index, digest in row["controller_sha256"].items():
                program = operation(int(index)).export_to_controller(version=2)
                assert program.pop("parameters") == {
                    "tau": {"value": float(4 * int(index) + 5), "reaches": ["timing"]}
                }
                assert sha256(canonical(program)).hexdigest() == digest
        observed.add(case.name)
    assert observed == names


def test_the_rust_controller_exports_match_the_python_performance_gate():
    from cudaq_pulse._target import canonical_bytes, export

    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    expected = json.loads((FIXTURES / "controller_exports.json").read_bytes())
    assert set(expected) == {
        "export_to_controller",
        "export_to_controller_sampled",
        "export_to_controller_detuned",
        "export_to_emulator",
        "export_to_controller_v2",
        "export_to_controller_v2_sampled",
    }
    compiled = cases._feedback_program(64)
    machine = compiled.options.machine
    control = machine._system if machine._system is not None else machine.controller
    target = export(compiled.quantum_system, control)
    assert (FIXTURES / "feedback-target.json").read_bytes() == canonical_bytes(target)
    observed = set()
    for case in cases.CASES:
        if case.name not in expected:
            continue
        row = expected[case.name]
        assert case.sizes is not None
        program = case.setup()(0)
        assert case.reps == row["repetitions"]
        assert case.sizes(program) == row["sizes"]
        if "golden" in row:
            assert (FIXTURES / row["golden"]).read_bytes() == canonical(program)
        else:
            if case.name == "export_to_controller_detuned":
                phase_step = 0.37 + math.tau * 3.0e-3 * 16 / program["clock_ghz"]
                for i, event in enumerate(program["events"]):
                    assert math.remainder(event["phase_rad"] - i * phase_step, math.tau) == (
                        pytest.approx(0.0, abs=1.0e-10)
                    )
                    event["phase_rad"] = 0.0
            assert sha256(canonical(program)).hexdigest() == row["sha256"]
        observed.add(case.name)
    assert observed == set(expected)


def test_the_rust_compilation_cases_match_the_python_performance_gate(monkeypatch):
    from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    expected = json.loads((FIXTURES / "compile.json").read_bytes())
    assert set(expected) == {
        "first_compile",
        "compile_bell",
        "compile_cnot_cr",
        "compile_qaoa4",
        "compile_syndrome",
        "compile_dd_cpmg8",
        "compile_vqe_hea",
        "compile_tone_list",
        "compile_drifting_nest",
        "compile_surface_d5",
        "compile_calls_small",
        "compile_calls_large",
        "compile_arm_first_fetches",
        "compile_constant_tone_chains",
        "compile_kept_requests",
    }
    original = PackedIRBuilder.get_buffer
    packed_sizes: list[int] = []

    def capture(builder):
        buffer = original(builder)
        packed_sizes.append(len(buffer) * buffer.itemsize)
        return buffer

    observed = set()
    for case in cases.CASES:
        if case.name not in expected:
            continue
        row = expected[case.name]
        assert case.sizes is not None
        packed_sizes.clear()
        with monkeypatch.context() as patch:
            patch.setattr(PackedIRBuilder, "get_buffer", capture)
            scheduled = case.setup()(0)
        assert case.reps == row["repetitions"]
        if case.name == "first_compile":
            assert case.warmup == 0
        assert packed_sizes == [row["sizes"]["packed_bytes"]]
        assert case.sizes(scheduled) == {"op_count": row["sizes"]["op_count"]}
        payload = canonical(scheduled.export_to_controller(version=2))
        if "export" in row:
            assert payload == row["export"].encode()
        else:
            assert sha256(payload).hexdigest() == row["export_sha256"]
        observed.add(case.name)
    assert observed == set(expected)


def test_the_rust_bytecode_load_matches_the_python_performance_gate():
    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    case = next(case for case in cases.CASES if case.name == "load_bytecode")
    operation = case.setup()
    bytecode = getclosurevars(operation).nonlocals["bytecode"]
    expected = json.loads((FIXTURES / "loading.json").read_bytes())
    assert (FIXTURES / "load_bytecode.mlirbc").read_bytes() == bytecode
    program = operation(0)
    assert case.reps == expected["repetitions"]
    assert len(bytecode) == expected["input_bytes"]
    assert program.metrics.op_count == expected["op_count"]
    assert canonical(program.export_to_controller(version=2)) == expected["export"].encode()


def test_the_rust_text_loads_match_the_python_performance_gate():
    from cudaq_pulse._target import canonical_bytes, export

    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    reference = json.loads((FIXTURES / "load_calls.json").read_bytes())
    for case in cases.CASES:
        if case.name not in reference:
            continue
        row = reference[case.name]
        operation = case.setup()
        inputs = getclosurevars(operation).nonlocals
        program = operation(0)
        kept = case.name == "load_kept_loop"
        delay = case.name == "load_calls_delayed"
        filename = f"{case.name}.mlir" if kept or delay else "load_calls.mlir"
        source = (FIXTURES / filename).read_text().partition("\n\n")[2].rstrip()
        assert case.reps == row["repetitions"]
        assert inputs["text"] == source
        assert len(source.encode()) == row["input_bytes"]
        assert case.sizes is not None
        assert case.sizes(program) == {"op_count": row["op_count"]}
        control = inputs.get("machine") if delay else inputs.get("control_system")
        target = export(program.quantum_system, control)
        target_fixture = "target.json" if kept else f"{case.name}_target.json"
        assert (FIXTURES / target_fixture).read_bytes() == canonical_bytes(target)
        if delay:
            events = [
                (event.kind, event.line, event.qudit, event.start_cycles, event.duration_cycles)
                for event in program.schedule
            ]
            assert sha256(canonical(events)).hexdigest() == row["schedule_sha256"]
        else:
            output = program.export_to_controller(version=2)
            assert output.pop("parameters") == row["python_parameters"]
            assert sha256(canonical(output)).hexdigest() == row["export_sha256"]


def test_the_rust_loaded_amplitude_rebind_matches_the_python_gate():
    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    row = json.loads((FIXTURES / "rebind_amplitude.json").read_bytes())
    case = next(case for case in cases.CASES if case.name == "rebind_amplitude")
    assert case.reps == row["repetitions"]
    assert case.sizes is not None
    run = case.setup()
    for result in row["runs"]:
        program = run(result["repetition"])
        assert case.sizes(program) == {"op_count": result["op_count"]}
        export = program.export_to_controller(version=2)
        assert export.pop("parameters") == result["python_parameters"]
        assert sha256(canonical(export)).hexdigest() == result["export_sha256"]


def test_the_rust_loaded_definition_rebinds_match_the_python_gate():
    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    rows = json.loads((FIXTURES / "rebind_definitions.json").read_bytes())
    assert set(rows) == {"rebind_definitions_same_timing", "rebind_definitions_length"}
    for case in cases.CASES:
        if case.name not in rows:
            continue
        row = rows[case.name]
        assert case.reps == row["repetitions"]
        assert case.sizes is not None
        run = case.setup()
        for result in row["runs"]:
            program = run(result["repetition"])
            assert case.sizes(program) == {"op_count": result["op_count"]}
            duration = max(e.start_cycles + e.duration_cycles for e in program.schedule)
            assert duration == result["duration_cycles"]
            export = program.export_to_controller(version=2)
            assert export.pop("parameters") == result["python_parameters"]
            assert sha256(canonical(export)).hexdigest() == result["export_sha256"]


def test_the_rust_host_submission_matches_the_python_performance_gate():
    from benchmarks.perf_gate import cases

    case = next(case for case in cases.CASES if case.name == "submit")
    expected = json.loads((FIXTURES / "submit.json").read_bytes())
    run = case.setup()
    assert case.reps == expected["repetitions"]
    assert case.sizes is not None
    assert case.sizes(run(0)) == expected["sizes"]


def test_the_rust_rebuilt_definition_workload_matches_the_python_gate():
    from benchmarks.perf_gate import cases

    case = next(case for case in cases.CASES if case.name == "replace_definition_kernels")
    expected = json.loads((FIXTURES / "replace_definition_kernels.json").read_bytes())
    assert case.reps == expected["repetitions"]
    assert dict(case.setup()(0).mlir_definitions) == expected["definitions"]


def test_the_rust_first_idle_replacement_matches_the_python_gate():
    from benchmarks.perf_gate import cases
    from tests.export_v2.plugin import canonical

    case = next(case for case in cases.CASES if case.name == "first_idle_replacement")
    assert case.reps == 1
    assert case.warmup == 0
    program = case.setup()(0)
    assert case.sizes is not None
    assert case.sizes(program) == {"export_events": 21}
    expected = (FIXTURES / "first_idle_replacement.json").read_bytes().rstrip()
    assert canonical(program) == expected


def test_the_rust_simulation_fixture_matches_the_python_performance_gate():
    from benchmarks.perf_gate import cases

    case = next(case for case in cases.CASES if case.name == "simulate_setup")
    result = case.setup()(0)
    expected = json.loads((FIXTURES / "simulation.json").read_bytes())
    assert case.reps == expected["repetitions"]
    assert result.times_ns == tuple(expected["times_ns"])
    actual = [complex(value) for value in result.density_matrix.flat]
    assert actual == pytest.approx(
        [complex(*value) for value in expected["density_matrix"]], abs=1e-10, rel=0
    )
