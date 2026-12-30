# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The full Rust parity report can enforce static coverage on request."""

import json
import runpy
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._sources import whole_tree

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not whole_tree(), reason="requires the Rust parity tool and source inventory")
def test_partial_opcode_log_only_blocks_strict_parity(tmp_path, capsys):
    main = runpy.run_path(str(ROOT / "tools/check-full-parity.py"))["main"]
    schema = tomllib.loads((ROOT / "core/schema/packed.toml").read_text(encoding="utf-8"))
    opcodes = sorted(row["value"] for row in schema["opcodes"])
    log = tmp_path / "builder.log"
    log.write_text(f"packed-opcodes partial {json.dumps(opcodes[:1])}\n", encoding="utf-8")
    args = ["--root", str(ROOT), "--builder-log", str(log)]

    assert main(args) == 0
    report = capsys.readouterr()
    assert f"builder 1/{len(opcodes)}, macro awaiting test output" in report.out
    assert report.err == ""

    assert main([*args, "--strict"]) == 1
    strict = capsys.readouterr()
    assert strict.out == report.out
    assert f"E4: supplied builder log is missing opcodes {opcodes[1:]}" in strict.err
    assert "supplied macro log" not in strict.err


@pytest.mark.skipif(
    not (ROOT / "tools/check-full-parity.py").is_file(), reason="requires the parity checker"
)
def test_owner_accepted_ratio_miss_only_covers_its_named_ratio(tmp_path, monkeypatch):
    measure = runpy.run_path(str(ROOT / "tools/check-full-parity.py"))["performance_evidence"]
    head = "a" * 40
    reviewed = "b" * 40
    artifact = tmp_path / "artifact"
    scaling = tmp_path / "scaling"
    pairs = {
        "first_compile": ("schedule", 200, 1000),
        "compile_surface_d5": ("schedule", 200, 1000),
        "bind_cached": ("schedule", 50, 1000),
        "simulate_setup": ("state", 200, 1000),
        "compile_example_a": ("schedule", 450, 1000),
        "compile_example_b": ("schedule", 400, 1000),
    }
    native_floors = {"compile_example_a": (105, 100, 8), "untuned": (105, 100, None)}
    native_budgets = {"compile_example_a": (100, 2, 1000)}

    def write(path, contents):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    def write_json(path, payload):
        write(path, json.dumps(payload))

    write(
        tmp_path / "benchmarks/rust/twins.toml",
        "".join(f'[twins.{name}]\nstatus = "measured"\nrust_case = "{name}"\n' for name in pairs),
    )
    write_json(
        tmp_path / "rust/cudaq-pulse-bench/fixtures/compile.json",
        {name: {"sizes": {"op_count": 10}} for name in ("compile_example_a", "compile_example_b")},
    )
    write(artifact / "comparison.log", f"Candidate {head} on Linux")
    write(artifact / "native-floor.md", "")
    write(artifact / "budgets.log", "")
    write_json(artifact / "python-twins/summary.json", {})
    sample = {"borrowed_packed_input": [True] * 5, "c_string_bytes": [0] * 5}
    counts = {
        "crossings_within_budget": True,
        "constant_allocations": True,
        "recorded_inputs": {
            "constant_allocations": True,
            "compile_syndrome": sample,
            "compile_surface_d5": sample,
        },
    }
    write_json(artifact / "compile-counts.json", counts)
    timing_tool = runpy.run_path(str(ROOT / "benchmarks/rust/build_times.py"))
    timings = {
        "commit": head,
        "checks": {
            name: {"seconds": elapsed, "limit_seconds": timing_tool["BUDGETS"][name]}
            for name, elapsed in zip(timing_tool["BUDGETS"], (27, 1, 29, 1, 2), strict=True)
        },
    }
    write_json(artifact / "build-times/summary.json", timings)
    write(scaling / "commit.txt", head)
    scaling_data = {
        "one_worker_seconds": [3] * 5,
        "four_worker_seconds": [1] * 5,
        "compiles_per_sample": 400,
    }
    write_json(scaling / "scaling.json", scaling_data)

    tools = {
        "perf-gate-rust.py": {"read_artifact": lambda *_: SimpleNamespace(cases=pairs)},
        "complete_frontend.py": {"paired_observations": lambda *_: pairs},
        "native_floor.py": {"measure_floors": lambda *_: native_floors},
        "native_budgets.py": {"measure_budgets": lambda *_: native_budgets},
        "build_times.py": timing_tool,
    }
    monkeypatch.setitem(
        measure.__globals__, "runpy", SimpleNamespace(run_path=lambda path: tools[Path(path).name])
    )

    def audit():
        return measure(tmp_path, artifact, head, scaling)

    _, problems = audit()
    assert len(problems) == 1
    assert "`compile_example_a`" in problems[0]
    assert "has no owner acceptance" in problems[0]

    findings = tmp_path / "benchmarks/rust/ratio-findings.toml"
    record = (
        "[findings.small_compile.compile_example_a]\n"
        'owner = "Example owner"\n'
        "approved_on = 2026-12-28\n"
        'approval = "The owner accepts this isolated ratio miss."\n'
        'ci_run = "https://github.com/NVIDIA/cudaq-pulse/actions/runs/123"\n'
        f'commit = "{reviewed}"\n'
        "rust_ir = 440\n"
        "python_ir = 990\n"
    )
    write(findings, record)
    report, problems = audit()
    assert problems == []
    assert "1/2 compiles under 100 operations meet 2.4×" in report
    assert "Owner-accepted ratio miss for `compile_example_a` at 0.450000×" in report
    assert "Example owner (2026-12-28)" in report
    assert f"at `{reviewed}`" in report
    assert "actions/runs/123" in report

    pairs["compile_example_b"] = ("schedule", 430, 1000)
    pairs["first_compile"] = ("schedule", 230, 1000)
    _, problems = audit()
    assert len(problems) == 2
    assert any("`compile_example_b`" in problem for problem in problems)
    assert any("`first_compile`" in problem for problem in problems)

    pairs.update(
        compile_example_a=("schedule", 1100, 1000),
        compile_example_b=("schedule", 400, 1000),
        first_compile=("schedule", 200, 1000),
    )
    native_floors["compile_example_a"] = (109, 100, 8)
    native_budgets["compile_example_a"] = (2001, 2, 1000)
    counts["crossings_within_budget"] = False
    write_json(artifact / "compile-counts.json", counts)
    write(artifact / "comparison.log", "Candidate different commit")
    timings["checks"]["Macros clean"]["seconds"] = 31
    timings["checks"]["Macros added clean build time"]["seconds"] = 4
    write_json(artifact / "build-times/summary.json", timings)
    scaling_data["one_worker_seconds"] = [2] * 5
    write_json(scaling / "scaling.json", scaling_data)
    _, problems = audit()
    assert len(problems) == 7
    for gate in (
        "regression comparison",
        "twins use at most Python's instructions",
        "twins meet the native overhead limits",
        "C API crossings exceed the budget",
        "measured Rust-native budgets pass",
        "hosted Rust build-time budgets pass",
        "Private-context speedup",
    ):
        assert any(gate in problem for problem in problems)

    timings["checks"]["Macros clean"]["limit_seconds"] = 60
    write_json(artifact / "build-times/summary.json", timings)
    with pytest.raises(ValueError, match="wrong budget"):
        audit()
    timings["checks"]["Macros clean"]["limit_seconds"] = 30

    timings["checks"].pop("Macros one-line edit")
    write_json(artifact / "build-times/summary.json", timings)
    with pytest.raises(ValueError, match="all five budget checks"):
        audit()

    write(findings, record.replace("[findings.small_compile.", "[findings.fixed."))
    with pytest.raises(ValueError, match="does not name a benchmark with this ratio target"):
        audit()
    write(
        findings, record.replace('approval = "The owner accepts this isolated ratio miss."\n', "")
    )
    with pytest.raises(ValueError, match="requires fields"):
        audit()
