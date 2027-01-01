#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report Rust parity and optionally require complete static coverage.

The optional benchmarks/rust/ratio-findings.toml file records owner approvals
for individual E12(g) misses. Use [findings.fixed.<benchmark>] for a named
ratio target or [findings.small_compile.<benchmark>] for the 2.4× target.
Each record contains the owner, approved_on (a TOML date), approval (a reference
or quotation), ci_run (a GitHub Actions URL), commit (the reviewed head SHA),
and the historical rust_ir and python_ir per repetition. All reported counts
and targets are still evaluated against the current hosted artifact.
"""

import argparse
import json
import math
import re
import runpy
import sys
import tomllib
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    with path.open("rb") as source:
        return tomllib.load(source)


def ratio_passes(group: str, limit: float, rust: float, python: float) -> bool:
    if group == "small_compile":
        return rust * 12 <= python * 5
    return rust <= python * limit


def read_ratio_findings(root: Path, limits: dict[str, dict[str, float]]) -> dict:
    path = root / "benchmarks/rust/ratio-findings.toml"
    if not path.is_file():
        return {}
    document = read(path)
    if set(document) != {"findings"} or not isinstance(document["findings"], dict):
        raise ValueError(f"{path}: expected a [findings] table")
    fields = {"owner", "approved_on", "approval", "ci_run", "commit", "rust_ir", "python_ir"}
    findings = document["findings"]
    for group, entries in findings.items():
        if group not in limits or not isinstance(entries, dict):
            raise ValueError(f"{path}: unknown ratio target group {group}")
        for name, entry in entries.items():
            location = f"{path}: findings.{group}.{name}"
            if name not in limits[group]:
                raise ValueError(f"{location} does not name a benchmark with this ratio target")
            if not isinstance(entry, dict) or entry.keys() != fields:
                raise ValueError(f"{location} requires fields {', '.join(sorted(fields))}")
            if (
                any(
                    not isinstance(entry[field], str) or not entry[field].strip()
                    for field in ("owner", "approval", "ci_run", "commit")
                )
                or type(entry["approved_on"]) is not date
            ):
                raise ValueError(f"{location} requires provenance and a TOML approval date")
            if not re.fullmatch(r"[0-9a-f]{40}", entry["commit"]):
                raise ValueError(f"{location} requires a full reviewed commit SHA")
            if not re.fullmatch(
                r"https://github\.com/NVIDIA/cudaq-pulse/actions/runs/[1-9][0-9]*"
                r"(?:/(?:job|artifacts|attempts)/[1-9][0-9]*)?",
                entry["ci_run"],
                re.IGNORECASE,
            ):
                raise ValueError(f"{location} requires a CUDA-Q Pulse GitHub Actions run URL")
            rust, python = entry["rust_ir"], entry["python_ir"]
            if any(
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                for value in (rust, python)
            ):
                raise ValueError(f"{location} requires positive finite instruction counts")
            if ratio_passes(group, limits[group][name], rust, python):
                raise ValueError(f"{location} does not record a miss of this ratio target")
    return findings


def performance_evidence(
    root: Path, artifact: Path | None, commit: str | None, scaling: Path | None = None
) -> tuple[str, list[str]]:
    ledger = read(root / "benchmarks/rust/twins.toml")["twins"]
    measured = {row["rust_case"] for row in ledger.values() if row["status"] == "measured"}
    facts = [f"{len(measured)}/{len(ledger)} twins have hosted measurements."]
    if artifact is None or commit is None:
        facts.append("Supply the current hosted artifact to check the performance budgets.")
        return " ".join(facts), []

    required = (
        "comparison.log",
        "python-twins/summary.json",
        "native-floor.md",
        "compile-counts.json",
        "budgets.log",
        "build-times/summary.json",
    )
    problems = [
        f"Missing performance evidence {name}"
        for name in required
        if not (artifact / name).is_file()
    ]

    def report_limit(passing: int, total: int, label: str) -> None:
        facts.append(f"{passing}/{total} {label}.")
        if passing != total:
            problems.append(f"Rust performance budget: {passing}/{total} {label}")

    gate = runpy.run_path(str(root / "tools/perf-gate-rust.py"))
    actual = gate["read_artifact"](artifact, commit).cases
    if actual.keys() != measured:
        raise ValueError("Rust artifact workloads differ from the performance ledger")
    facts.append(f"Verified {len(actual)} raw profiles at `{commit[:12]}`.")
    source = artifact / "comparison.log"
    if source.is_file() and f"Candidate {commit} on " in source.read_text():
        facts.append("A Rust regression comparison is recorded for this commit.")
    elif source.is_file():
        problems.append("Rust regression comparison does not identify the candidate")

    if (artifact / "python-twins/summary.json").is_file():
        observer = runpy.run_path(str(root / "benchmarks/rust/complete_frontend.py"))
        pairs = observer["paired_observations"](artifact, commit)
        passing = sum(rust <= python for _, rust, python in pairs.values())
        report_limit(passing, len(pairs), "twins use at most Python's instructions")
        targets = {
            "first_compile": 1 / 4.5,
            "compile_surface_d5": 0.2,
            "bind_cached": 1 / 15,
            "simulate_setup": 0.25,
        }
        compile_shapes = json.loads(
            (root / "rust/cudaq-pulse-bench/fixtures/compile.json").read_bytes()
        )
        small = {
            name: 5 / 12
            for name, row in compile_shapes.items()
            if name.startswith("compile_") and row["sizes"]["op_count"] < 100
        }
        limits = {"fixed": targets, "small_compile": small}
        findings = read_ratio_findings(root, limits)
        labels = {
            "fixed": "cold compile, surface-d5, cached bind and simulation targets pass",
            "small_compile": "compiles under 100 operations meet 2.4×",
        }
        for group, checks in limits.items():
            misses = {}
            for name, limit in checks.items():
                _, rust, python = pairs[name]
                if not ratio_passes(group, limit, rust, python):
                    misses[name] = (
                        f"`{name}` at {rust / python:.6f}× Python Ir (target ≤{limit:.6f}×)"
                    )
            facts.append(f"{len(checks) - len(misses)}/{len(checks)} {labels[group]}.")
            for name, result in misses.items():
                finding = findings.get(group, {}).get(name)
                if finding is None:
                    problems.append(f"Rust performance budget: {result} has no owner acceptance")
                    continue
                owner, approval = (
                    " ".join(finding[field].split()).replace("|", "\\|")
                    for field in ("owner", "approval")
                )
                facts.append(
                    f"Owner-accepted ratio miss for {result}: {owner} ({finding['approved_on']}), "
                    f"{approval}. Reviewed {finding['rust_ir']:g} Rust Ir / "
                    f"{finding['python_ir']:g} Python Ir at `{finding['commit']}` "
                    f"([CI evidence]({finding['ci_run']}))."
                )
    if (artifact / "native-floor.md").is_file():
        observer = runpy.run_path(str(root / "benchmarks/rust/native_floor.py"))
        floors = observer["measure_floors"](artifact, commit)
        budgeted = [(total, floor, cap) for total, floor, cap in floors.values() if cap is not None]
        passing = sum((total - floor) * 100 <= floor * cap for total, floor, cap in budgeted)
        report_limit(passing, len(budgeted), "twins meet the native overhead limits")
    counts_path = artifact / "compile-counts.json"
    if counts_path.is_file():
        counts = json.loads(counts_path.read_bytes())
        crossings = "pass" if counts["crossings_within_budget"] else "over budget"
        allocations = "pass" if counts["constant_allocations"] else "vary between workloads"
        facts.append(f"C API crossings {crossings}. End-to-end allocations {allocations}.")
        if not counts["crossings_within_budget"]:
            problems.append("C API crossings exceed the budget or depend on the workload")
        recorded = counts.get("recorded_inputs")
        if recorded is None:
            facts.append("Copied bytes require measurement.")
            problems.append("Recorded-input allocation and copying measurements are missing")
        else:
            status = "pass" if recorded["constant_allocations"] else "vary between workloads"
            facts.append(f"Allocations for recorded inputs {status}.")
            samples = [recorded[case] for case in ("compile_syndrome", "compile_surface_d5")]
            borrowed_packed_input = all(
                len(sample["borrowed_packed_input"]) == 5
                and all(borrowed is True for borrowed in sample["borrowed_packed_input"])
                for sample in samples
            )
            if borrowed_packed_input:
                facts.append("Both workloads pass their original packed buffers to C.")
            copies = [amount for sample in samples for amount in sample["c_string_bytes"]]
            facts.append(
                f"C string marshalling copies {min(copies)}–{max(copies)} bytes per compile."
            )
            if not recorded["constant_allocations"]:
                problems.append("Warmed compile allocations depend on the workload")
            if not borrowed_packed_input or any(copies):
                problems.append("Warmed compiles copy packed input or C string metadata")
    if (artifact / "budgets.log").is_file():
        observer = runpy.run_path(str(root / "benchmarks/rust/native_budgets.py"))
        budgets = observer["measure_budgets"](artifact, commit)
        passing = sum(total <= units * cap for total, units, cap in budgets.values())
        report_limit(passing, len(budgets), "measured Rust-native budgets pass")
    timing_path = artifact / "build-times/summary.json"
    if timing_path.is_file():
        timings = json.loads(timing_path.read_bytes())
        if timings["commit"] != commit:
            raise ValueError("Rust build timings identify a different commit")
        checks = timings["checks"]
        passing = sum(row["seconds"] <= row["limit_seconds"] for row in checks.values())
        report_limit(passing, len(checks), "hosted Rust build-time budgets pass")
    if scaling is not None:
        if (scaling / "commit.txt").read_text().strip() != commit:
            raise ValueError("Private-context scaling identifies a different commit")
        measurement = json.loads((scaling / "scaling.json").read_text())
        one, four = measurement["one_worker_seconds"], measurement["four_worker_seconds"]
        if measurement["compiles_per_sample"] != 400 or len(one) != 5 or len(four) != 5:
            raise ValueError("Private-context scaling requires five samples of 400 compiles")
        if any(not math.isfinite(elapsed) or elapsed <= 0 for elapsed in [*one, *four]):
            raise ValueError("Private-context samples must be finite, positive durations")
        speedup = median(one) / median(four)
        facts.append(f"Four private compiler contexts give {speedup:.3f}× speedup.")
        if speedup < 2.5:
            problems.append(f"Private-context speedup {speedup:.3f}× is below 2.5×")
    return " ".join(facts), problems


def summarize(
    root: Path,
    builder_log: Path | None,
    macro_log: Path | None,
    rust_perf_artifact: Path | None = None,
    rust_perf_commit: str | None = None,
    rust_scaling_artifact: Path | None = None,
    *,
    strict: bool = False,
) -> tuple[list[tuple[str, str]], list[str]]:
    checker = runpy.run_path(str(root / "tools/check-rust-parity.py"))
    docs_tool = runpy.run_path(str(root / "tools/docs-rust.py"))
    kernel_tool = runpy.run_path(str(root / "tools/check-kernel-language.py"))
    symbols = read(root / "rust/PARITY.toml")["symbols"]
    approvals = read(root / "rust/WAIVERS_APPROVED.toml")["approved"]
    kinds = Counter(row["status"] for row in symbols.values())
    option_statuses = Counter(
        option["status"] for row in symbols.values() for option in row.get("options", {}).values()
    )
    verified = kinds["done"] + option_statuses["done"]
    entries = kinds.total() + option_statuses.total()
    direct_options = sum(
        bool(row.get("test")) for _, row in checker["completed_keyword_options"](symbols)
    )
    waived = [(name, row) for name, row in symbols.items() if row["status"] == "waived"]
    waived.extend(
        (f"{name}.{option}", value)
        for name, row in symbols.items()
        for option, value in row.get("options", {}).items()
        if value["status"] == "waived"
    )
    approved = sum(
        not checker["check_language_waiver"](name, row, approvals) for name, row in waived
    )
    public = checker["public_names"](root)
    definitions, aliases = checker["source_index"](root)
    inventory = checker["inventory_from_index"](definitions, aliases, public)
    systems = root / "rust/systems_keys.toml"
    if not systems.is_file():
        systems = root / "rust/systems_subset.toml"
    keys = Counter(value for table in read(systems).values() for value in table.values())
    constructs = read(root / "rust/KERNEL_LANGUAGE.toml")["constructs"]
    schema = read(root / "core/schema/packed.toml")
    opcodes = {row["value"] for row in schema["opcodes"]}
    done_constructs = sum(row["status"] == "done" for row in constructs.values())
    builder_files = kernel_tool["builder_authoring_files"](root)
    coverage = {
        kind: kernel_tool["corpus_opcodes"](path, opcodes)
        for kind, path in (("builder", builder_log), ("macro", macro_log))
        if path is not None
    }

    def opcode_coverage(kind: str) -> str:
        if kind not in coverage:
            return "awaiting test output"
        return f"{len(coverage[kind])}/{len(opcodes)}"

    pairs = docs_tool["collect_pairs"](root)
    blocks = Counter(row["status"] for row in pairs if not row.get("standalone"))
    examples = root / "examples"
    python_examples = sorted(examples.rglob("*.py"))
    targets = read(examples / "rust/Cargo.toml").get("example", [])
    ci_examples = {
        target["path"]
        for target in targets
        if target.get("test") and (examples / "rust" / target["path"]).is_file()
    }
    missing_twins = []
    for path in python_examples:
        path = path.relative_to(examples)
        twin = path.with_name("main.rs") if path.name == "__init__.py" else path.with_suffix(".rs")
        if twin.as_posix() not in ci_examples:
            missing_twins.append(path)
    display = sum(symbols.get(name, {}).get("display") == "done" for name in inventory["repr"])
    error_classes = checker["error_class_table"](inventory["errors"], definitions, aliases, symbols)
    error_statuses = Counter(row["status"] for row in error_classes.values())
    approved_status = f"{approved}/{len(waived)} waivers meet the language evidence rule"
    known_api = public | inventory["members"] | inventory["errors"]
    missing_options = sum(
        option not in symbols.get(callable_name, {}).get("options", {})
        for name in inventory["options"]
        for callable_name, _, option in [name.rpartition(".")]
    )
    missing_display = sum("display" not in symbols.get(name, {}) for name in inventory["repr"])
    performance, performance_problems = performance_evidence(
        root, rust_perf_artifact, rust_perf_commit, rust_scaling_artifact
    )
    report = [
        (
            "E1",
            f"{verified}/{entries} API and keyword entries verified, "
            f"{kinds['pending']} pending symbol entries, "
            f"{option_statuses['pending']} pending keyword options, {approved_status}. "
            f"{direct_options}/{option_statuses['done']} done keyword options cite a direct test.",
        ),
        (
            "E2",
            f"{len(known_api - symbols.keys())} missing API rows, "
            f"{missing_options} missing options, {missing_display} missing Display statuses",
        ),
        ("E3", f"{keys['refused']} of {sum(keys.values())} system-reader keys refused"),
        (
            "E4",
            f"{done_constructs}/{len(constructs)} constructs, "
            f"builder {opcode_coverage('builder')}, macro {opcode_coverage('macro')}. "
            f"{len(builder_files)} Rust docs, examples and "
            "benchmark files reference the builder.",
        ),
        ("E5", "Full P1–P25 and consecutive nightlies require hosted CI evidence"),
        (
            "E6",
            f"{error_statuses['done']}/{len(error_classes)} error and warning classes "
            f"mapped with test references, {error_statuses['pending']} pending, "
            f"{error_statuses['waived']} waived. Raised error codes and full message "
            "coverage require P7 test evidence.",
        ),
        ("E7", f"{display}/{len(inventory['repr'])} types have verified Display entries"),
        (
            "E8",
            f"{blocks['done']}/{sum(blocks.values())} paired code blocks, "
            f"{blocks['pending']} pending, {blocks['missing']} missing, {blocks['waived']} waived, "
            f"{len(python_examples) - len(missing_twins)}/{len(python_examples)} Python examples "
            "with matching Rust test targets",
        ),
        ("E9", "Python instruction-count gate requires hosted CI evidence for this revision"),
        ("E10", "C ABI comparison with main requires built-library and symbol lock evidence"),
        ("E11", "Sustained acceptance on main requires release history"),
        ("E12", performance),
    ]
    problems = []
    if strict:
        problems.extend(f"E12: {problem}" for problem in performance_problems)
        if checker["main"](["--root", str(root), "--require-complete"]):
            problems.append("E1–E3: Rust API inventory or ledger validation failed")
        if keys["refused"]:
            problems.append(f"E3: {keys['refused']} system-reader keys remain refused")
        for name, row in constructs.items():
            if row["status"] != "done" or not all(
                isinstance(row.get(field), str) and row[field].strip()
                for field in ("source", "python", "rust", "test")
            ):
                problems.append(f"E4: kernel-language construct {name} lacks complete evidence")
        if schema["rust_pending"]:
            problems.append("E4: packed schema still lists pending Rust writers")
        if builder_files:
            problems.extend(
                f"E4: builder authoring appears outside implementation tests in {path}"
                for path in builder_files
            )
        for kind, observed in coverage.items():
            if missing := opcodes - observed:
                problems.append(f"E4: supplied {kind} log is missing opcodes {sorted(missing)}")
        if error_statuses["pending"]:
            problems.append(f"E6: {error_statuses['pending']} diagnostic classes remain pending")
        for name in sorted(inventory["repr"]):
            row = symbols.get(name, {})
            display_status = row.get("display")
            if display_status != "done" and (
                display_status != "waived"
                or row.get("status") != "waived"
                or checker["check_language_waiver"](name, row, approvals)
            ):
                problems.append(f"E7: {name} needs a Display implementation or approved waiver")
        if docs_tool["main"](["--root", str(root), "--check", "--strict"], pairs=pairs):
            problems.append("E8: documentation sources or generated snippets failed validation")
        problems.extend(
            f"E8: examples/{path} has no matching Rust example test target"
            for path in missing_twins
        )
    return report, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--builder-log", type=Path)
    parser.add_argument("--macro-log", type=Path)
    parser.add_argument("--rust-perf-artifact", type=Path)
    parser.add_argument("--rust-perf-commit", help="full head SHA recorded in the Rust artifact")
    parser.add_argument("--rust-scaling-artifact", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail on static parity gaps or incomplete supplied test and performance evidence",
    )
    args = parser.parse_args(argv)
    if bool(args.rust_perf_artifact) != bool(args.rust_perf_commit):
        parser.error("--rust-perf-artifact and --rust-perf-commit must be used together")
    if args.rust_scaling_artifact and not args.rust_perf_artifact:
        parser.error("--rust-scaling-artifact requires --rust-perf-artifact and --rust-perf-commit")
    try:
        report, problems = summarize(
            args.root.resolve(),
            args.builder_log,
            args.macro_log,
            args.rust_perf_artifact,
            args.rust_perf_commit,
            args.rust_scaling_artifact,
            strict=args.strict,
        )
    except (KeyError, OSError, SyntaxError, TypeError, ValueError) as error:
        print(f"full-parity: {error}", file=sys.stderr)
        return 1
    print("## Rust feature-parity audit\n")
    print("| Criterion | Evidence |")
    print("| --- | --- |")
    for criterion, evidence in report:
        print(f"| {criterion} | {evidence} |")
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
