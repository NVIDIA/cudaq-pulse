#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize the full Rust parity acceptance criteria for a staging revision."""

import argparse
import json
import runpy
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    with path.open("rb") as source:
        return tomllib.load(source)


def performance_evidence(root: Path, artifact: Path | None, commit: str | None) -> str:
    ledger = read(root / "benchmarks/rust/twins.toml")["twins"]
    measured = {row["rust_case"] for row in ledger.values() if row["status"] == "measured"}
    facts = [f"{len(measured)}/{len(ledger)} twins have hosted measurements."]
    if artifact is None or commit is None:
        facts.append("Supply the current hosted artifact to check the performance budgets.")
        return " ".join(facts)

    gate = runpy.run_path(str(root / "tools/perf-gate-rust.py"))
    actual = gate["read_artifact"](artifact, commit).cases
    if actual.keys() != measured:
        raise ValueError("Rust artifact workloads differ from the performance ledger")
    facts.append(f"Verified {len(actual)} raw profiles at `{commit[:12]}`.")
    source = artifact / "comparison.log"
    if source.is_file() and f"Candidate {commit} on " in source.read_text():
        facts.append("A Rust regression comparison is recorded for this commit.")

    if (artifact / "python-twins/summary.json").is_file():
        observer = runpy.run_path(str(root / "benchmarks/rust/complete_frontend.py"))
        pairs = observer["paired_observations"](artifact, commit)
        passing = sum(rust <= python for _, rust, python in pairs.values())
        facts.append(f"{passing}/{len(pairs)} twins use at most Python's instructions.")
        targets = {
            "first_compile": 1 / 4.5,
            "compile_surface_d5": 0.2,
            "bind_cached": 1 / 15,
            "simulate_setup": 0.25,
        }
        passing = sum(pairs[name][1] <= pairs[name][2] * limit for name, limit in targets.items())
        facts.append(
            f"{passing}/4 cold compile, surface-d5, cached bind and simulation targets pass."
        )
        compile_shapes = json.loads(
            (root / "rust/cudaq-pulse-bench/fixtures/compile.json").read_bytes()
        )
        small = [
            pairs[name]
            for name, row in compile_shapes.items()
            if name.startswith("compile_") and row["sizes"]["op_count"] < 100
        ]
        passing = sum(rust * 12 <= python * 5 for _, rust, python in small)
        facts.append(f"{passing}/{len(small)} compiles under 100 operations meet 2.4×.")
    if (artifact / "native-floor.md").is_file():
        observer = runpy.run_path(str(root / "benchmarks/rust/native_floor.py"))
        floors = observer["measure_floors"](artifact, commit)
        budgeted = [(total, floor, cap) for total, floor, cap in floors.values() if cap is not None]
        passing = sum((total - floor) * 100 <= floor * cap for total, floor, cap in budgeted)
        facts.append(f"{passing}/{len(budgeted)} twins meet the native overhead limits.")
    counts_path = artifact / "compile-counts.json"
    if counts_path.is_file():
        counts = json.loads(counts_path.read_bytes())
        crossings = "pass" if counts["crossings_within_budget"] else "over budget"
        allocations = "pass" if counts["constant_allocations"] else "vary between workloads"
        facts.append(f"C API crossings {crossings}. End-to-end allocations {allocations}.")
        recorded = counts.get("recorded_inputs")
        if recorded is None:
            facts.append("Copied bytes require measurement.")
        else:
            status = "pass" if recorded["constant_allocations"] else "vary between workloads"
            facts.append(f"Allocations for recorded inputs {status}.")
            samples = [recorded[case] for case in ("compile_syndrome", "compile_surface_d5")]
            if all(
                len(sample["borrowed_packed_input"]) == 5
                and all(borrowed is True for borrowed in sample["borrowed_packed_input"])
                for sample in samples
            ):
                facts.append("Both workloads pass their original packed buffers to C.")
            copies = [amount for sample in samples for amount in sample["c_string_bytes"]]
            facts.append(
                f"C string marshalling copies {min(copies)}–{max(copies)} bytes per compile."
            )
    if (artifact / "budgets.log").is_file():
        observer = runpy.run_path(str(root / "benchmarks/rust/native_budgets.py"))
        budgets = observer["measure_budgets"](artifact, commit)
        passing = sum(total <= units * cap for total, units, cap in budgets.values())
        facts.append(f"{passing}/{len(budgets)} measured Rust-native budgets pass.")
    timing_path = artifact / "build-times/summary.json"
    if timing_path.is_file():
        timings = json.loads(timing_path.read_bytes())
        if timings["commit"] != commit:
            raise ValueError("Rust build timings identify a different commit")
        checks = timings["checks"]
        passing = sum(row["seconds"] <= row["limit_seconds"] for row in checks.values())
        facts.append(f"{passing}/{len(checks)} hosted Rust build-time budgets pass.")
    return " ".join(facts)


def summarize(
    root: Path,
    builder_log: Path | None,
    macro_log: Path | None,
    rust_perf_artifact: Path | None = None,
    rust_perf_commit: str | None = None,
) -> list[tuple[str, str]]:
    checker = runpy.run_path(str(root / "tools/check-rust-parity.py"))
    docs_tool = runpy.run_path(str(root / "tools/docs-rust.py"))
    kernel_tool = runpy.run_path(str(root / "tools/check-kernel-language.py"))
    symbols = read(root / "rust/PARITY.toml")["symbols"]
    approvals = read(root / "rust/WAIVERS_APPROVED.toml")["approved"]
    kinds = Counter(row["status"] for row in symbols.values())
    option_statuses = Counter(
        option["status"] for row in symbols.values() for option in row.get("options", {}).values()
    )
    waived = [name for name, row in symbols.items() if row["status"] == "waived"]
    approved = sum(
        not checker["check_language_waiver"](name, symbols[name], approvals) for name in waived
    )
    public = checker["public_names"](root)
    definitions, aliases = checker["source_index"](root)
    inventory = checker["inventory_from_index"](definitions, aliases, public)
    systems = root / "rust/systems_keys.toml"
    if not systems.is_file():
        systems = root / "rust/systems_subset.toml"
    keys = Counter(value for table in read(systems).values() for value in table.values())
    constructs = read(root / "rust/KERNEL_LANGUAGE.toml")["constructs"]
    opcodes = {row["value"] for row in read(root / "core/schema/packed.toml")["opcodes"]}
    done_constructs = sum(row["status"] == "done" for row in constructs.values())

    def opcode_coverage(path):
        return (
            f"{len(kernel_tool['corpus_opcodes'](path, opcodes))}/{len(opcodes)}"
            if path is not None
            else "awaiting test output"
        )

    docs = root / "docs"
    blocks = Counter(
        row["status"]
        for page in sorted(docs.rglob("*.rst"))
        if page.relative_to(docs).parts[0] not in {"api", "rust"}
        and not page.relative_to(docs).parts[0].startswith("_")
        for row in docs_tool["page_pairs"](root, page)
    )
    examples = root / "examples"
    python_examples = sorted(examples.rglob("*.py"))
    targets = read(examples / "rust/Cargo.toml").get("example", [])
    ci_examples = {
        target["path"]
        for target in targets
        if target.get("test") and (examples / "rust" / target["path"]).is_file()
    }
    relative_examples = (path.relative_to(examples) for path in python_examples)
    path_twins = sum(
        (
            path.with_name("main.rs") if path.name == "__init__.py" else path.with_suffix(".rs")
        ).as_posix()
        in ci_examples
        for path in relative_examples
    )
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
    return [
        (
            "E1",
            f"{kinds['pending']} pending symbol entries, "
            f"{option_statuses['pending']} pending keyword options, {approved_status}",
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
            f"builder {opcode_coverage(builder_log)}, macro {opcode_coverage(macro_log)}. "
            f"{len(kernel_tool['builder_authoring_files'](root))} Rust docs, examples and "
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
            f"{path_twins}/{len(python_examples)} Python examples with matching Rust test targets",
        ),
        ("E9", "Python instruction-count gate requires hosted CI evidence for this revision"),
        ("E10", "Stable ABI 1.0 comparison requires built-library and release lock evidence"),
        ("E12", performance_evidence(root, rust_perf_artifact, rust_perf_commit)),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--builder-log", type=Path)
    parser.add_argument("--macro-log", type=Path)
    parser.add_argument("--rust-perf-artifact", type=Path)
    parser.add_argument("--rust-perf-commit", help="full head SHA recorded in the Rust artifact")
    args = parser.parse_args()
    if bool(args.rust_perf_artifact) != bool(args.rust_perf_commit):
        parser.error("--rust-perf-artifact and --rust-perf-commit must be used together")
    print("## Rust feature-parity audit\n")
    print("| Criterion | Evidence |")
    print("| --- | --- |")
    for criterion, evidence in summarize(
        args.root, args.builder_log, args.macro_log, args.rust_perf_artifact, args.rust_perf_commit
    ):
        print(f"| {criterion} | {evidence} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
