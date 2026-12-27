#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the Rust performance ledger or compare two hosted Callgrind artifacts."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "benchmarks" / "rust" / "twins.toml"
CAPABILITIES = {"available", "partial", "missing"}
COMMIT = re.compile(r"[0-9a-f]{40}")
BENCHMARK = re.compile(r"^([a-z][a-z0-9_]*::\S+) ([a-z][a-z0-9_]*)(?::|$)")
INSTRUCTIONS = re.compile(r"^\s+Instructions:\s+(\d+)\|N/A(?:\s|$)")
SHAPES = re.compile(r"^test result: ok\. [1-9]\d* passed; 0 failed;", re.MULTILINE)


def check_twins(strict: bool = False) -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from benchmarks.perf_gate import cases

    with LEDGER.open("rb") as source:
        ledger = tomllib.load(source)
    twins = ledger.get("twins")
    if not isinstance(twins, dict):
        print("twins.toml must contain a twins table", file=sys.stderr)
        return 1

    names = Counter(case.name for case in cases.CASES)
    issues = [f"duplicate Python performance case {name}" for name in names if names[name] > 1]
    issues.extend(
        f"missing Rust twin entry for {name}" for name in sorted(names.keys() - twins.keys())
    )
    issues.extend(
        f"unknown Python performance case {name}" for name in sorted(twins.keys() - names.keys())
    )
    statuses: Counter[str] = Counter()
    capabilities: Counter[str] = Counter()
    rust_cases: Counter[str] = Counter()
    measurement_sources: Counter[str] = Counter()
    for name, row in twins.items():
        if not isinstance(row, dict):
            issues.append(f"{name} must be a table")
            continue
        match row.get("status"):
            case "pending":
                statuses["pending"] += 1
                if strict:
                    issues.append(f"{name} still needs a hosted Rust measurement")
                if row.get("milestone") not in ("M17", "M21"):
                    issues.append(f"{name} needs a pending milestone of M17 or M21")
                if "rust_case" in row or "measured_on" in row:
                    issues.append(f"{name} is pending and cannot name a measured Rust case")
            case "measured":
                statuses["measured"] += 1
                measured_on = row.get("measured_on")
                if measured_on in ("isolated", "integrated"):
                    measurement_sources[measured_on] += 1
                else:
                    issues.append(f"{name} must identify its measurement source")
                rust_case = row.get("rust_case")
                if not isinstance(rust_case, str) or not rust_case.strip():
                    issues.append(f"{name} needs the name of its measured Rust case")
                else:
                    rust_cases[rust_case] += 1
            case _:
                issues.append(f"{name} needs a status of pending or measured")
        capability = row.get("capability")
        if not isinstance(capability, str) or capability not in CAPABILITIES:
            issues.append(f"{name} needs a capability of available, partial, or missing")
        else:
            capabilities[capability] += 1
        note = row.get("note")
        if not isinstance(note, str) or not note.strip():
            issues.append(f"{name} needs a note describing its Rust capability")

    issues.extend(
        f"duplicate measured Rust case {name}" for name, count in rust_cases.items() if count > 1
    )
    if issues:
        print("\n".join(issues), file=sys.stderr)
        return 1
    print(
        f"{len(names)} Python cases, {statuses['measured']} measured Rust twins, "
        f"{statuses['pending']} pending."
    )
    print(
        f"Hosted Rust measurements cover {measurement_sources['isolated']} isolated cases and "
        f"{measurement_sources['integrated']} integrated cases."
    )
    print(
        f"Rust capabilities available for {capabilities['available']}, "
        f"partial for {capabilities['partial']}, and missing for {capabilities['missing']} cases."
    )
    return 0


@dataclass(frozen=True)
class Measurement:
    module: str
    instructions: int


@dataclass(frozen=True)
class HostedArtifact:
    rustc: str
    valgrind: str
    cpu: str
    cases: dict[str, Measurement]


def text_measurements(path: Path, suite: str = "instructions") -> dict[str, Measurement]:
    measurements = {}
    heading = None
    for line in path.read_text().splitlines():
        if line.startswith(f"{suite}::") and (match := BENCHMARK.match(line)):
            heading = match.groups()
        if match := INSTRUCTIONS.match(line):
            if heading is None:
                raise ValueError(f"{path} has an instruction count without a benchmark name")
            module, case = heading
            count = int(match[1])
            if case in measurements or count <= 0:
                raise ValueError(f"{path} has a duplicate or invalid instruction count for {case}")
            measurements[case] = Measurement(module, count)
            heading = None
    return measurements


def raw_instructions(path: Path, module: str, valgrind: str) -> int:
    fields = {}
    keys = {"creator", "cmd", "events", "summary", "totals"}
    with path.open() as profile:
        for line in profile:
            key, _, value = line.partition(":")
            if key in keys:
                if key in fields:
                    raise ValueError(f"{path} repeats its {key} field")
                fields[key] = value.split()
    if fields.keys() != keys or not fields["cmd"]:
        raise ValueError(f"{path} is missing Callgrind profile metadata")
    if fields["creator"] != [valgrind.replace("valgrind-", "callgrind-", 1)]:
        raise ValueError(f"{path} came from a different Valgrind version")
    if fields["cmd"][-1] != module:
        raise ValueError(f"{path} came from a different benchmark")
    events = fields["events"]
    if events.count("Ir") != 1:
        raise ValueError(f"{path} lacks an unambiguous instruction count")
    index = events.index("Ir")
    if any(not index < len(fields[key]) <= len(events) for key in ("summary", "totals")):
        raise ValueError(f"{path} lacks an unambiguous instruction count")
    count = int(fields["summary"][index])
    if count <= 0 or count != int(fields["totals"][index]):
        raise ValueError(f"{path} has inconsistent instruction totals")
    return count


def summary_measurement(path: Path, valgrind: str) -> tuple[str, Measurement]:
    try:
        summary = json.loads(path.read_bytes())
        case = summary["id"]
        module = summary["module_path"]
        if not isinstance(case, str) or not isinstance(module, str):
            raise ValueError("missing benchmark identity")
        function = summary["function_name"]
        expected_directory = f"{function}.{case}"
        if path.parent.name != expected_directory or module.rsplit("::", 1)[-1] != function:
            raise ValueError("benchmark identity does not match the profile path")
        if summary["kind"] != "LibraryBenchmark" or summary["baselines"] != [None, None]:
            raise ValueError("expected a standalone library measurement")
        (profile,) = summary["profiles"]
        if profile["tool"] != "Callgrind":
            raise ValueError("expected a Callgrind measurement")
        (raw_path,) = profile["out_paths"]
        if Path(raw_path).name != f"callgrind.{expected_directory}.out":
            raise ValueError("raw profile name does not match the benchmark")
        total = profile["summaries"]["total"]["summary"]["Callgrind"]["Ir"]["metrics"]["Left"][
            "Int"
        ]
        actual = raw_instructions(path.with_name(Path(raw_path).name), module, valgrind)
        if type(total) is not int or total != actual:
            raise ValueError("JSON count differs from the raw Callgrind profile")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return case, Measurement(module, total)


def read_artifact(path: Path, commit: str, suite: str = "instructions") -> HostedArtifact:
    environment = (path / "environment.txt").read_text()
    if not environment or environment.splitlines()[0] != commit:
        raise ValueError(f"{path} does not identify commit {commit}")
    rustc = re.search(r"^rustc (.+)$", environment, re.MULTILINE)
    host = re.search(r"^host: (.+)$", environment, re.MULTILINE)
    valgrind = re.search(r"^valgrind-[^\s]+$", environment, re.MULTILINE)
    cpu = re.search(r"^Model name:\s*(.+)$", environment, re.MULTILINE)
    if not (rustc and host and valgrind and cpu) or host[1] != "x86_64-unknown-linux-gnu":
        raise ValueError(f"{path} lacks the expected Linux x86-64 toolchain provenance")
    shape_results = [
        line
        for line in (path / "shapes.log").read_text().splitlines()
        if line.startswith("test result:")
    ]
    if len(shape_results) != 1 or not SHAPES.match(shape_results[0]):
        raise ValueError(f"{path} lacks successful Rust workload shape checks")

    expected = text_measurements(path / f"{suite}.log", suite)
    observed = {}
    profiles = path / "callgrind" / "cudaq-pulse-bench" / suite
    for summary in sorted(profiles.glob("*/*/summary.json")):
        case, measurement = summary_measurement(summary, valgrind[0])
        if case in observed:
            raise ValueError(f"{path} has duplicate summaries for {case}")
        observed[case] = measurement
    if not expected:
        raise ValueError(f"{path} has no reported instruction counts")
    for case in sorted(expected.keys() | observed.keys()):
        if expected.get(case) != observed.get(case):
            raise ValueError(f"{path} has missing or inconsistent measurements for {case}")
    return HostedArtifact(rustc[1], valgrind[0], cpu[1], observed)


def compare_artifacts(
    baseline_path: Path,
    candidate_path: Path,
    base_commit: str,
    head_commit: str,
    max_regression_percent: Fraction | None,
) -> bool:
    baseline = read_artifact(baseline_path, base_commit)
    candidate = read_artifact(candidate_path, head_commit)
    if (baseline.rustc, baseline.valgrind) != (candidate.rustc, candidate.valgrind):
        raise ValueError("baseline and candidate used different Rust or Valgrind versions")

    twins = tomllib.loads(LEDGER.read_text())["twins"]
    required = {row["rust_case"] for row in twins.values() if row["status"] == "measured"}
    baseline_required = baseline_measurements(base_commit)
    known = required | twins.keys()
    baseline_names = baseline.cases.keys()
    candidate_names = candidate.cases.keys()
    unknown = (baseline_names | candidate_names) - known
    if unknown:
        raise ValueError(f"unknown Rust benchmark cases: {', '.join(sorted(unknown))}")
    print(f"Baseline {base_commit} on {baseline.cpu}")
    print(f"Candidate {head_commit} on {candidate.cpu}")
    print(f"Toolchain rustc {baseline.rustc}, {baseline.valgrind}")
    failed = False
    for label, missing in (
        ("baseline", baseline_required - baseline_names),
        ("candidate", (required | baseline_names) - candidate_names),
    ):
        if missing:
            print(
                f"{label} is missing measurements for {', '.join(sorted(missing))}", file=sys.stderr
            )
            failed = True
    for case in sorted(candidate_names - baseline_names):
        print(f"{case}: {candidate.cases[case].instructions:,} Ir (candidate only)")
    for case in sorted(baseline_names & candidate_names):
        before, after = baseline.cases[case], candidate.cases[case]
        if before.module != after.module:
            raise ValueError(f"{case} changed its benchmark identity")
        difference = after.instructions - before.instructions
        regression = (
            max_regression_percent is not None
            and difference * 100 > max_regression_percent * before.instructions
        )
        suffix = " regression" if regression else ""
        print(
            f"{case}: {before.instructions:,} -> {after.instructions:,} Ir "
            f"({difference:+,}, {difference / before.instructions:+.4%}){suffix}"
        )
        failed |= regression
    return failed


def baseline_measurements(commit: str) -> set[str]:
    """Read the measured Rust cases registered at the baseline's own commit."""
    result = subprocess.run(
        ["git", "show", f"{commit}:benchmarks/rust/twins.toml"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"cannot read the Rust twin ledger at baseline commit {commit}")
    twins = tomllib.loads(result.stdout)["twins"]
    return {row["rust_case"] for row in twins.values() if row["status"] == "measured"}


def regression_limit(value: str) -> Fraction:
    if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", value):
        raise argparse.ArgumentTypeError("expected a nonnegative percentage such as 0.4")
    return Fraction(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-twins", action="store_true")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--base-commit", help="full head SHA of the baseline workflow run")
    parser.add_argument("--head-commit", help="full head SHA of the candidate workflow run")
    parser.add_argument(
        "--max-regression-percent",
        type=regression_limit,
        help="report regressions above this percentage, such as 0.4",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail on pending twins, invalid measurements, or regressions above an explicit limit",
    )
    args = parser.parse_args(argv)
    if args.check_twins:
        if args.base_commit or args.head_commit or args.max_regression_percent is not None:
            parser.error("commit arguments and regression limits require --compare")
        try:
            return check_twins(args.strict)
        except (OSError, tomllib.TOMLDecodeError) as error:
            print(f"Cannot read {LEDGER.name} ({error})", file=sys.stderr)
            return 1
    if not all(
        commit and COMMIT.fullmatch(commit) for commit in (args.base_commit, args.head_commit)
    ):
        parser.error("--compare requires full --base-commit and --head-commit SHAs")
    try:
        failed = compare_artifacts(
            *args.compare, args.base_commit, args.head_commit, args.max_regression_percent
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Rust performance comparison unavailable: {error}", file=sys.stderr)
        failed = True
    return int(args.strict and failed)


if __name__ == "__main__":
    raise SystemExit(main())
