#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the Rust performance twins against the Python gate's case registry."""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "benchmarks" / "rust" / "twins.toml"
CAPABILITIES = {"available", "partial", "missing"}


def check_twins() -> int:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-twins", action="store_true", required=True)
    parser.parse_args(argv)
    try:
        return check_twins()
    except (OSError, tomllib.TOMLDecodeError) as error:
        print(f"Cannot read {LEDGER.name} ({error})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
