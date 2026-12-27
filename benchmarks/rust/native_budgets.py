# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report the instruction budgets of Rust-native performance cases."""

import argparse
import json
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "rust/cudaq-pulse-bench/fixtures"
CALIBRATION_LOOKUPS = 1024  # The batch in benches/budgets.rs.
RECORDING = ("bell", "syndrome", "surface_d5")


def measure_budgets(artifact: Path, commit: str) -> dict[str, tuple[int, int, int]]:
    gate = run_path(str(ROOT / "tools" / "perf-gate-rust.py"))
    native = gate["read_artifact"](artifact, commit, suite="budgets").cases
    twins = gate["read_artifact"](artifact, commit).cases
    compile_shapes = json.loads((FIXTURES / "compile.json").read_bytes())
    bind_reps = json.loads((FIXTURES / "lowering.json").read_bytes())["bind_cached"]["repetitions"]
    measurements = {
        "calibration_query": (
            native.pop("calibration_query").instructions,
            CALIBRATION_LOOKUPS,
            50,
        ),
        "bind_cached": (twins["bind_cached"].instructions, bind_reps, 1_000),
    }
    for name in RECORDING:
        case = f"build_{name}"
        shape = compile_shapes[f"compile_{name}"]
        operations = shape["repetitions"] * shape["sizes"]["op_count"]
        measurements[case] = (native.pop(case).instructions, operations, 1_000)
    if native:
        raise ValueError(f"Missing budgets for {', '.join(sorted(native))}")
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--commit", required=True, help="full head SHA of the Rust workflow run")
    args = parser.parse_args()
    measurements = measure_budgets(args.artifact, args.commit)
    print("### Rust-native workload budgets\n")
    print(
        "| Workload | Total Ir | Operations or calls | Ir per operation or call | Budget | Result |"
    )
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for name, (instructions, units, limit) in sorted(measurements.items()):
        result = "pass" if instructions <= units * limit else "over budget"
        print(
            f"| `{name}` | {instructions:,} | {units:,} | {instructions / units:,.2f} "
            f"| {limit:,} | {result} |"
        )


if __name__ == "__main__":
    main()
