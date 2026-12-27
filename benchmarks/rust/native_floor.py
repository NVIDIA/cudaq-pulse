# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report the inclusive native C API instruction cost of each Rust workload."""

import argparse
import json
import re
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[2]
NATIVE_LIBRARY = "libcudaq_pulse_c.so"
C_API = re.compile(r"cqp_[a-z0-9_]+(?:'\d+)?")


def native_instructions(path: Path) -> int:
    """Sum inclusive edges from the Rust benchmark executable into cqp_*.

    Callgrind charges each edge's instructions to its measured cost line.
    The edge's call count also includes warmup, so it is not used here.
    """
    executable = caller_object = target_object = target = ""
    positions = instruction_column = None
    read_cost = False
    total = 0
    with path.open() as profile:
        for line in profile:
            if read_cost:
                if instruction_column is None:
                    raise ValueError(f"Missing instruction column in {path}")
                values = line.split()
                if len(values) > instruction_column:
                    total += int(values[instruction_column])
                read_cost = False
                continue

            if line.startswith("cmd:"):
                executable = line.split()[1]
            elif line.startswith("positions:"):
                positions = len(line.split()) - 1
            elif line.startswith("events:"):
                if positions is None:
                    raise ValueError(f"Missing positions metadata in {path}")
                instruction_column = positions + line.split()[1:].index("Ir")
            elif line.startswith("ob="):
                caller_object = line[3:].rstrip()
            elif line.startswith("fn="):
                target_object = caller_object
                target = ""
            elif line.startswith("cob="):
                target_object = line[4:].rstrip()
            elif line.startswith("cfn="):
                target = line[4:].rstrip()
            elif line.startswith("calls="):
                read_cost = (
                    caller_object == executable
                    and Path(target_object).name == NATIVE_LIBRARY
                    and C_API.fullmatch(target) is not None
                )
    if not executable or instruction_column is None or read_cost:
        raise ValueError(f"Incomplete Callgrind attribution in {path}")
    return total


def measure_floors(artifact: Path, commit: str) -> dict[str, tuple[int, int, int | None]]:
    gate = run_path(str(ROOT / "tools" / "perf-gate-rust.py"))
    measurements = gate["read_artifact"](artifact, commit).cases
    compile_shapes = json.loads(
        (ROOT / "rust/cudaq-pulse-bench/fixtures/compile.json").read_bytes()
    )
    profiles = artifact / "callgrind/cudaq-pulse-bench/instructions"
    floors = {}
    for summary in profiles.glob("*/*/summary.json"):
        function, case = summary.parent.name.split(".", 1)
        profile = summary.with_name(f"callgrind.{function}.{case}.out")
        floors[case] = native_instructions(profile)
    rows = {}
    for name, measurement in sorted(measurements.items()):
        floor = floors[name]
        total = measurement.instructions
        if not 0 <= floor <= total:
            raise ValueError(
                f"Invalid native instruction attribution for {name}: {floor} of {total}"
            )
        if name in compile_shapes:
            budget = 8 if compile_shapes[name]["sizes"]["op_count"] < 100 else 4
        elif name.startswith(("load_", "specialize_", "rebind_", "export_")):
            budget = 5
        else:
            budget = None
        rows[name] = (total, floor, budget)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--commit", required=True, help="full head SHA of the Rust workflow run")
    args = parser.parse_args()
    rows = measure_floors(args.artifact, args.commit)
    print("### Rust instructions above the native floor\n")
    print("| Workload | Total Ir | Native Ir | Over floor | Budget |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, (total, floor, budget) in rows.items():
        overhead = f"{(total - floor) / floor:.2%}" if floor else "—"
        limit = f"{budget}%" if budget is not None else "—"
        print(f"| `{name}` | {total:,} | {floor:,} | {overhead} | {limit} |")


if __name__ == "__main__":
    main()
