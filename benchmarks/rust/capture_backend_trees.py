#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the Python backend-tree benchmark shapes and prepared coupling modules."""

from __future__ import annotations

import json
from hashlib import sha256
from inspect import getclosurevars
from pathlib import Path

from benchmarks.perf_gate import cases

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "rust/cudaq-pulse-bench/fixtures"
HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
    "All rights reserved.\n"
    "// SPDX-License-Identifier: Apache-2.0\n\n"
)
WALK = "walk_tree_tone_changes"
PROJECTIONS = ("without_coupling_lines", "without_coupling_lines_rolled")


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def capture():
    """Collect the same prepared input and observations the gate uses."""
    rows = {}
    sources = {}
    for case in (case for case in cases.CASES if case.name in (WALK, *PROJECTIONS)):
        operation = case.setup()
        result = operation(0)
        row = rows[case.name] = {"repetitions": case.reps, "sizes": case.sizes(result)}
        if case.name == WALK:
            lines, nodes, definitions = result
            assert not definitions
            assert all(not node[6] for node in nodes)
            row["lines_sha256"] = digest(lines)
            row["nodes_sha256"] = digest(
                [
                    [kind, line, tone, start, length, variable, amount[0] if amount else None]
                    for kind, _, line, tone, start, length, _, variable, *amount in nodes
                ]
            )
        else:
            program = getclosurevars(operation).nonlocals["program"]
            source = program.mlir().strip()
            sources[case.name] = source
            row["schedule_sha256"] = digest(
                [
                    [event.kind, event.line, event.qudit, event.start_cycles, event.duration_cycles]
                    for event in result.schedule
                ]
            )
            rest = result.export_to_controller(version=2)
            row["program_sha256"] = digest([rest["events"], rest["lines"], rest["waveforms"]])
            row["rolled"] = "scf.for" in result.mlir()
            row["frequencies_hz"] = [line["native_frequencies_hz"][0] for line in rest["lines"]]
    return rows, sources


def main():
    rows, sources = capture()
    (FIXTURES / "backend_trees.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    for name, source in sources.items():
        (FIXTURES / f"{name}.mlir").write_text(HEADER + source + "\n")


if __name__ == "__main__":
    main()
