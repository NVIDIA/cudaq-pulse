#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Observe Python's complete binding and export operations beside Rust's."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from runpy import run_path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXPORT_CASES = ("export_to_controller_v2", "export_to_controller_v2_sampled")


def _materialize(bound: Any) -> Any:
    bound._concrete()
    return bound


def _canonical(program: Any) -> bytes:
    return json.dumps(program, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _finished(case: Any, suffix: str, finish: Callable[[Any], Any]) -> Any:
    def setup() -> Callable[[int], Any]:
        operation = case.setup()
        return lambda index: finish(operation(index))

    return replace(case, name=f"{case.name}_{suffix}", setup=setup)


def _measure(library: Path, state: int) -> dict[str, int]:
    cases = run_path(str(ROOT / "benchmarks" / "perf_gate" / "cases.py"))
    cases["_align_arenas"](str(library))
    _starting_blocks = cases["starting_state"](state)
    marks = ctypes.CDLL(str(library))
    marks.perf_gate_stop.argtypes = [ctypes.c_char_p]
    start, stop = marks.perf_gate_start, marks.perf_gate_stop
    pymalloc = cases["_pymalloc"](str(library))
    cases["_steady_counters"]()

    by_name = {case.name: case for case in cases["CASES"]}
    cached, new_value = by_name["bind_cached"], by_name["bind_new_value"]
    byte_exports = [_finished(by_name[name], "bytes", _canonical) for name in EXPORT_CASES]
    workloads = (
        cached,
        new_value,
        _finished(cached, "eager", _materialize),
        _finished(new_value, "eager", _materialize),
        *byte_exports,
    )
    for case in workloads:
        operation = cases["_ready"](case, cases["STEADY_WARMUP"])
        cases["_measured"](case, operation, pymalloc, start, stop)
    fixtures = ROOT / "rust" / "cudaq-pulse-bench" / "fixtures"
    for name, case in zip(EXPORT_CASES, byte_exports, strict=True):
        if case.setup()(0) != (fixtures / f"{name}.json").read_bytes():
            raise RuntimeError(f"{name} differs from the benchmark's canonical controller bytes")
    return {case.name: case.reps for case in workloads}


def _capture(directory: Path) -> dict[str, Any]:
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    gate = run_path(str(ROOT / "tools" / "perf-gate.py"))
    marks = gate["_build_marks"](directory)
    prefix = gate["_no_aslr"]()
    if not prefix:
        raise RuntimeError("Complete frontend observations require address randomization off")
    pythonpath = str(ROOT / "build" / "dev" / "python")
    env = gate["_run_env"](pythonpath, str(directory / "home"))
    gate["_byte_compile"](sys.executable, env, pythonpath)
    counts: dict[str, list[int]] = {}
    repetitions: dict[str, int] = {}
    for state in range(3):
        run = directory / f"run{state}"
        run.mkdir()
        result = subprocess.run(
            [
                *prefix,
                "valgrind",
                "--tool=callgrind",
                "--instr-atstart=no",
                "--cache-sim=yes",
                *gate["CACHES"],
                f"--callgrind-out-file={run}/callgrind.out",
                sys.executable,
                str(Path(__file__).resolve()),
                "--measure",
                str(marks),
                "--state",
                str(state),
            ],
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        (run / "valgrind.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Callgrind failed in {run.name}:\n{result.stderr[-4000:]}")
        reps = json.loads(result.stdout.splitlines()[-1])
        if repetitions and repetitions != reps:
            raise RuntimeError(f"The benchmark registry changed in {run.name}")
        repetitions = reps
        seen = set()
        for path in run.glob("callgrind.out*"):
            dump = gate["parse_dump"](path.read_text(encoding="utf-8", errors="replace"))
            if dump is None:
                continue
            if dump.name not in repetitions or dump.name in seen or dump.events.get("Ir", 0) <= 0:
                raise RuntimeError(f"Unexpected Callgrind report {path.name} in {run.name}")
            seen.add(dump.name)
            counts.setdefault(dump.name, []).append(dump.events["Ir"])
        if seen != repetitions.keys():
            raise RuntimeError(f"Missing Callgrind reports in {run.name}")

    return {
        name: {
            "repetitions": reps,
            "batch_instructions": counts[name],
            "instructions_per_repetition": median(counts[name]) / reps,
        }
        for name, reps in repetitions.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", type=Path)
    mode.add_argument("--measure", type=Path)
    parser.add_argument("--state", type=int, default=0)
    args = parser.parse_args()
    if args.capture is not None:
        rows = _capture(args.capture)
        payload = json.dumps(rows, indent=2, sort_keys=True)
        (args.capture / "summary.json").write_text(payload + "\n", encoding="utf-8")
        print(payload)
    else:
        print(json.dumps(_measure(args.measure, args.state)))


if __name__ == "__main__":
    main()
