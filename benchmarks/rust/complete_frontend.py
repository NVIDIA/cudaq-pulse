#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Observe Python frontend operations beside their Rust performance twins."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from runpy import run_path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXPORT_CASES = ("export_to_controller_v2", "export_to_controller_v2_sampled")
EAGER_CASES = {
    "bind_cached",
    "bind_new_value",
    "load_calls_asap",
    "load_calls_delayed",
    "load_calls_rcp",
    "load_kept_loop",
    "rebind_amplitude",
    "rebind_definitions_length",
    "rebind_definitions_same_timing",
}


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


def _boundary(name: str) -> tuple[str, Callable[[Any], Any] | None]:
    if name in EAGER_CASES:
        return "eager", _materialize
    if name.startswith("export_to_") or name == "first_idle_replacement":
        return "bytes", _canonical
    return "operation", None


def _paired_case(case: Any) -> Any:
    boundary, finish = _boundary(case.name)
    return _finished(case, boundary, finish) if finish is not None else case


def _measure(library: Path, state: int, all_twins: bool) -> dict[str, int]:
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
    selected = tuple(map(_paired_case, cases["CASES"])) if all_twins else workloads
    for case in selected:
        operation = cases["_ready"](case, cases["STEADY_WARMUP"])
        cases["_measured"](case, operation, pymalloc, start, stop)
    fixtures = ROOT / "rust" / "cudaq-pulse-bench" / "fixtures"
    for name, case in zip(EXPORT_CASES, byte_exports, strict=True):
        if case.setup()(0) != (fixtures / f"{name}.json").read_bytes():
            raise RuntimeError(f"{name} differs from the benchmark's canonical controller bytes")
    return {case.name: case.reps for case in selected}


def _capture(directory: Path, all_twins: bool) -> dict[str, Any]:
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

    def measure_state(state: int) -> tuple[dict[str, int], dict[str, int]]:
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
                *(["--all-twins"] if all_twins else []),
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
        measured = {}
        for path in run.glob("callgrind.out*"):
            dump = gate["parse_dump"](path.read_text(encoding="utf-8", errors="replace"))
            if dump is None:
                continue
            if dump.name not in reps or dump.name in measured or dump.events.get("Ir", 0) <= 0:
                raise RuntimeError(f"Unexpected Callgrind report {path.name} in {run.name}")
            measured[dump.name] = dump.events["Ir"]
        if measured.keys() != reps.keys():
            raise RuntimeError(f"Missing Callgrind reports in {run.name}")
        return reps, measured

    counts: dict[str, list[int]] = {}
    repetitions: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=3 if all_twins else 1) as pool:
        for state, (reps, measured) in enumerate(pool.map(measure_state, range(3))):
            if repetitions and repetitions != reps:
                raise RuntimeError(f"The benchmark registry changed in run{state}")
            repetitions = reps
            for name, instructions in measured.items():
                counts.setdefault(name, []).append(instructions)

    return {
        name: {
            "repetitions": reps,
            "batch_instructions": counts[name],
            "instructions_per_repetition": median(counts[name]) / reps,
        }
        for name, reps in repetitions.items()
    }


def paired_observations(directory: Path, commit: str) -> dict[str, tuple[str, float, float]]:
    gate = run_path(str(ROOT / "tools" / "perf-gate-rust.py"))
    rust = gate["read_artifact"](directory, commit).cases
    python = json.loads((directory / "python-twins" / "summary.json").read_bytes())
    rows = {}
    for name, measurement in sorted(rust.items()):
        boundary, finish = _boundary(name)
        python_name = f"{name}_{boundary}" if finish is not None else name
        observed = python.pop(python_name)
        counts = observed["batch_instructions"]
        repetitions = observed["repetitions"]
        if len(counts) != 3 or any(type(count) is not int or count <= 0 for count in counts):
            raise ValueError(f"Invalid Python instruction counts for {python_name}")
        if type(repetitions) is not int or repetitions <= 0:
            raise ValueError(f"Invalid Python repetition count for {python_name}")
        reference = median(counts)
        candidate = measurement.instructions
        rows[name] = (boundary, candidate / repetitions, reference / repetitions)
    if python:
        raise ValueError(f"Missing Rust measurements for {', '.join(sorted(python))}")
    return rows


def _compare_twins(directory: Path) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    rows = paired_observations(directory, commit)
    print("### Rust and Python instructions per repetition\n")
    print("| Workload | Output boundary | Rust Ir | Python median Ir | Rust / Python |")
    print("| --- | --- | ---: | ---: | ---: |")
    for name, (boundary, candidate, reference) in rows.items():
        ratio = candidate / reference
        print(f"| `{name}` | {boundary} | {candidate:,.2f} | {reference:,.2f} | {ratio:.4f}× |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", type=Path)
    mode.add_argument("--compare-twins", type=Path)
    mode.add_argument("--measure", type=Path)
    parser.add_argument("--state", type=int, default=0)
    parser.add_argument("--all-twins", action="store_true", help="capture the whole twin registry")
    args = parser.parse_args()
    if args.capture is not None:
        rows = _capture(args.capture, args.all_twins)
        payload = json.dumps(rows, indent=2, sort_keys=True)
        (args.capture / "summary.json").write_text(payload + "\n", encoding="utf-8")
        print(payload)
    elif args.compare_twins is not None:
        _compare_twins(args.compare_twins)
    else:
        print(json.dumps(_measure(args.measure, args.state, args.all_twins)))


if __name__ == "__main__":
    main()
