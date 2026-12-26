# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the Python reference corpus for the packed C API and Rust frontend.

From the checkout root, with the dev build's Python package on PYTHONPATH::

    CUDAQ_PULSE_UPDATE_GOLDENS=1 python -m tests.parity.make_goldens
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from cudaq_pulse import CompilationError, Qudit, Register
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline, PulseModuleBuilder
from cudaq_pulse.compiler import (
    _PASS_MAP,
    CompileMetrics,
    CompileOptions,
    ScheduledKernel,
)
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.ir_builder import Parameter
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

from tests._handles import LADDER
from tests._tools import in_ci
from tests.kernel.ir_corpus import CASES, UNROLL_THRESHOLD, Case

HERE = Path(__file__).resolve().parent
GOLDENS = HERE / "golden"
UPDATE_VAR = "CUDAQ_PULSE_UPDATE_GOLDENS"
_INLINE_LINES = 80
_OPTIONS = CompileOptions(unroll_threshold=UNROLL_THRESHOLD)


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)


def corpus() -> dict[str, dict[str, Any]]:
    manifest = _read_toml(HERE / "cases.toml")
    return {name: {**manifest["defaults"], **case} for name, case in manifest["cases"].items()}


def _argument(value: Any) -> dict[str, Any]:
    if isinstance(value, Qudit):
        return {"qudit": value.index}
    if isinstance(value, Register):
        return {"register": [qudit.index for qudit in value]}
    if isinstance(value, Parameter):
        return {"parameter": value.name, "index": value.index, "type": value.dtype}
    raise TypeError(f"undeclared corpus argument type: {type(value).__name__}")


def _error(exception: CompilationError) -> dict[str, Any]:
    result: dict[str, Any] = {"kind": type(exception).__name__, "code": str(exception.code)}
    source = getattr(exception, "pulse_source", None)
    if source is not None:
        decoded, index = source
        _, line, end, col, end_col = decoded.location(index)
        first = decoded.code.co_firstlineno
        result["source"] = {
            "function": decoded.code.co_name,
            "lines": [line - first, None if end is None else end - first],
            "columns": [col, end_col],
        }
    return result


def _digest_text(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    result: dict[str, Any] = {
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "line_count": len(lines),
    }
    if len(lines) <= _INLINE_LINES:
        result["text"] = text
    return result


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _digest_rows(rows: list[Any]) -> dict[str, Any]:
    text = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    result: dict[str, Any] = {
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "count": len(rows),
    }
    if len(rows) <= _INLINE_LINES:
        result["rows"] = rows
    return result


def _schedule(program: ScheduledKernel) -> dict[str, Any]:
    duration = program.duration.exact_ns
    timing = program.timing
    detail = program.detail()
    return {
        "duration_ns": [duration.numerator, duration.denominator],
        "events": _digest_rows([_plain(event) for event in program.schedule]),
        "segments": _plain(program.segments()),
        "timing": {
            "exact": timing.exact,
            "latest_end_cycles": timing.latest_end_cycles,
            "lines": _plain(timing.lines),
            "breaks": _plain(timing.breaks),
            "loops": _plain(timing.loops),
            "reserved": _plain(timing.reserved),
        },
        "detail": {
            "clock_ghz": detail.clock_ghz,
            "lines": _plain(detail.lines),
            "events": _digest_rows(
                [{"type": type(event).__name__, **_plain(event)} for event in detail.events]
            ),
            "acquisitions": _plain(detail.acquisitions),
        },
    }


def _measurement_attributes(native: Any) -> str:
    # Bind one repeatable outcome at each measurement actually reached. The
    # native walk supplies the readout numbers and iterations after scheduling.
    path: list[list[int]] = []
    while (measurement := native.next_measurement(path)) is not None:
        index, iterations, _, _, _ = measurement
        resolved = [index, *iterations, 0]
        if resolved in path:
            raise ValueError("a measurement is visited twice on the same outcome path")
        path.append(resolved)
    if not path:
        return ""
    entries = ", ".join(f"array<i64: {', '.join(map(str, row))}>" for row in path)
    return f"{{pulse.path = [{entries}]}}"


def record(case: Case, entry: dict[str, Any]) -> dict[str, Any]:
    fixture = _read_toml(HERE / entry["target"])
    if fixture != {"name": LADDER.name, "qudit_count": len(LADDER.qudits)}:
        raise ValueError(f"{case.name}: target descriptor differs from the corpus fixture")
    args = case.args()
    if [_argument(arg) for arg in args] != entry["arguments"]:
        raise ValueError(f"{case.name}: arguments differ from the IR corpus")

    fn = case.kernel.__wrapped__
    builder = PackedIRBuilder(name=fn.__name__, clock_ghz=LADDER.clock_ghz)
    builder.unroll_threshold = UNROLL_THRESHOLD
    builder.line_tones = LADDER._line_tones
    try:
        _trace_kernel_with_builder(fn, builder, args)
    except CompilationError as error:
        failure = _error(error)
        if {key: failure[key] for key in ("kind", "code")} != entry.get("error"):
            raise
        return {"error": failure}
    if "error" in entry:
        raise ValueError(f"{case.name}: expected a trace error, but tracing succeeded")

    params = sorted((arg for arg in args if isinstance(arg, Parameter)), key=lambda p: p.index)
    names = [p.name for p in params]
    types = [p.dtype for p in params]
    _, frequencies, readouts = LADDER._frequency_tables(builder.qudit_count)
    frequencies = frequencies[: builder.qudit_count]
    readouts = readouts[: builder.qudit_count]
    version = _read_toml(HERE.parents[1] / "core/schema/packed.toml")["version"]
    buffer = builder.get_buffer()
    inputs = {
        "schema_major": version["major"],
        "schema_minor": version["minor"],
        "clock_ghz": LADDER.clock_ghz,
        "qudit_count": builder.qudit_count,
        "qubit_freqs": list(frequencies),
        "readout_freqs": list(readouts),
        "param_names": names,
        "param_types": types,
        "name": fn.__name__,
        "slot_count": 0,
        "flags": 0,
        "lost_lines": [],
    }
    native = PulseModuleBuilder().build_from_packed(
        buffer,
        LADDER.clock_ghz,
        builder.qudit_count,
        frequencies,
        names,
        types,
        name=fn.__name__,
        readout_freqs=readouts,
    )
    ir = {"packed": _digest_text(native.print())}
    schedule_args = _OPTIONS.schedule_args()

    # Keep both numeric parameters in the packed program. The i64 argument
    # sets a wait length, so specialize it before the default verifier runs.
    values = entry.get("bind", [])
    if params:
        floats, ints = [], []
        for param, value in zip(params, values, strict=True):
            if param.dtype == "f64":
                floats.append(float(value))
            else:
                ints.append(int(value))
        native = native.specialize(floats, ints, *schedule_args)

    passes = [_PASS_MAP[item] for item in _OPTIONS.passes]
    native.run_passes(passes)
    ir["optimized"] = _digest_text(native.print())
    native.schedule(*schedule_args)
    program = ScheduledKernel(
        native,
        quantum_system=LADDER,
        metrics=CompileMetrics(op_count=builder.op_count, quantum_system=LADDER.name),
        parameters=(),
        qudits=builder.used_qudits or builder.qudits,
        options=_OPTIONS,
    )
    ir["pulse"] = _digest_text(program.mlir())
    schedule = _schedule(program)
    attributes = _measurement_attributes(native)
    if attributes:
        native.set_attributes(attributes)
    levels = entry["ir_levels"]
    if "qop" in levels or "cudm" in levels:
        pipeline = MLIRPipeline()
        qop = pipeline.run_pulse_to_qop(native.print())
        if "qop" in levels:
            ir["qop"] = _digest_text(qop)
        if "cudm" in levels:
            ir["cudm"] = _digest_text(pipeline.run_qop_to_cudm(qop))
    if "llvm" in levels:
        ir["llvm"] = _digest_text(native.run_full_lowering())
    return {
        "packed_words": list(buffer),
        "op_count": builder.op_count,
        "build_inputs": inputs,
        "passes": passes,
        "schedule_args": list(schedule_args),
        "bind": values,
        "lowering_attributes": attributes,
        "mlir": ir,
        "schedule": schedule,
    }


def main() -> None:
    if in_ci():
        raise SystemExit("CI checks the parity goldens. Regenerate and review them locally.")
    if os.environ.get(UPDATE_VAR) != "1":
        raise SystemExit(f"Set {UPDATE_VAR}=1 to regenerate the parity goldens.")
    entries = corpus()
    if set(entries) != {case.name for case in CASES}:
        raise SystemExit("The parity manifest differs from the IR corpus.")
    records = {case.name: record(case, entries[case.name]) for case in CASES}
    GOLDENS.mkdir(exist_ok=True)
    for name, value in records.items():
        path = GOLDENS / f"{name}.json"
        text = json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            print(path.relative_to(HERE))


if __name__ == "__main__":
    main()
