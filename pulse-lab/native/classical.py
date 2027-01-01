# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic host replies on fixed-time classical submits through the Pulse C ABI."""

import ctypes as C  # noqa: N812, consistent with the companion C binding
import math
from contextlib import contextmanager
from dataclasses import dataclass

from capi import (
    Buffer,
    Pointer,
    ScheduleOptions,
    SpanFloat,
    SpanInt,
    Strings,
    f64,
    float_span,
    i64,
    int_span,
    ptr,
    record,
    size,
    sized,
    string,
    u8,
    u32,
)

CallStop = record(
    "CallStop",
    [
        ("size", size),
        ("storage", Buffer),
        ("found", u8),
        ("index", i64),
        ("start_ns", f64),
        ("function", string),
        ("input_types", Pointer(string)),
        ("input_count", size),
        ("result_types", Pointer(string)),
        ("result_count", size),
        ("input_values", SpanFloat),
    ],
)
Range = record("Range", [("begin", size), ("count", size)])
TimingBreak = record(
    "TimingBreak",
    [
        ("kind", size),
        ("site", i64),
        ("line_or_link", i64),
        ("function", size),
        ("lowest", i64),
        ("highest", i64),
        ("trips", i64),
        ("first_start", i64),
        ("held", Range),
        ("free", Range),
        ("moved", Range),
    ],
)
TimingTable = record(
    "TimingTable",
    [
        ("size", size),
        ("storage", Buffer),
        ("strings", Strings),
        ("lines", ptr),
        ("line_count", size),
        ("breaks", Pointer(TimingBreak)),
        ("break_count", size),
        ("loops", ptr),
        ("loop_count", size),
        ("reserved", ptr),
        ("reserved_count", size),
        ("line_lists", SpanInt),
    ],
)
DetailLine = record("DetailLine", [("role", size), ("qudit", i64), ("slot", i64)])
WaveformNode = record(
    "WaveformNode", [("operation", size), ("numbers", Range), ("children", Range)]
)
Acquisition = record(
    "Acquisition",
    [
        ("measurement", i64),
        ("offset", i64),
        ("duration", i64),
        ("present", u8),
        ("weights", size),
        ("levels", Range),
    ],
)
DetailTable = record(
    "DetailTable",
    [
        ("size", size),
        ("storage", Buffer),
        ("strings", Strings),
        ("clock_ghz", f64),
        ("lines", Pointer(DetailLine)),
        ("line_count", size),
        ("count", size),
        ("kinds", Pointer(size)),
        ("event_lines", Pointer(i64)),
        ("qudits", Pointer(i64)),
        ("starts", Pointer(i64)),
        ("durations", Pointer(i64)),
        ("ends", Pointer(i64)),
        ("present", Pointer(u8)),
        ("waveform_indices", Pointer(size)),
        ("iterations", Pointer(Range)),
        ("frequencies_hz", Pointer(f64)),
        ("phases", Pointer(f64)),
        ("conditions", ptr),
        ("joined", ptr),
        ("refs", ptr),
        ("callees", ptr),
        ("wait_modes", ptr),
        ("timeouts", ptr),
        ("frame_changes", ptr),
        ("frame_values", ptr),
        ("segments", ptr),
        ("runtime_indices", ptr),
        ("acquisitions_by_event", Pointer(Range)),
        ("operation_ids", ptr),
        ("waveforms", Pointer(Range)),
        ("waveform_count", size),
        ("waveform_nodes", Pointer(WaveformNode)),
        ("waveform_node_count", size),
        ("acquisitions", Pointer(Acquisition)),
        ("acquisition_count", size),
        ("condition_rows", ptr),
        ("condition_count", size),
        ("expressions", ptr),
        ("expression_count", size),
        ("runtime_values", ptr),
        ("runtime_value_count", size),
        ("frame_updates", ptr),
        ("frame_update_count", size),
        ("waveform_operands", ptr),
        ("waveform_operand_count", size),
        ("final_frames", ptr),
        ("final_frame_count", size),
        ("runtime_tones", ptr),
        ("runtime_tone_count", size),
        ("integers", SpanInt),
        ("expression_indices", ptr),
        ("expression_index_count", size),
        ("numbers", SpanFloat),
    ],
)

NO_INDEX = size(-1).value
CALLBACK_EXPORTS = (
    "module_next_classical_call",
    "module_bind_classical_call",
    "module_timing",
    "module_detail",
)
PULSE_KINDS = {b"drive", b"readout", b"probe"}
SCALARS = {"u8", "i32", "i64", "f32", "f64"}


@dataclass(frozen=True)
class ClassicalCall:
    index: int
    start_ns: float
    function: str
    input_types: tuple
    result_types: tuple
    input_values: tuple


def _name(strings, index):
    return C.string_at(strings.bytes + strings.offsets[index])


def _section(column, bounds):
    return column[bounds.begin : bounds.begin + bounds.count] if bounds.count else ()


def _number(value):
    return None if math.isnan(value) else value


def _signature(table, time_ns):
    """Compare physical pulses and acquisition windows that already started."""
    lines = tuple(
        (_name(table.strings, line.role), line.qudit, line.slot)
        for line in table.lines[: table.line_count]
    )

    def waveform(index):
        if index == NO_INDEX:
            return None
        return tuple(
            (
                _name(table.strings, node.operation),
                tuple(map(_number, _section(table.numbers.data, node.numbers))),
                tuple(_section(table.integers.data, node.children)),
            )
            for node in _section(table.waveform_nodes, table.waveforms[index])
        )

    pulses, windows = [], []
    for index in range(table.count):
        kind = _name(table.strings, table.kinds[index])
        if kind not in PULSE_KINDS or not table.present[index] & 1:
            continue
        start = table.starts[index]
        if start / table.clock_ghz < time_ns:
            pulses.append(
                (
                    index,
                    kind,
                    table.event_lines[index],
                    table.qudits[index],
                    start,
                    table.durations[index] if table.present[index] & 2 else None,
                    tuple(_section(table.integers.data, table.iterations[index])),
                    _number(table.frequencies_hz[index]),
                    _number(table.phases[index]),
                    waveform(table.waveform_indices[index]),
                )
            )
        for window in _section(table.acquisitions, table.acquisitions_by_event[index]):
            if window.present & 1 and (start + window.offset) / table.clock_ghz < time_ns:
                windows.append(
                    (
                        index,
                        window.measurement,
                        start + window.offset,
                        window.duration if window.present & 2 else None,
                        waveform(window.weights),
                        tuple(map(_number, _section(table.numbers.data, window.levels))),
                    )
                )
    return table.clock_ghz, lines, pulses, windows


def _scalar_type(descriptor):
    if descriptor in ("bits:1", "levels:1"):
        return "u8"
    return descriptor.removesuffix("[1]")


def _scalar_value(descriptor, kind, raw):
    if descriptor == "bits:1" and math.isfinite(raw):
        return int(raw != 0.0)
    if kind == "f64" and math.isfinite(raw):
        return raw
    if kind == "f32":
        converted = C.c_float(raw).value
        if math.isfinite(converted):
            return converted
    limits = {"i64": (-(2**53) + 1, 2**53 - 1), "i32": (-(2**31), 2**31 - 1), "u8": (0, 255)}
    if kind in limits:
        low, high = limits[kind]
        if low <= raw <= high and raw == int(raw):
            return int(raw)
    raise ValueError(f"Classical input is outside the range for {descriptor}.")


def _lookup_values(name, value):
    if not isinstance(value, list) or not 1 <= len(value) <= 256:
        raise ValueError(f"Classical lookup {name!r} needs 1 to 256 input and reply pairs.")
    rows = {}
    for pair in value:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(
                type(number) not in (int, float) or not -math.inf < number < math.inf
                for number in pair
            )
        ):
            raise ValueError(f"Classical lookup {name!r} needs finite pairs with unique inputs.")
        argument, reply = pair
        if argument in rows:
            raise ValueError(f"Classical lookup {name!r} needs finite pairs with unique inputs.")
        try:
            rows[float(argument)] = float(reply)
        except OverflowError as error:
            raise ValueError(
                f"Classical lookup {name!r} needs finite pairs with unique inputs."
            ) from error
    if len(rows) != len(value):
        raise ValueError(f"Classical lookup {name!r} needs finite pairs with unique inputs.")
    return rows


def _table_scalar(descriptor, raw):
    if descriptor == "bits:1" and raw not in (0, 1):
        raise ValueError("A classical lookup bit must be 0 or 1.")
    return _scalar_value(descriptor, _scalar_type(descriptor), raw)


class ClassicalFeedback:
    @staticmethod
    def supported(abi):
        return all(hasattr(abi.library, f"cqp_{export}") for export in CALLBACK_EXPORTS)

    def __init__(self, abi, settings):
        self.abi = abi
        self.handlers = {}
        definitions = settings.get("classical_handlers", {})
        if not isinstance(definitions, dict):
            raise ValueError("classical_handlers must map function names to handler definitions.")
        for name, spec in definitions.items():
            kind = spec.get("kind") if isinstance(spec, dict) else None
            if kind not in ("identity", "not_bit", "lookup"):
                raise ValueError(f"Unknown simulated classical handler for {name!r}.")
            self.handlers[name] = (
                kind,
                _lookup_values(name, spec.get("values")) if kind == "lookup" else None,
            )
        if not self.supported(abi):
            raise ValueError("This Pulse C library does not support bounded classical feedback.")
        abi._declare(
            "module_next_classical_call", C.c_int, ptr, Pointer(SpanInt), size, Pointer(CallStop)
        )
        abi._declare("module_bind_classical_call", C.c_int, ptr, i64, SpanFloat, Pointer(ptr))
        abi._declare("module_timing", C.c_int, ptr, Pointer(TimingTable))
        abi._declare("module_detail", C.c_int, ptr, u32, Pointer(DetailTable))
        self.settings = settings

    def next_call(self, module, path):
        entries = (SpanInt * len(path))(*(int_span(entry) for entry in path))
        stop = sized(CallStop)
        try:
            self.abi.call(
                "module_next_classical_call", module, entries, len(entries), C.byref(stop)
            )
            if stop.found:
                return ClassicalCall(
                    stop.index,
                    stop.start_ns,
                    stop.function.decode(),
                    tuple(item.decode() for item in stop.input_types[: stop.input_count]),
                    tuple(item.decode() for item in stop.result_types[: stop.result_count]),
                    tuple(stop.input_values.data[: stop.input_values.size]),
                )
        finally:
            self.abi.library.cqp_buffer_free(stop.storage)

    def reply(self, call):
        spec = self.handlers.get(call.function)
        if spec is None:
            raise ValueError(f"Classical function {call.function!r} has no simulator handler.")
        handler, table = spec
        if len(call.input_types) == len(call.input_values) == len(call.result_types) == 1:
            descriptor, result = call.input_types[0], call.result_types[0]
            kind = _scalar_type(descriptor)
            if handler == "lookup" and kind in SCALARS and _scalar_type(result) in SCALARS:
                value = _scalar_value(descriptor, kind, call.input_values[0])
                resolved = {
                    _table_scalar(descriptor, key): _table_scalar(result, reply)
                    for key, reply in table.items()
                }
                if len(resolved) != len(table):
                    raise ValueError(
                        f"Classical lookup {call.function!r} has duplicate inputs at the "
                        f"callable's precision."
                    )
                if value not in resolved:
                    raise ValueError(
                        f"Classical lookup {call.function!r} has no reply for input {value}."
                    )
                answer = resolved[value]
            elif handler != "lookup" and kind in SCALARS and kind == _scalar_type(result):
                value = _scalar_value(descriptor, kind, call.input_values[0])
                if kind == "u8" and value in (0, 1):
                    answer = value ^ int(handler == "not_bit")
                elif kind != "u8" and handler == "identity":
                    answer = value
                else:
                    raise ValueError(
                        f"Classical handler {call.function!r} expects a one-bit input."
                    )
            else:
                raise ValueError(
                    f"Classical handler {call.function!r} needs compatible scalar input and "
                    f"result fields."
                )
            return (answer,), {
                "function": call.function,
                "start_ns": call.start_ns,
                "in_time": True,
                "inputs": [[value]],
                "answer": [[answer]],
            }
        raise ValueError(
            f"Classical handler {call.function!r} needs matching one-bit or scalar input "
            f"and result fields."
        )

    @contextmanager
    def bind(self, module, call, values):
        with self.abi.module(
            "module_bind_classical_call", module, call.index, float_span(values)
        ) as bound:
            if self._has_variable_wait(module):
                prefix = self._prefix(module, call.start_ns)
                settings = self.settings
                schedule = sized(
                    ScheduleOptions,
                    policy=settings["schedule"].encode(),
                    max_drives=settings["max_drives"],
                    max_readouts=settings["max_readouts"],
                    readout_latency=settings["readout_latency_cycles"],
                    switch_penalty=settings["switch_penalty_cycles"],
                )
                self.abi.call("module_schedule", bound, C.byref(schedule))
                self.abi.call(
                    "module_check_program_limits", bound, settings["readout_latency_cycles"]
                )
                if self._prefix(bound, call.start_ns) != prefix:
                    raise ValueError(
                        "A classical reply rescheduled a pulse or acquisition that already started."
                    )
            yield bound

    def _has_variable_wait(self, module):
        table = sized(TimingTable)
        try:
            self.abi.call("module_timing", module, C.byref(table))
            return any(
                _name(table.strings, point.kind) == b"wait"
                for point in table.breaks[: table.break_count]
            )
        finally:
            self.abi.library.cqp_buffer_free(table.storage)

    def _prefix(self, module, time_ns):
        table = sized(DetailTable)
        try:
            self.abi.call("module_detail", module, 0, C.byref(table))
            return _signature(table, time_ns)
        finally:
            self.abi.library.cqp_buffer_free(table.storage)
