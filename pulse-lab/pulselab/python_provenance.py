# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python locations while the SDK traces its ordinary packed program."""

import json
import operator
import re
import sys
from array import array
from bisect import bisect_left
from types import GeneratorType

_LOCATED = {
    "pulse.get_drive_line",
    "pulse.get_readout_line",
    "pulse.drive",
    "pulse.probe",
    "pulse.readout",
    "pulse.acquire",
    "pulse.wait",
    "pulse.sync",
    "pulse.sync_move",
    "pulse.set_phase",
    "pulse.shift_phase",
    "pulse.set_frequency",
    "pulse.shift_frequency",
    "pulse.square",
    "pulse.gaussian",
    "pulse.drag",
    "pulse.cosine",
    "pulse.gaussian_square",
    "pulse.tanh_ramp",
    "pulse.custom_samples",
    "pulse.derivative",
    "pulse.scale",
    "pulse.add",
    "pulse.sub",
    "pulse.mul",
    "pulse.neg",
    "pulse.move",
    "scf.if",
    "scf.for",
}
_OPERATION = re.compile(
    r"^\s*(?:%[\w.$#-]+(?::\d+)?(?:\s*,\s*%[\w.$#-]+(?::\d+)?)*\s*=\s*)?"
    r"((?:pulse|scf|classical|arith)\.[\w_]+)(?=\s|$)"
)
_BINARY = {
    "add": (operator.add, operator.iadd),
    "sub": (operator.sub, operator.isub),
    "mul": (operator.mul, operator.imul),
    "div": (operator.truediv, operator.itruediv),
    "floordiv": (operator.floordiv, operator.ifloordiv),
    "mod": (operator.mod, operator.imod),
}
_ARITHMETIC = {
    "i64": {
        "add": "arith.addi",
        "sub": "arith.subi",
        "mul": "arith.muli",
        "div": "arith.divsi",
        "floordiv": "arith.floordivsi",
        "mod": "arith.remsi",
    },
    "f64": {"add": "arith.addf", "sub": "arith.subf", "mul": "arith.mulf", "div": "arith.divf"},
}


def source_recording_builder(source_path, on_buffer=None):
    from cudaq_pulse.kernel import packed_ir_builder as packed
    from cudaq_pulse.kernel._emitter import tracing_frames

    sources = source_path if isinstance(source_path, dict) else {source_path: source_path}

    def instruction_location(program, instruction):
        path, line, _, column, _ = program.location(instruction)
        if path in sources and line and column is not None:
            return {"path": sources[path], "line": line, "column": column + 1}
        return None

    try:
        from cudaq_pulse.kernel import _bytecode_normalize as bytecode
        from cudaq_pulse.kernel._emitter import PulseIREmitter
        from cudaq_pulse.kernel.ir_builder import ParameterExpression, _SymbolicNumber

        expression_steps = packed.PackedIRBuilder._expression_steps
        trace_frame = sys._getframe
        if not all(map(callable, (expression_steps, trace_frame))):
            raise TypeError("The SDK's private arithmetic trace hooks are unavailable")
        binary = packed._header(packed._NUM_BINARY, 5)
        neg = packed._header(packed._NUM_NEG, 3)
        numeric = packed._NUMERIC_TYPE
        operations = {
            (numeric[dtype], packed._BINARY_OP[name]): operation
            for dtype, variants in _ARITHMETIC.items()
            for name, operation in variants.items()
        }
        negations = {numeric["i64"]: "arith.subi", numeric["f64"]: "arith.negf"}
        binary_methods = (_SymbolicNumber._binary.__code__, _SymbolicNumber._rbinary.__code__)
        neg_method = _SymbolicNumber.__neg__.__code__
        loop_method = PulseIREmitter._loop.__code__
    except (ImportError, AttributeError, KeyError, TypeError):
        arithmetic_enabled = False
    else:
        arithmetic_enabled = True

    if arithmetic_enabled:

        class ArithmeticEmitter(PulseIREmitter):
            __slots__ = ()

            def trace(self, *args, **kwargs):
                builder = self.b
                initialize = ParameterExpression.__init__

                def at_operator(expression, op, *operands, **options):
                    initialize(expression, op, *operands, **options)
                    try:
                        caller = trace_frame(1)
                        if caller.f_code in binary_methods:
                            caller = caller.f_back
                        elif caller.f_code is not neg_method:
                            return
                        frame = caller.f_back if caller is not None else None
                        if frame is None or frame.f_code is not loop_method:
                            return
                        local = frame.f_locals
                        if getattr(local.get("self"), "b", None) is not builder:
                            return
                        origin, index = local["prog"], local["pc"] - 1
                        if not 0 <= index < len(origin.instrs):
                            return
                        opcode, fn = origin.instrs[index]
                        authored = (opcode == bytecode.BINARY and fn in _BINARY.get(op, ())) or (
                            opcode == bytecode.UNARY and op == "neg" and fn is operator.neg
                        )
                        if authored and len(builder.arithmetic_origins) < 16384:
                            if location := instruction_location(origin, index):
                                # Keep the object alive so its id cannot be reused.
                                builder.arithmetic_origins[id(expression)] = (expression, location)
                    except (
                        AttributeError,
                        IndexError,
                        KeyError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                    ):
                        # A different interpreter/SDK can trace without arithmetic locations.
                        return

                # Lab tracing runs synchronously in an isolated browser or native worker.
                # Record only during this trace and always restore the SDK constructor.
                try:
                    ParameterExpression.__init__ = at_operator
                except (AttributeError, TypeError):
                    return super().trace(*args, **kwargs)
                try:
                    return super().trace(*args, **kwargs)
                finally:
                    ParameterExpression.__init__ = initialize

    def record_expression_steps(builder, *args, **kwargs):
        steps = expression_steps(builder, *args, **kwargs)
        if not isinstance(steps, GeneratorType):
            return steps
        value = args[0] if args else kwargs.get("value")
        return observed_steps(builder, value, steps)

    def observed_steps(builder, value, steps):
        # Only inspect words this expression wrote between yielding its operands.
        # Ordinary packed pulse writes need no instrumentation.
        origin = builder.arithmetic_origins.get(id(value))
        location = origin[1] if origin is not None else None

        operand = None
        while True:
            start = builder.mark()
            try:
                request = steps.send(operand)
            except StopIteration as done:
                record_arithmetic(builder, start, value, location)
                return done.value
            record_arithmetic(builder, start, None, None)
            operand = yield request

    def record_arithmetic(builder, start, value, location):
        try:
            buffer, end = builder._buf, builder.mark()
            records = []
            while start < end:
                header = buffer[start]
                payload = header >> 8 & 0xFF
                size = 1 + payload if payload != 0xFF else 2 + buffer[start + 1]
                if size < 1 or start + size > end:
                    return
                operation, authored = None, False
                if header == binary and size == 6:
                    numeric_type, opcode = buffer[start + 2], buffer[start + 3]
                    operation = operations.get((numeric_type, opcode))
                    authored = value is not None and packed._BINARY_OP.get(value.op) == opcode
                elif header == neg and size == 4:
                    operation = negations.get(buffer[start + 2])
                    authored = value is not None and value.op == "neg"
                if operation:
                    records.append((start, operation, authored))
                start += size
            for position, operation, authored in records:
                builder.arithmetic_locations.append(
                    (
                        position,
                        {
                            "operation": operation,
                            "location": location if authored and len(records) == 1 else None,
                        },
                    )
                )
        except (AttributeError, IndexError, TypeError, ValueError):
            # Skip metadata if a different SDK uses another private tape layout.
            return

    class SourceRecordingBuilder(packed.PackedIRBuilder):
        def __init__(self, **options):
            super().__init__(**options)
            self.pulse_lab_locations = []
            self.arithmetic_locations = []
            self.arithmetic_origins = {}

        def emit(self, kind, operands=(), result_types=(), attrs=None):
            start = self.mark()
            results = super().emit(kind, operands, result_types, attrs)
            if kind in _LOCATED and self.mark() != start:
                self.record_location(start, kind)
            return results

        def is_set(self, measurement):
            start = self.mark()
            result = super().is_set(measurement)
            self.record_location(start, "pulse.is_set")
            return result

        def classical_submit(self, index, operands):
            start = self.mark()
            result = super().classical_submit(index, operands)
            self.record_location(start, "classical.submit")
            return result

        def classical_wait(self, index, future, dtypes, timeout_ns):
            start = self.mark()
            result = super().classical_wait(index, future, dtypes, timeout_ns)
            self.record_location(start, "classical.wait")
            return result

        def record_location(self, start, kind):
            # Use the actual instruction currently being traced. Keep rows
            # without locations so missing or synthesized sites cannot shift a link.
            location = None
            try:
                if frames := tracing_frames():
                    program, instruction = frames[0]
                    location = instruction_location(program, instruction)
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                pass
            self.pulse_lab_locations.append((start, {"operation": kind, "location": location}))

        def rollback(self, checkpoint):
            super().rollback(checkpoint)
            cursor = self.mark()
            for locations in (self.pulse_lab_locations, self.arithmetic_locations):
                while locations and locations[-1][0] >= cursor:
                    locations.pop()

        def get_buffer(self):
            words = super().get_buffer()
            if on_buffer:
                runs = self.splice_runs()
                if runs is None:
                    on_buffer(words, self.source_locations())
                elif runs:
                    # The SDK's outer get_buffer wrapper applies these same edits.
                    spliced = array("q")
                    for start, size, replacement in runs:
                        spliced += (
                            words[start : start + size] if replacement is None else replacement
                        )
                    on_buffer(spliced, self.source_locations(runs))
                else:
                    on_buffer(words, [])
            return words

        def splice_runs(self):
            if not getattr(self, "_splices", None):
                return None
            try:
                from cudaq_pulse.kernel._arm_lines import _runs

                return _runs(self, self.mark())
            except (ImportError, AttributeError, TypeError, ValueError, IndexError):
                # A different native SDK can still compile with its own tape.
                return []

        def source_locations(self, runs=None):
            if runs is None:
                runs = self.splice_runs()
            recorded = self.pulse_lab_locations
            if self.arithmetic_locations:
                recorded = sorted(recorded + self.arithmetic_locations, key=lambda item: item[0])
            if runs is None:
                return [row for _, row in recorded]
            # Each retained original run names its old word indices. Deleted
            # allocs and replaced region terminators carry no authored site.
            starts = [word for word, _ in recorded]
            return [
                row
                for start, size, replacement in runs
                if replacement is None
                for _, row in recorded[
                    bisect_left(starts, start) : bisect_left(starts, start + size)
                ]
            ]

    if arithmetic_enabled:
        SourceRecordingBuilder.tracer = ArithmeticEmitter
        SourceRecordingBuilder._expression_steps = record_expression_steps
    return SourceRecordingBuilder


def annotated_python_mlir(text, recording):
    """Attach proven locations to the unscheduled module produced by the decoder."""
    lines = text.split("\n")
    decoded = [
        (index, match[1]) for index, line in enumerate(lines) if (match := _OPERATION.match(line))
    ]
    aligned = []
    for arithmetic in (False, True):
        # Some packed opcodes expand into synthetic arithmetic. If the sequence
        # differs, discard arithmetic links without discarding pulse links.
        recorded = [row for row in recording if row["operation"].startswith("arith.") == arithmetic]
        kinds = {row["operation"] for row in recorded}
        matching = [(index, operation) for index, operation in decoded if operation in kinds]
        if [operation for _, operation in matching] == [row["operation"] for row in recorded]:
            aligned.extend(zip(matching, recorded, strict=True))
    linked = False
    for (index, _), row in aligned:
        if location := row["location"]:
            line = lines[index]
            if row["operation"] in {"scf.if", "scf.for"} and line.rstrip().endswith("{"):
                indent = line[: len(line) - len(line.lstrip())]
                index = next(
                    (i for i in range(index + 1, len(lines)) if lines[i].rstrip() == indent + "}"),
                    None,
                )
                if index is None:
                    continue
            lines[index] += (
                f" loc({json.dumps(location['path'])}:{location['line']}:{location['column']})"
            )
            linked = True
    return "\n".join(lines) if linked else None
