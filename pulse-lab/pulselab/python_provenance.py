# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python locations while the SDK traces its ordinary packed program."""

import json
import re

_LOCATED = {
    "pulse.get_drive_line",
    "pulse.get_readout_line",
    "pulse.drive",
    "pulse.probe",
    "pulse.readout",
    "pulse.acquire",
    "pulse.wait",
    "pulse.sync",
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
}
_OPERATION = re.compile(
    r"^\s*(?:%[\w.$#-]+(?::\d+)?(?:\s*,\s*%[\w.$#-]+(?::\d+)?)*\s*=\s*)?"
    r"(pulse\.[\w_]+)(?=\s|$)"
)


def source_recording_builder(source_path, on_buffer=None):
    from cudaq_pulse.kernel._emitter import tracing_frames
    from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

    class SourceRecordingBuilder(PackedIRBuilder):
        def __init__(self, **options):
            super().__init__(**options)
            self.pulse_lab_locations = []

        def emit(self, kind, operands=(), result_types=(), attrs=None):
            start = self.mark()
            results = super().emit(kind, operands, result_types, attrs)
            if kind not in _LOCATED or self.mark() == start:
                return results
            # Use the actual instruction currently being traced. Keep rows
            # without locations so missing or synthesized sites cannot shift a link.
            location = None
            if frames := tracing_frames():
                program, instruction = frames[0]
                path, line, _, column, _ = program.location(instruction)
                if path == source_path and line and column is not None:
                    location = {"line": line, "column": column + 1}
            self.pulse_lab_locations.append((start, {"operation": kind, "location": location}))
            return results

        def rollback(self, checkpoint):
            super().rollback(checkpoint)
            cursor = self.mark()
            while self.pulse_lab_locations and self.pulse_lab_locations[-1][0] >= cursor:
                self.pulse_lab_locations.pop()

        def get_buffer(self):
            words = super().get_buffer()
            if on_buffer:
                on_buffer(words, self.source_locations())
            return words

        def source_locations(self):
            # The SDK can splice records when moving line allocations out of a
            # branch. Those buffers no longer have the original emission order.
            if getattr(self, "_splices", None):
                return []
            return [row for _, row in self.pulse_lab_locations]

    return SourceRecordingBuilder


def annotated_python_mlir(text, source_path, recording):
    """Attach proven locations to the unscheduled module produced by the decoder."""
    kinds = {row["operation"] for row in recording}
    lines = text.split("\n")
    decoded = [
        (index, match[1])
        for index, line in enumerate(lines)
        if (match := _OPERATION.match(line)) and match[1] in kinds
    ]
    if [operation for _, operation in decoded] != [row["operation"] for row in recording]:
        return None
    linked = False
    for (index, _), row in zip(decoded, recording, strict=True):
        if location := row["location"]:
            lines[index] += (
                f" loc({json.dumps(source_path)}:{location['line']}:{location['column']})"
            )
            linked = True
    return "\n".join(lines) if linked else None
