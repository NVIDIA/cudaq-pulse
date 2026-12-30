# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture symbolic Pulse MLIR from the installed Python SDK for browser sweeps."""

from __future__ import annotations

import math
from contextlib import ExitStack
from unittest.mock import patch

from .browser_bundle import CONCRETE_OPERATIONS, export_browser_bundle, export_browser_point
from .python_provenance import annotated_python_mlir, source_recording_builder
from .workspace import TEXT_LIMIT, WorkspaceError, json_object

FORMAT = "cudaq-pulse.lab.python-sweep/1"
ARTIFACT = "python_symbolic_sweep"
POLICIES = {"asap", "alap", "rcp", "alap_rcp"}


def eligible_device(profile):
    """Match a single-controller target whose timing can be reproduced locally."""
    model = profile.get("model")
    if not isinstance(model, dict) or model.get("kind") != "transmon":
        return False
    control = profile.get("control_system")
    if not control:
        return True
    if not isinstance(control, dict) or set(control) != {"controllers"}:
        return False
    controllers = control["controllers"]
    if (
        not isinstance(controllers, list)
        or len(controllers) != 1
        or not isinstance(controllers[0], dict)
    ):
        return False
    controller = controllers[0]
    if set(controller) - {"clock_ghz", "sample_rate_ghz", "drive_lines", "readout_lines"}:
        return False
    return all(
        isinstance(lines, list) and all(type(carrier) is int for carrier in lines)
        for lines in (controller.get("drive_lines", []), controller.get("readout_lines", []))
    )


def _finite(value):
    return type(value) in (int, float) and -1e18 <= value <= 1e18 and math.isfinite(value)


def eligible_schedule(schedule):
    return (
        not schedule["truncated"]
        and not schedule["motion_events"]
        and bool(schedule["events"])
        and all(
            event["operation"].removeprefix("pulse.") in CONCRETE_OPERATIONS
            for event in schedule["events"]
        )
    )


def lower_and_capture(entry, positional, keyword, axes=None, *, source=None):
    """Keep the official module before scheduling while the pinned SDK lowers the point.

    The worker owns its interpreter. The wrapper delegates to nanobind and
    records the verified IR produced by the real packed-module builder. The
    SDK continues its ordinary lowering on the same module.
    """
    import cudaq_pulse.compiler as compiler

    real_builder = getattr(compiler, "PulseModuleBuilder", None)
    if real_builder is None:
        return entry.lower(*positional, **keyword), None, None
    captures = []
    located = None
    last_buffer = None

    def record_buffer(words, recording):
        nonlocal last_buffer
        last_buffer = words, recording

    class CaptureBuilder:
        def __init__(self):
            self._builder = real_builder()

        def __getattr__(self, name):
            return getattr(self._builder, name)

        def build_from_packed(self, *args, **kwargs):
            nonlocal located
            module = self._builder.build_from_packed(*args, **kwargs)
            captures.append(None)
            if len(captures) == 1 and len(args) >= 4:
                try:
                    captures[0] = {
                        "mlir": module.print(),
                        "parameter_names": list(args[4] if len(args) > 4 else ()),
                        "slots": kwargs.get("slot_count", 0),
                        "qudit_count": args[2],
                        "drive_frequencies_hz": list(map(float, args[3])),
                        "readout_frequencies_hz": list(map(float, kwargs.get("readout_freqs", ()))),
                    }
                    if (
                        source
                        and last_buffer
                        and (args[0] is last_buffer[0] or args[0] == last_buffer[0])
                    ):
                        located = annotated_python_mlir(captures[0]["mlir"], last_buffer[1])
                except (AttributeError, ValueError, TypeError, RuntimeError):
                    pass
            return module

    with ExitStack() as active:
        active.enter_context(patch.object(compiler, "PulseModuleBuilder", CaptureBuilder))
        if source:
            try:
                from cudaq_pulse.kernel import packed_ir_builder

                recording = source_recording_builder(source, record_buffer)
            except (ImportError, AttributeError):
                pass
            else:
                active.enter_context(patch.object(packed_ir_builder, "PackedIRBuilder", recording))
        program = entry.lower(*positional, **keyword)
    if len(captures) != 1 or captures[0] is None:
        return program, None, None
    if located and len(located.encode("utf-8")) > TEXT_LIMIT:
        located = None
    if axes is None or getattr(program, "rescheduled", True):
        return program, None, located
    capture = captures[0]
    names = tuple(capture["parameter_names"])
    arguments = getattr(program, "arguments", ()) or ()
    qudits = getattr(program, "qudits", ()) or ()
    generic = getattr(program, "generic", None)
    policy = getattr(getattr(program, "options", None), "schedule", None)
    if (
        not isinstance(policy, str)
        or policy not in POLICIES
        or len(qudits) != 1
        or type(qudits[0]) is not int
        or qudits[0] < 0
        or len(names) != len(arguments)
        or names != getattr(generic, "parameters", None)
        or not set(axes).issubset(names)
        or not all(_finite(item) for item in arguments)
        or not isinstance(capture["mlir"], str)
        or len(capture["mlir"].encode("utf-8")) > TEXT_LIMIT
        or not (
            (capture["slots"] == 1 and capture["qudit_count"] == 0)
            or (capture["slots"] == 0 and qudits[0] < capture["qudit_count"])
        )
    ):
        return program, None, located
    if capture["slots"]:
        # An unplaced kernel has no carrier frequencies in its packed build.
        # Resolve the same tables used by the SDK when it places this slot.
        try:
            _, drive, readout = program.quantum_system._frequency_tables(qudits[0] + 1)
            capture.update(
                drive_frequencies_hz=list(map(float, drive)),
                readout_frequencies_hz=list(map(float, readout)),
            )
        except (AttributeError, ValueError, TypeError, RuntimeError):
            return program, None, located
    # Bindings for recipe axes come from the sweep grid. Any remaining floats
    # were captured as fixed values, including defaults supplied by Python.
    capture.update(
        format=FORMAT,
        policy=policy,
        carrier=qudits[0],
        fixed={
            name: value for name, value in zip(names, arguments, strict=True) if name not in axes
        },
    )
    return program, capture, located


def export_python_sweep(plan, captured, point, concrete_mlir, capture, source_revision):
    recipe = plan["recipe"]
    routine = plan.get("lowered_routine", recipe["routine"])
    axes = recipe["axes"]
    if routine["kind"] != "python" or not axes or capture.get("format") != FORMAT:
        raise WorkspaceError(
            "Choose a compiled Python point with captured symbolic sweep inputs.",
            "unsupported_adapter",
        )
    point_bundle = export_browser_point(plan, captured, point, concrete_mlir)
    point_routine = point_bundle["recipe"]["routine"]
    options = point_routine["options"]
    profile = json_object(point_bundle["target"], "Python sweep device profile")
    carrier = capture.get("carrier")
    names = capture.get("parameter_names")
    fixed = capture.get("fixed")
    policy = capture.get("policy")
    mlir = capture.get("mlir")
    drive = capture.get("drive_frequencies_hz")
    readout = capture.get("readout_frequencies_hz")
    slot_count = capture.get("slots")
    qudit_count = capture.get("qudit_count")
    axis_names = {axis["name"] for axis in axes}
    if (
        not eligible_device(profile)
        or type(carrier) is not int
        or options["carriers"] != [carrier]
        or not isinstance(names, list)
        or any(not isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
        or not isinstance(fixed, dict)
        or set(names) != axis_names | fixed.keys()
        or set(fixed) & axis_names
        or not all(_finite(value) for value in fixed.values())
        or not isinstance(policy, str)
        or policy not in POLICIES
        or not isinstance(mlir, str)
        or not mlir
        or not isinstance(drive, list)
        or not isinstance(readout, list)
        or not 0 <= carrier < min(len(drive), len(readout))
        or not all(map(_finite, drive + readout))
        or type(slot_count) is not int
        or type(qudit_count) is not int
        or not (
            (slot_count == 1 and qudit_count == 0) or (slot_count == 0 and carrier < qudit_count)
        )
    ):
        raise WorkspaceError(
            (
                "Browser sweep export requires a captured symbolic Python grid on one "
                "stationary transmon carrier."
            ),
            "unsupported_adapter",
        )
    options = {
        **options,
        "concrete": False,
        "place_qudits": slot_count == 1,
        "schedule": policy,
        "qudit_frequency_hz": drive,
        "drive_frequencies_hz": drive,
        "readout_frequencies_hz": readout,
    }
    path = "captured-python-sweep.mlir"
    portable_recipe = {
        **recipe,
        "name": f"{recipe['name']} · Python sweep",
        "parameters": fixed,
        "routine": {**point_routine, "source": path, "options": options},
    }
    bundle = export_browser_bundle(
        {"recipe": portable_recipe, "execution": {"shots": 1}},
        {**captured, path: mlir.encode("utf-8")},
    )
    return {**bundle, "python_capture": {"source_revision": source_revision}}
