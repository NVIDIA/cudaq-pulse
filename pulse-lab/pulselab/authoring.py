# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate the supported visual pulse operations into editable source."""

import keyword
import math
import re

OPERATIONS = {
    "gaussian": {"duration_ns": 32, "sigma_ns": 8, "amplitude": "amplitude"},
    "square": {"duration_ns": 32, "amplitude": "amplitude"},
    "frequency": {"hz": "detuning_hz"},
    "phase": {"radians": 0.0},
    "wait": {"duration_ns": 16},
    "calibrated_gate": {"gate": "X90"},
    "measure": {},
    "conditional_gate": {"gate": "X"},
}

RUST_RESERVED = set(
    (
        "as async await break const continue crate dyn else enum extern false fn for if impl in "
        "let loop match mod move mut pub ref return self Self static struct super trait true "
        "type unsafe use where while abstract become box do final macro override priv try "
        "typeof unsized virtual yield"
    ).split()
)
INTERNAL_NAMES = {
    "qudit",
    "carrier",
    "control",
    "detector",
    "pulse",
    "wave",
    "drive",
    "wait",
    "gaussian",
    "square",
    "shift_phase",
    "shift_frequency",
    "lab_kernel",
}
GATES = {"X", "X90", "Y", "Y90", "Z", "S", "T"}


def identifier(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value)
        or keyword.iskeyword(value)
        or value in RUST_RESERVED
        or value in INTERNAL_NAMES
        or value.startswith(("outcome_", "gate_", "measurement_"))
    ):
        raise ValueError(f"Invalid or reserved name: {value!r}")
    return value


def number(value, field, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{field} must be a finite {'positive ' if positive else ''}number")
    return repr(float(value))


def generate_routine(language, name, operations):
    """Return source and a typed parameter list without writing to the workspace."""
    if language not in {"python", "rust"}:
        raise ValueError("Choose Python or Rust for visual source generation")
    name = identifier(name)
    if not isinstance(operations, list) or not 1 <= len(operations) <= 200:
        raise ValueError("Provide between 1 and 200 visual operations")
    rust = language == "rust"
    declared = {}
    body = []

    def value(item, field, unit, default):
        if isinstance(item, str):
            param = identifier(item)
            existing = declared.setdefault(
                param, {"name": param, "type": "float", "unit": unit, "default": default}
            )
            if existing["unit"] != unit:
                raise ValueError(f"Parameter {param!r} is used with incompatible units")
            return f"&{param}" if rust else param
        return number(item, field)

    def duration(item, field):
        result = number(item, field, positive=True)
        return f"NS.checked_scale({result})?" if rust else f"{result} * pulse.ns"

    last_measurement = None
    has_measurement = False
    has_gate = False
    needs_units = False
    for index, operation in enumerate(operations):
        if not isinstance(operation, dict) or operation.get("kind") not in OPERATIONS:
            raise ValueError(f"Unsupported visual operation: {operation!r}")
        kind = operation["kind"]
        fields = OPERATIONS[kind] | operation
        if kind in {"gaussian", "square"}:
            needs_units = True
            length = duration(fields["duration_ns"], "duration_ns")
            amplitude = value(fields["amplitude"], "amplitude", "", 0.16)
            arguments = f"{length}, {amplitude}"
            if kind == "gaussian":
                arguments += ", " + duration(fields["sigma_ns"], "sigma_ns")
            if rust:
                body += [f"    let wave = {kind}({arguments})?;", "    drive(&mut control, wave)?;"]
            else:
                body.append(f"    drive(control, {kind}({arguments}))")
        elif kind == "wait":
            needs_units = True
            length = duration(fields["duration_ns"], "duration_ns")
            body.append(
                f"    wait(&mut control, {length})?;" if rust else f"    wait(control, {length})"
            )
        elif kind == "measure":
            has_measurement = True
            last_measurement = f"outcome_{index}"
            if rust:
                body += [
                    "    sync(&mut control, &mut detector)?;",
                    f"    let measurement_{index} = readout_calibration(&detector, [0, 1])?;",
                    (
                        f"    let {last_measurement} = readout_calibrated(&mut detector, "
                        f"measurement_{index})?;"
                    ),
                    "    sync(&mut control, &mut detector)?;",
                ]
            else:
                body += [
                    "    sync(control, detector)",
                    (
                        f"    {last_measurement} = readout(detector, "
                        f"detector.get_calibration(pulse.gates.READOUT))"
                    ),
                    "    sync(control, detector)",
                ]
        elif kind in {"calibrated_gate", "conditional_gate"}:
            gate = fields["gate"]
            if not isinstance(gate, str) or gate not in GATES:
                raise ValueError("Choose a supported calibrated gate")
            has_gate = True
            conditional = kind == "conditional_gate"
            if conditional and last_measurement is None:
                raise ValueError("Add a measurement before a conditional gate")
            indent = "        " if conditional else "    "
            if rust:
                body.append(
                    f"    let gate_{index} = drive_calibration(&control, Gate::{gate}, [0, 1])?;"
                )
                if conditional:
                    body.append(f"    if {last_measurement} {{")
                body.append(f"{indent}drive_calibrated(&mut control, gate_{index})?;")
                if conditional:
                    body.append("    }")
            else:
                body.append(f"    gate_{index} = control.get_calibration(pulse.gates.{gate})")
                if conditional:
                    body.append(f"    if {last_measurement}:")
                body.append(f"{indent}drive(control, gate_{index})")
        else:
            if kind == "frequency":
                op, operand = "shift_frequency", value(fields["hz"], "hz", "Hz", 0.0)
            else:
                op, operand = "shift_phase", value(fields["radians"], "radians", "rad", 0.0)
            body.append(
                f"    {op}(control.tone(), {operand})?;"
                if rust
                else f"    {op}(control.tone, {operand})"
            )

    if rust:
        imports = ["BuildError", "Kernel", "Target", "kernel"]
        if needs_units:
            imports.insert(-1, "NS")
        if declared:
            imports.insert(-1, "Param")
        if has_gate:
            imports.insert(1, "Gate")
        imports = ", ".join(imports)
        header = [
            f"use cudaq_pulse::{{{imports}}};",
            "",
            "#[kernel]",
            f"fn {name}(carrier: i64) {{",
            "    let qudit = qudit(carrier)?;",
            "    let mut control = drive_line(&qudit)?;",
        ]
        if has_measurement:
            header.append("    let mut detector = readout_line(&qudit)?;")
        header += [
            f'    let {param} = Param::<f64>::new({index}, "{param}");'
            for index, param in enumerate(declared)
        ]
        footer = [
            "}",
            "",
            "pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError> {",
            f"    {name}(target, 0)",
            "}",
        ]
        extension = "rs"
    else:
        arguments = "".join(f", {param}: float" for param in declared)
        header = [
            "import cudaq_pulse as pulse",
            "",
            "",
            "@pulse.kernel",
            f"def {name}(qudit{arguments}):",
            "    control = get_drive_line(qudit)",
        ]
        if has_measurement:
            header.append("    detector = get_readout_line(qudit)")
        footer = []
        extension = "py"
    return {
        "text": "\n".join([*header, *body, *footer, ""]),
        "suggested_path": f"routines/{name}.{extension}",
        "parameters": list(declared.values()),
        "entry": "lab_kernel" if rust else name,
    }
