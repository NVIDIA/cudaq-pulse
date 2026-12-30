# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the browser authoring subset and run the pinned SDK bytecode tracer."""

import ast
import json
import math
import re
import sys
import types
from contextlib import contextmanager
from difflib import get_close_matches
from itertools import pairwise

WAVEFORM_SHAPES = {
    "square": 2,
    "gaussian": 3,
    "drag": 4,
    "cosine": 2,
    "gaussian_square": 4,
    "tanh_ramp": 3,
}
WAVEFORM_ALGEBRA = {
    "wf_add": 2,
    "wf_sub": 2,
    "wf_mul": 2,
    "wf_scale": 2,
    "wf_neg": 1,
    "derivative": 1,
}
WAVEFORM_NAMES = WAVEFORM_SHAPES.keys() | WAVEFORM_ALGEBRA.keys() | {"custom_samples"}
TONE_OPERATIONS = {"set_phase", "shift_phase", "set_frequency", "shift_frequency"}
SEQUENCE_OPERATIONS = TONE_OPERATIONS | {"drive", "readout", "wait", "sync"}

RESERVED = (
    WAVEFORM_NAMES
    | TONE_OPERATIONS
    | {
        "_",
        "pulse",
        "float",
        "bool",
        "get_drive_line",
        "get_readout_line",
        "get_coupling_line",
        "drive",
        "wait",
        "sync",
        "range",
        "readout",
        "probe",
        "acquire",
    }
)
MAX_CARRIERS = 4


def require(condition, node, message):
    if not condition:
        line = getattr(node, "lineno", 1)
        raise ValueError(f"Line {line}. {message}")


def named(node, name):
    return isinstance(node, ast.Name) and node.id == name


def attribute(node, name, member):
    return isinstance(node, ast.Attribute) and named(node.value, name) and node.attr == member


def call(node, name, length):
    return (
        isinstance(node, ast.Call)
        and named(node.func, name)
        and len(node.args) == length
        and not node.keywords
    )


def drive_call(node):
    if not isinstance(node, ast.Call) or not named(node.func, "drive") or len(node.args) != 2:
        return False
    line = node.args[0]
    return not node.keywords or (
        len(node.keywords) == 1
        and node.keywords[0].arg == "tone"
        and isinstance(line, ast.Name)
        and attribute(node.keywords[0].value, line.id, "tone")
    )


def independent_readout(settings):
    message = (
        "Choose an independent dispersive readout with an explicit frequency and zero depletion."
    )
    if (
        not isinstance(settings, dict)
        or settings.get("kind") != "dispersive"
        or settings.keys()
        - {"kind", "frequency_hz", "dispersive_shift_hz", "linewidth_hz", "depletion_ns"}
        or type(settings.get("depletion_ns")) not in (int, float)
        or settings["depletion_ns"] != 0
    ):
        raise ValueError(message)
    frequency = settings.get("frequency_hz")
    shift = settings.get("dispersive_shift_hz", 0)
    linewidth = settings.get("linewidth_hz", 1)
    if (
        type(frequency) not in (int, float)
        or not 0 < frequency <= 1e12
        or type(shift) not in (int, float)
        or not abs(shift) <= 1e12
        or type(linewidth) not in (int, float)
        or not 0 < linewidth <= 1e12
    ):
        raise ValueError(message)
    return frequency


def default_fields(document, fields, defaults):
    return isinstance(document, dict) and all(
        key in fields or key in defaults and value == defaults[key]
        for key, value in document.items()
    )


def flux_device(document, clock, carriers):
    message = (
        "Choose two exchange-coupled transmons with one tabulated flux tuning and one matching "
        "controller coupling line."
    )
    control = document.get("control_system")
    defaults = {
        "links": {},
        "max_concurrent_drives": None,
        "max_concurrent_readouts": None,
        "line_switch_penalty_cycles": 0,
        "reference_clock_ghz": None,
    }
    if not default_fields(control, {"controllers"}, defaults):
        raise ValueError(message)
    controllers = control.get("controllers")
    if not isinstance(controllers, list) or len(controllers) != 1:
        raise ValueError(message)
    controller = controllers[0]
    defaults = {
        "cycles_per_timestep": 1,
        "instruction_cycles": 1,
        "min_idle_cycles": 0,
        "sample_rate_ghz": None,
        "waveform_memory_samples": None,
        "max_frequencies_per_line": None,
        "detectors": {},
        "detector_recovery_cycles": 0,
        "feedback_latency_cycles": 0,
        "max_pulses": None,
        "max_fine_delay_ns": 0,
        "alignment_tolerance_cycles": 0,
        "supports_timeouts": True,
        "readout_lines": [],
        "clock_skew_cycles": 0,
        "supports": None,
        "backend": None,
        "model": None,
        "version": None,
    }
    if (
        not default_fields(controller, {"clock_ghz", "drive_lines", "coupling_lines"}, defaults)
        or controller.get("clock_ghz", clock) != clock
        or controller.get("drive_lines") != [0, 1]
    ):
        raise ValueError(
            "Use one controller on the program clock with drive lines for both physical carriers."
        )
    lines = controller.get("coupling_lines")
    tunings = document.get("tunings")
    exchange = document.get("couplings")
    if (
        len(carriers) != 2
        or not all(
            isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict)
            for rows in (lines, tunings, exchange)
        )
        or document.get("residual_zz", [])
    ):
        raise ValueError(message)
    line, tuning, coupling = lines[0], tunings[0], exchange[0]
    carrier = tuning.get("qudit")
    strength = coupling.get("strength_hz")
    if (
        type(carrier) is not int
        or carrier not in carriers
        or line.get("qudits") != [carrier]
        or line.keys() - {"qudits", "delay_ns", "cycles_per_timestep", "sample_rate_ghz"}
        or coupling.get("qudits") not in ([0, 1], [1, 0])
        or coupling.keys() - {"qudits", "strength_hz"}
        or type(strength) not in (int, float)
        or not 0 < abs(strength) <= 1e12
    ):
        raise ValueError(message)
    amplitudes, frequencies = tuning.get("amplitudes"), tuning.get("values")
    if (
        tuning.get("kind") != "table"
        or tuning.keys() - {"qudit", "kind", "amplitudes", "values", "source"}
        or not isinstance(tuning.get("source", ""), str)
        or not isinstance(amplitudes, list)
        or not isinstance(frequencies, list)
        or len(amplitudes) != len(frequencies)
        or len(amplitudes) < 2
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in amplitudes)
        or any(type(value) not in (int, float) or not 0 < value <= 1e12 for value in frequencies)
        or not amplitudes[0] <= 0 <= amplitudes[-1]
        or any(left >= right for left, right in pairwise(amplitudes))
    ):
        raise ValueError("Use a frequency table with increasing finite amplitudes spanning zero.")
    return {
        "line": line,
        "carrier": carrier,
        "exchange_couplings": [{"carriers": [0, 1], "strength_hz": strength}],
        "flux_tunings": [
            {
                "carrier": carrier,
                "points": [
                    {
                        "amplitude": amplitude,
                        "frequency_hz": frequency,
                        "anharmonicity_hz": carriers[carrier]["anharmonicity"],
                    }
                    for amplitude, frequency in zip(amplitudes, frequencies, strict=True)
                ],
            }
        ],
    }


def projected_single_carrier(device, projection):
    message = (
        "The stock Python capture needs a single-carrier projection from its CUDA-Q Pulse system."
    )
    if (
        not isinstance(device, dict)
        or device.get("format") != "cudaq-pulse.system/1"
        or not isinstance(device.get("model"), dict)
        or device["model"].get("kind") != projection
    ):
        raise ValueError(message)
    rows, layout = device.get("qudits"), device.get("layout")
    if not isinstance(rows, list) or not isinstance(layout, list) or 0 not in layout:
        raise ValueError(message)
    row = next((row for row in rows if isinstance(row, dict) and row.get("index") == 0), None)
    clock, name = device.get("clock_ghz"), device.get("name")
    if (
        not row
        or not isinstance(row.get("drive"), dict)
        or type(clock) not in (int, float)
        or not 0.001 <= clock <= 1000
        or not isinstance(name, str)
        or not name.strip()
    ):
        raise ValueError(message)
    readout = row.get("readout") or {}
    levels = device["model"].get("levels", {})
    if not isinstance(readout, dict) or not isinstance(levels, dict):
        raise ValueError(message)
    level_count = levels.get("0", 2)
    if type(level_count) is not int or not 2 <= level_count <= 32:
        raise ValueError(message)
    values = {
        "frequency": row.get("frequency_hz") or 0,
        "scale": row["drive"].get("amplitude_scale_rad_per_ns"),
        "anharmonicity": row.get("anharmonicity_hz") or 0,
        "t1_us": row.get("t1_us") or 0,
        "t2_us": row.get("t2_star_us") or 0,
        "thermal_population": row.get("thermal_population") or 0,
    }
    if values["scale"] is None:
        values["scale"] = 1
    if (
        any(
            type(value) not in (float, int) or not math.isfinite(value) for value in values.values()
        )
        or not 0 <= values["frequency"] <= 1e12
        or not 0 < values["scale"] <= 1e6
        or not abs(values["anharmonicity"]) <= 1e12
        or min(values["t1_us"], values["t2_us"]) < 0
        or not 0 <= values["thermal_population"] <= 1
    ):
        raise ValueError(message)
    frequency = readout.get("frequency_hz")
    if frequency is not None:
        if type(frequency) not in (int, float) or not 0 < frequency <= 1e12:
            raise ValueError(message)
        values["readout"] = frequency
    return {
        "name": name.strip(),
        "clock": clock,
        "layout": [0],
        "carriers": [{**values, "levels": level_count}],
    }


def browser_device(text, projection=None):
    if text is None:
        return {
            "name": "Browser Python single-carrier simulator",
            "clock": 2,
            "layout": [0],
            "carriers": [{"frequency": 5e9, "scale": 1}],
        }
    device = json.loads(text)
    if projection in ("transmon", "neutral_atom", "cat"):
        return projected_single_carrier(device, projection)
    if isinstance(device, dict):
        model = device.get("model")
        if (
            isinstance(model, dict)
            and model.get("kind") == "transmon"
            and model.keys() == {"kind", "levels"}
            and device.get("layout") == [0]
            and isinstance(device.get("qudits"), list)
            and len(device["qudits"]) == 1
            and not any(
                device.get(key) for key in ("couplings", "residual_zz", "tunings", "control_system")
            )
        ):
            return projected_single_carrier(device, "transmon")
    has_flux = isinstance(device, dict) and bool(device.get("tunings"))
    fields = {
        "format",
        "name",
        "clock_ghz",
        "model",
        "layout",
        "qudits",
        "attribution",
        "written_by",
    }
    if has_flux:
        fields |= {"control_system", "couplings", "residual_zz", "tunings"}
    if (
        not isinstance(device, dict)
        or device.get("format") != "cudaq-pulse.system/1"
        or device.get("model") != {"kind": "transmon"}
        or device.keys() - fields
    ):
        raise ValueError(
            "Choose a CUDA-Q Pulse system/1 profile for independent transmons or a "
            "flux-tuned transmon pair."
        )
    clock = device.get("clock_ghz")
    name = device.get("name")
    if (
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(device.get("attribution", ""), str)
        or type(clock) not in (int, float)
        or not 0.001 <= clock <= 1000
    ):
        raise ValueError(
            "Give the Python device profile a name and a clock from 0.001 to 1,000 GHz."
        )
    rows = device.get("qudits")
    layout = device.get("layout")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CARRIERS:
        raise ValueError(
            f"Choose a Python device profile with one to {MAX_CARRIERS} physical carriers."
        )
    ids = list(range(len(rows)))
    if (
        not isinstance(layout, list)
        or not all(type(index) is int for index in layout)
        or sorted(layout) != ids
    ):
        raise ValueError(
            "Give the Python device profile an explicit layout containing every physical "
            "carrier once."
        )
    carriers = {}
    for row in rows:
        fields = {"index", "frequency_hz", "drive", "t1_us", "t2_star_us", "readout"}
        defaults = {}
        if has_flux:
            fields.add("anharmonicity_hz")
            defaults = {"label": "", "t2_echo_us": None, "thermal_population": 0}
        if not default_fields(row, fields, defaults) or any(
            type(row.get(key, 0)) not in (int, float) or row.get(key, 0) != 0
            for key in ("t1_us", "t2_star_us")
        ):
            raise ValueError(
                "Browser Python capture supports independent, two-level carriers without "
                "relaxation or dephasing."
            )
        index = row.get("index")
        frequency = row.get("frequency_hz")
        drive = row.get("drive")
        if (
            type(index) is not int
            or index not in ids
            or index in carriers
            or type(frequency) not in (int, float)
            or not 0 < frequency <= 1e12
            or not isinstance(drive, dict)
            or drive.keys() != {"kind", "amplitude_scale_rad_per_ns"}
            or drive.get("kind") != "drive"
        ):
            raise ValueError(
                "Use distinct physical indices from zero, positive frequencies and one "
                "independent drive per carrier."
            )
        scale = drive.get("amplitude_scale_rad_per_ns")
        if type(scale) not in (int, float) or not 0 < scale <= 1e6:
            raise ValueError(
                "Give each Python carrier a positive drive scale of at most 1,000,000 rad/ns."
            )
        carriers[index] = {"frequency": frequency, "scale": scale}
        if has_flux:
            anharmonicity = row.get("anharmonicity_hz") or 0
            if (
                type(anharmonicity) not in (int, float)
                or not abs(anharmonicity) <= 1e12
                or row.get("readout") is not None
            ):
                raise ValueError(
                    "Use a finite anharmonicity and no readout on the flux-tuned device."
                )
            carriers[index]["anharmonicity"] = anharmonicity
        elif row.get("readout") is not None:
            carriers[index]["readout"] = independent_readout(row["readout"])
    projected = {
        "name": name.strip(),
        "clock": clock,
        "layout": layout,
        "carriers": [carriers[index] for index in ids],
    }
    if has_flux:
        projected["flux"] = flux_device(device, clock, carriers)
    return projected


def literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = node.operand
        if isinstance(value, ast.Constant) and type(value.value) in (int, float):
            return -value.value if isinstance(node.op, ast.USub) else value.value
    return None


def bounded(node, maximum, label, *, minimum=1):
    value = literal(node)
    require(
        type(value) is int and minimum <= value <= maximum,
        node,
        f"Use a literal {label} from {minimum} to {maximum}.",
    )
    return value


def time_cycles(node, clock, label, *, whole=True):
    if clock is not None and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for amount, unit in ((node.left, node.right), (node.right, node.left)):
            if (
                isinstance(unit, ast.Attribute)
                and named(unit.value, "pulse")
                and unit.attr in {"ns", "us", "ms", "s"}
            ):
                from cudaq_pulse import _units

                value = number(amount, {}, 1e12, label)
                cycles, divisor = _units.in_cycles(value * getattr(_units, unit.attr), clock)
                require(
                    not whole or divisor == 1,
                    node,
                    f"Choose a {label} aligned to the {clock:g} GHz program clock.",
                )
                return cycles if whole else cycles / divisor
    return literal(node)


def waveform_cycles(
    waveform, bindings, *, square_only=False, arithmetic=False, durations=None, clock=None
):
    if square_only:
        require(call(waveform, "square", 2), waveform, "Use square(cycles, amplitude) here.")
    else:
        require(
            call(waveform, "square", 2) or call(waveform, "gaussian", 3),
            waveform,
            "Use square(cycles, amplitude) or gaussian(cycles, amplitude, sigma_cycles).",
        )
    return shape_cycles(waveform, bindings, arithmetic=arithmetic, durations=durations, clock=clock)


def shape_cycles(waveform, bindings, *, arithmetic=True, durations=None, clock=None):
    duration, amplitude, *shape = waveform.args
    check_amplitude = calibration_number if arithmetic else number
    check_amplitude(amplitude, bindings, 1e6, "amplitude")
    if shape:
        sigma = time_cycles(shape[0], clock, "waveform shape time", whole=False)
        require(
            sigma is not None and 0 < sigma <= 4096,
            shape[0],
            "Use a literal waveform sigma greater than zero and at most 4,096 cycles.",
        )
    if durations is not None and isinstance(duration, ast.Name) and duration.id in durations:
        require(
            1 <= bindings[duration.id] <= 4096,
            duration,
            "Choose a flux duration default from 1 to 4,096 cycles.",
        )
        durations[duration.id] = True
        return 4096
    cycles = time_cycles(duration, clock, "waveform duration")
    require(
        type(cycles) is int and 1 <= cycles <= 4096,
        duration,
        "Use a waveform duration from 1 to 4,096 cycles or its equivalent in time units.",
    )
    if waveform.func.id == "drag":
        calibration_number(shape[1], bindings, 1e6, "DRAG beta in cycles")
    elif waveform.func.id == "gaussian_square":
        width = time_cycles(shape[1], clock, "Gaussian-square flat top")
        require(
            type(width) is int and 0 <= width < cycles,
            shape[1],
            "Use a flat top shorter than the Gaussian-square duration.",
        )
        require(
            (cycles - width) % 2 == 0,
            shape[1],
            "Give Gaussian-square equal whole-cycle rising and falling edges.",
        )
    return cycles


def samples_cycles(waveform, clock):
    args, keywords = waveform.args, waveform.keywords
    require(
        (len(args) in (1, 2) and not keywords)
        or (len(args) == 1 and len(keywords) == 1 and keywords[0].arg == "sample_rate_ghz"),
        waveform,
        "Use custom_samples([values]) or give its sample rate in GHz.",
    )
    if len(args) == 2 or keywords:
        rate = args[1] if len(args) == 2 else keywords[0].value
        require(
            literal(rate) == clock,
            rate,
            f"Use the line's {clock:g} GHz program clock for custom samples.",
        )
    samples = args[0]
    require(
        isinstance(samples, (ast.List, ast.Tuple)) and 1 <= len(samples.elts) <= 252,
        samples,
        "Give custom_samples 1 to 252 real numeric literals.",
    )
    for sample in samples.elts:
        value = literal(sample)
        require(
            value is not None and abs(value) <= 1e6,
            sample,
            "Use a finite real literal of magnitude at most 1,000,000 for every custom sample.",
        )
    return len(samples.elts)


def join_waveforms(node, left, right):
    require(left[0] == right[0], node, "Waveform arithmetic needs equal durations.")
    size = 1 + left[1] + right[1]
    require(size <= 256, node, "Use at most 256 operations in a waveform expression.")
    return left[0], size


def waveform_expression(node, bindings, waveforms, clock, depth=0):
    """Validate shape and duration. The SDK emits all waveform operations."""
    require(depth <= 16, node, "Use up to 16 nested waveform expressions.")

    def expression(child):
        return waveform_expression(child, bindings, waveforms, clock, depth + 1)

    if isinstance(node, ast.Name):
        return waveforms.get(node.id)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name in WAVEFORM_SHAPES:
            require(
                call(node, name, WAVEFORM_SHAPES[name]),
                node,
                f"Give {name} its explicit positional shape arguments.",
            )
            return shape_cycles(node, bindings, clock=clock), 1
        if name == "custom_samples":
            return samples_cycles(node, clock), 1
        if name in WAVEFORM_ALGEBRA:
            require(
                call(node, name, WAVEFORM_ALGEBRA[name]),
                node,
                f"Check the positional arguments to {name}.",
            )
            left = expression(node.args[0])
            require(left, node.args[0], "Use a waveform here.")
            if name in {"wf_add", "wf_sub", "wf_mul"}:
                right = expression(node.args[1])
                require(right, node.args[1], "Use a waveform here.")
                return join_waveforms(node, left, right)
            if name == "wf_scale":
                calibration_number(
                    node.args[1], bindings, 1e6, "a waveform scale", complex_scale=True
                )
            require(left[1] < 256, node, "Use at most 256 operations in a waveform expression.")
            return left[0], left[1] + 1
    if isinstance(node, ast.UnaryOp):
        operand = expression(node.operand)
        if operand:
            require(isinstance(node.op, ast.USub), node, "Use unary minus to negate a waveform.")
            require(operand[1] < 256, node, "Use at most 256 operations in a waveform expression.")
            return operand[0], operand[1] + 1
    if isinstance(node, ast.BinOp):
        left, right = expression(node.left), expression(node.right)
        if left and right:
            require(
                isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)),
                node,
                "Combine two waveforms with +, - or *.",
            )
            return join_waveforms(node, left, right)
        if left or right:
            wave, scalar = (left, node.right) if left else (right, node.left)
            require(
                isinstance(node.op, ast.Mult) or left and isinstance(node.op, ast.Div),
                node,
                "Multiply a waveform by a scalar, or divide a waveform by a scalar.",
            )
            calibration_number(scalar, bindings, 1e6, "a waveform scale", complex_scale=True)
            require(wave[1] < 256, node, "Use at most 256 operations in a waveform expression.")
            return wave[0], wave[1] + 1
    return None


def number(node, bindings, maximum, label):
    value = bindings.get(node.id) if isinstance(node, ast.Name) else literal(node)
    require(
        value is not None and abs(value) <= maximum and math.isfinite(value),
        node,
        (
            f"Use a finite literal or declared float parameter for {label} with magnitude at "
            f"most {maximum:g}."
        ),
    )
    return value


def calibration_number(node, bindings, maximum, label, *, complex_scale=False):
    """Validate expression syntax and leaves before the SDK traces the original bytecode."""
    pending = [node]
    operators = 0
    while pending:
        value = pending.pop()
        if isinstance(value, ast.BinOp):
            require(
                isinstance(value.op, (ast.Add, ast.Sub, ast.Mult)),
                value,
                f"Use +, - or * in an expression for {label}.",
            )
            pending.extend((value.right, value.left))
        elif isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
            pending.append(value.operand)
        else:
            if complex_scale and isinstance(value, ast.Constant) and type(value.value) is complex:
                require(
                    abs(value.value) <= maximum, value, f"Use a finite complex literal for {label}."
                )
            else:
                number(value, bindings, maximum, label)
            continue
        operators += 1
        require(
            operators <= 16,
            node,
            f"Use up to 16 arithmetic operators in an expression for {label}.",
        )


def symbol(name, node, forbidden):
    valid = (
        re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", name)
        and not name.startswith("__")
        and name not in forbidden
    )
    require(valid, node, "Choose a distinct name that does not shadow a pulse operation.")


def parameters(kernel, carrier_count, inverter, constants, supplied):
    args = kernel.args
    qudit_count = next(
        (index for index, arg in enumerate(args.args) if named(arg.annotation, "float")),
        len(args.args),
    )
    defaults = dict(
        zip(
            (arg.arg for arg in args.args[len(args.args) - len(args.defaults) :]),
            args.defaults,
            strict=True,
        )
    )
    require(
        not (
            args.posonlyargs
            or args.vararg
            or args.kwonlyargs
            or args.kwarg
            or kernel.type_params
            or kernel.returns
        )
        and 1 <= qudit_count <= MAX_CARRIERS
        and len(args.args) - qudit_count <= 8,
        kernel,
        (
            f"Use one to {MAX_CARRIERS} leading qudit parameters followed by up to eight float "
            f"parameters."
        ),
    )
    carriers = "1 carrier" if carrier_count == 1 else f"{carrier_count} carriers"
    require(
        qudit_count == carrier_count,
        kernel,
        (
            f"The selected Python device has {carriers}. Match its carrier count to the "
            f"kernel's leading qudits."
        ),
    )
    qudits, bindings = args.args[:qudit_count], args.args[qudit_count:]
    reserved = RESERVED | {kernel.name} | constants.keys()
    if inverter is not None:
        reserved.add(inverter)
    for qudit in qudits:
        symbol(qudit.arg, qudit, reserved)
        require(
            qudit.arg not in defaults
            and (
                (qudit_count == 1 and qudit.annotation is None)
                or attribute(qudit.annotation, "pulse", "Qudit")
            ),
            qudit,
            "Declare qudits without defaults and use pulse.Qudit for the annotation.",
        )
        reserved.add(qudit.arg)
    values = {}
    require(
        isinstance(supplied, dict) and supplied.keys() <= {binding.arg for binding in bindings},
        kernel,
        "Supply values for trailing float parameters by name.",
    )
    for binding in bindings:
        symbol(binding.arg, binding, reserved | values.keys())
        require(named(binding.annotation, "float"), binding, "Annotate this parameter as float.")
        # Validate source defaults even when a capture supplies a binding. CPython evaluates them
        # at definition time.
        default = defaults.get(binding.arg)
        value = number(default, {}, 1e12, "the parameter default") if default is not None else None
        value = supplied.get(binding.arg, value)
        require(
            type(value) in (int, float) and abs(value) <= 1e12,
            binding,
            (
                f"Give {binding.arg} a finite numeric default or supply its value under Python "
                f"parameter bindings."
            ),
        )
        values[binding.arg] = float(value)
    return [qudit.arg for qudit in qudits], values, reserved


def synchronizes(operation, ports, readouts):
    if not call(operation, "sync", 2):
        return False
    lines = {arg.id for arg in operation.args if isinstance(arg, ast.Name)}
    return len(lines & ports) == 1 and len(lines & readouts) == 1


def unsupported_sequence_statement(stmt):
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        callee = stmt.value.func
        if isinstance(callee, ast.Name):
            if callee.id in SEQUENCE_OPERATIONS:
                require(
                    False, callee, f"Check '{callee.id}' arguments for the browser Pulse kernel."
                )
            candidates = get_close_matches(callee.id, sorted(SEQUENCE_OPERATIONS), n=2, cutoff=0.8)
            suggestion = f" Did you mean '{candidates[0]}'?" if len(candidates) == 1 else ""
            require(
                False,
                callee,
                f"The browser Pulse kernel does not recognize '{callee.id}'.{suggestion} "
                "Use the local Pulse Lab for SDK operations outside the browser subset.",
            )
        if isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name):
            require(
                False,
                callee,
                f"'{callee.value.id}.{callee.attr}' is unsupported in a browser Pulse kernel. "
                "Use the local Pulse Lab for SDK operations outside the browser subset.",
            )
    require(
        False,
        stmt,
        "Use drives, readout, waits, synchronization, tone updates or bounded for-range loops. "
        "Use the local Pulse Lab for SDK operations outside the browser subset.",
    )


def sequence(
    statements,
    ports,
    bindings,
    readouts,
    depth=0,
    *,
    flux_ports=frozenset(),
    durations=None,
    clock=None,
    reserved=RESERVED,
    waveforms=None,
):
    driven = set()
    lines = ports | readouts | flux_ports
    events = cycles = 0
    has_readout = False
    if waveforms is None:
        waveforms = {}
    for stmt in statements:
        if clock is not None and isinstance(stmt, ast.Assign):
            require(
                depth == 0 and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name),
                stmt,
                "Assign a waveform to one name outside loops.",
            )
            name = stmt.targets[0].id
            symbol(name, stmt, reserved | waveforms.keys())
            expression = waveform_expression(stmt.value, bindings, waveforms, clock)
            require(expression, stmt, "Assign a pulse waveform or waveform expression.")
            waveforms[name] = expression
        elif isinstance(stmt, ast.For):
            require(
                depth < 3
                and named(stmt.target, "_")
                and not stmt.orelse
                and call(stmt.iter, "range", 1),
                stmt,
                "Repeat with 'for _ in range(count)' and at most three nested loops.",
            )
            count = bounded(stmt.iter.args[0], 128, "loop count")
            inner_driven, inner_events, inner_cycles, _ = sequence(
                stmt.body,
                ports,
                bindings,
                readouts,
                depth + 1,
                flux_ports=flux_ports,
                durations=durations,
                clock=clock,
                reserved=reserved,
                waveforms=waveforms,
            )
            driven.update(inner_driven)
            events += count * inner_events
            cycles += count * inner_cycles
        elif isinstance(stmt, ast.Expr) and drive_call(stmt.value):
            line, waveform = stmt.value.args
            require(
                isinstance(line, ast.Name) and line.id in ports | flux_ports,
                line,
                "Drive a declared drive or flux line.",
            )
            flux = line.id in flux_ports
            require(
                not flux or not stmt.value.keywords,
                stmt,
                "Drive a flux line with a baseband waveform.",
            )
            if flux or clock is None:
                cycles += waveform_cycles(
                    waveform,
                    bindings,
                    arithmetic=True,
                    durations=durations if flux else None,
                    clock=clock,
                )
            else:
                expression = waveform_expression(waveform, bindings, waveforms, clock)
                require(expression, waveform, "Drive a waveform or waveform expression.")
                cycles += expression[0]
            driven.add(line.id)
            events += 1
        elif isinstance(stmt, ast.Expr) and call(stmt.value, "readout", 2):
            require(depth == 0, stmt, "Use the retained reset pattern for readout inside a loop.")
            cycles += readout_cycles(stmt.value, readouts, bindings, clock=clock)
            has_readout = True
            events += 1
        elif isinstance(stmt, ast.Expr) and call(stmt.value, "wait", 2):
            line, duration = stmt.value.args
            require(
                isinstance(line, ast.Name) and line.id in lines,
                line,
                "Wait on a declared pulse line.",
            )
            wait = time_cycles(duration, clock, "wait duration")
            require(
                type(wait) is int and 0 <= wait <= 4096,
                duration,
                "Use a wait from 0 to 4,096 cycles or its equivalent in time units.",
            )
            cycles += wait
            events += 1
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and named(stmt.value.func, "sync")
        ):
            args = stmt.value.args
            require(
                not stmt.value.keywords
                and args
                and all(isinstance(line, ast.Name) and line.id in lines for line in args)
                and len({line.id for line in args}) == len(args),
                stmt,
                "Pass distinct declared pulse lines to sync.",
            )
            events += 1
        elif isinstance(stmt, ast.Expr) and any(
            call(stmt.value, name, 2) for name in TONE_OPERATIONS
        ):
            tone, value = stmt.value.args
            require(
                isinstance(tone, ast.Attribute)
                and tone.attr == "tone"
                and isinstance(tone.value, ast.Name)
                and tone.value.id in ports,
                tone,
                "Update a declared drive line's default tone.",
            )
            if stmt.value.func.id.endswith("_phase"):
                calibration_number(value, bindings, 1e6, "phase in radians")
            else:
                calibration_number(value, bindings, 1e12, "frequency in Hz")
            events += 1
        else:
            unsupported_sequence_statement(stmt)
        require(
            events <= 256 and cycles <= 65536,
            stmt,
            "Use at most 256 expanded operations and 65,536 cycles.",
        )
    return driven, events, cycles, has_readout


def line_allocations(statements, qudits, bindings, reserved, device):
    drives, readouts, flux_ports = set(), set(), set()
    binding_names = set(bindings)
    remaining = set(qudits)
    readout_qudits = {
        name
        for name, physical in zip(qudits, device["layout"], strict=True)
        if "readout" in device["carriers"][physical]
    }
    index = 0
    for assignment in statements:
        if not isinstance(assignment, ast.Assign):
            break
        drive = call(assignment.value, "get_drive_line", 1)
        operation = assignment.value
        flux = isinstance(operation, ast.Call) and named(operation.func, "get_coupling_line")
        if not (drive or flux or call(operation, "get_readout_line", 1)):
            break
        if flux:
            require(
                call(operation, "get_coupling_line", 1),
                operation,
                (
                    "Use get_coupling_line(qudit) for a calibrated flux line. Use the host for "
                    "a driven pair coupler."
                ),
            )
        require(
            len(assignment.targets) == 1 and isinstance(assignment.targets[0], ast.Name),
            assignment,
            "Assign each pulse line to a distinct name.",
        )
        qudit = assignment.value.args[0]
        if drive:
            require(
                isinstance(qudit, ast.Name) and qudit.id in remaining,
                assignment,
                "Assign one drive line per declared qudit.",
            )
            remaining.remove(qudit.id)
        elif flux:
            profile = device.get("flux")
            require(
                profile
                and not flux_ports
                and isinstance(qudit, ast.Name)
                and qudit.id in qudits
                and device["layout"][qudits.index(qudit.id)] == profile["carrier"],
                assignment,
                "Fetch the flux line of the physical carrier with a saved frequency table.",
            )
        else:
            require(
                isinstance(qudit, ast.Name) and qudit.id in readout_qudits,
                assignment,
                (
                    "Assign one readout line per qudit with a dispersive readout on the "
                    "selected device."
                ),
            )
            readout_qudits.remove(qudit.id)
        port = assignment.targets[0].id
        symbol(port, assignment, reserved | binding_names | drives | readouts | flux_ports)
        (drives if drive else flux_ports if flux else readouts).add(port)
        index += 1
    require(
        not remaining or device.get("flux"),
        statements[0] if statements else None,
        "Start by assigning one drive line per qudit, for example port = get_drive_line(q).",
    )
    return drives, readouts, flux_ports, statements[index:]


def readout_cycles(operation, readouts, bindings, *, clock=None):
    line, waveform = operation.args
    require(
        isinstance(line, ast.Name) and line.id in readouts, line, "Use the declared readout line."
    )
    return waveform_cycles(waveform, bindings, square_only=True, clock=clock)


def is_acquire(operation):
    return call(operation, "acquire", 3) or call(operation, "acquire", 4)


def probe_cycles(prepared, operation, readouts, bindings, reserved):
    probe, offset, weights, *levels = operation.args
    require(
        isinstance(prepared, ast.Assign)
        and len(prepared.targets) == 1
        and isinstance(prepared.targets[0], ast.Name)
        and call(prepared.value, "probe", 2)
        and named(probe, prepared.targets[0].id),
        prepared,
        "Assign a named probe immediately before acquiring it.",
    )
    symbol(probe.id, prepared, reserved)
    line, waveform = prepared.value.args
    require(
        isinstance(line, ast.Name) and line.id in readouts,
        line,
        "Use the declared readout line for the probe.",
    )
    pulse_cycles = waveform_cycles(waveform, bindings, square_only=True)
    window_cycles = waveform_cycles(weights, {}, square_only=True)
    start = literal(offset)
    require(
        type(start) is int and 0 <= start <= pulse_cycles - window_cycles,
        offset,
        "Use a literal acquisition offset and keep the integration window within the probe pulse.",
    )
    if levels:
        rows = levels[0]
        require(
            isinstance(rows, (ast.Tuple, ast.List))
            and len(rows.elts) == 2
            and all(
                isinstance(row, (ast.Tuple, ast.List)) and len(row.elts) == 3 for row in rows.elts
            ),
            rows,
            "Use two discriminator rows of three real literals.",
        )
        for row in rows.elts:
            for coefficient in row.elts:
                number(coefficient, {}, 1e6, "a discriminator coefficient")
    return pulse_cycles


def bit_reply(statement, inverter, measured, reserved):
    message = "Assign the built-in reply with answer = invert.submit([measured]).result()."
    require(
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name),
        statement,
        message,
    )
    result = statement.targets[0].id
    symbol(result, statement, reserved | {measured})
    value = statement.value
    require(
        isinstance(value, ast.Call)
        and not (value.args or value.keywords)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "result",
        statement,
        message,
    )
    submit = value.func.value
    require(
        isinstance(submit, ast.Call)
        and attribute(submit.func, inverter, "submit")
        and not submit.keywords
        and len(submit.args) == 1
        and isinstance(submit.args[0], ast.List)
        and len(submit.args[0].elts) == 1
        and named(submit.args[0].elts[0], measured),
        statement,
        message,
    )
    return result


def conditioned_drive(
    statements, ports, readouts, bindings, reserved, inverter, *, allow_probe=False, clock=None
):
    branch = statements[-1]
    tail_length = 4 if inverter is not None else 3
    two_arms = not allow_probe and inverter is None and len(branch.orelse) == 1
    require(
        len(statements) >= tail_length
        and len(branch.body) == 1
        and (not branch.orelse or two_arms),
        branch,
        (
            "Use one square drive per arm of a terminal measured if. Use one arm for retained "
            "loops or registered bit replies."
        ),
    )
    outcome, align, *reply = statements[-tail_length:-1]
    require(
        isinstance(outcome, ast.Assign)
        and len(outcome.targets) == 1
        and isinstance(outcome.targets[0], ast.Name),
        outcome,
        "Assign the measurement result immediately before syncing and testing it.",
    )
    result = outcome.targets[0].id
    symbol(result, outcome, reserved)
    require(
        isinstance(align, ast.Expr) and synchronizes(align.value, ports, readouts),
        align,
        "Sync the drive and readout lines between readout and the conditional drive.",
    )
    if inverter is not None:
        answer = bit_reply(reply[0], inverter, result, reserved)
        require(
            named(branch.test, answer),
            branch.test,
            "Test the registered bit reply with 'if answer'.",
        )
    else:
        test = branch.test
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test = test.operand
        require(
            named(test, result),
            branch.test,
            "Test the measured result with 'if result' or 'if not result'.",
        )
    correction_cycles = 0
    for correction in [*branch.body, *branch.orelse]:
        require(
            isinstance(correction, ast.Expr) and drive_call(correction.value),
            correction,
            "Use one square drive inside each measurement-conditioned arm.",
        )
        line, waveform = correction.value.args
        require(
            isinstance(line, ast.Name) and line.id in ports, line, "Drive the declared drive line."
        )
        correction_cycles += waveform_cycles(
            waveform, bindings, square_only=True, arithmetic=True, clock=clock
        )
    if call(outcome.value, "readout", 2):
        cycles = readout_cycles(outcome.value, readouts, bindings, clock=clock) + correction_cycles
        return statements[:-tail_length], "readout", tail_length + len(branch.orelse), cycles
    require(
        allow_probe and is_acquire(outcome.value) and len(statements) > tail_length,
        outcome,
        "Use a readout or assign a probe and acquire its window inside a retained reset loop.",
    )
    tail_length += 1
    cycles = (
        probe_cycles(
            statements[-tail_length], outcome.value, readouts, bindings, reserved | {result}
        )
        + correction_cycles
    )
    return statements[:-tail_length], "acquire", tail_length, cycles


def terminal_measurement(statements, ports, readouts, bindings, reserved, inverter, clock):
    last = statements[-1] if statements else None
    if inverter is not None:
        require(
            readouts and isinstance(last, ast.If),
            last,
            "Use the declared bit reply in a terminal readout-conditioned drive.",
        )
    if not readouts:
        return statements, None, 0, 0
    if isinstance(last, ast.If):
        return conditioned_drive(
            statements, ports, readouts, bindings, reserved, inverter, clock=clock
        )
    if isinstance(last, ast.Expr) and is_acquire(last.value):
        require(len(statements) >= 2, last, "Assign a named probe before acquiring it.")
        cycles = probe_cycles(statements[-2], last.value, readouts, bindings, reserved)
        return statements[:-2], "acquire", 2, cycles
    return statements, None, 0, 0


def retained_reset(statements, ports, readouts, bindings, reserved, inverter):
    loop = statements[-1]
    require(
        inverter is None
        and len(statements) == 1
        and named(loop.target, "_")
        and not loop.orelse
        and call(loop.iter, "range", 1),
        loop,
        "Use one 'for _ in range(count)' reset loop after allocating the lines.",
    )
    count = bounded(loop.iter.args[0], 6, "retained measurement round count", minimum=2)
    require(
        len(loop.body) >= 2
        and isinstance(loop.body[-2], ast.If)
        and isinstance(loop.body[-1], ast.Expr)
        and synchronizes(loop.body[-1].value, ports, readouts),
        loop,
        "End each retained round with a conditioned drive and a final sync of both lines.",
    )
    body, measurement, measurement_events, measurement_cycles = conditioned_drive(
        loop.body[:-1], ports, readouts, bindings, reserved, None, allow_probe=True
    )
    require(
        not any(isinstance(stmt, ast.For) for stmt in body),
        loop,
        "Use one retained measurement loop without nested loops.",
    )
    driven, events, cycles, _ = sequence(body, ports, bindings, readouts)
    return (
        driven,
        measurement,
        count * (events + measurement_events + 1),
        count * (cycles + measurement_cycles),
    )


def bit_inverter(declaration):
    message = (
        "The browser supports one @pulse.classical(max_latency_ns=0) bit inverter "
        "with signature (bit: pulse.Bits) -> bool and body 'return not bit[0]'."
    )
    require(
        isinstance(declaration, ast.FunctionDef) and len(declaration.decorator_list) == 1,
        declaration,
        message,
    )
    decorator = declaration.decorator_list[0]
    args = declaration.args
    require(
        isinstance(decorator, ast.Call)
        and attribute(decorator.func, "pulse", "classical")
        and not decorator.args
        and len(decorator.keywords) == 1
        and decorator.keywords[0].arg == "max_latency_ns"
        and literal(decorator.keywords[0].value) == 0
        and not (
            args.posonlyargs
            or args.vararg
            or args.kwonlyargs
            or args.kwarg
            or args.defaults
            or declaration.type_params
        )
        and len(args.args) == 1
        and attribute(args.args[0].annotation, "pulse", "Bits")
        and named(declaration.returns, "bool"),
        declaration,
        message,
    )
    body = declaration.body[1:] if ast.get_docstring(declaration) is not None else declaration.body
    require(len(body) == 1 and isinstance(body[0], ast.Return), declaration, message)
    value = body[0].value
    require(
        isinstance(value, ast.UnaryOp)
        and isinstance(value.op, ast.Not)
        and isinstance(value.operand, ast.Subscript)
        and named(value.operand.value, args.args[0].arg)
        and isinstance(value.operand.slice, ast.Constant)
        and type(value.operand.slice.value) is int
        and value.operand.slice.value == 0,
        body[0],
        message,
    )
    symbol(declaration.name, declaration, RESERVED)
    return declaration.name


def kernel_option(keywords, name, accepts, message):
    node = keywords.get(name)
    if node is None:
        return None
    require(
        isinstance(node, ast.Constant) and (node.value is None or accepts(node.value)),
        node,
        message,
    )
    return node.value


def validate_kernel_settings(kernel):
    require(len(kernel.decorator_list) == 1, kernel, "Use one @pulse.kernel decorator.")
    decorator = kernel.decorator_list[0]
    if attribute(decorator, "pulse", "kernel"):
        return
    require(
        isinstance(decorator, ast.Call)
        and attribute(decorator.func, "pulse", "kernel")
        and not decorator.args,
        decorator,
        "Use @pulse.kernel with optional keyword arguments.",
    )
    keywords = {keyword.arg: keyword.value for keyword in decorator.keywords}
    require(
        len(keywords) == len(decorator.keywords)
        and not keywords.keys()
        - {"schedule", "unroll_threshold", "cache_size", "max_duration_cycles", "loop_exit"},
        decorator,
        "Use only schedule, unroll_threshold, cache_size, max_duration_cycles, and loop_exit "
        "as explicit kernel keywords.",
    )
    kernel_option(
        keywords,
        "schedule",
        lambda value: value in ("asap", "alap"),
        'Choose a literal kernel schedule of "asap", "alap", or None. '
        "RCP policies apply to whole-program compilation.",
    )
    unroll = kernel_option(
        keywords,
        "unroll_threshold",
        lambda value: type(value) is int and value >= 0,
        "Use a non-negative integer literal or None for unroll_threshold.",
    )
    kernel_option(
        keywords,
        "cache_size",
        lambda value: type(value) is int and value > 0,
        "Use a positive integer literal or None for cache_size.",
    )
    kernel_option(
        keywords,
        "max_duration_cycles",
        lambda value: type(value) is int and 0 < value < 2**53,
        "Use a positive integer literal below 2**53 or None for max_duration_cycles.",
    )
    loop_exit = kernel_option(
        keywords,
        "loop_exit",
        lambda value: value == "run_out",
        'Choose a literal loop_exit of "run_out" or None. The host policy is unavailable.',
    )
    require(
        loop_exit is None or unroll in (None, 0),
        keywords.get("unroll_threshold", decorator),
        'Use unroll_threshold=0 or None with loop_exit="run_out" to retain the loops.',
    )


def program(source, path):
    tree = ast.parse(source, filename=path)
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    require(
        len(body) >= 2
        and isinstance(body[0], ast.Import)
        and [(item.name, item.asname) for item in body[0].names] == [("cudaq_pulse", "pulse")]
        and isinstance(body[-1], ast.FunctionDef),
        tree,
        "Start with 'import cudaq_pulse as pulse', then define one pulse kernel.",
    )
    declarations = body[1:-1]
    inverter = (
        bit_inverter(declarations.pop())
        if declarations and isinstance(declarations[-1], ast.FunctionDef)
        else None
    )
    imported_names = set()
    for declaration in declarations:
        require(
            isinstance(declaration, ast.ImportFrom)
            and declaration.level == 0
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,127}", declaration.module or ""),
            declaration,
            (
                "Use 'from module import CONSTANT' for saved calibration files before the "
                "optional bit inverter and kernel."
            ),
        )
        root = declaration.module.split(".")[0]
        require(
            root != "cudaq_pulse" and root not in sys.stdlib_module_names,
            declaration,
            "Import calibration constants from a workspace module with a distinct name.",
        )
        for item in declaration.names:
            local_name = item.asname or item.name
            symbol(item.name, declaration, RESERVED)
            symbol(local_name, declaration, RESERVED | imported_names | {inverter})
            imported_names.add(local_name)
    require(
        len({item.module for item in declarations}) <= 8 and len(imported_names) <= 32,
        tree,
        "Use up to eight saved calibration modules and 32 imported constants.",
    )
    return tree, body[-1], inverter, declarations


def workspace_imports(source, path):
    try:
        _, _, _, imports = program(source, path)
        return json.dumps({"modules": list(dict.fromkeys(item.module for item in imports))})
    except SyntaxError as reason:
        return json.dumps({"error": f"Line {reason.lineno or 1}. {reason.msg}"})
    except ValueError as reason:
        return json.dumps({"error": str(reason)})


def calibration_module(name, path, source):
    module = types.ModuleType(name)
    module.__file__ = path
    try:
        tree = ast.parse(source, filename=path)
        body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
        for statement in body:
            require(
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name),
                statement,
                "Use numeric calibration assignments such as GAIN = 1.25.",
            )
            key = statement.targets[0].id
            symbol(key, statement, RESERVED | module.__dict__.keys())
            module.__dict__[key] = number(statement.value, {}, 1e12, "the calibration constant")
    except SyntaxError as reason:
        raise ValueError(f"{path}. Line {reason.lineno or 1}. {reason.msg}") from reason
    except ValueError as reason:
        raise ValueError(f"{path}. {reason}") from reason
    return module


@contextmanager
def staged_imports(imports, workspace):
    modules, constants = {}, {}
    for declaration in imports:
        name = declaration.module
        if name not in modules:
            require(
                name in workspace,
                declaration,
                f"Save the Python calibration module {name!r} in this workspace.",
            )
            require(
                name not in sys.modules,
                declaration,
                f"Choose a distinct name for the calibration module {name!r}.",
            )
            file = workspace[name]
            modules[name] = calibration_module(name, file["path"], file["source"])
        module = modules[name]
        for item in declaration.names:
            value = getattr(module, item.name, None)
            require(
                type(value) in (int, float),
                declaration,
                f"{module.__file__} must define {item.name!r}.",
            )
            constants[item.asname or item.name] = value
    sys.modules.update(modules)
    try:
        yield constants
    finally:
        for name in modules:
            del sys.modules[name]


def validate(tree, kernel, inverter, device, constants, supplied):
    symbol(kernel.name, kernel, RESERVED | {inverter} | constants.keys())
    validate_kernel_settings(kernel)
    early_exit = next(
        (node for node in ast.walk(kernel) if isinstance(node, (ast.Break, ast.Continue))), None
    )
    require(early_exit is None, early_exit, "Use the native Lab for loops with break or continue.")
    qudits, bindings, reserved = parameters(
        kernel, len(device["layout"]), inverter, constants, supplied
    )
    numbers = constants | bindings
    statements = kernel.body[1:] if ast.get_docstring(kernel) is not None else kernel.body
    ports, readouts, flux_ports, statements = line_allocations(
        statements, qudits, numbers, reserved, device
    )
    reserved = reserved | bindings.keys() | ports | readouts | flux_ports
    durations = dict.fromkeys(bindings, False)
    measurement_loop = bool(readouts and statements and isinstance(statements[-1], ast.For))
    if measurement_loop:
        driven, measurement, events, cycles = retained_reset(
            statements, ports, readouts, numbers, reserved, inverter
        )
    else:
        body, measurement, measurement_events, measurement_cycles = terminal_measurement(
            statements, ports, readouts, numbers, reserved, inverter, device["clock"]
        )
        driven, events, cycles, has_readout = sequence(
            body,
            ports,
            numbers,
            readouts,
            flux_ports=flux_ports,
            durations=durations,
            clock=device["clock"],
            reserved=reserved,
        )
        if measurement is None and has_readout:
            measurement = "readout"
        events += measurement_events
        cycles += measurement_cycles
    require(driven == ports | flux_ports and driven, kernel, "Add a drive on each declared line.")
    require(
        events <= 256 and cycles <= 65536,
        kernel,
        "Use at most 256 expanded operations and 65,536 cycles.",
    )
    return (
        bindings,
        measurement,
        measurement_loop,
        [name for name, used in durations.items() if used],
    )


def registered_reply(builder, namespace, inverter):
    if inverter is None:
        if builder.classical:
            raise ValueError("Use the native Lab for unregistered classical replies.")
        return {}
    if len(builder.classical) != 1:
        raise ValueError("The SDK recording must declare exactly one supported bit reply.")
    declaration = builder.classical[0]
    # Use the SDK's specialized callable name, including its instantiated bit width.
    if (
        declaration.implementation is not namespace[inverter].implementation
        or [arg.descriptor for arg in declaration.args] != ["bits:1"]
        or [result.descriptor for result in declaration.results] != ["bits:1"]
        or declaration.max_latency_ns != 0
    ):
        raise ValueError("The SDK recording does not match the registered one-bit inversion.")
    return {declaration.name: {"kind": "not_bit"}}


def capture(
    source,
    device_text=None,
    workspace_text=None,
    source_path="<Pulse Lab editor>",
    bindings_text=None,
    projection=None,
):
    try:
        device = browser_device(device_text, projection)
        tree, declaration, inverter, imports = program(source, source_path)
        workspace = json.loads(workspace_text) if workspace_text else {}
        supplied = json.loads(bindings_text) if bindings_text else {}
        import cudaq_pulse as pulse
        from cudaq_pulse.kernel._unroll import resolve_unroll_threshold
        from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
        from cudaq_pulse.kernel.ir_builder import Parameter

        # Emit the user's original code using CPython and the SDK's own recorder.
        namespace = {"__name__": "pulse_lab_editor", "__file__": source_path}
        name = declaration.name
        with staged_imports(imports, workspace) as constants:
            bindings, measurement, measurement_loop, durations = validate(
                tree, declaration, inverter, device, constants, supplied
            )
            exec(compile(tree, source_path, "exec"), namespace)
        handle = types.SimpleNamespace(fingerprint="pulse-lab-browser-transmons")
        qudits = tuple(
            pulse.Qudit(handle, physical, logical)
            for logical, physical in enumerate(device["layout"])
        )
        recorder = globals().get("source_recording_builder")
        if recorder is None:
            from pulselab.python_provenance import source_recording_builder as recorder
        builder = recorder(source_path)(name=name, clock_ghz=device["clock"])
        if flux := device.get("flux"):
            from cudaq_pulse.controller import CouplingLine

            # Give the SDK recorder its clock and line facts without constructing a native
            # controller.
            controller = types.SimpleNamespace(
                coupling_lines=(CouplingLine(**flux["line"]),),
                cycles_per_timestep=1,
                sample_rate_ghz=None,
                max_fine_delay_ns=0,
                alignment_tolerance_cycles=0,
                space_updates=False,
            )
            builder.machine = types.SimpleNamespace(controller=controller, _system=None)
        kernel = namespace[name]
        loop_exit = getattr(kernel, "loop_exit", None)
        builder.unroll_threshold = (
            0 if loop_exit is not None else resolve_unroll_threshold(kernel.unroll_threshold)
        )
        if loop_exit is not None:
            builder.loop_exit = loop_exit
        params = tuple(Parameter(param, index, "f64") for index, param in enumerate(bindings))
        _trace_kernel_with_builder(kernel.__wrapped__, builder, (*qudits, *params))
        words = builder.get_buffer()
        if builder.qudit_count != len(qudits) or not 0 < len(words) <= 16384:
            raise ValueError(
                "The browser recording must match the selected carriers and contain at most "
                "16,384 packed words."
            )
        return json.dumps(
            {
                "name": name,
                "schedule": kernel.schedule or "asap",
                "max_duration_cycles": kernel.max_duration_cycles,
                "parameters": bindings,
                "words": list(map(str, words)),
                "locations": builder.source_locations(),
                "device": device,
                "measurement": measurement,
                "measurement_loop": measurement_loop,
                "durations": durations,
                "handlers": registered_reply(builder, namespace, inverter),
            }
        )
    except SyntaxError as reason:
        return json.dumps({"error": f"Line {reason.lineno or 1}. {reason.msg}"})
    except Exception as reason:
        return json.dumps({"error": str(reason) or type(reason).__name__})
