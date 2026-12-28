# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lower a validated visual program to Pulse MLIR for the shared C ABI."""

from __future__ import annotations

import json
import math
from fractions import Fraction

from .gaussian_area import (
    GAUSSIAN_LEAKAGE_CROSSING,
    MAX_SOLVED_CYCLES,
    solve_measured_gaussian_area,
)
from .visual_program import FRAME_METHODS, SHAPES, constant, finite, transition_levels

LINE_TYPES = {
    "drive": "!pulse.drive_line",
    "broadcast_drive": "!pulse.drive_line",
    "readout": "!pulse.readout_line",
    "coupling": "!pulse.coupling_line",
    "move": "!pulse.move_line",
}
WAVE = "!pulse.waveform"
TONE = "!pulse.tone"
MEASUREMENT = "!pulse.measurement"
PROBE = "!pulse.probe"
QUDIT = "!pulse.qudit"
DURATION = "!pulse.duration"
DEFAULT_TRANSITION = (0, 1)
EXPLICIT_TONE_OPERATIONS = {*SHAPES[:-1], *FRAME_METHODS, "drive_waveform"}
GAUSSIAN_AREA_FRACTION = math.sqrt(math.tau) * math.erf(math.sqrt(2.0)) / 4.0


def broadcast_frequency(name, channel, options, clock):
    label = f"Broadcast drive {name}"
    system = options.get("control_system")
    controllers = system.get("controllers") if isinstance(system, dict) else None
    if (
        not isinstance(controllers, list)
        or len(controllers) != 1
        or not isinstance(controllers[0], dict)
    ):
        raise ValueError(f"{label} needs a captured target with one controller.")
    controller = controllers[0]
    limits = controller.get("limits", controller)
    lines = limits.get("drive_lines") if isinstance(limits, dict) else None
    if not isinstance(lines, list) or len(lines) != 1:
        raise ValueError(
            f"{label} needs exactly one physical drive line in the captured controller."
        )
    line = lines[0]
    carriers = line.get("qudits") if isinstance(line, dict) else None
    if (
        not isinstance(carriers, list)
        or any(type(carrier) is not int for carrier in carriers)
        or sorted(carriers) != channel["carriers"]
        or line.get("broadcast") is not True
        or (channel.get("line") and line.get("name") != channel["line"])
    ):
        name_hint = f" named {channel['line']}" if channel.get("line") else ""
        raise ValueError(
            f"{label} needs a captured broadcast line with carriers "
            f"{channel['carriers']}{name_hint}."
        )
    fields = {"qudits", "broadcast", "name", "frequency_hz", "max_concurrent_tones", "delay_ns"}
    if (
        line.get("delay_ns", 0) != 0
        or line.get("max_concurrent_tones", 1) != 1
        or any(value is not None and key not in fields for key, value in line.items())
    ):
        raise ValueError(
            f"{label} needs the Python or Rust compiler for captured line delays, "
            f"overrides, or tone limits."
        )
    if (
        controller.get("index", 0) != 0
        or controller.get("grid_cycles", 1) != 1
        or limits.get("cycles_per_timestep", 1) != 1
        or limits.get("instruction_cycles", 1) != 1
        or limits.get("min_idle_cycles", 0) != 0
        or limits.get("clock_skew_cycles", 0) != 0
        or any(
            limits.get(key) is not None
            and not math.isclose(
                finite(limits[key], "Captured clock or sample rate"), clock, rel_tol=1e-12
            )
            for key in ("clock_ghz", "sample_rate_ghz")
        )
        or any(
            controller.get(key) not in (None, [1, 1])
            for key in ("clock_ratio", "sample_rate", "samples_per_controller_cycle")
        )
        or controller.get("persistent_tone_state") is True
        or controller.get("max_program_duration_cycles") is not None
        or any(
            limits.get(key) is not None
            for key in (
                "waveform_memory_samples",
                "max_frequencies_per_line",
                "max_pulses",
                "max_slew_per_ns",
                "max_frequency_offset_hz",
            )
        )
        or limits.get("max_line_instructions")
    ):
        raise ValueError(
            f"{label} needs the Python or Rust compiler for captured controller timing or limits."
        )
    if line.get("frequency_hz") is not None and (
        options.get("own_carrier") is True or options.get("frequency_frame") == "shared_reference"
    ):
        raise ValueError(
            f"{label} needs absolute carrier frequencies for its explicit line frequency."
        )
    if options.get("own_carrier") is True:
        return 0.0
    frequencies = options.get("drive_frequencies_hz")
    members = [
        finite(
            frequencies[carrier]
            if isinstance(frequencies, list) and carrier < len(frequencies)
            else None,
            f"Captured drive frequency for carrier {carrier}",
        )
        for carrier in channel["carriers"]
    ]
    if line.get("frequency_hz") is not None:
        return finite(line["frequency_hz"], f"Frequency for {label}")
    if any(frequency != members[0] for frequency in members):
        raise ValueError(f"{label} needs a shared carrier frequency or an explicit line frequency.")
    return members[0]


class MlirSource:
    def __init__(self, program, options):
        self.program = program
        self.options = options
        clock = options.get("clock_ghz", 2.0)
        if type(clock) not in (int, float) or not math.isfinite(clock) or not 0 < clock <= 1000:
            raise ValueError(
                "Pulse MLIR lowering needs a positive clock rate of at most 1,000 GHz."
            )
        self.clock = round(1_000_000 / clock)
        self.clock_ghz = 1_000_000 / self.clock
        if not math.isclose(self.clock_ghz, clock, rel_tol=1e-12):
            raise ValueError(
                "The clock rate must correspond to an integral number of femtoseconds per cycle."
            )
        if not program.carriers:
            raise ValueError("Add a physical carrier before generating Pulse MLIR.")
        self.params = {
            name: data for name, data in program.parameters.items() if name in program.uses
        }
        self.motion = any(channel["kind"] == "move" for channel in program.channels.values())
        self.bounded_schedule = self.has_schedule_budget(program.operations)
        self.broadcast = next(
            (
                (name, channel)
                for name, channel in program.channels.items()
                if channel["kind"] == "broadcast_drive"
            ),
            None,
        )
        if self.broadcast:
            if len(program.channels) != 1:
                raise ValueError(
                    "Direct Pulse MLIR supports broadcast drive as the graph's only physical line."
                )
            name, channel = self.broadcast
            self.broadcast_hz = broadcast_frequency(name, channel, options, self.clock_ghz)
        self.allocated = (
            bool(self.broadcast)
            or self.motion
            or self.bounded_schedule
            or self.needs_allocated_entry(program.operations)
        )
        if self.allocated and any(data["type"] != "float" for data in self.params.values()):
            raise ValueError(
                "Direct Pulse MLIR with preallocated carriers needs floating-point parameters."
            )
        self.entry = "main" if self.allocated else program.name
        self.qudits = {
            carrier: f"%carrier_{index}" for index, carrier in enumerate(program.carriers)
        }
        self.arguments = {name: f"%parameter_{index}" for index, name in enumerate(self.params)}
        self.lines = []
        self.depth = 2
        self.source_map = {}
        self.observations = {name: index for index, name in enumerate(program.observations)}
        self.tone_indices = {}
        self.transition_choices = {}
        self.collect_transitions(program.operations)
        self.counter = 0

    def collect_transitions(self, operations):
        for row in operations:
            if row["kind"] in EXPLICIT_TONE_OPERATIONS and "transition" in row:
                choices = self.transition_choices.setdefault(row["channel"], {})
                choices[tuple(row["transition"])] = None
            for region in ("body", "else_body", "_body"):
                self.collect_transitions(row.get(region, []))

    def has_schedule_budget(self, operations):
        # The generic entry loader strips max_duration_cycles before scheduling.
        return any(
            (row["kind"] == "schedule_region" and row.get("max_duration_cycles"))
            or any(
                self.has_schedule_budget(row.get(region, []))
                for region in ("body", "else_body", "_body")
            )
            for row in operations
        )

    def needs_allocated_entry(self, operations):
        for row in operations:
            if row["kind"] == "gaussian_area" and constant(row["area_rad"]) is None:
                carrier = self.program.channels[row["channel"]]["carrier"]
                area_drives = self.options.get("area_drives", {})
                drive = area_drives.get(str(carrier)) if isinstance(area_drives, dict) else None
                if isinstance(drive, dict) and "response_curve" in drive:
                    raise ValueError(
                        "A measured Rabi response requires a rotation known while compiling."
                    )
                if row["mode"] == "ceiling" or (
                    row["mode"] == "automatic"
                    and isinstance(drive, dict)
                    and drive.get("peak_amplitude") is not None
                ):
                    return True
            if any(
                self.needs_allocated_entry(row.get(region, []))
                for region in ("body", "else_body", "_body")
            ):
                return True
        return False

    def line(self, statement):
        self.lines.append("  " * self.depth + statement)

    def fresh(self):
        self.counter += 1
        return f"%lab_v{self.counter}"

    def value(self, expression):
        name = self.fresh()
        self.line(f"{name} = {expression}")
        return name

    def scalar(self, value):
        if isinstance(value, str):
            argument = self.arguments[value]
            if self.params[value]["type"] == "integer":
                return self.value(f"arith.sitofp {argument} : i64 to f64")
            return argument
        if not isinstance(value, dict):
            return self.value(f"arith.constant {float(value):.17e} : f64")
        known = constant(value)
        if known is not None:
            return self.scalar(known)
        op = value["op"]
        if op == "neg":
            return self.value(f"arith.negf {self.scalar(value['value'])} : f64")
        left = self.scalar(value["left"])
        right = self.scalar(value["right"])
        operator = {"+": "addf", "-": "subf", "*": "mulf", "/": "divf"}[op]
        return self.value(f"arith.{operator} {left}, {right} : f64")

    def integer(self, value, bits=64):
        return self.value(f"arith.constant {value} : i{bits}")

    def integer_operand(self, value):
        known = constant(value)
        if known is not None:
            if int(known) != known or not -(2**63) <= known < 2**63:
                raise ValueError("Use a signed integer number of cycles.")
            return self.integer(int(known))
        if isinstance(value, str) and self.params[value]["type"] == "integer":
            return self.arguments[value]
        if isinstance(value, dict):
            op = value["op"]
            if op == "neg":
                return self.value(
                    f"arith.subi {self.integer(0)}, {self.integer_operand(value['value'])} : i64"
                )
            if op in ("+", "-", "*"):
                left = self.integer_operand(value["left"])
                right = self.integer_operand(value["right"])
                instruction = {"+": "addi", "-": "subi", "*": "muli"}[op]
                return self.value(f"arith.{instruction} {left}, {right} : i64")
        raise ValueError(
            "Acquisition offsets need an integer-cycle value or integer parameter expression."
        )

    def ticks(self, ns):
        known = constant(ns)
        if known is not None:
            time = math.floor(known * self.clock_ghz + 0.5)
            if not 0 < time < 2**63:
                raise ValueError(
                    "Duration must occupy at least one cycle and fit in a signed 64-bit integer."
                )
            return self.integer(time)
        duration = self.scalar(ns)
        clock = self.scalar(self.clock_ghz)
        half = self.scalar(0.5)
        scaled = self.value(f"arith.mulf {duration}, {clock} : f64")
        rounded = self.value(f"arith.addf {scaled}, {half} : f64")
        return self.value(f"arith.fptosi {rounded} : f64 to i64")

    def clock_scalar(self, ns):
        known = constant(ns)
        if known is not None:
            return self.scalar(known * self.clock_ghz)
        amount = self.scalar(ns)
        clock = self.scalar(self.clock_ghz)
        return self.value(f"arith.mulf {amount}, {clock} : f64")

    def gaussian_square_edge(self, row):
        duration = math.floor(constant(row["duration_ns"]) * self.clock_ghz + 0.5)
        width = math.floor(constant(row["width_ns"]) * self.clock_ghz + 0.5)
        edges = duration - width
        if edges < 2 or edges % 2:
            raise ValueError(
                "Gaussian-square rise and fall must occupy equal positive numbers of "
                "controller cycles."
            )
        return self.integer(edges // 2)

    def waveform(self, shape, row):
        if shape == "samples":
            samples = ", ".join(f"{float(sample):.17e}" for sample in row["samples"])
            rate = row.get("sample_rate_ghz")
            rate_attr = ""
            if rate:
                ratio = Fraction(str(rate)) * Fraction(self.clock, 1_000_000)
                if not all(0 < part < 2**63 for part in (ratio.numerator, ratio.denominator)):
                    raise ValueError(
                        "The sample rate cannot be represented as a controller-clock ratio."
                    )
                if (len(row["samples"]) * ratio.denominator) % ratio.numerator:
                    raise ValueError("The samples must span a whole number of controller cycles.")
                rate_attr = f" {{rate = array<i64: {ratio.numerator}, {ratio.denominator}>}}"
            return self.value(f"pulse.custom_samples [{samples}]{rate_attr} : {WAVE}")
        values = [self.ticks(row["duration_ns"]), self.scalar(row["amplitude"])]
        types = ["i64", "f64"]
        fields = {
            "square": [("f64", lambda: self.scalar(0))],
            "cosine": [],
            "gaussian": [("f64", lambda: self.clock_scalar(row["sigma_ns"]))],
            "tanh_ramp": [("f64", lambda: self.clock_scalar(row["sigma_ns"]))],
            "drag": [
                ("f64", lambda: self.clock_scalar(row["sigma_ns"])),
                ("f64", lambda: self.clock_scalar(row["beta_ns"])),
            ],
            "gaussian_square": [
                ("f64", lambda: self.clock_scalar(row["sigma_ns"])),
                ("i64", lambda: self.gaussian_square_edge(row)),
            ],
        }
        for typ, produce in fields[shape]:
            types.append(typ)
            values.append(produce())
        return self.value(f"pulse.{shape} {', '.join(values)} : {', '.join(types)} -> {WAVE}")

    def gaussian_area(self, row, lanes):
        channel = self.program.channels[row["channel"]]
        calibrated = self.options.get("area_drives", {})
        drive = calibrated.get(str(channel["carrier"])) if isinstance(calibrated, dict) else None
        if channel.get("line") or not isinstance(drive, dict):
            raise ValueError("Attach a calibrated Rabi response to this default drive.")
        mode = row["mode"]
        area = row["area_rad"]
        literal = constant(area)
        if "response_curve" in drive:
            duration = constant(row["duration_ns"]) if mode == "duration" else None
            cycles, peak = solve_measured_gaussian_area(
                mode,
                duration,
                row.get("peak_ceiling"),
                drive,
                literal,
                self.clock_ghz,
            )
            ticks, amplitude, sigma = (
                self.integer(cycles),
                self.scalar(peak),
                self.scalar(cycles / 4.0),
            )
            wave = self.value(
                f"pulse.gaussian {ticks}, {amplitude}, {sigma} : i64, f64, f64 -> {WAVE}"
            )
            self.drive_waveform(row, wave, lanes)
            return
        rate = finite(drive.get("rate_rad_per_ns"), "Calibrated Rabi rate")
        if rate == 0:
            raise ValueError("The calibrated Rabi rate must be nonzero.")
        per_cycle = rate * GAUSSIAN_AREA_FRACTION / self.clock_ghz
        if not per_cycle or not math.isfinite(1.0 / per_cycle):
            raise ValueError("The calibrated Gaussian area coefficient must be finite and nonzero.")
        cap = None
        if mode == "duration":
            duration = constant(row["duration_ns"]) * self.clock_ghz
            minimum = round(duration)
            if minimum < 1 or abs(duration - minimum) > 1e-9:
                raise ValueError("A fixed-area Gaussian needs a positive whole-cycle duration.")
        else:
            minimum = 1
            if mode == "ceiling":
                cap = row["peak_ceiling"]
            else:
                cap = drive.get("peak_amplitude")
                alpha = drive.get("anharmonicity_hz")
                if alpha is not None:
                    alpha = finite(alpha, "Calibrated anharmonicity")
                if alpha:
                    detuning = math.tau * abs(alpha) * 1e-9
                    minimum = max(
                        1, math.ceil(GAUSSIAN_LEAKAGE_CROSSING / detuning * self.clock_ghz - 1e-9)
                    )
                elif cap is None:
                    raise ValueError(
                        "Automatic Gaussian length needs calibrated anharmonicity or a "
                        "controller amplitude limit."
                    )
        if cap is not None:
            cap = finite(cap, "Peak amplitude ceiling")
            if cap <= 0:
                raise ValueError("The peak amplitude ceiling must be positive.")
            response_limit = abs(per_cycle) * cap
            if not response_limit or not math.isfinite(1.0 / response_limit):
                raise ValueError(
                    "The calibrated rotation per cycle under the ceiling must be finite and "
                    "nonzero."
                )
        if (mode != "duration" and minimum > MAX_SOLVED_CYCLES) or minimum >= 2**63:
            raise ValueError("The rotation needs more than 4,194,304 controller cycles.")

        if cap is not None and literal is None:
            angle = self.scalar(area)
            ticks, cycles = self.variable_area_cycles(angle, response_limit, minimum)
            sigma = self.value(f"arith.mulf {cycles}, {self.scalar(0.25)} : f64")
            response = self.value(f"arith.mulf {cycles}, {self.scalar(per_cycle)} : f64")
            amplitude = self.value(f"arith.divf {angle}, {response} : f64")
        else:
            required = abs(literal) / response_limit if cap is not None else minimum
            if mode != "duration" and required > MAX_SOLVED_CYCLES:
                raise ValueError("The rotation needs more than 4,194,304 controller cycles.")
            cycles = max(minimum, math.ceil(required))
            ticks, sigma = self.integer(cycles), self.scalar(cycles / 4.0)
            response = per_cycle * cycles
            if literal is None:
                amplitude = self.value(
                    f"arith.mulf {self.scalar(area)}, {self.scalar(1.0 / response)} : f64"
                )
            else:
                solved = literal / response
                amplitude = self.scalar(max(-cap, min(cap, solved)) if cap is not None else solved)
        wave = self.value(f"pulse.gaussian {ticks}, {amplitude}, {sigma} : i64, f64, f64 -> {WAVE}")
        self.drive_waveform(row, wave, lanes)

    def variable_area_cycles(self, value, response, minimum):
        negative = self.value(f"arith.negf {value} : f64")
        magnitude = self.value(f"arith.maximumf {value}, {negative} : f64")
        scaled = self.value(f"arith.mulf {magnitude}, {self.scalar(1.0 / response)} : f64")
        needed = self.value(f"arith.maximumf {scaled}, {self.scalar(minimum)} : f64")
        within_limit = self.value(
            f"arith.cmpf ole, {needed}, {self.scalar(MAX_SOLVED_CYCLES)} : f64"
        )
        bounded = self.value(f"arith.select {within_limit}, {needed}, {self.scalar(0)} : f64")
        truncated = self.value(f"arith.fptosi {bounded} : f64 to i64")
        floor = self.value(f"arith.sitofp {truncated} : i64 to f64")
        extra = self.value(f"arith.cmpf ogt, {bounded}, {floor} : f64")
        one_or_zero = self.value(f"arith.extui {extra} : i1 to i64")
        rounded = self.value(f"arith.addi {truncated}, {one_or_zero} : i64")
        return rounded, self.value(f"arith.sitofp {rounded} : i64 to f64")

    def combine(self, row, operands):
        action = row["action"]
        left = operands[row["left"]]
        if action == "scale":
            real = self.scalar(row["gain"])
            if constant(row["gain_q"]) == 0:
                return self.value(f"pulse.scale {left}, {real} : {WAVE}, f64 -> {WAVE}")
            imaginary = self.scalar(row["gain_q"])
            gain = self.value(f"complex.create {real}, {imaginary} : complex<f64>")
            return self.value(f"pulse.scale {left}, {gain} : {WAVE}, complex<f64> -> {WAVE}")
        if action in ("negate", "derivative"):
            name = "neg" if action == "negate" else action
            return self.value(f"pulse.{name} {left} : {WAVE}")
        name = {"add": "add", "subtract": "sub", "multiply": "mul"}[action]
        return self.value(f"pulse.{name} {left}, {operands[row['right']]} : {WAVE}")

    def line_type(self, name):
        return LINE_TYPES[self.program.channels[name]["kind"]]

    def sync(self, names, lanes):
        if len(names) < 2:
            return
        group = self.fresh()
        inputs = ", ".join(lanes[name][0] for name in names)
        types = ", ".join(self.line_type(name) for name in names)
        self.line(f"{group}:{len(names)} = pulse.sync {inputs} : {types} -> {types}")
        for index, name in enumerate(names):
            lanes[name] = (f"{group}#{index}", *lanes[name][1:])

    def tone_index(self, row):
        if row["kind"] in EXPLICIT_TONE_OPERATIONS and "transition" in row:
            return self.tone_indices[row["channel"]][tuple(row["transition"])]
        return 1

    def change_tone(self, row, lanes):
        name = row["channel"]
        lane = list(lanes[name])
        index = self.tone_index(row)
        val = row["hz"] if "hz" in row else row["radians"]
        operation = FRAME_METHODS[row["kind"]]
        lane[index] = self.value(
            f"pulse.{operation} {lane[index]}, {self.scalar(val)} : {TONE}, f64 -> {TONE}"
        )
        lanes[name] = tuple(lane)

    def drive_waveform(self, row, wave, lanes):
        name = row["channel"]
        lane = list(lanes[name])
        line = lane[0]
        typ = self.line_type(name)
        if typ == LINE_TYPES["coupling"]:
            lane[0] = self.value(f"pulse.drive_baseband {line}, {wave} : {typ}, {WAVE} -> {typ}")
        else:
            index = self.tone_index(row)
            updated, next_tone = self.fresh(), self.fresh()
            self.line(
                f"{updated}, {next_tone} = pulse.drive {line}, {wave}, {lane[index]} : "
                f"{typ}, {WAVE}, {TONE} -> {typ}, {TONE}"
            )
            lane[0], lane[index] = updated, next_tone
        lanes[name] = tuple(lane)

    def wait(self, row, lanes):
        name = row["channel"]
        line, *tones = lanes[name]
        length = self.ticks(row["duration_ns"])
        time = self.value(f"pulse.duration_from_int {length} : (i64) -> {DURATION}")
        typ = self.line_type(name)
        limits = ""
        if constant(row["duration_ns"]) is None:
            limits = " {pulse.variable_wait, pulse.min_cycles = 1 : i64}"
        updated = self.value(f"pulse.wait {line}, {time}{limits} : ({typ}, {DURATION}) -> {typ}")
        lanes[name] = (updated, *tones)

    def move(self, row, lanes):
        name = row["channel"]
        (line,) = lanes[name]
        duration = self.value(
            f"pulse.duration_from_int {self.ticks(row['duration_ns'])} : (i64) -> {DURATION}"
        )
        moves = row["moves"]
        carriers = ", ".join(self.qudits[entry["carrier"]] for entry in moves)
        sources = ", ".join(str(entry["from"]) for entry in moves)
        destinations = ", ".join(str(entry["to"]) for entry in moves)
        typ = self.line_type(name)
        types = ", ".join((typ, DURATION, *[QUDIT] * len(moves)))
        updated = self.value(
            f"pulse.move {line}, {duration}, {carriers} "
            f"{{from_sites = array<i64: {sources}>, to_sites = array<i64: {destinations}>}} "
            f": ({types}) -> {typ}"
        )
        lanes[name] = (updated,)

    def calibration(self, channel_name, gate):
        channel = self.program.channels[channel_name]
        carrier = channel["carrier"]
        tones = self.options.get("line_tones")
        if isinstance(tones, list):
            matching = [
                line
                for line in tones
                if isinstance(line, dict)
                and line.get("qudit") == carrier
                and line.get("is_readout") == (channel["kind"] == "readout")
            ]
            if len(matching) > 1 or any(
                line.get("default_transition") != [0, 1] for line in matching
            ):
                raise ValueError(f"Channel {channel_name} needs a captured default 0→1 tone.")
        rows = self.options.get("gate_calibrations")
        if not isinstance(rows, list):
            raise ValueError(
                f"Attach a target profile with resolved {gate} calibration for carrier {carrier}."
            )
        pulses = [
            row.get("pulse")
            for row in rows
            if isinstance(row, dict)
            and row.get("qudit") == carrier
            and row.get("gate") == gate.lower()
            and row.get("transition") == [0, 1]
        ]
        if len(pulses) != 1 or not isinstance(pulses[0], dict):
            raise ValueError(
                f"Choose one captured {gate} calibration for carrier {carrier}, transition 0→1."
            )
        return pulses[0]

    def calibrated_drive(self, row, lanes):
        name = row["channel"]
        pulse = self.calibration(name, row["gate"])
        phase = finite(pulse.get("phase_rad"), "Calibrated phase")
        if pulse.get("shape") == "virtual_z":
            line, tone, *alternates = lanes[name]
            next_tone = self.value(
                f"pulse.shift_phase {tone}, {self.scalar(phase)} : {TONE}, f64 -> {TONE}"
            )
            lanes[name] = (line, next_tone, *alternates)
            return
        if pulse.get("shape") != "drag":
            raise ValueError(
                "A captured drive gate needs a DRAG envelope or a virtual phase shift."
            )
        duration = finite(pulse.get("duration_ns"), "Calibrated duration")
        wave = self.waveform(
            "drag",
            {
                "duration_ns": duration,
                **{
                    key: finite(pulse.get(key), f"Calibrated {key}")
                    for key in ("amplitude", "sigma_ns", "beta_ns")
                },
            },
        )
        rotation = pulse.get("phase_rotation")
        if phase or rotation is not None:
            if rotation is None:
                rotation = [math.cos(phase), math.sin(phase)]
            if not isinstance(rotation, list) or len(rotation) != 2:
                raise ValueError("A captured phase rotation needs real and imaginary coefficients.")
            real, imaginary = (
                self.scalar(finite(value, "Phase rotation coefficient")) for value in rotation
            )
            factor = self.value(
                f"pulse.square {self.ticks(duration)}, {real}, {imaginary} : i64, f64, f64 "
                f"-> {WAVE}"
            )
            wave = self.value(f"pulse.mul {wave}, {factor} : {WAVE}")
        self.drive_waveform(row, wave, lanes)

    def calibrated_readout(self, name):
        pulse = self.calibration(name, "readout")
        if pulse.get("shape") != "readout":
            raise ValueError("The captured readout must have a resolved envelope.")
        duration = finite(pulse.get("duration_ns"), "Calibrated readout duration")
        amplitude = pulse.get("amplitude")
        amplitude = 1 if amplitude is None else finite(amplitude, "Calibrated readout amplitude")
        sigma = finite(pulse.get("sigma_ns", 0), "Calibrated readout sigma")
        if sigma < 0:
            raise ValueError("Calibrated readout sigma must be nonnegative.")
        if sigma == 0:
            return self.waveform("square", {"duration_ns": duration, "amplitude": amplitude})
        return self.waveform(
            "gaussian_square",
            {
                "duration_ns": duration,
                "amplitude": amplitude,
                "sigma_ns": sigma,
                "width_ns": max(duration - 4 * sigma, 0),
            },
        )

    def readout(self, row, lanes, values):
        name = row["channel"]
        if row.get("waveform"):
            waveform = values[row["waveform"]]
        elif row["kind"] == "measure":
            waveform = self.calibrated_readout(name)
        else:
            raise ValueError("Select an explicit probe envelope for the direct Pulse MLIR routine.")
        line, tone = lanes[name]
        updated, next_tone, outcome = self.fresh(), self.fresh(), self.fresh()
        typ = self.line_type(name)
        op, flavor, result = (
            ("probe", "", PROBE) if row["kind"] == "probe" else ("readout", ", iq", MEASUREMENT)
        )
        self.line(
            f"{updated}, {next_tone}, {outcome} = pulse.{op} {line}, {waveform}, {tone}{flavor}"
            f" : {typ}, {WAVE}, {TONE} -> {typ}, {TONE}, {result}"
        )
        lanes[name] = (updated, next_tone)
        values[row["result"]] = outcome

    def acquire(self, row, values):
        weights = values[row["weights"]]
        if row.get("weights_q"):
            quadrature = values[row["weights_q"]]
            zero, one = self.scalar(0), self.scalar(1)
            imag = self.value(f"complex.create {zero}, {one} : complex<f64>")
            shifted = self.value(
                f"pulse.scale {quadrature}, {imag} : {WAVE}, complex<f64> -> {WAVE}"
            )
            weights = self.value(f"pulse.add {weights}, {shifted} : {WAVE}")
        offset = self.integer_operand(row["offset_cycles"])
        levels = ", ".join(
            self.scalar(coefficient) for level in row["levels"] for coefficient in level
        )
        values[row["result"]] = self.value(
            f"pulse.acquire {values[row['probe']]}, {offset}, {weights}, "
            f"levels({levels}) : i64 -> {MEASUREMENT}"
        )

    def expectation(self, row, lanes):
        carrier = row["carrier"]
        names = [
            name
            for name, channel in self.program.channels.items()
            if channel.get("carrier") == carrier
        ]
        if not names:
            raise ValueError("Add a drive or readout channel for this carrier's expectation time.")
        number = self.observations[row["metric"]]
        label = json.dumps(f"{row['metric']}__{number}", ensure_ascii=True)
        operands = ", ".join(lanes[name][0] for name in names)
        types = ", ".join(self.line_type(name) for name in names)
        outputs = [self.fresh() for _ in names]
        self.line(
            f"{', '.join(outputs)} = simulation.expectation {operands} "
            f"{{number = {number} : i64, operator_name = {label}}} : {types} -> {types}"
        )
        for name, output in zip(names, outputs, strict=True):
            lanes[name] = (output, *lanes[name][1:])

    def boolean(self, expression, values):
        operator, argument = next(iter(expression.items()))
        if operator == "measurement":
            return self.value(f"pulse.is_set {values[argument]} : {MEASUREMENT} -> i1")
        if operator == "not":
            operand = self.boolean(argument, values)
            return self.value(f"arith.xori {operand}, {self.integer(1, 1)} : i1")
        first, *following = argument
        combined = self.boolean(first, values)
        name = "andi" if operator == "all" else "ori"
        for element in following:
            right = self.boolean(element, values)
            combined = self.value(f"arith.{name} {combined}, {right} : i1")
        return combined

    def lane_values(self, names, lanes):
        return [
            (value, self.line_type(name) if index == 0 else TONE)
            for name in names
            for index, value in enumerate(lanes[name])
        ]

    def yield_lanes(self, names, lanes, carried=None, terminator="scf.yield"):
        items = self.lane_values(names, lanes)
        if carried is not None:
            items.append((carried, MEASUREMENT))
        if items:
            values, types = zip(*items, strict=False)
            self.line(f"{terminator} {', '.join(values)} : {', '.join(types)}")
        elif terminator == "pulse.yield":
            self.line(terminator)

    def replace_lanes(self, names, lanes, outputs):
        values = iter(outputs)
        for name in names:
            lanes[name] = tuple(next(values) for _ in lanes[name])

    def branch(self, row, lanes, values):
        if row["kind"] == "conditional_logic":
            expression = row["expression"]
        else:
            expression = {"measurement": row["condition"]}
            if row["negate"]:
                expression = {"not": expression}
        condition = self.boolean(expression, values)
        names = self.program.touched_channels(row["body"] + row["else_body"])
        types = ", ".join(typ for _, typ in self.lane_values(names, lanes))
        if names:
            result = self.fresh()
            count = len(self.lane_values(names, lanes))
            self.line(f"{result}:{count} = scf.if {condition} -> ({types}) {{")
        else:
            self.line(f"scf.if {condition} {{")
        for index, region in enumerate((row["body"], row["else_body"])):
            if index:
                self.line("} else {")
            arm = dict(lanes)
            self.depth += 1
            self.region(region, arm, dict(values))
            self.yield_lanes(names, arm)
            self.depth -= 1
        self.line("}")
        if names:
            self.replace_lanes(names, lanes, (f"{result}#{i}" for i in range(count)))

    def repeat(self, row, lanes, values):
        carry = row.get("carry")
        body = row["body"]
        periods = [op for op in body if op["kind"] == "round_period"]
        if len(periods) > 1 or periods and constant(periods[0]["duration_ns"]) is None:
            raise ValueError("A direct Pulse MLIR repeat takes one fixed round period.")
        period = ""
        if periods:
            duration = math.floor(constant(periods[0]["duration_ns"]) * self.clock_ghz + 0.5)
            if not 0 < duration < 2**63:
                raise ValueError("Round period must occupy at least one controller cycle.")
            period = f" {{pulse.period_cycles = {duration} : i64}}"
            body = [op for op in body if op["kind"] != "round_period"]
        names = self.program.touched_channels(body)
        items = self.lane_values(names, lanes)
        lane_count = len(items)
        if carry:
            # The validated loop runs at least once and overwrites this unread seed.
            items.append((self.value(f"ub.poison : {MEASUREMENT}"), MEASUREMENT))
        cross = [self.fresh() for _ in items]
        index = self.fresh()
        start = self.value("arith.constant 0 : index")
        limit = self.value(f"arith.constant {row['count']} : index")
        step = self.value("arith.constant 1 : index")
        loop = f"scf.for {index} = {start} to {limit} step {step}"
        local = dict(lanes)
        if items:
            result = self.fresh()
            inputs = ", ".join(
                f"{argument} = {value}" for argument, (value, _) in zip(cross, items, strict=True)
            )
            types = ", ".join(typ for _, typ in items)
            loop = f"{result}:{len(items)} = {loop} iter_args({inputs}) -> ({types})"
            self.replace_lanes(names, local, cross)
        self.line(f"{loop} {{")
        self.depth += 1
        local_values = dict(values)
        self.region(body, local, local_values)
        self.yield_lanes(names, local, local_values[carry] if carry else None)
        self.depth -= 1
        self.line("}" + period)
        if items:
            self.replace_lanes(names, lanes, (f"{result}#{i}" for i in range(lane_count)))
        if carry:
            values[row["result"]] = f"{result}#{lane_count}"

    def schedule_region(self, row, lanes):
        body = row["body"]
        names = self.program.touched_channels(body)
        ports = self.lane_values(names, lanes)
        inputs = ", ".join(value for value, _ in ports)
        types = ", ".join(kind for _, kind in ports)
        maximum = row.get("max_duration_cycles")
        budget = f" {{max_duration_cycles = {maximum} : i64}}" if maximum else ""
        result = self.fresh() if ports else None
        assignment = f"{result}:{len(ports)} = " if ports else ""
        self.line(
            f"{assignment}pulse.schedule_block {row['policy']} ({inputs}) "
            f"<{{callee = {json.dumps(row['id'])}}}>{budget} : ({types}) -> ({types}) {{"
        )
        self.depth += 1
        local_lanes = dict(lanes)
        if ports:
            arguments = [self.fresh() for _ in ports]
            params = ", ".join(
                f"{argument}: {kind}" for argument, (_, kind) in zip(arguments, ports, strict=True)
            )
            self.line(f"^bb0({params}):")
            self.depth += 1
            self.replace_lanes(names, local_lanes, arguments)
        self.region(body, local_lanes, {})
        self.yield_lanes(names, local_lanes, terminator="pulse.yield")
        self.depth -= 2 if ports else 1
        self.line("}")
        if ports:
            self.replace_lanes(names, lanes, (f"{result}#{i}" for i in range(len(ports))))

    def region(self, operations, lanes, values):
        for row in operations:
            start_line = len(self.lines) + 1
            self.line(f"// Pulse Lab: {row['id']}")
            try:
                self.operation(row, lanes, values)
            except ValueError as exc:
                raise ValueError(f"{row['id']} ({row['kind']}): {exc}") from exc
            self.source_map[row["id"]] = {"start_line": start_line, "end_line": len(self.lines)}

    def operation(self, row, lanes, values):
        kind = row["kind"]
        if (
            row.get("transition") is not None
            and kind not in EXPLICIT_TONE_OPERATIONS
            and (kind != "calibrated_gate" or row["transition"] != [0, 1])
        ):
            raise ValueError(
                "Use a Python or Rust lowering for an explicitly selected transition tone."
            )
        if kind in SHAPES[:-1]:
            self.drive_waveform(row, self.waveform(kind, row), lanes)
        elif kind == "calibrated_gate":
            self.calibrated_drive(row, lanes)
        elif kind == "gaussian_area":
            self.gaussian_area(row, lanes)
        elif kind == "drive_waveform":
            self.drive_waveform(row, values[row["waveform"]], lanes)
        elif kind == "waveform":
            values[row["result"]] = self.waveform(row["shape"], row)
        elif kind == "waveform_math":
            values[row["result"]] = self.combine(row, values)
        elif kind in FRAME_METHODS:
            self.change_tone(row, lanes)
        elif kind == "wait":
            self.wait(row, lanes)
        elif kind == "move":
            self.move(row, lanes)
        elif kind in ("measure", "probe"):
            self.readout(row, lanes, values)
        elif kind == "acquire":
            self.acquire(row, values)
        elif kind == "expectation":
            self.expectation(row, lanes)
        elif kind == "sync":
            self.sync(row["channels"], lanes)
        elif kind in ("sequence", "parallel"):
            if kind == "parallel":
                self.sync(row["channels"], lanes)
            self.region(row["body"], lanes, values)
            if kind == "parallel":
                self.sync(row["channels"], lanes)
        elif kind == "include":
            local = {}
            self.region(row["_body"], lanes, local)
            values.update(
                {name: local[reference] for name, reference in row["_output_bindings"].items()}
            )
        elif kind in ("conditional", "conditional_logic"):
            self.branch(row, lanes, values)
        elif kind == "repeat":
            self.repeat(row, lanes, values)
        elif kind == "schedule_region":
            self.schedule_region(row, lanes)
        else:
            raise ValueError("Choose a Python or Rust lowering for this operation.")

    def transition_frequency(self, name, carrier, levels, captured):
        derived = self.options.get("derived_numeric")
        numeric = derived.get("line_tones") if isinstance(derived, dict) else None
        derived_tones = (
            [
                tone
                for tone in numeric
                if isinstance(tone, dict)
                and tone.get("qudit") == carrier
                and tone.get("is_readout") is False
            ]
            if isinstance(numeric, list)
            else []
        )
        tones = captured.get("tones")
        candidates = [*(tones if isinstance(tones, list) else []), *derived_tones]
        for tone in candidates:
            if (
                isinstance(tone, dict)
                and tone.get("transition") == list(levels)
                and tone.get("frequency_hz") is not None
            ):
                return finite(
                    tone["frequency_hz"], f"Frequency for {name} transition {levels[0]}→{levels[1]}"
                )
        raise ValueError(
            f"Attach a target profile with a resolved tone for {name} transition "
            f"{levels[0]}→{levels[1]}."
        )

    def channel(self, name, channel):
        kind = channel["kind"]
        if kind == "move":
            return (
                self.value(
                    f"pulse.get_move_line {{line = {channel['index']} : i64}} : {LINE_TYPES[kind]}"
                ),
            )
        if (channel.get("line") and kind != "broadcast_drive") or kind not in LINE_TYPES:
            raise ValueError(
                f"Channel {name}: choose an unnamed drive, readout, or coupling line for "
                f"direct Pulse MLIR."
            )
        carrier_ids = channel.get("carriers", [channel.get("carrier")])
        inputs = ", ".join(self.qudits[index] for index in carrier_ids)
        types = ", ".join(QUDIT for _ in carrier_ids)
        typ = LINE_TYPES[kind]
        if kind == "coupling":
            return (self.value(f"pulse.get_coupling_line {inputs} : ({types}) -> {typ}"),)
        line, tone = self.fresh(), self.fresh()
        if kind == "broadcast_drive":
            self.line(
                f"{line}, {tone} = pulse.get_drive_line {inputs} "
                f"{{frequency_hz = {self.broadcast_hz:.17e} : f64}} : ({types}) -> ({typ}, {TONE})"
            )
            return line, tone
        frequencies = self.options.get(f"{kind}_frequencies_hz")
        if frequencies is None and (self.motion or self.bounded_schedule):
            frequencies = self.options.get("motion_frequencies", {}).get(kind)
        carrier = channel["carrier"]
        attrs = []
        if isinstance(frequencies, list) and carrier < len(frequencies):
            value = frequencies[carrier]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Channel {name}: native frequency must be finite.")
            attrs.append(f"frequency_hz = {float(value):.17e} : f64")
        elif self.motion or self.bounded_schedule:
            attrs.append("frequency_hz = 0.0 : f64")
        choices = self.transition_choices.get(name, ())
        captured = {}
        default = DEFAULT_TRANSITION
        if choices:
            tone_lines = self.options.get("line_tones")
            matching = (
                [
                    item
                    for item in tone_lines
                    if isinstance(item, dict)
                    and item.get("qudit") == carrier
                    and item.get("is_readout") is False
                ]
                if isinstance(tone_lines, list)
                else []
            )
            if len(matching) > 1:
                raise ValueError(f"Channel {name} needs a single captured default drive tone.")
            if matching:
                captured = matching[0]
                if captured.get("default_transition") is not None:
                    default = tuple(transition_levels(captured["default_transition"]))
            if default != DEFAULT_TRANSITION:
                frequency = self.transition_frequency(name, carrier, default, captured)
                attrs = [
                    f"frequency_hz = {frequency:.17e} : f64",
                    f"transition = array<i64: {default[0]}, {default[1]}>",
                ]
        properties = f" {{{', '.join(attrs)}}}" if attrs else ""
        self.line(
            f"{line}, {tone} = pulse.get_{kind}_line {inputs}{properties} : ({types}) -> "
            f"({typ}, {TONE})"
        )
        lane = [line, tone]
        indices = {}
        for levels in choices:
            if levels == default:
                indices[levels] = 1
                continue
            frequency = self.scalar(self.transition_frequency(name, carrier, levels, captured))
            phase = self.scalar(0)
            tag = (
                f" {{pulse.transition = array<i64: {levels[0]}, {levels[1]}>}}"
                if self.options.get("own_carrier") is True
                else ""
            )
            indices[levels] = len(lane)
            lane.append(self.value(f"pulse.tone {frequency}, {phase}{tag} : f64, f64 -> {TONE}"))
        self.tone_indices[name] = indices
        return tuple(lane)

    def generate(self):
        param_names = json.dumps(list(self.params), ensure_ascii=True)
        broadcast_line = ""
        if self.broadcast:
            carriers = ", ".join(map(str, self.broadcast[1]["carriers"]))
            broadcast_line = f", lines = [#pulse.line<drive, qudits = [{carriers}]>]"
        attrs = [
            f"pulse.param_names = {param_names}",
            (
                f"pulse.control_system = #pulse.control_system<clock_period_fs = "
                f"{self.clock}{broadcast_line}>"
            ),
        ]
        if self.allocated:
            attrs.append(f"pulse.qudit_count = {max(self.qudits) + 1} : i64")
        if self.motion:
            attrs.append("pulse.moves")
        if any(channel["kind"] == "coupling" for channel in self.program.channels.values()):
            attrs.append("pulse.coupling_lines")
        self.lines.append(f"module attributes {{{', '.join(attrs)}}} {{")
        args = [] if self.allocated else [f"{name}: {QUDIT}" for name in self.qudits.values()]
        for name, spec in self.params.items():
            typ = "i64" if spec["type"] == "integer" else "f64"
            args.append(f"{self.arguments[name]}: {typ}")
        self.lines.append(f"  func.func @{self.entry}({', '.join(args)}) {{")
        if self.allocated:
            for carrier, name in self.qudits.items():
                self.line(f"{name} = pulse.qudit_alloc {{qudit = {carrier} : i64}} : {QUDIT}")
        lanes = {
            name: self.channel(name, channel) for name, channel in self.program.channels.items()
        }
        self.region(self.program.operations, lanes, {})
        self.line("return")
        self.lines.extend(("  }", "}"))
        return "\n".join(self.lines) + "\n"
