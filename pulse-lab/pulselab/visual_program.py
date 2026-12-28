# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a versioned visual pulse graph and lower it to Python or Rust."""

import math
import re

from .authoring import identifier
from .observations import metric_name
from .visual_blocks import qualified, rewrite_operations
from .visual_catalog import GATES as GATES
from .visual_catalog import OPERATIONS, SHAPES, TIMED, migrate_kinds
from .visual_catalog import catalog as catalog

SPECS = {entry["kind"]: entry for entry in OPERATIONS}
MAX_OPERATIONS = 1000
MAX_DEPTH = 16
MAX_CHANNELS = 128
MAX_PARAMETERS = 128
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
FRAME_METHODS = {
    "frequency": "shift_frequency",
    "set_frequency": "set_frequency",
    "phase": "shift_phase",
    "set_phase": "set_phase",
}
WAVE_MATH = {
    "add": "wf_add",
    "subtract": "wf_sub",
    "multiply": "wf_mul",
    "negate": "wf_neg",
    "derivative": "derivative",
}
COMPARISONS = {
    "==": "Equal",
    "!=": "NotEqual",
    "<": "Less",
    "<=": "LessEqual",
    ">": "Greater",
    ">=": "GreaterEqual",
}
ARITHMETIC = {"+", "-", "*", "/", "neg"}
PYTHON_OPERATION_NAMES = {
    "pulse",
    "range",
    "get_drive_line",
    "get_readout_line",
    "get_coupling_line",
    "get_move_line",
    "expectation",
    "drive",
    "readout",
    "probe",
    "acquire",
    "wait",
    "sync",
    "call",
    "move",
    "custom_samples",
    *SHAPES,
    *FRAME_METHODS.values(),
    *WAVE_MATH.values(),
    "wf_scale",
}
GENERATED_IDENTIFIER = re.compile(
    r"(?:carrier|channel|envelope|probe|lab_external|lab_schedule)_\d+\Z"
)


def closed_dict(raw, allowed, label):
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(raw) - set(allowed)
    if unknown:
        raise ValueError(f"{label} contains unsupported field {sorted(map(str, unknown))[0]!r}")
    return raw


def object_list(value, label, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{label} must be an array of at most {maximum} items")
    return value


def transition_levels(value):
    levels = object_list(value, "Transition", 2)
    if len(levels) != 2:
        raise ValueError("Specify lower and upper transition levels")
    lower, upper = [integer(level, "Transition level", 0, 127) for level in levels]
    if lower >= upper:
        raise ValueError("The transition's lower level must be below its upper level")
    return [lower, upper]


def symbolic_id(value, label):
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def source_identifier(value):
    name = identifier(value)
    if name in PYTHON_OPERATION_NAMES or GENERATED_IDENTIFIER.fullmatch(name):
        raise ValueError(f"{name!r} is reserved for generated pulse source")
    return name


def finite(value, label):
    if type(value) not in (int, float) or abs(value) > 1e18 or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number within ±10¹⁸")
    return value


def constant(value):
    """Evaluate a validated, closed arithmetic expression without executing source."""
    if isinstance(value, str):
        return None
    if not isinstance(value, dict):
        return value
    operator = value["op"]
    if operator == "neg":
        operand = constant(value["value"])
        return None if operand is None else -operand
    left, right = constant(value["left"]), constant(value["right"])
    if left is None or right is None:
        return None
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    if operator == "*":
        return left * right
    return left / right


def integer(value, label, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer between {minimum} and {maximum}")
    return value


def show_field(spec, fields):
    return all(fields.get(key) in choices for key, choices in spec.get("show_when", {}).items())


def _string_python(value):
    return repr(value)


def _string_rust(value):
    # Escape Rust source independently of JSON (Rust uses \u{…}, not \uXXXX).
    escaped = "".join(
        {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(char, char)
        if ord(char) >= 32 or char in "\n\r\t"
        else f"\\u{{{ord(char):x}}}"
        for char in value
    )
    return f'"{escaped}"'


class Program:
    def __init__(self, document):
        closed_dict(
            document,
            (
                "version",
                "name",
                "label",
                "profile",
                "channels",
                "parameters",
                "operations",
                "blocks",
                "exports",
            ),
            "Visual program",
        )
        if document.get("version") != 2:
            raise ValueError("Choose visual program schema version 2")
        self.name = source_identifier(document.get("name"))
        self.label = document.get("label")
        self.profile = document.get("profile", "stable")
        if self.profile not in ("stable", "cudaq-pulse-0.35"):
            raise ValueError(f"Unsupported visual compiler profile: {self.profile!r}")
        if self.label is not None and (not isinstance(self.label, str) or len(self.label) > 200):
            raise ValueError("A visual program label must be text no longer than 200 characters")
        self.channels = {}
        self.parameters = {}
        self.operation_ids = set()
        self.operation_count = 0
        self.uses = set()
        self.carriers = []
        self.runtime_exit = False
        self.functions = {}
        self.observations = {}
        self.pumps = {}
        self.blocks = self.block_library(document.get("blocks", {}))
        claimed = set()
        for channel in object_list(document.get("channels", []), "Channels", MAX_CHANNELS):
            closed_dict(channel, ("id", "kind", "carrier", "carriers", "line", "index"), "Channel")
            symbol = symbolic_id(channel.get("id"), "channel ID")
            kind = channel.get("kind")
            if kind not in (*TIMED, "link"):
                raise ValueError(f"Unsupported channel kind for {symbol!r}: {kind!r}")
            if symbol in self.channels:
                raise ValueError(f"Channel ID {symbol!r} is already used")
            if kind in ("move", "link"):
                if "carrier" in channel or "carriers" in channel:
                    raise ValueError(
                        f"{kind.title()} channel {symbol!r} uses a line index, not a carrier"
                    )
                line = channel.get("line") or ""
                if (
                    not isinstance(line, str)
                    or len(line) > 120
                    or any(ord(char) < 32 for char in line)
                ):
                    raise ValueError(f"Invalid move line name for {symbol!r}")
                index = integer(channel.get("index", 0), "Target line index", 0, 1_000_000)
                address = kind, index
                normalized = {"index": index, **({"line": line} if line else {})}
            elif kind == "broadcast_drive":
                if "carrier" in channel or "index" in channel:
                    raise ValueError(f"Broadcast drive {symbol!r} takes its member carriers")
                values = object_list(
                    channel.get("carriers", []), "Broadcast carriers", MAX_CHANNELS
                )
                targets = tuple(
                    sorted(integer(carrier, "Carrier", 0, 1_000_000) for carrier in values)
                )
                if len(targets) < 2 or len(set(targets)) != len(targets):
                    raise ValueError(
                        f"Broadcast drive {symbol!r} needs at least two distinct carriers"
                    )
                line = channel.get("line")
                if line is not None and (
                    not isinstance(line, str)
                    or len(line) > 120
                    or any(ord(char) < 32 for char in line)
                ):
                    raise ValueError(f"Invalid target line name for {symbol!r}")
                address = kind, targets
                normalized = {"carriers": list(targets), **({"line": line} if line else {})}
                self.add_carriers(targets)
            elif kind == "coupling":
                if "carrier" in channel or channel.get("line") not in (None, ""):
                    raise ValueError(f"Coupling channel {symbol!r} takes a carrier pair")
                targets = object_list(channel.get("carriers", []), "Coupling carriers", 2)
                if not targets or len(set(map(str, targets))) != len(targets):
                    raise ValueError(
                        f"Coupling channel {symbol!r} needs one carrier or two distinct carriers"
                    )
                targets = tuple(
                    sorted(integer(carrier, "Carrier", 0, 1_000_000) for carrier in targets)
                )
                address = kind, targets
                normalized = {"carriers": list(targets)}
                self.add_carriers(targets)
            else:
                if "carriers" in channel:
                    raise ValueError(f"Channel {symbol!r} takes one carrier")
                targets = (integer(channel.get("carrier"), "Carrier", 0, 1_000_000),)
                line = channel.get("line") or ""
                if (
                    not isinstance(line, str)
                    or len(line) > 120
                    or any(ord(char) < 32 for char in line)
                ):
                    raise ValueError(f"Invalid target line name for {symbol!r}")
                if kind == "readout" and line and self.profile != "cudaq-pulse-0.35":
                    raise ValueError(
                        "Choose CUDA-Q Pulse 0.35+ features to use a named readout line"
                    )
                address = kind, targets, line
                normalized = {"carrier": targets[0], **({"line": line} if line else {})}
                self.add_carriers(targets)
            if address in claimed:
                raise ValueError(f"Channel {symbol!r} duplicates an existing target line")
            claimed.add(address)
            self.channels[symbol] = {"id": symbol, "kind": kind, **normalized}
        for param in object_list(document.get("parameters", []), "Parameters", MAX_PARAMETERS):
            closed_dict(param, ("name", "type", "unit", "default"), "Parameter")
            name = source_identifier(param.get("name"))
            param_type = param.get("type", "float")
            unit = param.get("unit", "")
            if name in self.parameters or param_type not in ("float", "integer"):
                raise ValueError(f"Duplicate name or unsupported type for parameter {name!r}")
            if unit not in ("", "ns", "cycles", "Hz", "rad"):
                raise ValueError(f"Use a binding unit of ns, cycles, Hz, rad, or none for {name!r}")
            value = finite(param.get("default", 0), f"Default of {name}")
            if param_type == "integer":
                value = integer(value, f"Default of {name}", -(1 << 53) + 1, (1 << 53) - 1)
            self.parameters[name] = {
                "name": name,
                "type": param_type,
                "unit": unit,
                "default": value,
            }
        visible = {}
        self.operations = self.region(
            document.get("operations"), visible, depth=0, library=self.blocks
        )
        if not self.operations:
            raise ValueError("Add at least one visual operation")
        if self.observations and self.functions:
            raise ValueError("Expectations cannot be combined with classical calls")
        self.exports = self.block_exports(document.get("exports", {}), visible)

    def add_carriers(self, carriers):
        for carrier in carriers:
            if carrier not in self.carriers:
                self.carriers.append(carrier)

    @staticmethod
    def block_library(value):
        if not isinstance(value, dict) or len(value) > 32:
            raise ValueError("A visual block library must contain at most 32 named snapshots")
        library = {}
        for name, entry in value.items():
            symbolic_id(name, "block name")
            if isinstance(entry, dict) and "program" in entry:
                closed_dict(entry, ("program", "origin"), f"Block {name!r}")
            else:
                entry = {"program": entry}
            graph = entry["program"]
            if not isinstance(graph, dict) or graph.get("version") != 2:
                raise ValueError(f"Block {name!r} needs a visual program version 2 snapshot")
            if "origin" in entry and entry["origin"] is not None:
                provenance = closed_dict(entry["origin"], ("path", "revision"), "Block origin")
                if any(
                    not isinstance(value, str) or len(value) > 1000 for value in provenance.values()
                ):
                    raise ValueError("Block origin fields must be short text values")
            library[name] = entry
        return library

    @staticmethod
    def block_exports(value, scope, prefix=None):
        if not isinstance(value, dict) or len(value) > 32:
            raise ValueError("Visual exports must contain at most 32 typed output ports")
        exports = {}
        for port, entry in value.items():
            symbolic_id(port, "export port")
            closed_dict(entry, ("value", "type"), f"Export {port!r}")
            kind = entry.get("type")
            symbol = symbolic_id(entry.get("value"), "output reference")
            local = qualified(prefix, symbol) if prefix else symbol
            if kind not in ("measurement", "decision", "waveform", "probe") or kind != scope.get(
                local
            ):
                raise ValueError(
                    f"Export {port!r} must name a visible earlier {kind or 'typed'} output"
                )
            exports[port] = {"type": kind, "value": local}
        return exports

    def scalar(self, value, spec, *, track=True, depth=0):
        field = spec["name"]
        unit = spec.get("unit", "")
        if isinstance(value, dict):
            value = self.expression(value, spec, track=track, depth=depth)
            known = constant(value)
            if known is not None:
                self.scalar(known, spec, track=False)
            if unit == "cycles" and not self.integral_expression(value):
                raise ValueError(f"{spec['label']} needs whole-cycle arithmetic")
            return value
        if isinstance(value, str):
            if value not in self.parameters:
                raise ValueError(f"Declare parameter {value!r} before using it in {field}")
            param = self.parameters[value]
            if param["unit"] != unit:
                raise ValueError(
                    f"Parameter {value!r} uses {param['unit'] or 'no unit'}, "
                    f"expected {unit or 'no unit'}"
                )
            if unit == "cycles" and param["type"] != "integer":
                raise ValueError(f"Cycle argument {value!r} must use an integer parameter")
            if track:
                self.uses.add(value)
            return value
        value = finite(value, spec["label"])
        if unit == "cycles":
            value = integer(
                value,
                spec["label"],
                -(1 << 53) + 1 if spec.get("allow_signed") else 0,
                (1 << 53) - 1,
            )
        if "min" in spec and (
            value < spec["min"] or spec.get("exclusive_min") and value == spec["min"]
        ):
            raise ValueError(f"{spec['label']} is below its allowed range")
        return value

    def expression(self, value, spec, *, track, depth):
        if depth >= 8 or not isinstance(value.get("op"), str) or value["op"] not in ARITHMETIC:
            raise ValueError(
                "Scalar expressions use +, -, *, /, and neg; at most 8 nested operators"
            )
        op = value["op"]
        unit = spec.get("unit", "")
        # Constraints on the whole expression do not apply to individual operands.
        inner = {"name": spec["name"], "label": spec["label"], "unit": unit, "allow_signed": True}
        if op == "neg":
            closed_dict(value, ("op", "value"), "Scalar expression")
            operand = self.scalar(value.get("value"), inner, track=track, depth=depth + 1)
            return {"op": op, "value": operand}
        closed_dict(value, ("op", "left", "right"), "Scalar expression")
        raw_left, raw_right = value.get("left"), value.get("right")
        left_unit = right_unit = unit
        if op == "*":
            if unit and self.expression_units(raw_right) == {unit}:
                left_unit = ""
            else:
                right_unit = ""
        elif op == "/":
            if unit == "cycles":
                raise ValueError("Use whole-cycle expressions for acquisition offsets")
            right_unit = ""
        left = self.scalar(raw_left, {**inner, "unit": left_unit}, track=track, depth=depth + 1)
        right = self.scalar(raw_right, {**inner, "unit": right_unit}, track=track, depth=depth + 1)
        if op == "/" and constant(right) == 0:
            raise ValueError("A scalar expression cannot divide by zero")
        return {"op": op, "left": left, "right": right}

    def expression_units(self, value, depth=0):
        if depth >= 8:
            raise ValueError("Scalar expressions are limited to 8 nested operators")
        if isinstance(value, str):
            unit = self.parameters.get(value, {}).get("unit")
            return {unit} if unit else set()
        if isinstance(value, dict):
            return set().union(
                *(
                    self.expression_units(value[key], depth + 1)
                    for key in ("left", "right", "value")
                    if key in value
                )
            )
        return set()

    def integral_expression(self, value):
        if isinstance(value, dict):
            if value["op"] == "neg":
                return self.integral_expression(value["value"])
            return (
                value["op"] != "/"
                and self.integral_expression(value["left"])
                and self.integral_expression(value["right"])
            )
        if isinstance(value, str):
            return self.parameters[value]["type"] == "integer"
        return type(value) is int

    def validate_field(self, value, spec, scope):
        type = spec["type"]
        label = spec["label"]
        if type == "transition":
            return None if value is None and spec.get("optional") else transition_levels(value)
        if spec.get("optional") and value in (None, "", []):
            return value
        if type == "channel":
            symbol = symbolic_id(value, "channel ID")
            if (
                symbol not in self.channels
                or self.channels[symbol]["kind"] not in spec["channel_kinds"]
            ):
                raise ValueError(
                    f"{label} needs a declared {' or '.join(spec['channel_kinds'])} channel"
                )
            if spec.get("unnamed") and self.channels[symbol].get("line"):
                raise ValueError(f"{label} needs an unnamed physical drive channel")
            return symbol
        if type == "channels":
            values = object_list(value, label, MAX_CHANNELS)
            picks = [
                self.validate_field(item, {**spec, "type": "channel"}, scope) for item in values
            ]
            if len(picks) < 2 or len(set(picks)) != len(picks):
                raise ValueError(f"{label} needs at least two distinct channels")
            return picks
        if type == "scalar":
            return self.scalar(value, spec)
        if type == "number":
            checked = finite(value, label)
            if "min" in spec and (
                checked < spec["min"] or spec.get("exclusive_min") and checked == spec["min"]
            ):
                raise ValueError(f"{label} is below its allowed range")
            return checked
        if type == "integer":
            return integer(
                value, label, spec.get("min", -(1 << 53) + 1), spec.get("max", (1 << 53) - 1)
            )
        if type == "choice":
            if value not in spec["choices"]:
                raise ValueError(f"Unsupported {label}: {value!r}")
            return value
        if type == "identifier":
            return symbolic_id(value, label)
        if type == "block":
            return symbolic_id(value, "block name")
        if type in ("measurement", "waveform", "probe", "pending", "numeric_result"):
            symbol = symbolic_id(value, label)
            actual = scope.get(symbol)
            compatible = (
                (type == "measurement" and actual == "decision")
                or (
                    type == "pending"
                    and actual in ("pending_bit", "pending_float", "pending_integer")
                )
                or (type == "numeric_result" and actual in ("number_float", "number_integer"))
            )
            if actual != type and not compatible:
                raise ValueError(f"{label} must reference a visible earlier {type} output")
            return symbol
        if type == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{label} must be true or false")
            return value
        if type == "json":
            return value
        raise AssertionError(f"Unconfigured field type {type!r}")

    def _operation_data(self, raw, spec, scope):
        fields = {
            entry["name"]: raw.get(entry["name"], entry["default"]) for entry in spec["fields"]
        }
        fields = {
            entry["name"]: self.validate_field(fields[entry["name"]], entry, scope)
            for entry in spec["fields"]
            if show_field(entry, fields)
        }
        if "samples" in fields:
            samples = object_list(fields["samples"], "Waveform samples", 252)
            if not samples:
                raise ValueError("A samples waveform needs at least one sample")
            fields["samples"] = [finite(sample, "Waveform sample") for sample in samples]
            rate = fields.get("sample_rate_ghz")
            if rate not in (None, "") and (not 0 < rate <= 1000 or len(samples) > 250):
                raise ValueError(
                    "An explicit sample rate must be positive, at most 1,000 GHz, with at "
                    "most 250 samples"
                )
        if spec["kind"] == "gaussian_square" or fields.get("shape") == "gaussian_square":
            if any(constant(fields[name]) is None for name in ("duration_ns", "width_ns")):
                raise ValueError("A Gaussian square needs static duration and flat width")
            if constant(fields["width_ns"]) >= constant(fields["duration_ns"]):
                raise ValueError("Gaussian square flat width must be shorter than its duration")
        if (
            spec["kind"] == "gaussian_area"
            and fields["mode"] == "duration"
            and constant(fields["duration_ns"]) is None
        ):
            raise ValueError("A fixed-duration area pulse needs a duration known when compiling")
        if spec["kind"] == "calibrated_gate":
            fields["transition"] = transition_levels(fields["transition"])
        elif "transition" in fields:
            if fields["transition"] is None:
                del fields["transition"]
            else:
                channel = self.channels[fields["channel"]]
                if channel["kind"] != "drive" or channel.get("line"):
                    raise ValueError("Select a target transition on an unnamed drive channel")
        if "levels" in fields:
            rows = object_list(fields["levels"], "Discriminator levels", 32)
            if len(rows) < 2 or any(not isinstance(row, list) or len(row) != 3 for row in rows):
                raise ValueError("Supply at least two discriminator rows of [I, Q, bias]")
            fields["levels"] = [
                [
                    self.scalar(value, {"name": "levels", "label": "Discriminator coefficient"})
                    for value in row
                ]
                for row in rows
            ]
        if "expression" in fields:
            fields["expression"] = self.condition(fields["expression"], scope)
        if "moves" in fields:
            moves = object_list(fields["moves"], "Site assignments", MAX_CHANNELS)
            if not moves:
                raise ValueError("Add at least one moving carrier")
            for item in moves:
                closed_dict(item, ("carrier", "from", "to"), "Site assignment")
                for name in ("carrier", "from", "to"):
                    integer(item.get(name), name, 0, 1_000_000)
                if item["from"] == item["to"]:
                    raise ValueError("A move must change the carrier's site")
            for key in ("carrier", "from", "to"):
                if len({item[key] for item in moves}) < len(moves):
                    raise ValueError(f"Site assignments cannot repeat a {key!r} value")
            self.add_carriers(item["carrier"] for item in moves)
        if spec["kind"] == "classical_submit":
            self.classical_function(fields, scope)
        if spec["kind"] == "definition_call":
            self.definition_signature(fields)
        if spec["kind"] == "pumped_coupling":
            self.pump_signature(fields)
        if spec["kind"] == "classical_wait":
            if bool(fields.get("timeout_ns") is not None) != bool(fields.get("in_time_result")):
                raise ValueError("Give a timeout and an in-time flag name together")
            fields["_reply_type"] = scope[fields["call"]].removeprefix("pending_")
        if spec["kind"] == "classical_compare":
            fields["_reply_type"] = scope[fields["left"]].removeprefix("number_")
            right = fields["right"]
            if fields["_reply_type"] == "integer":
                if not self.integral_expression(right):
                    raise ValueError("An integer reply must be compared with an integer threshold")
        if spec["kind"] == "variable_wait":
            if fields.get("max_cycles") is not None and fields["max_cycles"] < fields["min_cycles"]:
                raise ValueError("The maximum wait must be at least the minimum wait")
            if fields["unit"] == "cycles" and scope[fields["duration"]] != "number_integer":
                raise ValueError("A classical wait specified in cycles needs an integer reply")
        return fields

    def definition_signature(self, fields):
        name = fields["definition"]
        if not SAFE_ID.fullmatch(name):
            raise ValueError("Choose a definition symbol from the target")
        carriers = [
            integer(carrier, "Definition carrier", 0, 1_000_000)
            for carrier in object_list(fields["carriers"], "Definition carriers", MAX_CHANNELS)
        ]
        if not carriers or len(carriers) != len(set(carriers)):
            raise ValueError("A definition call needs distinct carrier indices")
        self.add_carriers(carriers)
        locations = object_list(fields["qudit_lines"], "Definition line uses", MAX_CHANNELS)
        if len(locations) != len(carriers):
            raise ValueError("Provide drive/readout line use for each definition carrier")
        for location in locations:
            closed_dict(location, ("drive", "readout"), "Definition line use")
            if any(type(value) is not bool for value in location.values()):
                raise ValueError("Drive/readout line uses must be Boolean")
        for row in object_list(fields["coupling_lines"], "Definition coupling lines", MAX_CHANNELS):
            positions = [
                integer(index, "Coupling carrier position", 0, len(carriers) - 1)
                for index in object_list(row, "Coupling carrier positions", MAX_CHANNELS)
            ]
            if not positions or len(positions) != len(set(positions)):
                raise ValueError(
                    "A coupling line needs distinct positions in the definition's carrier list"
                )
        argument_names = set()
        for argument in object_list(fields["arguments"], "Definition arguments", MAX_PARAMETERS):
            closed_dict(argument, ("name", "type", "value", "unit"), "Definition argument")
            argument_name = identifier(argument.get("name"))
            if argument_name in argument_names:
                raise ValueError(f"Argument {argument_name!r} is listed more than once")
            argument_names.add(argument_name)
            argument_type = argument.get("type")
            if argument_type not in ("float", "integer"):
                raise ValueError("Definition arguments use float or integer types")
            value = self.scalar(
                argument.get("value"),
                {
                    "name": "definition argument",
                    "label": argument_name,
                    "unit": argument.get("unit", ""),
                },
            )
            if argument_type == "integer":
                if not self.integral_expression(value):
                    raise ValueError(
                        f"Definition argument {argument_name!r} needs an integer binding"
                    )
        for result in object_list(fields["results"], "Definition measurement names", 128):
            symbolic_id(result, "definition result name")

    def pump_signature(self, fields):
        pump = fields["channel"]
        storage = self.channels[fields["storage"]]["carrier"]
        buffer = self.channels[fields["follower"]]["carrier"]
        if storage == buffer or sorted((storage, buffer)) != self.channels[pump]["carriers"]:
            raise ValueError("The pump line must connect the distinct storage and buffer carriers")
        if self.pumps.setdefault(pump, (storage, buffer)) != (storage, buffer):
            raise ValueError(
                "Use the same storage and buffer roles each time this pump line is played"
            )

    def classical_function(self, fields, scope):
        function = identifier(fields["function"])
        min_ns, nominal_ns, max_ns = (
            fields[f"{name}_latency_ns"] for name in ("min", "nominal", "max")
        )
        if not 0 <= min_ns <= nominal_ns <= max_ns:
            raise ValueError("Classical latencies must satisfy minimum ≤ nominal ≤ maximum")
        descriptors = []
        for argument in object_list(fields["arguments"], "Classical wire arguments", 32):
            closed_dict(argument, ("type", "value", "measurements"), "Classical wire argument")
            kind = argument.get("type")
            if kind == "bits":
                values = object_list(argument.get("measurements", []), "Measurement arguments", 128)
                if not values or "value" in argument:
                    raise ValueError("A bit array needs visible measurement values")
                for value in values:
                    self.validate_field(
                        value, {"type": "measurement", "label": "Measurement argument"}, scope
                    )
                    if scope[value] != "measurement":
                        raise ValueError(
                            "Wire bit arrays carry measurements. Decoder decisions are "
                            "Boolean branch values."
                        )
                descriptors.append((kind, len(values)))
            elif kind in ("float", "integer"):
                if "measurements" in argument:
                    raise ValueError("A numeric wire argument uses value")
                value = self.scalar(
                    argument.get("value"), {"name": "wire argument", "label": "Wire argument"}
                )
                if kind == "integer" and not self.integral_expression(value):
                    raise ValueError(
                        "An integer wire argument requires an integer literal or parameter"
                    )
                descriptors.append((kind, 1))
            else:
                raise ValueError("Wire arguments use bit arrays, floats, or integers")
        handler = fields["simulator_handler"]
        if handler != "none":
            bit = descriptors == [("bits", 1)] and fields["reply"] == "bit"
            numeric = (
                len(descriptors) == 1
                and fields["reply"] in ("float", "integer")
                and descriptors == [(fields["reply"], 1)]
            )
            if not bit and not (handler == "identity" and numeric):
                raise ValueError(
                    "Identity needs one matching argument and reply. Not-bit needs one "
                    "measurement bit and one decision bit."
                )
        signature = {
            "channel": fields["channel"],
            "descriptors": descriptors,
            "reply": fields["reply"],
            "minimum": min_ns,
            "nominal": nominal_ns,
            "maximum": max_ns,
            "handler": handler,
        }
        if self.functions.setdefault(function, signature) != signature:
            raise ValueError(
                f"Target function {function!r} is declared with different signatures or timing"
            )

    def condition(self, expression, scope, depth=0):
        if depth > 8 or not isinstance(expression, dict) or len(expression) != 1:
            raise ValueError(
                "Use a Boolean expression with one measurement, all, any, or not key per node"
            )
        operator, args = next(iter(expression.items()))
        if operator == "measurement":
            return {
                operator: self.validate_field(
                    args, {"type": "measurement", "label": "Measurement"}, scope
                )
            }
        if operator == "not":
            return {operator: self.condition(args, scope, depth + 1)}
        if operator in ("all", "any") and object_list(args, "Compound condition terms", 16):
            return {operator: [self.condition(item, scope, depth + 1) for item in args]}
        raise ValueError(
            "Use a measurement reference, not, or a nonempty list of all/any conditions"
        )

    def region(self, values, scope, *, depth, loop=None, library=None):
        if depth > MAX_DEPTH:
            raise ValueError(f"Nested regions are limited to {MAX_DEPTH} levels")
        operations = []
        for raw in object_list(values, "Operations", MAX_OPERATIONS):
            self.operation_count += 1
            if self.operation_count > MAX_OPERATIONS:
                raise ValueError(f"A program can contain at most {MAX_OPERATIONS:,} operations")
            kind = raw.get("kind") if isinstance(raw, dict) else None
            if not isinstance(kind, str) or kind not in SPECS:
                raise ValueError(f"Unsupported visual operation {kind!r}")
            spec = SPECS[kind]
            op_id = symbolic_id(raw.get("id", f"op-{self.operation_count}"), "operation ID")
            if op_id in self.operation_ids:
                raise ValueError(f"Operation ID {op_id!r} is already used")
            self.operation_ids.add(op_id)
            try:
                closed_dict(
                    raw,
                    [
                        "kind",
                        "id",
                        *(entry["name"] for entry in spec["fields"]),
                        *(entry["name"] for entry in spec.get("regions", [])),
                    ],
                    kind,
                )
                if (minimum := spec.get("requires_profile")) and self.profile != minimum:
                    raise ValueError(f"Select the {minimum} compiler profile for this operation")
                if spec.get("root_only") and depth != 0:
                    raise ValueError("Add this operation directly to the main sequence")
                if kind == "round_period" and loop is None:
                    raise ValueError("A repeat period can only appear inside a repeat region")
                fields = self._operation_data(raw, spec, scope)
                if kind == "expectation":
                    name = metric_name(fields["metric"])
                    if name in self.observations:
                        raise ValueError(f"Expectation metric {name!r} is already used")
                    self.observations[name] = dict(fields)
                    self.add_carriers([fields["carrier"]])
                if kind == "leave_if":
                    if loop is None:
                        raise ValueError("A loop exit belongs directly in a repeat body")
                    if loop.get("has_exit"):
                        raise ValueError("Each repeat region can have only one measurement exit")
                    loop["has_exit"] = self.runtime_exit = True
                row = {"id": op_id, "kind": kind, **fields}
                if kind == "include":
                    operations.append(self.include(row, scope, depth, loop, library or {}))
                    continue
                for region in spec.get("regions", []):
                    name = region["name"]
                    # Only a visual grouping shares its scope with subsequent operations.
                    sub = (
                        scope
                        if kind in ("sequence", "parallel")
                        else {}
                        if kind == "schedule_region"
                        else dict(scope)
                    )
                    nested_loop = (
                        {}
                        if kind == "repeat"
                        else loop
                        if kind in ("sequence", "parallel")
                        else None
                    )
                    row[name] = self.region(
                        raw.get(name, []), sub, depth=depth + 1, loop=nested_loop, library=library
                    )
                    if kind == "repeat":
                        carry = fields.get("carry")
                        if bool(carry) != bool(fields.get("result")):
                            raise ValueError(
                                "Name both the body measurement and the exported last-round "
                                "measurement"
                            )
                        if carry and (sub.get(carry) != "measurement" or carry in scope):
                            raise ValueError(
                                "The carried measurement must be defined directly in the "
                                "repeat body"
                            )
                        if carry and nested_loop.get("has_exit"):
                            raise ValueError(
                                "Choose a repeat without a runtime exit when carrying its "
                                "last measurement"
                            )
                if kind in (
                    "repeat",
                    "sequence",
                    "parallel",
                    "schedule_region",
                    "conditional",
                    "conditional_logic",
                ) and not row.get("body"):
                    raise ValueError("Add at least one child operation to this region")
                if kind == "parallel":
                    used = self.touched_channels(row["body"])
                    selected = fields.get("channels") or used
                    if len(selected) < 2 or not set(used).issubset(selected):
                        raise ValueError(
                            "A parallel region needs at least two selected channels "
                            "covering its operations"
                        )
                    row["channels"] = selected
                if output := fields.get("result"):
                    if output in scope:
                        raise ValueError(
                            f"Output name {output!r} is already visible in this region"
                        )
                    reply = fields.get("_reply_type")
                    scope[output] = {
                        "waveform": "waveform",
                        "waveform_math": "waveform",
                        "probe": "probe",
                        "classical_compare": "decision",
                        "classical_wait": "decision" if reply == "bit" else f"number_{reply}",
                        "classical_submit": f"pending_{fields.get('reply')}",
                    }.get(kind, "measurement")
                if flag := fields.get("in_time_result"):
                    if flag in scope:
                        raise ValueError(f"Output name {flag!r} is already visible in this region")
                    scope[flag] = "decision"
                if kind == "definition_call":
                    for result in fields["results"]:
                        if result in scope:
                            raise ValueError(
                                f"Output name {result!r} is already visible in this region"
                            )
                        scope[result] = "measurement"
                operations.append(row)
            except ValueError as exc:
                raise ValueError(f"{spec['label']} [{op_id}]: {exc}") from exc
        return operations

    def include(self, row, scope, depth, loop, library):
        block = library.get(row["block"])
        if block is None:
            raise ValueError(f"Attach a visual block named {row['block']!r} before including it")
        definition = block["program"]
        raw_bindings = closed_dict(row["bindings"], ("channels", "parameters"), "Port bindings")
        channels = {}
        carriers = {}
        formal_channels = object_list(
            definition.get("channels", []), "Block channel ports", MAX_CHANNELS
        )
        channel_inputs = raw_bindings.get("channels", {})
        closed_dict(
            channel_inputs,
            (entry.get("id") for entry in formal_channels if isinstance(entry, dict)),
            "Channel port bindings",
        )
        for port in formal_channels:
            if not isinstance(port, dict):
                raise ValueError("Invalid block channel port")
            symbol = symbolic_id(port.get("id"), "block channel port")
            actual = channel_inputs.get(symbol)
            if not isinstance(actual, str) or actual not in self.channels:
                raise ValueError(
                    f"Bind channel port {symbol!r} to one of the program's declared channels"
                )
            selected = self.channels[actual]
            if selected["kind"] != port.get("kind"):
                raise ValueError(f"Channel port {symbol!r} requires a {port.get('kind')} channel")
            channels[symbol] = actual
            old_carriers = port.get("carriers", [port["carrier"]] if "carrier" in port else [])
            new_carriers = selected.get(
                "carriers", [selected["carrier"]] if "carrier" in selected else []
            )
            if not isinstance(old_carriers, list) or len(old_carriers) != len(new_carriers):
                raise ValueError(
                    f"Channel port {symbol!r} must have the same number of carriers as its binding"
                )
            for original, placed in zip(old_carriers, new_carriers, strict=False):
                original = integer(original, "Block carrier", 0, 1_000_000)
                if carriers.setdefault(original, placed) != placed:
                    raise ValueError(
                        f"Channel ports disagree on the placement of block carrier {original}"
                    )
        parameters = {}
        formal_parameters = object_list(
            definition.get("parameters", []), "Block parameter ports", MAX_PARAMETERS
        )
        inputs = raw_bindings.get("parameters", {})
        closed_dict(
            inputs,
            (entry.get("name") for entry in formal_parameters if isinstance(entry, dict)),
            "Parameter port bindings",
        )
        for port in formal_parameters:
            if not isinstance(port, dict):
                raise ValueError("Invalid block parameter port")
            name = identifier(port.get("name"))
            candidate = self.scalar(
                inputs.get(name, port.get("default", 0)),
                {"name": name, "label": f"Block parameter {name}", "unit": port.get("unit", "")},
                track=False,
            )
            if port.get("type") == "integer":
                if not self.integral_expression(candidate):
                    raise ValueError(f"Block parameter {name!r} needs an integer binding")
            parameters[name] = candidate
        expanded = rewrite_operations(
            definition.get("operations"), row["id"], channels, parameters, carriers
        )
        if not expanded:
            raise ValueError("An included block needs at least one operation")
        local = {}
        body = self.region(
            expanded,
            local,
            depth=depth + 1,
            loop=loop,
            library=self.block_library(definition.get("blocks", {})),
        )
        exports = self.block_exports(definition.get("exports", {}), local, prefix=row["id"])
        outputs = closed_dict(row["outputs"], exports, "Export port bindings")
        bindings = {}
        for output, destination in outputs.items():
            destination = symbolic_id(destination, "bound export")
            if destination in scope:
                raise ValueError(f"Output name {destination!r} is already visible in this region")
            scope[destination] = exports[output]["type"]
            bindings[destination] = exports[output]["value"]
        return {**row, "_body": body, "_output_bindings": bindings}

    def touched_channels(self, operations):
        found = set()
        for operation in operations:
            if operation.get("channel"):
                found.add(operation["channel"])
            found.update(operation.get("channels") or [])
            if operation["kind"] == "pumped_coupling":
                found.update((operation["storage"], operation["follower"]))
            for child in ("body", "else_body", "_body"):
                found.update(self.touched_channels(operation.get(child, [])))
        return [symbol for symbol in self.channels if symbol in found]

    def document(self):
        def visible(region):
            return [
                {
                    key: visible(value) if key in ("body", "else_body") else value
                    for key, value in row.items()
                    if not key.startswith("_")
                }
                for row in region
            ]

        return {
            "version": 2,
            "name": self.name,
            **({"label": self.label} if self.label is not None else {}),
            **({"profile": self.profile} if self.profile != "stable" else {}),
            "channels": list(self.channels.values()),
            "parameters": list(self.parameters.values()),
            "operations": visible(self.operations),
            **({"blocks": self.blocks} if self.blocks else {}),
            **({"exports": self.exports} if self.exports else {}),
        }


class Source:
    def __init__(self, program, language):
        self.program = program
        self.rust = language == "rust"
        self.lines = []
        self.source_map = {}
        self.counter = 0
        self.channels = {name: f"channel_{index}" for index, name in enumerate(program.channels)}
        self.carriers = {
            carrier: f"carrier_{index}" for index, carrier in enumerate(program.carriers)
        }
        self.parameters = {
            name: f"param_{index}" if self.rust else name
            for index, name in enumerate(program.parameters)
        }
        self.imports = {"BuildResult", "Kernel", "Target", "kernel"}
        self.needs_target = False
        self.functions = {
            name: f"lab_external_{index}" for index, name in enumerate(program.functions)
        }
        self.observation_results = []
        self.schedule_helpers = {}
        self.pump_tones = {}
        self.named_readouts = {}
        self.selected_params = [
            (name, data) for name, data in program.parameters.items() if name in program.uses
        ]

    def line(self, depth, text):
        self.lines.append("    " * depth + text)

    def variable(self, prefix):
        self.counter += 1
        return f"{prefix}_{self.counter}"

    def scalar(self, value):
        if isinstance(value, dict):
            known = constant(value)
            return repr(float(known)) if known is not None else self.expression(value)
        if isinstance(value, str):
            if not self.rust:
                return self.parameters[value]
            expression = self.parameters[value] + ".expr()"
            if self.program.parameters[value]["type"] == "integer":
                self.imports.add("NumericType")
                return expression + ".cast(NumericType::F64)"
            return expression
        return repr(float(value))

    def cycles(self, value):
        if isinstance(value, dict):
            known = constant(value)
            return str(known) if known is not None else self.expression(value, integral=True)
        if isinstance(value, str):
            return self.parameters[value] + (".expr()" if self.rust else "")
        return str(value)

    def expression(self, tree, *, integral=False):
        def operand(value):
            if isinstance(value, dict):
                return self.expression(value, integral=integral)
            if isinstance(value, str):
                return self.cycles(value) if integral else self.scalar(value)
            literal = str(value) if integral else repr(float(value))
            if not self.rust:
                return literal
            self.imports.add("Expr")
            return f"Expr::from({literal}{'_i64' if integral else '_f64'})"

        op = tree["op"]
        if op == "neg":
            return f"(-{operand(tree['value'])})"
        return f"({operand(tree['left'])} {op} {operand(tree['right'])})"

    def duration(self, value, *, shape=False):
        if not self.rust:
            return f"({self.scalar(value)}) * pulse.ns"
        known = constant(value)
        if known is not None:
            self.imports.add("NS")
            return f"NS.checked_scale({self.scalar(known)})?"
        scaled = f"({self.scalar(value)} * {self.rust_clock()})"
        if shape:
            return scaled
        self.imports.add("NumericType")
        return f"({scaled} + 0.5).cast(NumericType::I64)"

    def rust_clock(self):
        self.needs_target = True
        return "target.clock_ghz()"

    def invoke(self, name, *args):
        return f"{name}({', '.join(args)})" + ("?" if self.rust else "")

    def assign(self, depth, variable, value, *, mutable=False):
        prefix = ("let mut " if mutable else "let ") if self.rust else ""
        self.line(depth, f"{prefix}{variable} = {value}{';' if self.rust else ''}")

    def statement(self, depth, method, *args):
        self.line(depth, self.invoke(method, *args) + (";" if self.rust else ""))

    def sync(self, depth, names):
        channels = [self.channels[name] for name in names]
        if self.rust:
            args = ["&mut [" + ", ".join(f"(&mut {line}).into()" for line in channels) + "]"]
        else:
            args = channels
        self.statement(depth, "sync", *args)

    def transition_tone(self, row):
        channel = row["channel"]
        a, b = row["transition"]
        if self.rust:
            return self.alternate_tones[(channel, a, b)]
        return f"{self.channels[channel]}.tones[({a}, {b})]"

    def wave(self, operation, shape):
        if shape == "samples":
            samples = "[" + ", ".join(self.scalar(value) for value in operation["samples"]) + "]"
            rate = operation.get("sample_rate_ghz")
            if self.rust and rate:
                return self.invoke(
                    "custom_samples_at_rate",
                    f"&{samples}",
                    (
                        f"Some([{round(rate * 1_000_000)}_i64, ({self.rust_clock()} * "
                        f"1_000_000.0).round() as i64])"
                    ),
                )
            if self.rust:
                return self.invoke("custom_samples", f"&{samples}")
            return self.invoke("custom_samples", samples, *([self.scalar(rate)] if rate else []))
        arguments = [self.duration(operation["duration_ns"]), self.scalar(operation["amplitude"])]
        if shape in ("gaussian", "drag", "tanh_ramp", "gaussian_square"):
            arguments.append(self.duration(operation["sigma_ns"], shape=True))
        if shape == "drag":
            arguments.append(self.duration(operation["beta_ns"], shape=True))
        if shape == "gaussian_square":
            arguments.append(self.duration(operation["width_ns"]))
        return self.invoke(shape, *arguments)

    def scoped(self, operations, depth, context):
        for row in operations:
            start = len(self.lines) + 1
            self.line(depth, f"{'//' if self.rust else '#'} Pulse Lab: {row['id']}")
            self.operation(row, depth, context)
            self.source_map[row["id"]] = {"start_line": start, "end_line": len(self.lines)}

    def operation(self, row, depth, context):
        kind = row["kind"]
        line = self.channels.get(row.get("channel"))
        channel = f"&mut {line}" if self.rust else line
        if kind in SHAPES[:-1] or kind == "drive_waveform":
            if kind == "drive_waveform":
                value = context[row["waveform"]]
            else:
                value = self.variable("envelope")
                self.assign(depth, value, self.wave(row, kind))
            if "transition" in row:
                tone = self.transition_tone(row)
                if self.rust:
                    self.statement(depth, "drive_with_tone", channel, value, tone)
                else:
                    self.statement(depth, "drive", channel, value, f"tone={tone}")
            else:
                method = (
                    "drive_coupling"
                    if self.rust and self.program.channels[row["channel"]]["kind"] == "coupling"
                    else "drive"
                )
                self.statement(depth, method, channel, value)
        elif kind == "pumped_coupling":
            lanes = [row["storage"], row["follower"], row["channel"]]
            follower = self.channels[row["follower"]]
            pump_wave = context[row["waveform"]]
            follower_wave = context[row["follower_waveform"]]
            self.sync(depth, lanes)
            if self.rust:
                self.statement(
                    depth,
                    "drive_coupling_with_tone",
                    channel,
                    pump_wave,
                    self.pump_tones[row["channel"]],
                )
                self.statement(depth, "drive", f"&mut {follower}", follower_wave)
            else:
                self.statement(depth, "drive", line, pump_wave, f"tone={line}.tone")
                self.statement(depth, "drive", follower, follower_wave)
            self.sync(depth, lanes)
        elif kind == "waveform":
            out = self.variable("envelope")
            self.assign(depth, out, self.wave(row, row["shape"]))
            context[row["result"]] = out
        elif kind == "waveform_math":
            out = self.variable("envelope")
            action = row["action"]
            args = [context[row["left"]]]
            if action in ("add", "subtract", "multiply"):
                args.append(context[row["right"]])
            if action == "scale":
                real = self.scalar(row["gain"])
                imag = self.scalar(row["gain_q"])
                if row["gain_q"] == 0:
                    value = self.invoke("wf_scale", *args, real)
                elif self.rust:
                    value = self.invoke("wf_scale_complex", *args, real, imag)
                else:
                    value = self.invoke("wf_scale", *args, f"{real} + ({imag}) * 1j")
            else:
                value = self.invoke(WAVE_MATH[action], *args)
            self.assign(depth, out, value)
            context[row["result"]] = out
        elif kind in FRAME_METHODS:
            tone = (
                self.transition_tone(row)
                if "transition" in row
                else f"{line}.tone()"
                if self.rust
                else f"{line}.tone"
            )
            value = row["hz"] if "hz" in row else row["radians"]
            self.statement(depth, FRAME_METHODS[kind], tone, self.scalar(value))
        elif kind == "wait":
            self.statement(depth, "wait", channel, self.duration(row["duration_ns"]))
        elif kind == "round_period":
            self.statement(
                depth,
                "round_period" if self.rust else "pulse.round_period",
                self.duration(row["duration_ns"]),
            )
        elif kind == "sync":
            self.sync(depth, row["channels"])
        elif kind in ("sequence", "parallel"):
            if kind == "parallel":
                self.sync(depth, row["channels"])
            self.scoped(row["body"], depth, context)
            if kind == "parallel":
                self.sync(depth, row["channels"])
        elif kind == "schedule_region":
            policy = row["policy"]
            maximum = row.get("max_duration_cycles")
            if self.rust:
                self.imports.add("BlockPolicy")
                cap = f"Some({maximum})" if maximum is not None else "None"
                self.line(
                    depth,
                    (
                        f"block(BlockPolicy::{policy.capitalize()}, {_string_rust(row['id'])}, "
                        f"{cap}, {{"
                    ),
                )
                self.scoped(row["body"], depth + 1, {})
                self.line(depth, "})?;")
            else:
                helper = self.schedule_helpers[row["id"]]
                args = list(self.carriers.values()) + [name for name, _ in self.selected_params]
                self.statement(depth, helper, *args)
        elif kind == "include":
            local = {}
            self.scoped(row["_body"], depth, local)
            context.update(
                {name: local[reference] for name, reference in row["_output_bindings"].items()}
            )
        elif kind in ("repeat", "conditional", "conditional_logic", "leave_if"):
            self.control(row, depth, context)
        elif kind == "calibrated_gate":
            a, b = row["transition"]
            if self.rust:
                self.imports.add("Gate")
                calibration = self.variable("gate")
                self.assign(
                    depth,
                    calibration,
                    self.invoke(
                        "drive_calibration", f"&{line}", f"Gate::{row['gate']}", f"[{a}, {b}]"
                    ),
                )
                if (a, b) == (0, 1):
                    self.statement(depth, "drive_calibrated", channel, calibration)
                else:
                    self.statement(
                        depth,
                        "drive_calibrated_with_tone",
                        channel,
                        calibration,
                        self.transition_tone(row),
                    )
            else:
                calibration = f"{line}.get_calibration(pulse.gates.{row['gate']}, ({a}, {b}))"
                tone = [f"tone={line}.tones[({a}, {b})]"] if (a, b) != (0, 1) else []
                self.statement(depth, "drive", line, calibration, *tone)
        elif kind == "gaussian_area":
            area = self.scalar(row["area_rad"])
            mode = row["mode"]
            if self.rust:
                if mode == "duration":
                    self.statement(
                        depth,
                        "drive_gaussian_area",
                        channel,
                        self.duration(row["duration_ns"]),
                        area,
                    )
                elif mode == "ceiling":
                    self.statement(
                        depth,
                        "drive_gaussian_area_with_ceiling",
                        channel,
                        self.scalar(row["peak_ceiling"]),
                        area,
                    )
                else:
                    waveform = self.variable("envelope")
                    self.assign(
                        depth, waveform, self.invoke("gaussian_area_auto", f"&{line}", area)
                    )
                    self.statement(depth, "drive", channel, waveform)
            else:
                args = [f"area={area}", f"tone={line}.tone"]
                if mode == "duration":
                    args.insert(0, f"duration={self.duration(row['duration_ns'])}")
                elif mode == "ceiling":
                    args.insert(0, f"amplitude={self.scalar(row['peak_ceiling'])}")
                self.statement(depth, "drive", channel, self.invoke("gaussian", *args))
        elif kind == "drag_area":
            a, b = row["transition"]
            tone = self.transition_tone(row)
            area = self.scalar(row["area_rad"])
            waveform = self.variable("envelope")
            if self.rust:
                self.assign(
                    depth, waveform, self.invoke("drag_area_auto", f"&{line}", f"[{a}, {b}]", area)
                )
                self.statement(depth, "drive_with_tone", channel, waveform, tone)
            else:
                self.assign(depth, waveform, self.invoke("drag", f"area={area}", f"tone={tone}"))
                self.statement(depth, "drive", channel, waveform, f"tone={tone}")
        elif kind == "expectation":
            carrier = self.carriers[row["carrier"]]
            if self.rust:
                self.statement(depth, "expectation", f"&[{carrier}]", _string_rust(row["metric"]))
            else:
                result = self.variable("_lab_observation")
                self.assign(
                    depth, result, self.invoke("expectation", carrier, f"_lab_{row['operator']}")
                )
                self.observation_results.append(result)
        elif kind in ("measure", "probe", "acquire"):
            self.acquisition(row, depth, context, line, channel)
        elif kind in ("classical_submit", "classical_wait", "classical_compare", "variable_wait"):
            self.classical(row, depth, context)
        elif kind == "definition_call":
            self.definition(row, depth, context)
        elif kind == "move":
            moves = row["moves"]
            duration = self.duration(row["duration_ns"])
            if self.rust:
                self.imports.add("SiteMove")
                assignments = ", ".join(
                    (
                        f"SiteMove {{ qudit: {self.carriers[item['carrier']]}, source: "
                        f"Some({item['from']}), destination: {item['to']} }}"
                    )
                    for item in moves
                )
                self.statement(depth, "move_qudits", channel, f"&[{assignments}]", duration)
            else:
                carriers = [self.carriers[item["carrier"]] for item in moves]
                sites = ", ".join(str(item["to"]) for item in moves)
                comma = "," if len(moves) == 1 else ""
                self.statement(
                    depth,
                    "move",
                    channel,
                    *carriers,
                    f"to=({sites}{comma})",
                    f"duration={duration}",
                )
        else:
            raise AssertionError(f"Unhandled node {kind!r}")

    def control(self, row, depth, context):
        if row["kind"] == "repeat":
            carried = row.get("carry")
            result = self.variable("measurement_after_repeat") if carried else None
            local = dict(context)
            if self.rust:
                if carried:
                    self.line(
                        depth,
                        (
                            f"let {result} = repeat_measurement(0..{row['count']}, "
                            f"{_string_rust(carried)}, {{"
                        ),
                    )
                else:
                    self.imports.add("LoopMode")
                    self.line(depth, f"repeat(0..{row['count']}, LoopMode::Recorded, {{")
                self.scoped(row["body"], depth + 1, local)
                if carried:
                    self.imports.add("BuildError")
                    self.line(depth + 1, local[carried])
                    self.line(
                        depth,
                        '})?.ok_or(BuildError::InvalidInput("Missing last-round measurement"))?;',
                    )
                else:
                    self.line(depth, "})?;")
            else:
                self.line(depth, f"for _ in range({row['count']}):")
                self.scoped(row["body"], depth + 1, local)
                if carried:
                    result = local[carried]
            if carried:
                context[row["result"]] = result
            return
        if row["kind"] == "conditional_logic":
            condition = self.boolean_source(row["expression"], context)
        else:
            condition = context[row["condition"]]
        if row["kind"] == "leave_if":
            if self.rust:
                self.imports.update(("ExitWhen", "LoopExit"))
                self.statement(
                    depth,
                    "leave_if",
                    condition,
                    "ExitWhen::False" if row["negate"] else "ExitWhen::True",
                    "LoopExit::RunOut",
                )
            else:
                self.line(depth, f"if {'not ' if row['negate'] else ''}{condition}:")
                self.line(depth + 1, "break")
            return
        if self.rust:
            if row.get("negate"):
                condition = f"!({condition})"
            self.line(depth, f"if {condition} {{")
            self.scoped(row["body"], depth + 1, dict(context))
            if row["else_body"]:
                self.line(depth, "} else {")
                self.scoped(row["else_body"], depth + 1, dict(context))
            self.line(depth, "}")
        else:
            self.line(depth, f"if {'not ' if row.get('negate') else ''}{condition}:")
            self.scoped(row["body"], depth + 1, dict(context))
            if row["else_body"]:
                self.line(depth, "else:")
                self.scoped(row["else_body"], depth + 1, dict(context))

    def boolean_source(self, expression, context):
        operator, args = next(iter(expression.items()))
        if operator == "measurement":
            measurement = context[args]
            if self.rust:
                self.imports.add("Cond")
                return f"Cond::from({measurement})"
            return measurement
        if operator == "not":
            inner = self.boolean_source(args, context)
            return f"!({inner})" if self.rust else f"(not {inner})"
        children = [self.boolean_source(child, context) for child in args]
        if self.rust:
            return f"Cond::{operator}([{', '.join(children)}])"
        infix = " and " if operator == "all" else " or "
        return "(" + infix.join(children) + ")"

    def acquisition(self, row, depth, context, line, channel):
        kind = row["kind"]
        output = self.variable("probe" if kind == "probe" else "_measurement")
        if kind == "probe":
            value = self.invoke("probe", channel, context[row["waveform"]])
        elif kind == "measure" and row.get("waveform"):
            value = self.invoke("readout", channel, context[row["waveform"]])
        elif kind == "measure":
            calibration = self.variable("readout_calibration")
            if self.rust:
                symbol = row["channel"]
                if self.program.channels[symbol].get("line"):
                    transition = self.named_readouts.setdefault(symbol, f"{line}_transition")
                else:
                    transition = "[0, 1]"
                self.assign(
                    depth, calibration, self.invoke("readout_calibration", f"&{line}", transition)
                )
                value = self.invoke("readout_calibrated", channel, calibration)
            else:
                value = self.invoke("readout", line, f"{line}.get_calibration(pulse.gates.READOUT)")
        else:
            probe = context[row["probe"]]
            weights = context[row["weights"]]
            q = context[row["weights_q"]] if row.get("weights_q") else None
            offset = self.cycles(row["offset_cycles"])
            if self.rust and q:
                imag = self.variable("weighted_quadrature")
                combined = self.variable("combined_weights")
                self.assign(depth, imag, self.invoke("wf_scale_complex", q, "0.0", "1.0"))
                self.assign(depth, combined, self.invoke("wf_add", weights, imag))
                weights = combined
            elif q:
                weights = f"({weights}, {q})"
            if self.rust:
                uses_parameters = any(
                    constant(item) is None for coeff in row["levels"] for item in coeff
                )
                coefficients = ", ".join(
                    "["
                    + ", ".join(
                        f"({self.scalar(item)}).into()"
                        if uses_parameters and constant(item) is not None
                        else self.scalar(item)
                        for item in coeff
                    )
                    + "]"
                    for coeff in row["levels"]
                )
                method = "acquire_with_level_expressions" if uses_parameters else "acquire"
                value = self.invoke(method, probe, weights, offset, f"&[{coefficients}]")
            else:
                coefficients = ", ".join(
                    "(" + ", ".join(self.scalar(item) for item in coeff) + ")"
                    for coeff in row["levels"]
                )
                value = self.invoke("acquire", probe, offset, weights, f"({coefficients})")
        self.assign(depth, output, value)
        context[row["result"]] = output

    def classical(self, row, depth, context):
        if row["kind"] == "variable_wait":
            value = context[row["duration"]]
            line = self.channels[row["channel"]]
            maximum = row.get("max_cycles")
            if self.rust:
                value = f"{value}.clone()"
                if row["unit"] == "ns":
                    value += f" * {self.rust_clock()}"
                else:
                    self.imports.add("NumericType")
                    value += ".cast(NumericType::F64)"
                upper = f"Some({maximum})" if maximum is not None else "None"
                self.statement(
                    depth, "variable_wait", f"&mut {line}", value, str(row["min_cycles"]), upper
                )
            else:
                if row["unit"] == "ns":
                    value += " * pulse.ns"
                self.statement(
                    depth, "wait", line, value, f"bounds=({row['min_cycles']}, {maximum})"
                )
            return
        if row["kind"] == "classical_compare":
            left = context[row["left"]]
            output = self.variable("_decision")
            is_integer = row["_reply_type"] == "integer"
            right = self.cycles(row["right"]) if is_integer else self.scalar(row["right"])
            operator = row["operator"]
            if self.rust:
                self.imports.update(("Comparison", "NumericType"))
                value = self.invoke(
                    "compare_classical",
                    f"Comparison::{COMPARISONS[operator]}",
                    f"{left}.clone()",
                    right,
                    f"NumericType::{'I64' if is_integer else 'F64'}",
                )
            else:
                value = f"{left} {operator} {right}"
            self.assign(depth, output, value)
            context[row["result"]] = output
            return
        if row["kind"] == "classical_wait":
            output = self.variable("_decision")
            pending = context[row["call"]]
            flag = self.variable("_in_time") if row.get("in_time_result") else None
            timeout = row.get("timeout_ns")
            if self.rust:
                self.imports.update(("BuildError", "ClassicalAnswer"))
                reply = self.variable("reply")
                timeout_arg = f"Some({self.scalar(timeout)})" if timeout is not None else "None"
                self.assign(
                    depth, reply, self.invoke("wait_classical", f"&mut {pending}", timeout_arg)
                )
                variant = "Bit" if row["_reply_type"] == "bit" else "Number"
                self.line(
                    depth,
                    (
                        f"let {output} = {reply}.answers.first().cloned().and_then(|answer| "
                        f"match answer {{"
                    ),
                )
                self.line(depth + 1, f"ClassicalAnswer::{variant}(value) => Some(value),")
                self.line(depth + 1, "_ => None,")
                self.line(depth, '}).ok_or(BuildError::InvalidInput("Missing classical reply"))?;')
                if flag:
                    self.assign(
                        depth,
                        flag,
                        (
                            f'{reply}.in_time.ok_or(BuildError::InvalidInput("Missing classical '
                            f'timeout flag"))?'
                        ),
                    )
            else:
                if flag:
                    self.assign(
                        depth,
                        f"{flag}, {output}",
                        f"{pending}.result(timeout={self.scalar(timeout)})",
                    )
                else:
                    self.assign(depth, output, f"{pending}.result()")
            context[row["result"]] = output
            if flag:
                context[row["in_time_result"]] = flag
            return
        output = self.variable("_pending")
        inputs = []
        for argument in row["arguments"]:
            if argument["type"] == "bits":
                bits = ", ".join(context[value] for value in argument["measurements"])
                value = f"ClassicalArgument::Measurements(&[{bits}])" if self.rust else f"[{bits}]"
            else:
                integer = argument["type"] == "integer"
                value = (
                    self.cycles(argument["value"]) if integer else self.scalar(argument["value"])
                )
                if self.rust:
                    if constant(argument["value"]) is not None:
                        value = f"({value}{'_i64' if integer else ''}).into()"
                    value = f"ClassicalArgument::Numbers(&[{value}])"
            inputs.append(value)
        function = self.functions[row["function"]]
        if self.rust:
            self.imports.add("ClassicalArgument")
            value = self.invoke("submit_classical", f"&{function}", f"&[{', '.join(inputs)}]")
        else:
            value = f"{function}.submit({', '.join(inputs)})"
        self.assign(depth, output, value, mutable=True)
        context[row["result"]] = output

    def definition(self, row, depth, context):
        targets = [self.carriers[carrier] for carrier in row["carriers"]]
        results = [self.variable("_definition_result") for _ in row["results"]]
        if not self.rust:
            arguments = []
            for argument in row["arguments"]:
                value = (
                    self.cycles(argument["value"])
                    if argument["type"] == "integer"
                    else self.scalar(argument["value"])
                )
                arguments.append(f"{argument['name']}={value}")
            expression = self.invoke(
                "call", _string_python(row["definition"]), *targets, *arguments
            )
            if results:
                self.assign(depth, ", ".join(results), expression)
            else:
                self.line(depth, expression)
        else:
            self.imports.update(("Definition", "DefinitionLines", "NumericType"))
            argument_types = []
            arguments = []
            for argument in row["arguments"]:
                value = argument["value"]
                integral = argument["type"] == "integer"
                argument_types.append(f"NumericType::{'I64' if integral else 'F64'}")
                if constant(value) is None:
                    arguments.append(self.cycles(value) if integral else self.scalar(value))
                elif integral:
                    arguments.append(f"({self.cycles(value)}_i64).into()")
                else:
                    arguments.append(f"({self.scalar(value)}).into()")
            lines = [
                (
                    f"DefinitionLines {{ drive: {str(item.get('drive', False)).lower()}, "
                    f"readout: {str(item.get('readout', False)).lower()} }}"
                )
                for item in row["qudit_lines"]
            ]
            coupling = ["&[" + ", ".join(map(str, line)) + "]" for line in row["coupling_lines"]]
            symbol = self.variable("definition")
            self.line(depth, f"let {symbol} = Definition {{")
            self.line(
                depth + 1,
                f"name: {_string_rust(row['definition'])}, "
                f"value_types: &[{', '.join(argument_types)}],",
            )
            self.line(
                depth + 1,
                f"qudit_lines: &[{', '.join(lines)}], coupling_lines: &[{', '.join(coupling)}],",
            )
            self.line(depth + 1, f"measurements: {len(results)}, readouts: {row['readouts']},")
            self.line(depth, "};")
            args = [f"&{symbol}", f"&[{', '.join(targets)}]", f"&[{', '.join(arguments)}]"]
            if not results:
                self.statement(depth, "call", *args)
            else:
                buffer = self.variable("defined_measurements")
                self.assign(depth, buffer, self.invoke("call", *args))
                for index, result in enumerate(results):
                    self.assign(depth, result, f"{buffer}[{index}]")
        context.update(zip(row["results"], results, strict=False))

    def declare_functions(self, depth):
        for name, spec in self.program.functions.items():
            symbol = self.functions[name]
            channel = self.program.channels[spec["channel"]]
            if self.rust:
                self.imports.update(("ClassicalFunction", "ClassicalType"))
                self.assign(
                    depth,
                    symbol,
                    f"ClassicalFunction::new({_string_rust(name)}, {self.scalar(spec['maximum'])})",
                    mutable=True,
                )
                self.line(depth, f"{symbol}.link = {channel['index']};")
                for field in ("minimum", "nominal"):
                    self.line(depth, f"{symbol}.{field}_ns = {self.scalar(spec[field])};")
                inputs = [
                    f"ClassicalType::Bits({count})"
                    if kind == "bits"
                    else "ClassicalType::I64"
                    if kind == "integer"
                    else "ClassicalType::F64"
                    for kind, count in spec["descriptors"]
                ]
                self.line(depth, f"{symbol}.args = vec![{', '.join(inputs)}];")
                outputs = {
                    "bit": "Bits(1)",  # remnant-ok (Rust ClassicalType)
                    "float": "F64",
                    "integer": "I64",
                }
                if spec["reply"] in outputs:
                    self.line(
                        depth, f"{symbol}.results = vec![ClassicalType::{outputs[spec['reply']]}];"
                    )
            else:
                link = (
                    _string_python(channel["line"])
                    if channel.get("line")
                    else str(channel["index"])
                )
                self.line(
                    0,
                    f"@pulse.classical.external(name={_string_python(name)}, link={link}, "
                    f"min_latency_ns={spec['minimum']}, nominal_latency_ns={spec['nominal']}, "
                    f"max_latency_ns={spec['maximum']})",
                )
                inputs = [
                    f"arg_{index}: "
                    + (
                        f"pulse.Length[pulse.Bits, {count}]"
                        if kind == "bits"
                        else "int"
                        if kind == "integer"
                        else "float"
                    )
                    for index, (kind, count) in enumerate(spec["descriptors"])
                ]
                returns = {"bit": "bool", "float": "float", "integer": "int", "none": "None"}[
                    spec["reply"]
                ]
                self.line(0, f"def {symbol}({', '.join(inputs)}) -> {returns}:")
                self.line(1, f"return {returns}()" if returns != "None" else "return None")
                self.line(0, "")

    def channel_declarations(self, depth):
        for name, info in self.program.channels.items():
            role = info["kind"]
            if role == "link":
                continue
            method = f"{role}_line" if self.rust else f"get_{role}_line"
            if role == "move":
                if self.rust:
                    args = [str(info["index"])]
                else:
                    args = [f"line={_string_python(info['line'])}"] if info.get("line") else []
            elif role in ("coupling", "broadcast_drive"):
                carriers = [self.carriers[carrier] for carrier in info["carriers"]]
                args = ["&[" + ", ".join(carriers) + "]"] if self.rust else carriers
                if role == "broadcast_drive" and not self.rust:
                    method = "get_drive_line"
                    if line := info.get("line"):
                        args.append(f"line={_string_python(line)}")
            else:
                carrier = self.carriers[info["carrier"]]
                args = [f"&{carrier}"] if self.rust else [carrier]
                if line := info.get("line"):
                    if self.rust:
                        method = f"{role}_line_named"
                        args.append(_string_rust(line))
                    else:
                        args.append(f"line={_string_python(line)}")
            self.assign(depth, self.channels[name], self.invoke(method, *args), mutable=True)
            if self.rust and name in self.program.pumps:
                self.declare_pump(depth, name)

    def declare_pump(self, depth, name):
        self.needs_target = True
        self.imports.add("CouplingPump")
        storage, buffer = self.program.pumps[name]
        frequency = self.variable("pump_frequency")
        sign = self.variable("pump_sign")
        tone = self.variable("pump_tone")
        frequencies = "target.qudit_frequencies_hz()"
        self.assign(depth, frequency, f"2.0 * {frequencies}[{storage}] - {frequencies}[{buffer}]")
        self.assign(depth, sign, f"if {frequency} < 0.0 {{ -1 }} else {{ 1 }}")
        pump = (
            f"CouplingPump {{ frequency_hz: {frequency}.abs(), "
            f"followers: [({storage}, 2 * {sign}), ({buffer}, -{sign})] }}"
        )
        self.assign(depth, tone, self.invoke("coupling_tone", f"&{self.channels[name]}", pump))
        self.pump_tones[name] = tone

    def python_parameters(self):
        return list(self.carriers.values()) + [
            f"{name}: {'int' if data['type'] == 'integer' else 'float'}"
            for name, data in self.selected_params
        ]

    def python_observers(self):
        operators = {entry["operator"] for entry in self.program.observations.values()}
        if not operators:
            return
        self.line(0, "from cudaq_pulse.ops import expectation")
        if "parity" in operators:
            self.line(0, "import numpy as _lab_np")
        self.line(0, "")
        if "number" in operators:
            self.line(0, "def _lab_number(a):")
            self.line(1, "return a.conj().T @ a")
            self.line(0, "")
        if "parity" in operators:
            self.line(0, "def _lab_parity(a):")
            self.line(1, "return _lab_np.diag(1 - 2 * (_lab_np.arange(a.shape[0]) % 2))")
            self.line(0, "")

    def python_scheduled_helpers(self, operations):
        for row in operations:
            for region in ("body", "else_body", "_body"):
                self.python_scheduled_helpers(row.get(region, []))
            if row["kind"] != "schedule_region":
                continue
            symbol = f"lab_schedule_{len(self.schedule_helpers)}"
            self.schedule_helpers[row["id"]] = symbol
            cap = (
                f", max_duration_cycles={row['max_duration_cycles']}"
                if row.get("max_duration_cycles") is not None
                else ""
            )
            loop_exit = ', loop_exit="run_out"' if self.program.runtime_exit else ""
            self.line(
                0, f'@pulse.kernel(schedule="{row["policy"]}", unroll_threshold=0{cap}{loop_exit})'
            )
            self.line(0, f"def {symbol}({', '.join(self.python_parameters())}):")
            self.channel_declarations(1)
            self.scoped(row["body"], 1, {})
            self.line(0, "")

    def generate(self):
        program = self.program
        selected = self.selected_params
        if self.rust:
            self.line(0, "")  # Import list filled after rendering used operations.
            self.line(0, "")
            self.line(0, "#[kernel]")
            signature = len(self.lines)
            self.line(0, "")
            depth = 1
            self.declare_functions(depth)
            for carrier, symbol in self.carriers.items():
                self.assign(depth, symbol, self.invoke("qudit", str(carrier)))
        else:
            self.line(0, "import cudaq_pulse as pulse")
            self.python_observers()
            self.line(0, "")
            self.declare_functions(0)
            self.python_scheduled_helpers(program.operations)
            loop_exit = ', loop_exit="run_out"' if program.runtime_exit else ""
            self.line(0, f"@pulse.kernel(unroll_threshold=0{loop_exit})")
            self.line(0, f"def {program.name}({', '.join(self.python_parameters())}):")
            depth = 1
        self.channel_declarations(depth)
        self.alternate_tones = {}
        if self.rust:
            self.declare_alternate_tones(depth, program.operations)
        if self.rust and selected:
            self.imports.add("Param")
            for index, (name, item) in enumerate(selected):
                datatype = "i64" if item["type"] == "integer" else "f64"
                self.assign(
                    depth,
                    self.parameters[name],
                    f"Param::<{datatype}>::new({index}, {_string_rust(name)})",
                )
        self.scoped(program.operations, depth, {})
        if self.rust:
            # Preserve graph names that are Rust 2024 keywords or shadow a generated import.
            reserved = {"gen", "lab_kernel", "pulse_lab_readout_transition"} | self.imports
            function = f"pulse_lab_{program.name}" if program.name in reserved else program.name
            arguments = ["target: &Target"] if self.needs_target else []
            arguments.extend(f"{symbol}: [i64; 2]" for symbol in self.named_readouts.values())
            self.lines[signature] = f"fn {function}({', '.join(arguments)}) -> BuildResult<()> {{"
            self.line(1, "Ok(())")
            self.line(0, "}")
            self.line(0, "")
            self.line(0, "pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {")
            if self.named_readouts:
                self.imports.add("BuildError")
                self.line(
                    1,
                    (
                        "let readout_target: serde_json::Value = "
                        "serde_json::from_str(&target.canonical_json())"
                    ),
                )
                self.line(2, '.map_err(|_| BuildError::InvalidInput("Invalid readout target"))?;')
                for channel, symbol in self.named_readouts.items():
                    info = self.program.channels[channel]
                    self.line(
                        1,
                        f"let {symbol} = pulse_lab_readout_transition(&readout_target, "
                        f"{info['carrier']}, {_string_rust(info['line'])})?;",
                    )
            values = ["target", "target"] if self.needs_target else ["target"]
            values.extend(self.named_readouts.values())
            self.line(1, f"{function}({', '.join(values)})")
            self.line(0, "}")
            if self.named_readouts:
                self.lines.extend(
                    (
                        "\n"
                        "fn pulse_lab_readout_transition(target: &serde_json::Value, "
                        "carrier: i64, name: &str) -> BuildResult<[i64; 2]> {\n"
                        '    let line = target["control_system"]["controllers"]'
                        ".as_array().into_iter().flatten()\n"
                        '        .filter_map(|controller| controller.get("limits")'
                        '.unwrap_or(controller)["readout_lines"].as_array())\n'
                        "        .flatten()\n"
                        '        .find(|line| line["name"].as_str() == Some(name) &&\n'
                        '            (line["qudit"].as_i64() == Some(carrier) ||\n'
                        '             line["qudits"].as_array().is_some_and('
                        "|qudits| qudits.iter().any(|q| q.as_i64() == Some(carrier)))))\n"
                        '        .ok_or(BuildError::InvalidInput("The target does not '
                        'publish the named readout line"))?;\n'
                        '    if line["transition"].is_null() {\n'
                        "        return Ok([0, 1]);\n"
                        "    }\n"
                        '    if let Some([from, to]) = line["transition"].as_array()'
                        ".map(Vec::as_slice) {\n"
                        "        if let (Some(from), Some(to)) = (from.as_i64(), to.as_i64()) {\n"
                        "            return Ok([from, to]);\n"
                        "        }\n"
                        "    }\n"
                        '    Err(BuildError::InvalidInput("The named readout line needs a '
                        'valid transition"))\n'
                        "}\n"
                    ).splitlines()
                )
            self.lines[0] = "use cudaq_pulse::{" + ", ".join(sorted(self.imports)) + "};"
        elif self.observation_results:
            self.line(depth, "return (" + ", ".join(self.observation_results) + ",)")
        return "\n".join(self.lines) + "\n"

    def declare_alternate_tones(self, depth, operations):
        for row in operations:
            transition = row.get("transition")
            if transition is not None and (
                row["kind"] != "calibrated_gate" or transition != [0, 1]
            ):
                a, b = transition
                key = row["channel"], a, b
                if key not in self.alternate_tones:
                    self.imports.add("LineRole")
                    info = self.program.channels[row["channel"]]
                    carrier = self.carriers[info["carrier"]]
                    tone = self.variable("transition_tone")
                    levels = f"[{a}, {b}]"
                    explicit = self.invoke(
                        "transition_tone", f"&{carrier}", "LineRole::Drive", levels
                    )
                    if not info.get("line"):
                        self.needs_target = True
                        line = self.channels[row["channel"]]
                        # The default transition uses the line's existing tone state in Python.
                        explicit = (
                            f"if target.line_tones({info['carrier']}, LineRole::Drive)"
                            f".is_some_and(|tones| tones.default_transition == {levels}) "
                            f"{{ {line}.tone() }} else {{ {explicit} }}"
                        )
                    self.assign(depth, tone, explicit)
                    self.alternate_tones[key] = tone
            for region in ("body", "else_body", "_body"):
                self.declare_alternate_tones(depth, row.get(region, []))


def generate_visual(language, program, *, target_options=None):
    """Return executable source, normalized visual data and block source spans."""
    if language not in ("python", "rust", "mlir"):
        raise ValueError("Choose Python, Rust, or Pulse MLIR for a visual program")
    graph = Program(migrate_kinds(program))
    if language == "mlir":
        from .visual_mlir import MlirSource

        compiler = MlirSource(graph, target_options or {})
        options = {
            "clock_ghz": compiler.clock_ghz,
            "carriers": list(graph.carriers),
            "qudit_count": max(graph.carriers) + 1,
            "modes": list(graph.carriers),
        }
        if compiler.allocated:
            options["place_qudits"] = False
        if (target_options or {}).get("target_profile"):
            options["use_target_profile"] = True
            options["target_profile"] = target_options["target_profile"]
        else:
            options["level_counts"] = [2] * options["qudit_count"]
    else:
        compiler = Source(graph, language)
        options = (
            {"modes": list(graph.carriers)}
            if language == "rust"
            else {"qudits": list(graph.carriers)}
        )
    text = compiler.generate()
    if graph.observations:
        options["visual_observations"] = list(graph.observations.values())
    handlers = {
        name: {"kind": spec["handler"]}
        for name, spec in graph.functions.items()
        if spec["handler"] != "none"
    }
    if handlers:
        options["classical_handlers"] = handlers
    extension = {"python": "py", "rust": "rs", "mlir": "mlir"}[language]
    return {
        "version": 2,
        "language": language,
        "program": graph.document(),
        "text": text,
        "suggested_path": f"routines/{graph.name}.{extension}",
        "parameters": [data for name, data in graph.parameters.items() if name in graph.uses],
        "entry": "lab_kernel"
        if language == "rust"
        else compiler.entry
        if language == "mlir"
        else graph.name,
        "carriers": list(graph.carriers),
        "routine_options": options,
        "source_map": compiler.source_map,
    }
