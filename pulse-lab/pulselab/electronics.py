# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build CUDA-Q Pulse control electronics from a versioned Lab JSON document."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from inspect import signature
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cudaq_pulse.electronics import System


_KINDS = (
    "Reference",
    "Sequencer",
    "DAC",
    "ADC",
    "Tones",
    "Memory",
    "Discriminator",
    "DigitalLink",
    "FineDelay",
    "Output",
    "Input",
    "Stage",
    "Cable",
    "Attenuator",
    "Amplifier",
)
_REFERENCES = {
    "Sequencer": ("reference",),
    "Output": ("sequencer", "dacs", "tones", "memory", "fine_delay"),
    "Input": ("sequencer", "adc", "discriminator", "tones"),
}
_OPTIONAL_REFERENCES = {("Sequencer", "reference"), ("Output", "fine_delay")}


def _object(value, where):
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise TypeError(f"{where} must be a JSON object")
    return value


def _keys(value, where, required, optional=()):
    missing = sorted(set(required) - value.keys())
    if missing:
        raise ValueError(f"{where} is missing {', '.join(missing)}")
    extra = sorted(value.keys() - set(required) - set(optional))
    if extra:
        raise ValueError(f"{where} has unknown fields {', '.join(extra)}")


def _array(value, where):
    if type(value) is not list:
        raise TypeError(f"{where} must be a JSON array")
    return value


def _id(value, where):
    if type(value) is not str:
        raise TypeError(f"{where} must be a string ID")
    if not value or value != value.strip() or not value.isprintable():
        raise ValueError(f"{where} must be a nonempty printable ID without surrounding whitespace")
    return value


def _entries(document, collection, required, optional=()):
    entries = {}
    for index, row in enumerate(_array(document.get(collection, []), collection)):
        where = f"{collection}[{index}]"
        entry = _object(row, where)
        _keys(entry, where, ("id", *required), optional)
        identifier = _id(entry["id"], f"{where}.id")
        if identifier in entries:
            raise ValueError(f"Duplicate ID {identifier!r} in {collection}")
        entries[identifier] = entry
    return entries


def _lookup(entries, value, where, kind):
    identifier = _id(value, where)
    if identifier not in entries:
        raise ValueError(f"{where} refers to unknown {kind} {identifier!r}")
    return entries[identifier]


def _number(value, where):
    if type(value) not in (int, float):
        raise TypeError(f"{where} must be a number")
    if type(value) is float and not isfinite(value):
        raise ValueError(f"{where} must be finite")
    return value


def _carrier(value, where):
    if type(value) is not int:
        raise TypeError(f"{where}.carrier must be an integer")
    if value < 0:
        raise ValueError(f"{where}.carrier must be zero or greater")
    return value


def _construct(where, constructor, /, *args, **fields):
    try:
        return constructor(*args, **fields)
    except TypeError as error:
        raise TypeError(f"{where}: {error}") from error
    except (ValueError, ArithmeticError) as error:
        raise ValueError(f"{where}: {error}") from error


def _part_dependencies(kind, fields, entries, where):
    references = {}
    for key, value in fields.items():
        field = f"{where}.{key}"
        if key == "dacs":
            references[key] = tuple(
                _lookup(entries, item, f"{field}[{index}]", "part")["id"]
                for index, item in enumerate(_array(value, field))
            )
        elif key in _REFERENCES.get(kind, ()):
            if value is not None or (kind, key) not in _OPTIONAL_REFERENCES:
                references[key] = _lookup(entries, value, field, "part")["id"]
        elif key == "band_hz":
            if value is not None:
                for index, frequency in enumerate(_array(value, field)):
                    _number(frequency, f"{field}[{index}]")
        else:
            _number(value, field)
    return references


def _build_parts(api, entries):
    constructors = {kind: getattr(api, kind) for kind in _KINDS}
    signatures = {kind: signature(constructor) for kind, constructor in constructors.items()}
    dependencies = TopologicalSorter()
    definitions = {}
    for identifier, entry in entries.items():
        where = f"Part {identifier!r}"
        kind = entry["kind"]
        if type(kind) is not str:
            raise TypeError(f"{where}.kind must be a string")
        if kind not in constructors:
            raise ValueError(f"{where} has unknown kind {kind!r}")
        fields = _object(entry["fields"], f"{where}.fields")
        _construct(where, signatures[kind].bind, **fields)
        references = _part_dependencies(kind, fields, entries, where)
        definitions[identifier] = constructors[kind], fields, references
        dependencies.add(identifier)
        for reference in references.values():
            dependencies.add(
                identifier, *(reference if isinstance(reference, tuple) else (reference,))
            )

    parts = {}
    try:
        for identifier in dependencies.static_order():
            constructor, fields, references = definitions[identifier]
            kwargs = dict(fields)
            for key, reference in references.items():
                kwargs[key] = (
                    [parts[item] for item in reference]
                    if isinstance(reference, tuple)
                    else parts[reference]
                )
            parts[identifier] = _construct(f"Part {identifier!r}", constructor, **kwargs)
    except CycleError as error:
        cycle = " -> ".join(error.args[1])
        raise ValueError(f"Electronics part references form a cycle: {cycle}") from error

    # System uses declaration order when assigning controller indices.
    return {identifier: parts[identifier] for identifier in entries}


def _build_lines(api, entries, parts):
    lines = []
    for identifier, line in entries.items():
        where = f"Line {identifier!r}"
        kind = line["kind"]
        if type(kind) is not str or kind not in ("drive", "probe", "return"):
            raise ValueError(f"{where} kind must be drive, probe, or return")
        element = _construct(where, api.QuantumElement, _carrier(line["carrier"], where))
        terminal = _lookup(parts, line["terminal"], f"{where}.terminal", "part")
        stages = [
            _lookup(parts, stage, f"{where}.stages[{index}]", "part")
            for index, stage in enumerate(_array(line["stages"], f"{where}.stages"))
        ]
        if kind == "return":
            lines.append(_construct(where, api.Line, element.readout, *stages, terminal))
        else:
            port = element.drive if kind == "drive" else element.readout
            lines.append(_construct(where, api.Line, terminal, *stages, port))
    return lines


def _build_wires(api, entries, parts):
    wires = {}
    for identifier, wire in entries.items():
        where = f"Wire {identifier!r}"
        source = _lookup(parts, wire["source"], f"{where}.source", "part")
        target = _lookup(parts, wire["target"], f"{where}.target", "part")
        via = (
            None if wire.get("via") is None else _lookup(parts, wire["via"], f"{where}.via", "part")
        )
        wires[identifier] = _construct(where, api.Wire, source, target, via=via)
    return wires


def _measurements(api, rows, wires):
    measured = {}
    for index, row in enumerate(_array(rows, "measurements")):
        where = f"measurements[{index}]"
        measurement = _object(row, where)
        kind = measurement.get("kind")
        if type(kind) is not str:
            raise TypeError(f"{where}.kind must be a string")
        if kind == "wire":
            _keys(measurement, where, ("kind", "wire", "ns"))
            key = _lookup(wires, measurement["wire"], f"{where}.wire", "wire")
        elif kind in ("round_trip", "probe"):
            _keys(measurement, where, ("kind", "carrier", "ns"))
            readout = api.QuantumElement(_carrier(measurement["carrier"], where)).readout
            key = readout.probe if kind == "probe" else readout
        else:
            raise ValueError(f"{where}.kind must be wire, round_trip, or probe")
        if key in measured:
            raise ValueError(f"{where} repeats a measurement for the same {kind}")
        measured[key] = _number(measurement["ns"], f"{where}.ns")
    return measured


def build_system(document: object) -> System:
    """Resolve component IDs and let CUDA-Q Pulse derive the control system."""
    document = _object(document, "Electronics document")
    _keys(
        document, "Electronics document", ("version", "parts", "lines"), ("wires", "measurements")
    )
    if type(document["version"]) is not int or document["version"] != 1:
        raise ValueError("Electronics document version must be 1")

    from cudaq_pulse import electronics as api

    parts = _build_parts(api, _entries(document, "parts", ("kind", "fields")))
    lines = _build_lines(
        api, _entries(document, "lines", ("kind", "carrier", "terminal", "stages")), parts
    )
    wires = _build_wires(api, _entries(document, "wires", ("source", "target"), ("via",)), parts)
    measured = _measurements(api, document.get("measurements", []), wires)
    return _construct(
        "Electronics system",
        api.System,
        parts=parts,
        lines=lines,
        wires=list(wires.values()),
        measured=measured,
    )


def describe_system(system: System) -> dict[str, object]:
    """Return the upstream control system document and its explanatory text."""
    return {
        "control_system": system.control_system.as_dict(),
        "graph": system.graph(),
        "explanation": system.explain(),
    }
