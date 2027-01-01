# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference substitution for embedded visual block snapshots."""

import hashlib

from .visual_catalog import OPERATIONS

SPECS = {entry["kind"]: entry for entry in OPERATIONS}
REFERENCE_TYPES = {"measurement", "waveform", "probe", "pending", "numeric_result"}


def qualified(prefix, name):
    if not isinstance(name, str) or not name:
        raise ValueError("Declare an output name before using it in a reusable block")
    value = f"{prefix}:{name}"
    if len(value) > 120:
        return "included:" + hashlib.sha256(value.encode()).hexdigest()
    return value


def binding(mapping, name, label):
    if not isinstance(name, str) or name not in mapping:
        raise ValueError(f"No binding for {label} {name!r}")
    return mapping[name]


def rewrite_operations(
    operations, prefix, channels, parameters, carriers, depth=0, operation_prefix=None
):
    if depth > 16 or not isinstance(operations, list) or len(operations) > 1000:
        raise ValueError("A reusable block has too many operations or nested regions")

    def channel(value):
        return binding(channels, value, "channel port")

    def scalar(value):
        if isinstance(value, str):
            return binding(parameters, value, "parameter port")
        if isinstance(value, dict) and "op" in value:
            return {
                name: scalar(item) if name in ("left", "right", "value") else item
                for name, item in value.items()
            }
        return value

    def reference(value):
        return qualified(prefix, value) if value else value

    def condition(value):
        if not isinstance(value, dict):
            return value
        return {
            operation: (
                reference(argument)
                if operation == "measurement"
                else condition(argument)
                if operation == "not"
                else [condition(item) for item in argument]
                if isinstance(argument, list)
                else argument
            )
            for operation, argument in value.items()
        }

    result = []
    for index, raw in enumerate(operations):
        if (
            not isinstance(raw, dict)
            or not isinstance(raw.get("kind"), str)
            or raw["kind"] not in SPECS
        ):
            raise ValueError("A reusable block contains an unknown operation")
        definition = SPECS[raw["kind"]]
        operation = dict(raw)
        operation["id"] = qualified(
            operation_prefix or prefix, raw.get("id", f"op-{depth}-{index + 1}")
        )
        if raw["kind"] == "include":
            declarations = raw.get("bindings", {})
            outputs = raw.get("outputs", {})
            if not isinstance(declarations, dict) or not isinstance(outputs, dict):
                raise ValueError("An included block needs binding and output objects")
            positional = declarations.get("channels", {})
            numeric = declarations.get("parameters", {})
            if not isinstance(positional, dict) or not isinstance(numeric, dict):
                raise ValueError("Included channel and parameter bindings must be objects")
            operation["bindings"] = {
                "channels": {port: channel(value) for port, value in positional.items()},
                "parameters": {port: scalar(value) for port, value in numeric.items()},
            }
            operation["outputs"] = {port: reference(output) for port, output in outputs.items()}
        elif raw["kind"] == "definition_call":
            if isinstance(raw.get("carriers"), list):
                operation["carriers"] = [carriers.get(item, item) for item in raw["carriers"]]
            if isinstance(raw.get("results"), list):
                operation["results"] = [reference(item) for item in raw["results"]]
        for field in definition["fields"]:
            name, type = field["name"], field["type"]
            value = raw.get(name, field["default"])
            if type == "channel":
                operation[name] = channel(value)
            elif type == "channels" and value:
                if not isinstance(value, list):
                    raise ValueError("A channel set must be an array")
                operation[name] = [channel(item) for item in value]
            elif type in REFERENCE_TYPES or name in ("result", "in_time_result", "carry"):
                operation[name] = reference(value)
            elif type == "scalar" and isinstance(value, (str, dict)):
                operation[name] = scalar(value)
            elif name == "levels" and isinstance(value, list):
                operation[name] = [
                    [scalar(cell) for cell in row] if isinstance(row, list) else row
                    for row in value
                ]
            elif name == "expression":
                operation[name] = condition(value)
            elif name == "arguments" and isinstance(value, list):
                operation[name] = [
                    {
                        **argument,
                        "measurements": [
                            reference(item) for item in argument.get("measurements", [])
                        ],
                    }
                    if isinstance(argument, dict) and argument.get("type") == "bits"
                    else {**argument, "value": scalar(argument.get("value"))}
                    if isinstance(argument, dict)
                    else argument
                    for argument in value
                ]
            elif name == "moves" and isinstance(value, list):
                operation[name] = [
                    {**item, "carrier": carriers.get(item.get("carrier"), item.get("carrier"))}
                    if isinstance(item, dict)
                    else item
                    for item in value
                ]
        for region in definition.get("regions", []):
            key = region["name"]
            operation[key] = rewrite_operations(
                raw.get(key, []),
                prefix,
                channels,
                parameters,
                carriers,
                depth + 1,
                operation_prefix=f"{operation['id']}:{key}",
            )
        result.append(operation)
    return result
