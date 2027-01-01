# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use the same SDK composition and tone allocation in the browser and on the host."""

import json

_RACK_LIMITS = (("parts", 512), ("lines", 512), ("wires", 512), ("measurements", 1024))


def _lines(items, constructor, role):
    seen = set()
    result = []
    for item in items:
        qudits = item["qudits"]
        tones = item["max_concurrent_tones"]
        if (
            not 2 <= len(qudits) <= 512
            or type(tones) is not int
            or not 1 <= tones <= len(qudits)
            or any(type(qudit) is not int or qudit < 0 for qudit in qudits)
        ):
            raise ValueError(
                f"A shared {role} line needs distinct carriers and a supported tone capacity."
            )
        for qudit in qudits:
            if qudit in seen:
                raise ValueError(
                    f"A carrier can belong to only one shared {role} line in the export."
                )
            seen.add(qudit)
        result.append(constructor(qudits, max_concurrent_tones=tones))
    return result


def decorate_outputs(request):
    from cudaq_pulse import _shared_lines
    from cudaq_pulse._system import Controller, ControlSystem, DriveLine, ReadoutLine

    program = request["program"]
    if program["format"] != "cudaq-pulse.controller/1":
        raise ValueError("Shared output decoration needs a controller format /1 artifact.")
    hardware = ControlSystem(
        controllers=[
            Controller(
                drive_lines=_lines(request["drive_lines"], DriveLine, "drive"),
                readout_lines=_lines(request["readout_lines"], ReadoutLine, "readout"),
            )
        ]
    )
    lines, events = program["lines"], program["events"]
    # A per-controller artifact can use a sparse set of globally allocated handles.
    handles = {line["line"]: index for index, line in enumerate(lines)}
    dense_events = [
        {
            "qudit": lines[handles[event["line"]]]["qudit"],
            **event,
            "line": handles[event["line"]],
        }
        if event.get("line") is not None
        else event
        for event in events
    ]
    slots = _shared_lines.flat(hardware, lines, dense_events)
    for event, decorated in zip(events, dense_events, strict=True):
        if "tone_slot" in decorated:
            event["tone_slot"] = decorated["tone_slot"]
    _shared_lines.framed(
        program, {line: slots[index] for line, index in handles.items() if index in slots}
    )
    return program


def electronics_request(action, body, build_rack, describe_rack):
    try:
        document = json.loads(body)
        if action == "derive":
            for field, limit in _RACK_LIMITS:
                if isinstance(document.get(field), list) and len(document[field]) > limit:
                    raise ValueError("This rack exceeds the browser composition size limit.")
            result = describe_rack(build_rack(document))
        elif action == "decorate":
            result = decorate_outputs(document)
        else:
            raise ValueError("Unknown control electronics operation.")
        return json.dumps({"result": result}, allow_nan=False)
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
    ) as error:
        return json.dumps({"error": str(error) or type(error).__name__})
