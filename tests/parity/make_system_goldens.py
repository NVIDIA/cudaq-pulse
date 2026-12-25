# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate Python's targets, normalized definitions, and invalid paths."""

import json
from pathlib import Path

from cudaq_pulse import QuantumSystem, QuantumSystemDefinitionError
from cudaq_pulse._target import canonical_bytes, export

SYSTEMS = Path(__file__).with_name("systems")


def system_data(system, source):
    data = system.as_dict()
    # Preserve the file's writer version across Python builds.
    if "written_by" in source:
        data["written_by"] = source["written_by"]
    else:
        data.pop("written_by")
    return data


def main():
    for path in sorted(SYSTEMS.glob("*.json")):
        if path.name == "problems.json" or path.name.endswith((".system.json", ".target.json")):
            continue
        source = json.loads(path.read_bytes())
        system = QuantumSystem.from_dict(source)
        target = path.with_suffix(".target.json")
        target.write_bytes(canonical_bytes(export(system)))
        normalized = path.with_suffix(".system.json")
        data = canonical_bytes(system_data(system, source))
        if data != canonical_bytes(source):
            normalized.write_bytes(data)
        else:
            normalized.unlink(missing_ok=True)

    path = SYSTEMS / "problems.json"
    problems = json.loads(path.read_bytes())
    for case in problems:
        if case["kind"] != "invalid":
            continue
        try:
            QuantumSystem.from_dict(case["input"])
        except QuantumSystemDefinitionError as error:
            case["paths"] = sorted({problem.path for problem in error.problems})
        else:
            raise ValueError(f"invalid system accepted: {case['name']}")
    path.write_text(json.dumps(problems, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
