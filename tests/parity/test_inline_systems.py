# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the Python side of the inline Rust system-reader corpus."""

import json

import pytest
from cudaq_pulse import QuantumSystem, QuantumSystemDefinitionError
from cudaq_pulse._target import canonical_bytes, export

from .make_system_goldens import FRAME_FREQUENCIES, SYSTEMS, frame_frequency_data, system_data
from .test_system_targets import _compare_derived


def test_frame_frequencies_match_python():
    assert json.loads(FRAME_FREQUENCIES.read_bytes()) == frame_frequency_data()


@pytest.mark.parametrize("target_path", sorted(SYSTEMS.glob("*.target.json")))
def test_inline_target_matches_python(target_path):
    name = target_path.name.removesuffix(".target.json")
    path = SYSTEMS / f"{name}.json"
    source = json.loads(path.read_bytes())
    system = QuantumSystem.from_dict(source)
    raw = target_path.read_bytes()
    saved = json.loads(raw)
    assert canonical_bytes(saved) == raw
    actual = export(system)
    _compare_derived(actual.pop("derived_numeric"), saved.pop("derived_numeric"))
    assert canonical_bytes(actual) == canonical_bytes(saved)

    normalized = SYSTEMS / f"{name}.system.json"
    if normalized.is_file():
        path = normalized
    assert canonical_bytes(system_data(system, source)) == canonical_bytes(
        json.loads(path.read_bytes())
    )


def _invalid_cases():
    for case in json.loads((SYSTEMS / "problems.json").read_bytes()):
        if case["kind"] == "invalid":
            yield pytest.param(case, id=case["name"])


@pytest.mark.parametrize("case", list(_invalid_cases()))
def test_inline_invalid_paths_match_python(case):
    with pytest.raises(QuantumSystemDefinitionError) as error:
        QuantumSystem.from_dict(case["input"])
    assert {problem.path for problem in error.value.problems} == set(case["paths"])
