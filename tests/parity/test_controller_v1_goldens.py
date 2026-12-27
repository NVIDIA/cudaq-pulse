# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the default Python controller export with its format /1 references."""

import json

import pytest

from tests._sources import whole_tree
from tests.export_v2.plugin import canonical
from tests.parity.make_controller_v1_goldens import (
    ABI_CASES,
    GOLDENS,
    abi_fixture,
    compare,
    export_cases,
    golden_path,
    payload,
)

CASES = export_cases()


@pytest.mark.parametrize("name", CASES)
def test_controller_format_1_matches_the_python_golden(name):
    data = payload(CASES[name])
    compare(golden_path(name, data), data)


def test_every_controller_format_1_golden_names_a_case():
    names = [path.name.split(".json", 1)[0] for path in GOLDENS.iterdir()]
    assert len(names) == len(CASES)
    assert set(names) == set(CASES)


def test_controller_format_1_abi_inputs_and_statuses_match_the_python_oracle():
    assert abi_fixture() == ABI_CASES.read_bytes()


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's toy backend example")
def test_toy_backend_validation_inputs_match_the_python_oracle():
    from tests.parity.make_toy_backend_validation import GOLDEN as TOY_BACKEND_GOLDEN
    from tests.parity.make_toy_backend_validation import payload as toy_backend_payload

    assert toy_backend_payload() == TOY_BACKEND_GOLDEN.read_bytes()


def test_the_abi_target_keeps_the_controller_limits_used_by_the_python_export():
    index = json.loads(ABI_CASES.read_bytes())
    target = index["validation_programs"]["validation--wait"]["target"]
    (controller,) = target["control_system"]["controllers"]
    expected = json.loads((GOLDENS / "validation--wait.json").read_bytes())
    assert controller["clock_ratio"] == [1, 1]
    assert controller["limits"]["clock_ghz"] == expected["limits"]["clock_ghz"] == 1.0


def test_a_deliberately_changed_controller_field_fails_byte_comparison(tmp_path):
    data = payload(CASES["validation--readout"])
    program = json.loads(data)
    program["clock_ghz"] += 1.0
    changed = tmp_path / "changed.json"
    changed.write_bytes(canonical(program))
    with pytest.raises(AssertionError, match="format /1 bytes differ for changed.json"):
        compare(changed, data)
