# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the packed stream, native build inputs, IR and schedule to Python's goldens."""

from __future__ import annotations

import json

import pytest

from tests.kernel.ir_corpus import CASES
from tests.parity.make_goldens import GOLDENS, UPDATE_VAR, corpus, main, record

pytestmark = pytest.mark.level0
_MANIFEST = corpus()


def test_goldens_cover_ir_corpus():
    ids = [case.name for case in CASES]
    assert len(ids) == len(set(ids))
    assert set(_MANIFEST) == set(ids)
    assert {path.stem for path in GOLDENS.glob("*.json")} == set(ids)


def test_refuse_regeneration_in_ci(monkeypatch):
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv(UPDATE_VAR, "1")
    with pytest.raises(SystemExit, match="CI checks the parity goldens"):
        main()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_matches_python_golden(case):
    path = GOLDENS / f"{case.name}.json"
    expected = json.loads(path.read_text(encoding="utf-8"))
    actual = record(case, _MANIFEST[case.name])
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key] == expected[key], f"{case.name}: {key} differs from the Python golden"
