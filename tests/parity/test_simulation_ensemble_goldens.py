# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the Rust measurement and expectation fixture tied to Python simulation."""

import json

import numpy as np
import pytest

from .make_simulation_ensemble_goldens import GOLDEN, oracle

CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("expected", CASES, ids=lambda case: str(case["angle"]))
def test_ensemble_matches_python(expected):
    actual = oracle(expected["angle"])
    assert actual["measurements"] == expected["measurements"]
    np.testing.assert_allclose(actual["density"], expected["density"], atol=1e-9, rtol=0)
    for got, want in zip(actual["branches"], expected["branches"], strict=True):
        assert got[0] == want[0]
        assert got[1] == pytest.approx(want[1], abs=1e-9, rel=0)
        np.testing.assert_allclose(got[2], want[2], atol=1e-9, rtol=0)
