# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the Rust transition-carriers example against the Python simulator."""

import json

import numpy as np

from .make_transition_carriers_golden import GOLDEN, fixture


def test_transition_carriers_matches_python():
    expected = json.loads(GOLDEN.read_bytes())
    actual = fixture()
    assert actual["target"] == expected["target"]
    for got, want in zip(actual["cases"], expected["cases"], strict=True):
        assert got["windows"] == want["windows"]
        np.testing.assert_allclose(got["populations"], want["populations"], atol=1e-9, rtol=0)
