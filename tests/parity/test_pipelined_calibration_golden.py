# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the Rust calibration pipeline's Python reference."""

import json

import numpy as np

from .make_pipelined_calibration_golden import GOLDEN, fixture


def test_pipelined_calibration_matches_python():
    actual, expected = fixture(), json.loads(GOLDEN.read_bytes())
    for field, tolerance in (
        ("probabilities", 1e-9),
        ("normals", 1e-14),
        ("settings", 1e-14),
    ):
        np.testing.assert_allclose(actual.pop(field), expected.pop(field), atol=tolerance, rtol=0)
    simulation = actual.pop("simulation")
    for key, value in expected.pop("simulation").items():
        np.testing.assert_allclose(simulation[key], value, rtol=1e-12, atol=0)
    assert actual == expected
