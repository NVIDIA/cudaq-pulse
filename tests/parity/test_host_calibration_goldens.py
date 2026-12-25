# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the Rust host calibration oracle tied to Python's estimators."""

import json

import pytest

from tests.parity.make_host_calibration_goldens import GOLDEN, payload


def test_host_calibration_oracle_matches_python():
    recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))
    computed = json.loads(payload())
    assert computed.keys() == recorded.keys()
    for name, rows in computed.items():
        for actual, expected in zip(rows, recorded[name], strict=True):
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12), name
