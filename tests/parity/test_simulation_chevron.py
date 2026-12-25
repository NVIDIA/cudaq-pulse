# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the shared chevron fixture against the Python CPU simulator."""

import json

import numpy as np

from .make_simulation_chevron_golden import GOLDEN, fixture


def test_simulation_chevron_matches_python():
    actual = fixture()
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for got, want in zip(actual.pop("cases"), expected.pop("cases"), strict=True):
        assert got["levels"] == want["levels"]
        assert np.shape(got["density"]) == np.shape(want["density"])
        difference = np.subtract(got["density"], want["density"])
        np.testing.assert_allclose(np.linalg.norm(difference, axis=-1), 0.0, atol=1e-9, rtol=0)
    # The dressed value comes from the Python runtime's LAPACK solve.
    np.testing.assert_allclose(
        actual.pop("anharmonicity_hz"), expected.pop("anharmonicity_hz"), rtol=1e-12, atol=0
    )
    assert actual == expected
