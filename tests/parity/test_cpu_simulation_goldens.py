# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep the dense CPU integration corpus tied to the NumPy propagator."""

import json

import numpy as np
import pytest

from .make_cpu_simulation_goldens import GOLDEN, evolve


@pytest.mark.parametrize(
    "case", json.loads(GOLDEN.read_text(encoding="utf-8")), ids=lambda c: c["name"]
)
def test_cpu_simulation_matches_python(case):
    np.testing.assert_allclose(evolve(case), case["density"], rtol=1e-12, atol=1e-13)
