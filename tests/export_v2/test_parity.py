# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run format /2 on the packed programs selected by the Rust parity corpus."""

from __future__ import annotations

import pytest

from tests.parity.controller_program import packed_program
from tests.parity.make_goldens import corpus


@pytest.mark.level1
@pytest.mark.parametrize("name", [name for name, case in corpus().items() if case["export_v2"]])
def test_packed_parity_export(name):
    assert (
        packed_program(name).export_to_controller(version=2)["format"] == "cudaq-pulse.controller/2"
    )
