# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the flux tuning samples that the Rust simulator interpolates."""

import json

import cudaq_pulse as pulse
import numpy as np

from .make_flux_cz_golden import GOLDEN, PAIR, probe, tuning_table


def test_flux_cz_lookup_matches_calibrated_tuning():
    reference = json.loads(GOLDEN.read_bytes())
    system = pulse.quantum_system("transmon_surface17")
    for carrier, table in zip(PAIR, reference["tuning"], strict=True):
        actual = tuning_table(system.physical_qudits[carrier], (r[0] for r in table))
        np.testing.assert_allclose(actual, table, atol=1e-5, rtol=1e-12)


def test_sampled_flux_probe_matches_python():
    reference = json.loads(GOLDEN.read_bytes())["probe"]
    actual = probe()
    np.testing.assert_allclose(actual.pop("coherences"), reference.pop("coherences"), atol=1e-10)
    assert actual == reference
