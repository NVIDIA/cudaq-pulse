# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The nightly format /2 differential on small generated pulse programs."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import PhysicalQudit
from hypothesis import given, seed, settings
from hypothesis import strategies as st

TARGET = pulse.quantum_system(
    name="generated-controller-export",
    qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-3.0e8)},
    clock_ghz=2.0,
)


@pytest.mark.nightly
@seed(20261225)
@settings(max_examples=40, deadline=None, database=None)
@given(
    st.lists(
        st.tuples(st.integers(1, 8), st.integers(-16, 16), st.booleans()), min_size=1, max_size=8
    ),
    st.sampled_from([None, 2.0, 3.0, 4.0]),
)
def test_generated_controller_v2(pulses, sample_rate):
    @pulse.kernel
    def generated(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for length, amplitude, measure in pulses:
            drive(d, gaussian(length * 8, amplitude / 32.0, length))
            if measure:
                sync(d, r)
                result = readout(r, square(24, 0.05))
                sync(r, d)
                if result:
                    drive(d, square(8, -amplitude / 32.0))

    scheduled = pulse.compile(generated, quantum_system=TARGET).lower(TARGET.qudits[0])
    assert (
        scheduled.export_to_controller(sample_rate, version=2)["format"]
        == "cudaq-pulse.controller/2"
    )
