# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trajectories on the GPU are the CPU's, shot for shot, for one seed."""

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import (
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
)
from cudaq_pulse.quantum_systems.cat import CatModel

BIG = pulse.quantum_system("cat_chain:2").replace(
    model=CatModel(cats={0: 1, 2: 3}, photons=4.0, levels={0: 40, 1: 16, 2: 20, 3: 4, 4: 2})
)


@pulse.kernel
def pumped(s, b):
    p, d = get_coupling_line(s, b), get_drive_line(b)
    sync(get_drive_line(s), d, p)
    drive(d, square(100, 0.5))
    sync(d, p)
    drive(p, square(200, 1.0), tone=p.tone)


@pulse.kernel
def shaped(s, b):
    d = get_drive_line(b)
    sync(get_drive_line(s), d)
    drive(d, gaussian(200, 0.5, 40.0))


@pulse.kernel
def measured(s, b):
    d, r = get_drive_line(b), get_readout_line(b)
    sync(get_drive_line(s), d, r)
    drive(d, square(100, 0.5))
    sync(d, r)
    if readout(r, square(64, 0.2)):
        sync(d, r)
        drive(d, gaussian(100, 0.4, 20.0))


@pytest.mark.gpu
@pytest.mark.parametrize("program", [pumped, shaped, measured])
def test_the_gpu_takes_the_cpu_trajectories(program):
    pytest.importorskip("cupy")
    qudits = BIG.qudit("C0"), BIG.qudit("B0")
    cpu = pulse.simulate(program, *qudits, shots_count=100, seed=1)
    gpu = pulse.simulate(program, *qudits, shots_count=100, seed=1, backend="gpu")
    assert gpu.dims == cpu.dims == (40, 16)
    for qudit in qudits:
        np.testing.assert_allclose(
            gpu.level_populations(qudit), cpu.level_populations(qudit), atol=1e-8
        )
