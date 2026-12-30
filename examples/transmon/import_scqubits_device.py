# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile and simulate a Pulse kernel on a device imported from scqubits."""

from math import pi

import cudaq_pulse as pulse
import scqubits as scq  # pyright: ignore[reportMissingImports]
from cudaq_pulse.ops import drive, get_drive_line, square


@pulse.kernel
def excite(qudit, amplitude: float):
    drive(get_drive_line(qudit), square(200, amplitude))


def main():
    transmon = scq.Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30, truncated_dim=4)
    resonator = scq.Oscillator(E_osc=7.5, truncated_dim=4)
    space = scq.HilbertSpace([transmon, resonator])
    quadrature = resonator.creation_operator() + resonator.annihilation_operator()
    space.add_interaction(g_strength=0.05, op1=transmon.n_operator, op2=(quadrature, resonator))
    device = pulse.QuantumSystem.from_spectrum(
        space, name="scqubits-chip", energy_unit="GHz", levels=4, t1_us=80.0, t2_star_us=60.0
    )
    program = pulse.compile(excite).lower(device.qudits[0], pi / 100.0)
    result = pulse.simulate(program)
    assert result.density_matrix.shape == (4, 4)
    print(f"Physical IDs: {list(device.physical_qudits)}")
    print(f"Scheduled events: {len(program.schedule)}")
    print(f"Excited state population: {result.level_population(1):.4f}")


if __name__ == "__main__":
    main()
