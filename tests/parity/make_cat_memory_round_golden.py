# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check two physical cat-chain parity measurements and their ancilla resets."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import OscillatorModel

MODES = (0, 2, 4, 6, 7)


@pulse.kernel
def joint(left, right, ancilla, amplitude: float):
    a, b = get_drive_line(left), get_drive_line(right)
    d, r = get_drive_line(ancilla), get_readout_line(ancilla)
    sync(a, b, d)
    drive(d, square(20, amplitude))
    wait(d, 480)
    drive(d, square(20, -amplitude))
    sync(a, b, d, r)
    return readout(r, square(200, 0.05))


def photons(a):
    return a.conj().T @ a


@pulse.kernel
def one_round(c0, c1, c2, a01, a12, left: float, right: float):
    s01 = joint(c0, c1, a01, left)
    s12 = joint(c1, c2, a12, right)
    d01, d12 = get_drive_line(a01), get_drive_line(a12)
    r01, r12 = get_readout_line(a01), get_readout_line(a12)
    sync(get_drive_line(c1), d01, d12, r01, r12)
    n = expectation(c1, photons)
    if s01:
        drive(d01, square(40, left))
    if s12:
        drive(d12, square(40, right))
    sync(d01, d12, r01, r12)
    return n


def main():
    chain = pulse.quantum_system("cat_chain:3")
    modes = {index: chain.physical_qudits[index] for index in MODES}
    system = pulse.quantum_system(
        name="cat memory checks",
        qudits={index: mode.replace(t1_us=0.0, t2_star_us=0.0) for index, mode in modes.items()},
        residual_zz=chain.residual_zz,
        clock_ghz=chain.clock_ghz,
        model=OscillatorModel(levels=dict.fromkeys(MODES, 2)),
    )
    handles = [system.qudit(mode.label) for mode in modes.values()]
    amplitudes = [
        (math.pi / 2) / (20 * modes[aux].drive.amplitude_scale_rad_per_ns) for aux in (6, 7)
    ]
    scheduled = pulse.compile(one_round, schedule="asap").lower(*handles, *amplitudes)
    cases = []
    for basis, fock, syndrome in [
        (0, "000", [0, 0]),
        (1, "100", [1, 0]),
        (2, "010", [1, 1]),
        (4, "001", [0, 1]),
    ]:
        state = np.zeros(32)
        state[basis] = 1.0
        result = pulse.simulate(scheduled, initial_state=state, dt_ns=0.5)
        cases.append(
            {
                "basis": basis,
                "fock": fock,
                "syndrome": syndrome,
                "probability": sum(
                    b.probability for b in result.branches if list(b.levels) == syndrome
                ),
                "photons": result.returned,
                "reset_excitation": [result.level_populations(aux)[1] for aux in handles[-2:]],
            }
        )
    Path(__file__).with_name("cat_memory_round.json").write_text(
        json.dumps(cases, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
