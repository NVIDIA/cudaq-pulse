# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A followed virtual Z (issue #698): when the drive line is more delayed than
the coupling line, compile must not place the change inside a pump that
``simulate`` then refuses. It places the change where the pump allows it, or
refuses the program by name."""

from __future__ import annotations

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import drive, get_coupling_line, get_drive_line, shift_phase, square, wait

from tests.test_load_coupling_lines import control_system, quantum_system


@pulse.kernel
def z_during_pump(a, b, theta: float):
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    wait(c, 16)
    drive(c, square(16, 0.4), tone=c.tone)  # the pump, cycles 16 to 32
    shift_phase(da.tone, theta)  # no sync: on the drive line's own timeline
    drive(da, square(16, 0.5))


def _ground_state_dm() -> np.ndarray:
    psi = np.zeros(12, complex)  # 4 x 3 levels of quantum_system()
    psi[0] = 1.0
    return np.outer(psi, psi.conj())


# The drive line's delay (ns) over the coupling line's. 0 is the control.
@pytest.mark.parametrize("drive_ns", [0.0, 4.0, 8.0, 9.0, 10.0, 12.0, 14.0, 20.0])
def test_a_compiled_program_is_never_one_simulate_refuses(drive_ns):
    qs = quantum_system(control_system(coupling_ns=0.0, drive_ns=drive_ns))
    try:
        program = pulse.compile(z_during_pump, quantum_system=qs).lower(
            qs.qudits[0], qs.qudits[1], 0.3
        )
    except pulse.CompilationError as refused:
        # Refusing at compile is allowed, by name.
        assert "before or after that drive" in str(refused)
        return
    # What compile hands over, simulate must take.
    pulse.simulate(program, initial_state=_ground_state_dm())


# The pump plays 8-16 ns. A change at its start or end is fine; one strictly
# inside is refused, and compile is where that is said.
@pytest.mark.parametrize(
    ("drive_ns", "refused"),
    [(4.0, False), (8.0, False), (9.0, True), (12.0, True), (14.0, True), (20.0, False)],
)
def test_compile_refuses_a_followed_change_strictly_inside_a_pump(drive_ns, refused):
    qs = quantum_system(control_system(coupling_ns=0.0, drive_ns=drive_ns))

    def compile_it():
        return pulse.compile(z_during_pump, quantum_system=qs).lower(
            qs.qudits[0], qs.qudits[1], 0.3
        )

    if refused:
        with pytest.raises(pulse.CompilationError, match="before or after that drive"):
            compile_it()
    else:
        compile_it()
