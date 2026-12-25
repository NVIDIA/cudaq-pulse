#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A flux CZ written as a kernel, kept in the calibrations of
transmon_surface17, and called from another kernel by a name of its own.

On the chip of Krinner et al. (Nature 605, 669 (2022)) a CZ is made with flux
pulses: the data qubit's coupling line drives a net-zero pulse (Negirneac et
al., PRL 126, 220502 (2021)) and the auxiliary's parks it, both drive lines
are held, and each drive tone turns by a phase correction after the gate. The
gate is a kernel kept as the system's definition ``cz``; a shot binds it,
``cz = system.gate("cz")``, and calls it like any Python function.

Demonstrates:
  - A definition kernel that fetches each qudit's coupling line and takes
    its lengths as int values, each with the length it is written at
  - ``cz(aux, data, ...)``: the definition run from a kernel, its lines
    fetched by the call, its values given by keyword
  - The same schedule as the library's CZ written as Pulse MLIR,
    ``transmon_surface17_flux_cz()``
  - A gate called by name and a pulse written in place in one kernel: the
    quarter turn of the data qubit starts where the CZ ends
  - A kernel argument rebound by its name, and a number the call gives
    rebound by the name the call gives it, ``X2__D4.cz.<value>``
  - A length the call gives (the plateau), rebound: the kernel compiled
    again for it
"""

# [start imports]
import cudaq_pulse as pulse
from cudaq_pulse import Qudit
from cudaq_pulse.ops import (
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    shift_phase,
    square,
    tanh_ramp,
    wait,
    wf_sub,
)
from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz

# [end imports]


# [start cz definition]
@pulse.kernel
def flux_cz(
    amplitude: float,
    transition: float,
    park: float,
    phase_aux: float,
    phase_data: float,
    aux: Qudit,
    data: Qudit,
    plateau: int = 51,
    step: int = 2,
    ramp: int = 32,
    buffer: int = 8,
):
    """The CZ of a pair: net-zero flux on the data qubit, the auxiliary
    parked, both drive lines held, then each drive tone turned. Lengths are
    cycles of the program clock; a ramp is a tanh of 8 sigmas."""
    sigma = ramp / 8
    rise = tanh_ramp(ramp, amplitude, sigma)
    park_rise = tanh_ramp(ramp, park, sigma)
    # The data qubit: up, two transition sections, down, back to 0.
    data_flux = get_coupling_line(data)
    wait(data_flux, buffer)
    drive(data_flux, rise)
    drive(data_flux, square(plateau, amplitude))
    drive(data_flux, square(step, transition))
    drive(data_flux, square(step, -transition))
    # The ramp down starts at the top: this plateau is one cycle shorter.
    drive(data_flux, square(plateau - 1, -amplitude))
    drive(data_flux, wf_sub(rise, square(ramp, amplitude)))
    wait(data_flux, buffer)
    # The auxiliary: parked at +park, then -park, for the two halves.
    aux_flux = get_coupling_line(aux)
    wait(aux_flux, buffer)
    drive(aux_flux, park_rise)
    drive(aux_flux, square(plateau + step, park))
    drive(aux_flux, square(plateau - 1 + step, -park))
    drive(aux_flux, wf_sub(park_rise, square(ramp, park)))
    wait(aux_flux, buffer)
    # Both drive lines held for the gate, then each tone's correction.
    whole = 2 * (plateau + step + ramp + buffer) - 1
    aux_drive, data_drive = get_drive_line(aux), get_drive_line(data)
    wait(aux_drive, whole)
    wait(data_drive, whole)
    shift_phase(aux_drive.tone, phase_aux)
    shift_phase(data_drive.tone, phase_data)


# [end cz definition]

# [start system]
AUX, DATA = 10, 3  # X2 and D4
system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"cz": flux_cz})
aux, data = system.qudits[AUX], system.qudits[DATA]
print(f"gates kept: {sorted(system.mlir_definitions)}")
# [end system]


# [start kernel]
cz = system.gate("cz")


@pulse.kernel
def cz_then_x90(aux, data, amplitude: float, transition: float, park: float):
    """The CZ of the pair, then a quarter turn of the data qubit."""
    cz(
        aux,
        data,
        amplitude=amplitude,
        transition=transition,
        park=park,
        phase_aux=0.0,
        phase_data=0.0,
        plateau=51,
        step=2,
        ramp=32,
        buffer=8,
    )
    drive(get_drive_line(data), gaussian(40, 0.15, 10))


values = {"amplitude": -0.3015, "transition": -0.2985, "park": 0.2003}
program = pulse.compile(cz_then_x90, schedule="asap").lower(aux, data, **values)
for event in program.schedule:
    print(event.kind, event.qudit, event.start_cycles, event.duration_cycles)
print(f"values: {program.generic.parameters}")
# [end kernel]

# [start same as shipped]
# The library's CZ, written as Pulse MLIR: the same shot runs the same pulses.
shipped = system.replace(mlir_definitions={"cz": transmon_surface17_flux_cz()})
theirs = pulse.compile(cz_then_x90, schedule="asap").lower(
    shipped.qudits[AUX], shipped.qudits[DATA], **values
)


def rows(compiled):
    return [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in compiled.schedule]


print(f"same schedule as the shipped CZ: {rows(program) == rows(theirs)}")
assert rows(program) == rows(theirs)
# [end same as shipped]

# [start rebind]
# A kernel argument by its name; a number the call gives by the call's name.
swept = program.rebind({"transition": -0.3, "X2__D4.cz.phase_data": 0.1})
assert [e.start_cycles for e in swept.schedule] == [e.start_cycles for e in program.schedule]
print(f"rebound: {dict(zip(program.generic.parameters, swept.arguments, strict=True))}")
# A length the call gives: the kernel compiled again for it.
longer = program.rebind({"X2__D4.cz.plateau": 53})
print(
    f"gate and quarter turn: {float(program.duration):.1f} ns, then {float(longer.duration):.1f} ns"
)
# [end rebind]
