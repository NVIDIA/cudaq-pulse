#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A flux CZ on transmon_surface17, written as a kernel and kept in the system's calibrations.

On the chip of Krinner et al. (Nature 605, 669 (2022)) a CZ is made with flux
pulses: the data qubit is pulsed up to the pair's interaction frequency, and
the auxiliary qubit is parked so that its 1-2 transition sits there too. The
states |11> and |20> then swap and come back with a sign: a CZ. The data
qubit's pulse is net-zero (Negirneac et al., PRL 126, 220502 (2021)): two
plateaus of opposite flux, which give the same frequency because a
transmon's frequency is even in flux about its sweet spot, joined by short
transition sections. Both qubits' pulses ramp up and down smoothly, so that
their 0-1 states follow the flux and do not swap.

Demonstrates:
  - The CZ as one kernel kept as a calibration definition: pulses on the
    coupling line of each qudit (its flux line), both drive lines held for
    the gate, and a phase correction of each drive tone after it; its
    lengths int values, each with the length it is written at
  - A shot kernel that calls the gate by a name of its own,
    ``cz = system.gate("cz")``: the amplitudes and phase corrections its
    float arguments, the plateau, step, ramp and buffer lengths numbers the
    call names after the pair, X2__D4.cz.<name>
  - The same schedule and the same simulated state as the library's CZ
    written as Pulse MLIR, transmon_surface17_flux_cz()
  - The conditional phase, the leakage and the swap of |01> and |10>, from
    the simulator; the phase corrections set from the phases each qubit gathers
  - The CZ's error from the simulation's ``gate_error``: with the qubits'
    decay, and without it
  - ``rebind`` of a value (nothing scheduled again) and of a length (the
    shot compiled again)
"""

# [start imports]
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse import Qudit
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    shift_phase,
    square,
    tanh_ramp,
    wait,
    wf_sub,
)
from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz
from cudaq_pulse.quantum_systems.tuning import FluxTuning

# [end imports]
# [start constants]
AUX, DATA = 10, 3  # X2 and D4: the pair the CZ is shown on
PAIR = "X2__D4"
# [end constants]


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
system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"cz": flux_cz})
system = pulse.QuantumSystem.from_dict(system.as_dict())  # as a system file keeps it
aux, data = system.physical_qudits[AUX], system.physical_qudits[DATA]
cz_slot = system.coupling(system.qudits[AUX], system.qudits[DATA]).get_calibration(pulse.gates.CZ)
assert cz_slot.interaction_frequency_hz is not None  # the chip's calibrated CZ states it
interaction_hz: float = cz_slot.interaction_frequency_hz
for qudit in (aux, data):
    print(f"{qudit.label} idles at {qudit.frequency_hz / 1e9:.3f} GHz")
print(f"{aux.label}-{data.label}: interaction at {interaction_hz / 1e9:.3f} GHz")
print(f"program clock {system.clock_ghz} GHz; gates kept: {sorted(system.mlir_definitions)}")
# [end system]

# [start amplitudes]
# The data qubit's flux offset that puts it at the interaction frequency, and
# the auxiliary's that puts its 1-2 transition there, less a calibrated
# offset that closes the swap at the plateaus' length.
PARK_OFFSET_HZ = -1.125e6
# Both qudits carry a flux tuning in the shipped calibration.
assert isinstance(aux.tuning, FluxTuning) and isinstance(data.tuning, FluxTuning)
aux_tuning: FluxTuning = aux.tuning
data_tuning: FluxTuning = data.tuning
amplitude = float(data_tuning.amplitude_for(interaction_hz))


def park_for(offset_hz: float) -> float:
    """The auxiliary's flux offset that puts its 1-2 transition *offset_hz*
    from the interaction frequency."""
    park = 0.0
    for _ in range(4):
        _, anharmonicity = aux_tuning(park)
        park = float(aux_tuning.amplitude_for(interaction_hz + offset_hz - anharmonicity))
    return park


park = park_for(PARK_OFFSET_HZ)
print(f"data {amplitude:+.4f} flux quanta, auxiliary {park:+.4f} flux quanta")
print(f"auxiliary 1-2 transition at {sum(aux_tuning(park)) / 1e9:.4f} GHz")
# [end amplitudes]

# [start shot]
cz = system.gate("cz")


@pulse.kernel
def shot(
    aux, data, amplitude: float, transition: float, park: float, phase_aux: float, phase_data: float
):
    """The CZ of the pair, called by the name the program gives it. Its
    amplitudes and phase corrections are the shot's arguments; its lengths,
    in cycles of the program clock, are numbers the call names
    X2__D4.cz.<name>."""
    cz(
        aux,
        data,
        amplitude=amplitude,
        transition=transition,
        park=park,
        phase_aux=phase_aux,
        phase_data=phase_data,
        plateau=51,
        step=2,
        ramp=32,
        buffer=8,
    )


# [end shot]

# [start values]
values = {
    "amplitude": amplitude,
    "transition": 0.99 * amplitude,
    "park": park,
    "phase_aux": 0.0,
    "phase_data": 0.0,
}
compiled = pulse.compile(shot, schedule="asap")
program = compiled.lower(system.qudits[AUX], system.qudits[DATA], **values)
for event in program.schedule:
    if event.kind == "drive":
        print(event.kind, event.start_cycles, event.duration_cycles)
print(f"gate length: {float(program.duration)} ns")
# [end values]

# [start same as shipped]
# The library ships the same gate written as Pulse MLIR text. The shot
# compiled on a system that keeps that text instead places the same pulses,
# and the simulator ends in the same state.
shipped = system.replace(mlir_definitions={"cz": transmon_surface17_flux_cz()})
written = compiled.lower(shipped.qudits[AUX], shipped.qudits[DATA], **values)
for plateau in (51, 53):
    ours = program.rebind({f"{PAIR}.cz.plateau": plateau})
    theirs = written.rebind({f"{PAIR}.cz.plateau": plateau})
    rows = [
        [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in p.schedule]
        for p in (ours, theirs)
    ]
    states = [pulse.simulate(p, levels=3).density_matrix for p in (ours, theirs)]
    difference = float(np.max(np.abs(states[0] - states[1])))
    print(
        f"plateau {plateau}: same schedule {rows[0] == rows[1]}, "
        f"largest difference of the simulated states {difference:.1e}"
    )
    assert rows[0] == rows[1] and difference < 1e-12
# [end same as shipped]

# [start measure]
LEVELS = 3


def state(aux_level: int, data_level: int) -> np.ndarray:
    """A basis state of the two qudits; the data qubit (the lower index) is
    the first digit."""
    psi = np.zeros(LEVELS * LEVELS, dtype=complex)
    psi[data_level + LEVELS * aux_level] = 1.0
    return psi


I00, I01, I10, I11 = (np.argmax(state(a, d)) for a, d in ((0, 0), (0, 1), (1, 0), (1, 1)))


def cz_numbers(program) -> tuple[float, float, float, float]:
    """The conditional phase, the leakage out of the qubits' states of |11>,
    and the phase each qubit gathers alone (data, then auxiliary), simulated.
    Phases are in degrees."""
    plus = (state(0, 0) + state(0, 1) + state(1, 0) + state(1, 1)) / 2
    rho = pulse.simulate(program, levels=LEVELS, initial_state=plus).density_matrix
    data_phase, aux_phase = np.angle(rho[I01, I00]), np.angle(rho[I10, I00])
    conditional = np.angle(rho[I11, I00]) - data_phase - aux_phase
    rho = pulse.simulate(program, levels=LEVELS, initial_state=state(1, 1)).density_matrix
    leakage = 1.0 - sum(rho[i, i].real for i in (I00, I01, I10, I11))
    return (
        math.degrees(conditional) % 360.0,
        leakage,
        math.degrees(data_phase),
        math.degrees(aux_phase),
    )


def swapped(program) -> float:
    """The population that goes from |01> (the data qubit excited) to |10>."""
    rho = pulse.simulate(program, levels=LEVELS, initial_state=state(0, 1)).density_matrix
    return float(rho[I10, I10].real)


phase, leakage, data_phase, aux_phase = cz_numbers(program)
swap = swapped(program)
print(f"conditional phase {phase:.1f} degrees, leakage {leakage:.1e}, |01> to |10> {swap:.1e}")
print(f"phase gathered alone: data {data_phase:.1f} degrees, auxiliary {aux_phase:.1f} degrees")
assert abs(phase - 180.0) < 1.0 and leakage < 1e-3 and swap < 1e-4
# [end measure]

# [start corrections]
# Each drive tone turns back by the phase its qubit gathered.
corrections = {
    "phase_data": -math.radians(data_phase),
    "phase_aux": -math.radians(aux_phase),
}
corrected = program.rebind(corrections)
simulated = pulse.simulate(corrected, levels=LEVELS)
error = simulated.gate_error(pulse.gates.CZ)  # simulates the gate from 81 states
print(f"CZ error {error:.1e}, fidelity {1.0 - error:.4f}, leakage {simulated.leakage():.1e}")
# Errors equal by symmetry (X and Y on a qubit) differ in the last bits;
# rounded, they tie and go in the order of their labels.
errors = simulated.pauli_error(pulse.gates.CZ)
largest = sorted(errors.items(), key=lambda kv: (-round(kv[1], 9), kv[0]))[:4]
print("largest Pauli errors:", ", ".join(f"{label} {p:.1e}" for label, p in largest))
assert error < 7e-3
# [end corrections]

# [start without decay]
# The same gate on the pair with T1 and T2 a thousand seconds long: what is
# left is the error of the pulses themselves.
lasting = {
    index: qudit.replace(t1_us=1e9, t2_star_us=2e9, t2_echo_us=None, tuning=qudit.tuning)
    for index, qudit in system.physical_qudits.items()
}
still = system.replace(qudits=lasting)
coherent = compiled.lower(still.qudits[AUX], still.qudits[DATA], **{**values, **corrections})
coherent_error = pulse.simulate(coherent, levels=LEVELS).gate_error(pulse.gates.CZ)
print(f"without decay: CZ error {coherent_error:.1e}, fidelity {1.0 - coherent_error:.5f}")
assert coherent_error < 1e-3
# [end without decay]

# [start sweep transition]
for fraction in (0.97, 0.99, 1.01):
    swept = program.rebind({"transition": fraction * amplitude})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"transition {fraction:.2f} x amplitude: {phase:6.1f} degrees, leakage {leakage:.1e}")
# [end sweep transition]

# [start sweep park]
for offset_mhz in (-3, -1.125, 1):
    swept = program.rebind({"park": park_for(offset_mhz * 1e6)})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"1-2 transition {offset_mhz:+.3f} MHz off: {phase:6.1f} degrees, leakage {leakage:.1e}")
# [end sweep park]

# [start rebind length]
same = program.rebind({"transition": 0.98 * amplitude})
assert [(e.start_cycles, e.duration_cycles) for e in same.schedule] == [
    (e.start_cycles, e.duration_cycles) for e in program.schedule
]
longer = program.rebind({f"{PAIR}.cz.plateau": 53})
print(f"gate length: {float(program.duration)} ns, then {float(longer.duration)} ns")
# [end rebind length]

# [start sudden]
# The same gate with ramps of one cycle: the flux jumps, and |01> and |10>
# swap.
sudden = program.rebind({f"{PAIR}.cz.ramp": 1, f"{PAIR}.cz.plateau": 82})
sudden_swap = swapped(sudden)
print(f"ramps of one cycle: |01> to |10> {sudden_swap:.1e}")
assert sudden_swap > 1e-3
# [end sudden]
