# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Flux CZ in the Calibration Database: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/transmons/tutorials/flux_cz.html

Generated from docs/targets/transmons/tutorials/flux_cz.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The pair and its interaction point
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz
from cudaq_pulse.quantum_systems.tuning import FluxTuning


AUX, DATA = 10, 3  # X2 and D4: the pair the CZ is shown on
PAIR = "X2__D4"
DRIVE = "!pulse.drive_line, !pulse.tone"
COUPLING = "!pulse.coupling_line"


# %% The gate as one definition
CZ = transmon_surface17_flux_cz()
print(CZ)

# Prints:
#   module attributes {pulse.coupling_lines} {
#     func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
#         %phase_data: f64, %plateau: i64, %step: i64, %ramp: i64, %buffer: i64,
#         %aux: !pulse.qudit, %data: !pulse.qudit)
#             attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
#       %zero = arith.constant 0.0 : f64
#       %sigmas = arith.constant 8.0 : f64
#       %one = arith.constant 1 : i64
#       %second = arith.subi %plateau, %one : i64
#       %held = arith.addi %plateau, %step : i64
#       %held_second = arith.addi %second, %step : i64
#       %half_ramped = arith.addi %held, %ramp : i64
#       %half = arith.addi %half_ramped, %buffer : i64
#       %twice = arith.addi %half, %half : i64
#       %whole = arith.subi %twice, %one : i64
#       %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
#       %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
#       %ramp_f = arith.sitofp %ramp : i64 to f64
#       %sigma = arith.divf %ramp_f, %sigmas : f64
#       %da, %ta = pulse.get_drive_line %aux
#           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %dd, %td = pulse.get_drive_line %data
#           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> !pulse.coupling_line
#       %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> !pulse.coupling_line
#       %minus_amplitude = arith.negf %amplitude : f64
#       %minus_transition = arith.negf %transition : f64
#       %minus_park = arith.negf %park : f64
#       %rise = pulse.tanh_ramp %ramp, %amplitude, %sigma : i64, f64, f64 -> !pulse.waveform
#       %top = pulse.square %ramp, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
#       %fall = pulse.sub %rise, %top : !pulse.waveform
#       %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
#       %mid_up = pulse.square %step, %transition, %zero : i64, f64, f64 -> !pulse.waveform
#       %mid_down = pulse.square %step, %minus_transition, %zero
#           : i64, f64, f64 -> !pulse.waveform
#       %down = pulse.square %second, %minus_amplitude, %zero
#           : i64, f64, f64 -> !pulse.waveform
#       %park_rise = pulse.tanh_ramp %ramp, %park, %sigma : i64, f64, f64 -> !pulse.waveform
#       %park_top = pulse.square %ramp, %park, %zero : i64, f64, f64 -> !pulse.waveform
#       %park_fall = pulse.sub %park_rise, %park_top : !pulse.waveform
#       %park_up = pulse.square %held, %park, %zero : i64, f64, f64 -> !pulse.waveform
#       %park_down = pulse.square %held_second, %minus_park, %zero : i64, f64, f64 -> !pulse.waveform
#       %fd1 = pulse.wait %fd, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %fd2 = pulse.drive_baseband %fd1, %rise
#           <{duration_cycles = 32 : i64, start_cycles = 8 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd3 = pulse.drive_baseband %fd2, %up
#           <{duration_cycles = 51 : i64, start_cycles = 40 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd4 = pulse.drive_baseband %fd3, %mid_up
#           <{duration_cycles = 2 : i64, start_cycles = 91 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd5 = pulse.drive_baseband %fd4, %mid_down
#           <{duration_cycles = 2 : i64, start_cycles = 93 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd6 = pulse.drive_baseband %fd5, %down
#           <{duration_cycles = 50 : i64, start_cycles = 95 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd7 = pulse.drive_baseband %fd6, %fall
#           <{duration_cycles = 32 : i64, start_cycles = 145 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd8 = pulse.wait %fd7, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 177 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %fa1 = pulse.wait %fa, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %fa2 = pulse.drive_baseband %fa1, %park_rise
#           <{duration_cycles = 32 : i64, start_cycles = 8 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fa3 = pulse.drive_baseband %fa2, %park_up
#           <{duration_cycles = 53 : i64, start_cycles = 40 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fa4 = pulse.drive_baseband %fa3, %park_down
#           <{duration_cycles = 52 : i64, start_cycles = 93 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fa5 = pulse.drive_baseband %fa4, %park_fall
#           <{duration_cycles = 32 : i64, start_cycles = 145 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fa6 = pulse.wait %fa5, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 177 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %da1 = pulse.wait %da, %whole_time
#           <{duration_cycles = 185 : i64, start_cycles = 0 : i64}>
#           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
#       %dd1 = pulse.wait %dd, %whole_time
#           <{duration_cycles = 185 : i64, start_cycles = 0 : i64}>
#           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
#       %ta1 = pulse.shift_phase %ta, %phase_aux
#           <{duration_cycles = 0 : i64, start_cycles = 185 : i64}>
#           : !pulse.tone, f64 -> !pulse.tone
#       %td1 = pulse.shift_phase %td, %phase_data
#           <{duration_cycles = 0 : i64, start_cycles = 185 : i64}>
#           : !pulse.tone, f64 -> !pulse.tone
#       return
#     }
#   }


system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"cz": CZ})
system = pulse.QuantumSystem.from_dict(system.as_dict())  # as a system file keeps it
aux, data = system.physical_qudits[AUX], system.physical_qudits[DATA]
cz_slot = system.coupling(system.qudits[AUX], system.qudits[DATA]).get_calibration(pulse.gates.CZ)
assert cz_slot.interaction_frequency_hz is not None  # the chip's calibrated CZ states it
interaction_hz: float = cz_slot.interaction_frequency_hz
for qudit in (aux, data):
    print(f"{qudit.label} idles at {qudit.frequency_hz / 1e9:.3f} GHz")
print(f"{aux.label}-{data.label}: interaction at {interaction_hz / 1e9:.3f} GHz")
print(f"program clock {system.clock_ghz} GHz; gates kept: {sorted(system.mlir_definitions)}")

# Prints:
#   X2 idles at 5.885 GHz
#   D4 idles at 3.878 GHz
#   X2-D4: interaction at 5.276 GHz
#   program clock 2.0 GHz; gates kept: ['cz']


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

# Prints:
#   data -0.3015 flux quanta, auxiliary +0.2003 flux quanta
#   auxiliary 1-2 transition at 5.2749 GHz


# %% A shot that calls the gate by name
# The named values of the gate on one pair, in the order the definition takes them.
FLOATS = ["amplitude", "transition", "park", "phase_aux", "phase_data"]
LENGTHS = ["plateau", "step", "ramp", "buffer"]
NAMES = [f"{PAIR}.cz.{name}" for name in FLOATS + LENGTHS]


def shot() -> str:
    """A shot of the two qudits that calls the CZ by name: its values are
    the shot's, named after the pair."""
    floats = ", ".join(f"%{name}: f64" for name in FLOATS)
    lengths = ", ".join(f"%{name}: i64" for name in LENGTHS)
    passed = ", ".join(f"%{name}" for name in FLOATS + LENGTHS)
    types = ", ".join(["f64"] * len(FLOATS) + ["i64"] * len(LENGTHS))
    names = ", ".join(f'"{name}"' for name in NAMES)
    return f"""module attributes {{pulse.coupling_lines, pulse.param_names = [{names}]}} {{
  func.func @shot({floats}, {lengths}, %aux: !pulse.qudit, %data: !pulse.qudit) {{
    %da, %ta = pulse.get_drive_line %aux : (!pulse.qudit) -> ({DRIVE})
    %dd, %td = pulse.get_drive_line %data : (!pulse.qudit) -> ({DRIVE})
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> {COUPLING}
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> {COUPLING}
    %da1, %ta1, %dd1, %td1, %fa1, %fd1 = pulse.call @cz({passed}, %da, %ta, %dd, %td, %fa, %fd)
        : ({types}, {DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
        -> ({DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
    return
  }}
}}"""


values = {
    f"{PAIR}.cz.amplitude": amplitude,
    f"{PAIR}.cz.transition": 0.99 * amplitude,
    f"{PAIR}.cz.park": park,
    f"{PAIR}.cz.phase_aux": 0.0,
    f"{PAIR}.cz.phase_data": 0.0,
    f"{PAIR}.cz.plateau": 51,
    f"{PAIR}.cz.step": 2,
    f"{PAIR}.cz.ramp": 32,
    f"{PAIR}.cz.buffer": 8,
}
pair = [system.qudits[AUX], system.qudits[DATA]]
program = pulse.load(shot(), entry="shot", qudits=pair, schedule="asap", values=values)
for event in program.schedule:
    if event.kind == "drive":
        print(event.kind, event.start_cycles, event.duration_cycles)
print(f"gate length: {float(program.duration)} ns")

# Prints:
#   drive 8 32
#   drive 40 51
#   drive 91 2
#   drive 93 2
#   drive 95 50
#   drive 145 32
#   drive 8 32
#   drive 40 53
#   drive 93 52
#   drive 145 32
#   gate length: 92.5 ns


# %% What the simulator says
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

# Prints:
#   conditional phase 179.9 degrees, leakage 8.7e-04, |01> to |10> 1.2e-05
#   phase gathered alone: data 116.4 degrees, auxiliary -20.2 degrees


# %% The phase corrections and the gate's error
# Each drive tone turns back by the phase its qubit gathered.
corrections = {
    f"{PAIR}.cz.phase_data": -math.radians(data_phase),
    f"{PAIR}.cz.phase_aux": -math.radians(aux_phase),
}
corrected = program.rebind(corrections)
cz = pulse.simulate(corrected, levels=LEVELS)
error = cz.gate_error(pulse.gates.CZ)  # simulates the gate from 81 states
print(f"CZ error {error:.1e}, fidelity {1.0 - error:.4f}, leakage {cz.leakage():.1e}")
# Errors equal by symmetry (X and Y on a qubit) differ in the last bits;
# rounded, they tie and go in the order of their labels.
errors = cz.pauli_error(pulse.gates.CZ)
largest = sorted(errors.items(), key=lambda kv: (-round(kv[1], 9), kv[0]))[:4]
print("largest Pauli errors:", ", ".join(f"{label} {p:.1e}" for label, p in largest))
assert error < 7e-3

# Prints:
#   CZ error 5.8e-03, fidelity 0.9942, leakage 2.6e-04
#   largest Pauli errors: IZ 2.7e-03, ZX 5.5e-04, ZY 5.5e-04, IX 5.5e-04


# The same gate on the pair with T1 and T2 a thousand seconds long: what is
# left is the error of the pulses themselves.
lasting = {
    index: qudit.replace(t1_us=1e9, t2_star_us=2e9, t2_echo_us=None, tuning=qudit.tuning)
    for index, qudit in system.physical_qudits.items()
}
still = system.replace(qudits=lasting)
still_pair = [still.qudits[AUX], still.qudits[DATA]]
coherent = pulse.load(
    shot(), entry="shot", qudits=still_pair, schedule="asap", values={**values, **corrections}
)
coherent_error = pulse.simulate(coherent, levels=LEVELS).gate_error(pulse.gates.CZ)
print(f"without decay: CZ error {coherent_error:.1e}, fidelity {1.0 - coherent_error:.5f}")
assert coherent_error < 1e-3

# Prints:
#   without decay: CZ error 4.8e-05, fidelity 0.99995


# %% Sweeping the named values
for fraction in (0.97, 0.99, 1.01):
    swept = program.rebind({f"{PAIR}.cz.transition": fraction * amplitude})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"transition {fraction:.2f} x amplitude: {phase:6.1f} degrees, leakage {leakage:.1e}")

# Prints:
#   transition 0.97 x amplitude:  160.1 degrees, leakage 9.3e-04
#   transition 0.99 x amplitude:  179.9 degrees, leakage 8.7e-04
#   transition 1.01 x amplitude:  199.4 degrees, leakage 8.5e-04


for offset_mhz in (-3, -1.125, 1):
    swept = program.rebind({f"{PAIR}.cz.park": park_for(offset_mhz * 1e6)})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"1-2 transition {offset_mhz:+.3f} MHz off: {phase:6.1f} degrees, leakage {leakage:.1e}")

# Prints:
#   1-2 transition -3.000 MHz off:  200.8 degrees, leakage 1.9e-03
#   1-2 transition -1.125 MHz off:  179.9 degrees, leakage 8.7e-04
#   1-2 transition +1.000 MHz off:  156.4 degrees, leakage 1.3e-03


# %% A new length
same = program.rebind({f"{PAIR}.cz.transition": 0.98 * amplitude})
assert [(e.start_cycles, e.duration_cycles) for e in same.schedule] == [
    (e.start_cycles, e.duration_cycles) for e in program.schedule
]
longer = program.rebind({f"{PAIR}.cz.plateau": 53})
print(f"gate length: {float(program.duration)} ns, then {float(longer.duration)} ns")

# Prints:
#   gate length: 92.5 ns, then 94.5 ns


# The same gate with ramps of one cycle: the flux jumps, and |01> and |10>
# swap.
sudden = program.rebind({f"{PAIR}.cz.ramp": 1, f"{PAIR}.cz.plateau": 82})
sudden_swap = swapped(sudden)
print(f"ramps of one cycle: |01> to |10> {sudden_swap:.1e}")
assert sudden_swap > 1e-3

# Prints:
#   ramps of one cycle: |01> to |10> 2.4e-03
