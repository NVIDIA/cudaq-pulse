# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure and React: Active Qubit Reset (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/measure_and_react.html?target=cat-qubits

Generated from docs/tutorials/measure_and_react.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% Outcomes and shots
import math

import numpy as np

import cudaq_pulse as pulse

system = pulse.quantum_system("cat_chain:2")
storage, ancilla = system.qudit("C0"), system.qudit("A01")
chi_hz = system.residual_zz[0].rate_hz
# A drive of amplitude A for T ns turns by A * scale * T.
storage_scale = system.drive_amplitude_scale(storage.index)
ancilla_scale = system.drive_amplitude_scale(ancilla.index)
push_ns, push_amplitude = 40.0, 0.6
quarter_ns, wait_ns = 20.0, 480.0
quarter_rate = (math.pi / 2) / quarter_ns / ancilla_scale
beta = push_amplitude * storage_scale * push_ns / 2
even = (1 + math.exp(-2 * beta**2)) / 2
print(f"chi: {chi_hz / 1e6:g} MHz per photon")
print(f"wait to the readout: {1e9 / (2 * chi_hz):g} ns")
print(f"quarter turn: amplitude {quarter_rate:.3f}, {quarter_ns:g} ns")
print(f"push: {beta**2:.2f} photons, even with probability {even:.3f}")

# Prints:
#   chi: 1 MHz per photon
#   wait to the readout: 500 ns
#   quarter turn: amplitude 0.625, 20 ns
#   push: 2.27 photons, even with probability 0.505


@pulse.kernel
def measure_parity(mode, aux):
    storage_drive = get_drive_line(mode)
    ancilla_drive = get_drive_line(aux)
    ancilla_readout = get_readout_line(aux)
    push = square(push_ns * pulse.ns, push_amplitude)
    quarter_turn = square(quarter_ns * pulse.ns, quarter_rate)
    measurement = square(200 * pulse.ns, 0.05)

    drive(storage_drive, push)
    sync(storage_drive, ancilla_drive)
    drive(ancilla_drive, quarter_turn)
    wait(ancilla_drive, wait_ns * pulse.ns)
    drive(ancilla_drive, quarter_turn)
    sync(ancilla_drive, ancilla_readout)
    return readout(ancilla_readout, measurement)


result = pulse.simulate(
    measure_parity,
    storage,
    ancilla,
    shots_count=1000,
    seed=7,
)
records = np.asarray(result.records)

print("first five shots:", records[:5, 0].tolist())
print("fraction that read 1:", records.mean())

# Prints:
#   first five shots: [1, 1, 1, 1, 1]
#   fraction that read 1: 0.503


# %% Branch on the outcome
@pulse.kernel
def parity_and_reset(mode, aux):
    storage_drive = get_drive_line(mode)
    ancilla_drive = get_drive_line(aux)
    ancilla_readout = get_readout_line(aux)
    push = square(push_ns * pulse.ns, push_amplitude)
    quarter_turn = square(quarter_ns * pulse.ns, quarter_rate)
    # Two quarter turns' worth: a flip at the same amplitude.
    flip = square(2 * quarter_ns * pulse.ns, quarter_rate)
    measurement = square(200 * pulse.ns, 0.05)

    drive(storage_drive, push)
    sync(storage_drive, ancilla_drive)
    drive(ancilla_drive, quarter_turn)
    wait(ancilla_drive, wait_ns * pulse.ns)
    drive(ancilla_drive, quarter_turn)
    sync(ancilla_drive, ancilla_readout)
    outcome = readout(ancilla_readout, measurement)

    sync(ancilla_drive, ancilla_readout)
    if outcome:
        drive(ancilla_drive, flip)

    sync(ancilla_drive, ancilla_readout)
    return readout(ancilla_readout, measurement)


result = pulse.simulate(
    parity_and_reset,
    storage,
    ancilla,
    shots_count=1000,
    seed=7,
)
records = np.asarray(result.records)
first, second = records.mean(axis=0)

print(f"parity readout read 1:  {first:.3f}")
print(f"second readout read 1:  {second:.3f}")
print(
    "ancilla in |0> at the end: "
    f"{result.level_populations(ancilla)[0]:.3f}"
)

# Prints:
#   parity readout read 1:  0.503
#   second readout read 1:  0.019
#   ancilla in |0> at the end: 0.977


# %% How the simulator follows both outcomes
for branch in result.branches:
    if branch.probability < 0.01:
        continue
    probability = round(branch.probability, 3)
    print(f"readouts {branch.levels}: {probability}")

# Prints:
#   readouts (0, 0): 0.497
#   readouts (1, 0): 0.48
#   readouts (1, 1): 0.023


# %% See the branch in the schedule
scheduled = parity_and_reset.lower(storage, ancilla)

print(f"{'kind':8} {'qudit':>5} {'start':>6} {'length':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {event.qudit:>5} {start:>6} {length:>6}")

# Prints:
#   kind     qudit  start length
#   drive        0      0     40
#   drive        4     40     20
#   wait         4     60    480
#   drive        4    540     20
#   readout      4    560    200
#   drive        4    760     40
#   readout      4    800    200


# %% With a controller's feedback latency
latency_cycles = round(200 * system.clock_ghz)
controller = pulse.Controller(feedback_latency_cycles=latency_cycles)
control_system = pulse.ControlSystem(controllers=[controller])
controlled = system.replace(control_system=control_system)

compiled = pulse.compile(parity_and_reset, quantum_system=controlled)
delayed = compiled.lower(
    controlled.qudit("C0"), controlled.qudit("A01")
)

print(f"feedback latency: {latency_cycles} cycles")

print(f"{'kind':8} {'qudit':>5} {'start':>6} {'length':>6}")
for event in delayed.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {event.qudit:>5} {start:>6} {length:>6}")

# Prints:
#   feedback latency: 200 cycles
#   kind     qudit  start length
#   drive        0      0     40
#   drive        4     40     20
#   wait         4     60    480
#   drive        4    540     20
#   readout      4    560    200
#   drive        4    960     40
#   readout      4   1000    200


for name, program in (
    ("no control system", scheduled),
    ("200 ns feedback", delayed),
):
    ready = pulse.simulate(program).level_populations(ancilla.index)[0]
    print(f"{name:18} ancilla in |0> at the end: {ready:.4f}")

# Prints:
#   no control system  ancilla in |0> at the end: 0.9774
#   200 ns feedback    ancilla in |0> at the end: 0.9756
