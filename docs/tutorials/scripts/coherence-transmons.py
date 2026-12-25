# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coherence: T1, Ramsey and Echo (Transmons): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/coherence.html?target=transmons

Generated from docs/tutorials/coherence.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What the model knows
import numpy as np

import cudaq_pulse as pulse

system = pulse.quantum_system("transmon_surface17")
qubit = system.qudits[0]
physical = system.physical_qudits[0]

print(f"qubit:   {physical.label}")
print(f"T1:      {physical.t1_us} µs")
print(f"T2*:     {physical.t2_star_us} µs")
print(f"T2 echo: {physical.t2_echo_us} µs")

# Prints:
#   qubit:   D1
#   T1:      29.1 µs
#   T2*:     35.0 µs
#   T2 echo: 46.2 µs


flip = qubit.get_calibration(pulse.gates.X)
print(f"{flip.duration_ns} ns DRAG, amplitude {flip.amplitude:.4f}")

# Prints:
#   40.0 ns DRAG, amplitude 0.1313


# %% Measure T1
@pulse.kernel
def t1(qudit, wait_ns: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = drive_line.get_calibration(pulse.gates.X)
    measurement = readout_line.get_calibration(pulse.gates.READOUT)

    drive(drive_line, flip)
    wait(drive_line, wait_ns * pulse.ns)
    sync(drive_line, readout_line)
    return readout(readout_line, measurement)


waits = np.linspace(0, 60_000, 7)
populations = pulse.simulate(t1, qubit, waits).level_population(1)

print("wait (µs)  excited")
for wait_ns, excited in zip(waits, populations):
    print(f"{wait_ns / 1000:9.0f}  {excited:.3f}")
print("compilations:", t1.cache_info().compiled)

# Prints:
#   wait (µs)  excited
#           0  0.968
#          10  0.686
#          20  0.491
#          30  0.355
#          40  0.259
#          50  0.191
#          60  0.143
#   compilations: 1


# %% Fit T1
def fit_us(waits_ns, signal):
    slope, _ = np.polyfit(waits_ns, np.log(signal), 1)
    return -1 / slope / 1000


excess = populations - physical.thermal_population
fitted_t1_us = fit_us(waits, excess)
assert np.isclose(fitted_t1_us, physical.t1_us, rtol=0.1)


print(f"fitted T1: {fitted_t1_us:.1f} µs")

# Prints:
#   fitted T1: 29.3 µs


leaked = pulse.simulate(t1, qubit, 20_000.0).level_population(2)
print(f"level 2 after 20 µs:   {leaked:.3f}")

two_level = pulse.simulate(t1, qubit, waits, levels=2)
excess = two_level.level_population(1) - physical.thermal_population
two_level_us = fit_us(waits, excess)
print(f"fitted T1, two levels: {two_level_us:.1f} µs")

# Prints:
#   level 2 after 20 µs:   0.011
#   fitted T1, two levels: 29.1 µs


# %% Ramsey fringes
@pulse.kernel
def ramsey(qudit, tau_ns: float, detuning_hz: float, last: int):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    half_flip = drive_line.get_calibration(pulse.gates.X90)
    measurement = readout_line.get_calibration(pulse.gates.READOUT)

    shift_frequency(drive_line.tone, detuning_hz)
    drive(drive_line, half_flip)
    wait(drive_line, tau_ns * pulse.ns)
    final = half_flip.replace(amplitude=last * half_flip.amplitude)
    drive(drive_line, final)
    sync(drive_line, readout_line)
    return readout(readout_line, measurement)


taus = np.linspace(0, 4_000, 41)
result = pulse.simulate(ramsey, qubit, taus, 1e6, 1)
fringes = result.level_population(1)

# The first revival lies between the 5th and the 15th wait.
first_peak = 5 + int(np.argmax(fringes[5:15]))
print(f"first revival at {taus[first_peak]:.0f} ns")

# Prints:
#   first revival at 1000 ns


ramsey_waits = waits
plus, minus = (
    pulse.simulate(ramsey, qubit, ramsey_waits, 0.0, last)
    .level_population(1)
    for last in (1, -1)
)
contrast = plus - minus


# %% Fit the Ramsey contrast
fitted_t2_us = fit_us(ramsey_waits, contrast)
assert np.isclose(fitted_t2_us, physical.t2_star_us, rtol=0.1)


print(f"fitted T2*: {fitted_t2_us:.1f} µs")

# Prints:
#   fitted T2*: 34.1 µs


# %% Cancel the detuning with an echo
@pulse.kernel
def echo(qudit, tau_ns: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    half_flip = drive_line.get_calibration(pulse.gates.X90)
    flip = drive_line.get_calibration(pulse.gates.X)
    measurement = readout_line.get_calibration(pulse.gates.READOUT)

    shift_frequency(drive_line.tone, 1e6)
    drive(drive_line, half_flip)
    wait(drive_line, tau_ns / 2 * pulse.ns)
    drive(drive_line, flip)
    wait(drive_line, tau_ns / 2 * pulse.ns)
    drive(drive_line, half_flip)
    sync(drive_line, readout_line)
    return readout(readout_line, measurement)


echoed = pulse.simulate(echo, qubit, taus[::5]).level_population(1)
print("wait (ns)  excited")
for tau_ns, excited in zip(taus[::5], echoed):
    print(f"{tau_ns:9.0f}  {excited:.3f}")

# Prints:
#   wait (ns)  excited
#           0  0.022
#         500  0.031
#        1000  0.035
#        1500  0.047
#        2000  0.048
#        2500  0.055
#        3000  0.061
#        3500  0.074
#        4000  0.073


# %% Any detuning, not only this one
@pulse.kernel
def detuned(
    qudit,
    tau_ns: float,
    detuning_hz: float,
    refocus: int,
    last: int,
):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    half_flip = drive_line.get_calibration(pulse.gates.X90)
    flip = drive_line.get_calibration(pulse.gates.X)
    measurement = readout_line.get_calibration(pulse.gates.READOUT)

    shift_frequency(drive_line.tone, detuning_hz)
    drive(drive_line, half_flip)
    wait(drive_line, tau_ns / 2 * pulse.ns)
    if refocus:
        drive(drive_line, flip)
    wait(drive_line, tau_ns / 2 * pulse.ns)
    final = half_flip.replace(amplitude=last * half_flip.amplitude)
    drive(drive_line, final)
    sync(drive_line, readout_line)
    return readout(readout_line, measurement)


detunings = np.array([0.0, 100e3, 250e3, 400e3, 1e6])
plain, refocused = (
    pulse.simulate(detuned, qubit, 2000.0, detunings, refocus, 1)
    .level_population(1)
    for refocus in (0, 1)
)
print("detuning (kHz)  no echo   echo")
for detuning_hz, a, b in zip(detunings, plain, refocused):
    print(f"{detuning_hz / 1e3:14.0f}  {a:7.3f}  {b:.3f}")

# Prints:
#   detuning (kHz)  no echo   echo
#                0    0.940  0.049
#              100    0.619  0.048
#              250    0.049  0.048
#              400    0.681  0.048
#             1000    0.919  0.048


# %% Fit the echo's T2
def echo_t2_us(**options):
    minus, plus = (
        pulse.simulate(detuned, qubit, waits, 0.0, 1, last, **options)
        .level_population(1)
        for last in (-1, 1)
    )
    contrast = minus - plus
    return fit_us(waits, contrast)


print(f"default dephasing:     {echo_t2_us():.1f} µs")
fitted_echo = echo_t2_us(dephasing="t2_echo")
print(f"dephasing='t2_echo':   {fitted_echo:.1f} µs")
two_level = echo_t2_us(dephasing="t2_echo", levels=2)
print(f"the same, two levels:  {two_level:.1f} µs")

# Prints:
#   default dephasing:     34.0 µs
#   dephasing='t2_echo':   44.6 µs
#   the same, two levels:  46.2 µs


# %% The error of a gate
@pulse.kernel
def x_gate(qubit):
    drive_line = get_drive_line(qubit)
    drive(drive_line, drive_line.get_calibration(pulse.gates.X))


x_result = pulse.simulate(x_gate, qubit)
print(
    f"error {x_result.gate_error(pulse.gates.X):.2e}, "
    f"leakage {x_result.leakage():.2e}"
)
for label, p in x_result.pauli_error(pulse.gates.X).items():
    print(f"{label}: {p:.2e}")

# Prints:
#   error 7.57e-04, leakage 1.45e-04
#   X: 3.45e-04
#   Y: 3.05e-04
#   Z: 2.68e-04


moved_d1 = physical.replace(frequency_hz=physical.frequency_hz + 100e3)
moved = system.replace(qudits={**system.physical_qudits, 0: moved_d1})


@pulse.kernel
def idle(qubit):
    wait(get_drive_line(qubit), 1 * pulse.us)


plus = np.array([1, 1, 0]) / np.sqrt(2)
reported = pulse.simulate(
    idle, qubit, initial_state=plus, quantum_system=moved
)
phase = np.angle(reported.density_matrix[0, 1])
print(f"as simulate reports it: {round(phase, 3) + 0.0:+.3f} rad")
waited = pulse.simulate(idle, qubit, quantum_system=moved)
error = waited.gate_error(np.eye(2))
print(f"the wait against the identity: error {error:.2e}")
x_moved = pulse.simulate(x_gate, qubit, quantum_system=moved)
print(f"X at +100 kHz: error {x_moved.gate_error(pulse.gates.X):.2e}")

# Prints:
#   as simulate reports it: +0.000 rad
#   the wait against the identity: error 7.75e-02
#   X at +100 kHz: error 7.79e-04
