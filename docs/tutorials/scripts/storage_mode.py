# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Storage Mode and Its Ancilla: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/cat_qubits/tutorials/storage_mode.html

Generated from docs/targets/cat_qubits/tutorials/storage_mode.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A storage mode
# A storage mode: a qudit with no anharmonicity, simulated with 30
# levels
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

LEVELS = 30
model = OscillatorModel(levels={0: LEVELS})
system = pulse.quantum_system(
    name="storage-mode",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            0.0,
            0.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
    model=model,
)
storage = system.qudit("storage")
print(model)
print(
    model.energies_hz(system.physical_qudits[0], 4)
)  # evenly spaced: a linear mode

# Prints:
#   OscillatorModel(levels={0: 30})
#   [0.0, 4000000000.0, 8000000000.0, 12000000000.0]


# A resonant square pulse of Rabi rate A for a time T displaces the
# vacuum by beta = -i A T / 2: here |beta|^2 = 4 photons.
RATE, LENGTH_NS = 0.1, 40.0


@pulse.kernel
def displace(mode):
    drive(get_drive_line(mode), square(LENGTH_NS * pulse.ns, RATE))


result = pulse.simulate(displace, storage)
populations = np.array(result.level_populations())
beta = -1j * RATE * LENGTH_NS / 2
mean = abs(beta) ** 2
poisson = np.array(
    [
        math.exp(-mean) * mean**n / math.factorial(n)
        for n in range(LEVELS)
    ]
)
lowering = np.diag(np.sqrt(np.arange(1, LEVELS)), 1)
amplitude = np.trace(result.density_matrix @ lowering)
purity = np.real(
    np.trace(result.density_matrix @ result.density_matrix)
)

print(
    f"mean photon number {populations @ np.arange(LEVELS):.6f} "
    f"(|beta|^2 = {mean:g})"
)
print(
    f"<a> = {abs(amplitude.real):.6f} {amplitude.imag:+.6f}i "
    f"(beta = {beta.imag:+g}i)"
)
print(f"purity {purity:.9f}")
assert np.allclose(populations, poisson, atol=1e-6)
assert abs(amplitude - beta) < 1e-6
assert abs(purity - 1.0) < 1e-6

# Prints:
#   mean photon number 4.000000 (|beta|^2 = 4)
#   <a> = 0.000000 -2.000000i (beta = -2i)
#   purity 1.000000000


# %% Counting photons
# A readout of the mode itself measures its photon number: one outcome
# per level, each with its Poisson probability.


@pulse.kernel
def displace_and_count(mode):
    drive_line = get_drive_line(mode)
    readout_line = get_readout_line(mode)
    drive(drive_line, square(LENGTH_NS * pulse.ns, RATE))
    sync(drive_line, readout_line)
    return readout(readout_line, square(200 * pulse.ns, 0.05))


counted = pulse.simulate(
    displace_and_count, storage, shots_count=2000, seed=11
)
outcomes = {
    branch.levels[0]: branch.probability for branch in counted.branches
}
for n in range(8):
    print(
        f"n = {n}: probability {outcomes.get(n, 0.0):.4f}, "
        f"Poisson {poisson[n]:.4f}"
    )
    assert abs(outcomes.get(n, 0.0) - poisson[n]) < 1e-6
assert (
    counted.records is not None
)  # the kernel reads out, so there are shots
shots_mean = float(np.mean(counted.records))
print(f"mean of 2000 shots {shots_mean:.3f}")
assert abs(shots_mean - mean) < 0.2

# Prints:
#   n = 0: probability 0.0183, Poisson 0.0183
#   n = 1: probability 0.0733, Poisson 0.0733
#   n = 2: probability 0.1465, Poisson 0.1465
#   n = 3: probability 0.1954, Poisson 0.1954
#   n = 4: probability 0.1954, Poisson 0.1954
#   n = 5: probability 0.1563, Poisson 0.1563
#   n = 6: probability 0.1042, Poisson 0.1042
#   n = 7: probability 0.0595, Poisson 0.0595
#   mean of 2000 shots 4.130


# %% Losing photons
# A storage mode with a T1 of 1 us and no dephasing beyond it (T2 = 2 T1)
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

LEVELS, T1_US = 30, 1.0
system = pulse.quantum_system(
    name="lossy-storage-mode",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            T1_US,
            2 * T1_US,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
    model=OscillatorModel(levels={0: LEVELS}),
)
storage = system.qudit("storage")


# A coherent state of amplitude 2 (4 photons), as the initial state


def coherent(beta: complex, levels: int) -> np.ndarray:
    amplitudes = np.zeros(levels, dtype=complex)
    amplitudes[0] = 1.0
    for n in range(1, levels):
        amplitudes[n] = amplitudes[n - 1] * beta / math.sqrt(n)
    return amplitudes / np.linalg.norm(amplitudes)


BETA = 2.0
lowering = np.diag(np.sqrt(np.arange(1, LEVELS)), 1)
number = np.diag(np.arange(LEVELS, dtype=float))


# Idle for a time t and compare with the closed forms


@pulse.kernel
def idle_mode(mode, wait_ns: float):
    wait(get_drive_line(mode), wait_ns * pulse.ns)


# One simulation per wait, from one call: an array sweeps wait_ns.
waits_ns = np.array([250.0, 500.0, 1000.0])
idled = pulse.simulate(
    idle_mode,
    storage,
    waits_ns,
    initial_state=coherent(BETA, LEVELS),
    dt_ns=1.0,
)
for wait_ns, rho in zip(waits_ns, idled.density_matrix, strict=True):
    mean = np.real(np.trace(rho @ number))
    amplitude = np.trace(rho @ lowering)
    purity = np.real(np.trace(rho @ rho))
    t_over_t1 = wait_ns / (1000.0 * T1_US)
    print(
        f"t = {wait_ns:6.0f} ns: <n> = {mean:.6f} (closed form "
        f"{BETA**2 * math.exp(-t_over_t1):.6f}), "
        f"<a> = {amplitude.real:.6f} (closed form "
        f"{BETA * math.exp(-t_over_t1 / 2):.6f}), purity {purity:.9f}"
    )
    assert abs(mean - BETA**2 * math.exp(-t_over_t1)) < 1e-6
    assert abs(amplitude - BETA * math.exp(-t_over_t1 / 2)) < 1e-6
    assert abs(purity - 1.0) < 1e-6

# Prints:
#   t =    250 ns: <n> = 3.115203 (closed form 3.115203), <a> = 1.764994 (closed form 1.764994), purity 1.000000000
#   t =    500 ns: <n> = 2.426123 (closed form 2.426123), <a> = 1.557602 (closed form 1.557602), purity 1.000000000
#   t =   1000 ns: <n> = 1.471518 (closed form 1.471518), <a> = 1.213061 (closed form 1.213061), purity 1.000000000


# %% The dispersive shift
# A transmon (5 levels) and a mode (12 levels), coupled by exchange
import cmath
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    Coupling,
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

F_Q, ALPHA, F_R, G = 6.0e9, -250.0e6, 7.0e9, 80.0e6
NQ, NR = 5, 12
system = pulse.quantum_system(
    name="transmon-and-mode",
    qudits={
        0: PhysicalQudit(
            0,
            F_Q,
            0.0,
            0.0,
            anharmonicity_hz=ALPHA,
            label="ancilla",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
        1: PhysicalQudit(
            1,
            F_R,
            0.0,
            0.0,
            label="mode",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
    },
    couplings=[Coupling((0, 1), G)],
    model=OscillatorModel(levels={0: NQ, 1: NR}),
)
ancilla, mode = system.qudit("ancilla"), system.qudit("mode")


# chi from the exact energies, in numpy: the dressed states that are
# most like |transmon level, photons>, and chi = E11 - E10 - E01 + E00.
a_q = np.kron(np.diag(np.sqrt(np.arange(1, NQ)), 1), np.eye(NR))
a_r = np.kron(np.eye(NQ), np.diag(np.sqrt(np.arange(1, NR)), 1))
n_q, n_r = a_q.T @ a_q, a_r.T @ a_r
hamiltonian = (
    F_Q * n_q
    + ALPHA / 2 * n_q @ (n_q - np.eye(NQ * NR))
    + F_R * n_r
    + G * (a_q.T @ a_r + a_q @ a_r.T)
)
energies, vectors = np.linalg.eigh(hamiltonian)


def dressed(level: int, photons: int) -> float:
    return energies[np.argmax(np.abs(vectors[level * NR + photons, :]))]


chi_exact = (
    dressed(1, 1) - dressed(1, 0) - dressed(0, 1) + dressed(0, 0)
)
delta = F_Q - F_R
chi_formula = 2 * G**2 * ALPHA / (delta * (delta + ALPHA))
print(f"chi, exact energies: {chi_exact / 1e6:.4f} MHz")
print(f"chi, formula:        {chi_formula / 1e6:.4f} MHz")

# Prints:
#   chi, exact energies: -2.5074 MHz
#   chi, formula:        -2.5600 MHz


# A Ramsey of the mode: (|0> + |1>) / sqrt(2) photons, the transmon in
# |k>, idle for T; the mode's coherence turns 2 pi chi T more with the
# transmon in |1>.
T_NS = 500.0


@pulse.kernel
def idle(q, m, wait_ns: float):
    wait(get_drive_line(q), wait_ns * pulse.ns)
    wait(get_drive_line(m), wait_ns * pulse.ns)


phases = []
for k in (0, 1):
    # Digit 0 of the state index is the transmon, digit 1 the mode.
    psi = np.zeros(NQ * NR, dtype=complex)
    psi[k] = psi[k + NQ] = 1.0 / math.sqrt(2.0)
    rho = pulse.simulate(
        idle,
        ancilla,
        mode,
        T_NS,
        levels={0: NQ, 1: NR},
        initial_state=psi,
    ).density_matrix
    phases.append(cmath.phase(rho[k, k + NQ]))
conditional = (phases[1] - phases[0] + math.pi) % (
    2 * math.pi
) - math.pi
turns = round(
    (2 * math.pi * chi_exact * T_NS * 1e-9 - conditional)
    / (2 * math.pi)
)
chi_ramsey = (conditional + 2 * math.pi * turns) / (
    2 * math.pi * T_NS * 1e-9
)
print(f"chi, simulated Ramsey: {chi_ramsey / 1e6:.4f} MHz")
assert abs(chi_ramsey / chi_exact - 1) < 1e-3
assert abs(chi_formula / chi_exact - 1) < 0.03

# Prints:
#   chi, simulated Ramsey: -2.5078 MHz


# %% The parity, read through the ancilla
# A storage mode (20 levels) and a two-level ancilla, with a residual ZZ
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
    ResidualZZ,
)

MODE_LEVELS, CHI = 20, 1.0e6
system = pulse.quantum_system(
    name="mode-and-ancilla",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            0.0,
            0.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
        1: PhysicalQudit(
            1,
            5.0e9,
            0.0,
            0.0,
            anharmonicity_hz=-200.0e6,
            label="ancilla",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
    },
    residual_zz=[ResidualZZ((0, 1), CHI)],
    model=OscillatorModel(levels={0: MODE_LEVELS, 1: 2}),
)
storage, ancilla = system.qudit("storage"), system.qudit("ancilla")


# The parity measurement: a quarter turn, a wait, a quarter turn, a readout.
# The two pulses and the wait together last about 1 / (2 chi) = 500 ns.
QUARTER_NS, WAIT_NS = 20.0, 480.0


@pulse.kernel
def parity(mode, aux):
    s = get_drive_line(mode)
    d = get_drive_line(aux)
    r = get_readout_line(aux)
    quarter = square(QUARTER_NS * pulse.ns, (math.pi / 2) / QUARTER_NS)
    drive(d, quarter)
    wait(d, WAIT_NS * pulse.ns)
    drive(d, quarter)
    sync(d, r, s)
    return readout(r, square(200 * pulse.ns, 0.05))


# Three states of the storage: the even cat, the odd cat and a coherent
# state


def coherent_state(beta: float, levels: int) -> np.ndarray:
    amplitudes = np.zeros(levels, dtype=complex)
    amplitudes[0] = 1.0
    for n in range(1, levels):
        amplitudes[n] = amplitudes[n - 1] * beta / math.sqrt(n)
    return amplitudes / np.linalg.norm(amplitudes)


BETA = 1.5
plus, minus = (
    coherent_state(BETA, MODE_LEVELS),
    coherent_state(-BETA, MODE_LEVELS),
)
states = {
    "even cat": (plus + minus) / np.linalg.norm(plus + minus),
    "odd cat": (plus - minus) / np.linalg.norm(plus - minus),
    "coherent": plus,
}
ancilla_ground = np.array([1.0, 0.0], dtype=complex)
read_one = {}
for name, state in states.items():
    # Digit 0 of the state index is the storage, digit 1 the ancilla.
    result = pulse.simulate(
        parity,
        storage,
        ancilla,
        initial_state=np.kron(ancilla_ground, state),
        dt_ns=0.25,
    )
    read_one[name] = sum(
        b.probability for b in result.branches if b.levels[0] == 1
    )
    print(f"{name:9s}: P(ancilla reads 1) = {read_one[name]:.4f}")

# The pulses take time while the shift acts, so the even cat reads 1 a
# little less than always; the coherent state reads (1 + e^{-2 beta^2}) / 2
# ideally.
assert read_one["even cat"] > 0.99
assert read_one["odd cat"] < 0.01
assert abs(read_one["coherent"] - (1 + math.exp(-2 * BETA**2)) / 2) < 0.01

# Prints:
#   even cat : P(ancilla reads 1) = 0.9977
#   odd cat  : P(ancilla reads 1) = 0.0021
#   coherent : P(ancilla reads 1) = 0.5054


# %% ``X`` as a phase change
# A phase change of the storage tone by pi: the same pulse that displaced
# the vacuum by beta now displaces by -beta, and takes the mode back to the
# vacuum.
DISPLACE_NS, RATE = 20.0, 2 * BETA / 20.0


@pulse.kernel
def there_and_back(mode, turn: float):
    s = get_drive_line(mode)
    push = square(DISPLACE_NS * pulse.ns, RATE)
    drive(s, push)
    shift_phase(s.tone, turn)
    drive(s, push)


number = np.diag(np.arange(40, dtype=float))
turns = np.array([0.0, math.pi])  # an array sweeps turn: one call
pushed = pulse.simulate(there_and_back, storage, turns, levels={0: 40})
for turn, rho in zip(turns, pushed.density_matrix, strict=True):
    photons = abs(np.real(np.trace(rho @ number)))
    print(
        f"tone turned by {turn:.4f} rad: mean photon number {photons:.6f}"
    )
    expected = (2 * BETA) ** 2 if turn == 0.0 else 0.0
    assert abs(photons - expected) < 1e-6

# Prints:
#   tone turned by 0.0000 rad: mean photon number 9.000000
#   tone turned by 3.1416 rad: mean photon number 0.000000
