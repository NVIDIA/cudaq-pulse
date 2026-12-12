# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Budgeting a Round's Errors from Coherence and Readout (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/error_budget.html?target=cat-qubits

Generated from docs/tutorials/error_budget.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The round and its idle time
import math

import cudaq_pulse as pulse

system = pulse.quantum_system("cat_chain:2")
names = {q.index: q.label for q in system.physical_qudits.values()}
storage, ancilla = system.qudit("C0"), system.qudit("A01")
for qudit in (storage, ancilla):
    q = system.physical_qudits[qudit.index]
    print(f"{q.label}: T1 {q.t1_us:g} us, T2* {q.t2_star_us:g} us")
quarter_ns, wait_ns = 20.0, 480.0
# A quarter turn of the ancilla: amplitude times scale times time.
scale = system.drive_amplitude_scale(ancilla.index)


@pulse.kernel
def check(mode, aux):
    s = get_drive_line(mode)
    d = get_drive_line(aux)
    r = get_readout_line(aux)
    rate = (math.pi / 2) / quarter_ns / scale
    quarter = square(quarter_ns * pulse.ns, rate)

    drive(s, square(40 * pulse.ns, 0.05))
    drive(d, quarter)
    sync(s, d)
    wait(d, wait_ns * pulse.ns)
    drive(d, quarter)

    sync(s, d, r)
    odd = readout(r, square(200 * pulse.ns, 0.05))
    sync(d, r)
    if odd:
        drive(d, square(2 * quarter_ns * pulse.ns, rate))


program = check.lower(storage, ancilla)
print(program.exposure)

# Prints:
#   C0: T1 100 us, T2* 150 us
#   A01: T1 50 us, T2* 30 us
#   qudit  loop  rounds  cycles  drive  readout  idle  idle %  exact     decay  dephasing
#       0     -       1     780     40        0   740    94.9    yes  7.37e-03   6.16e-04
#       4     -       1     780     40      200   540    69.2     no  1.07e-02   6.26e-03


# %% A budget per qubit
def budget(program, system):
    """Per qudit: idle decay, idle dephasing, the pulse-time bound and
    readout error."""
    clock_ghz = system.clock_ghz
    rows = {}
    for row in program.exposure:
        qudit = system.physical_qudits[row.qudit]
        busy_us = (
            (row.drive_cycles + row.readout_cycles) / clock_ghz / 1000
        )
        pulses = -math.expm1(-busy_us / qudit.t1_us)
        reads = 0.0
        confusion = getattr(qudit.readout, "confusion", None)
        if row.readout_cycles and confusion is not None:
            reads = max(1 - confusion[0][0], 1 - confusion[1][1])
        rows[qudit.label] = (row.decay, row.dephasing, pulses, reads)
    return rows


rows = budget(program, system)
print(
    f"{'qudit':7} {'decay':>9} {'dephase':>9} "
    f"{'pulses':>9} {'readout':>9} {'sum':>9}"
)
for label, parts in rows.items():
    print(
        f"{label:7}"
        + "".join(f" {part:9.2e}" for part in parts)
        + f" {sum(parts):9.2e}"
    )
print(f"A01 / C0: {sum(rows['A01']) / sum(rows['C0']):.1f}")

# Prints:
#   qudit       decay   dephase    pulses   readout       sum
#   C0       7.37e-03  6.16e-04  4.00e-04  0.00e+00  8.39e-03
#   A01      1.07e-02  6.26e-03  4.79e-03  2.00e-02  4.18e-02
#   A01 / C0: 5.0


# %% A slower control system
for feedback_ns in (100, 400):
    controller = pulse.Controller(
        feedback_latency_cycles=round(feedback_ns * system.clock_ghz)
    )
    slower = system.replace(
        control_system=pulse.ControlSystem(controllers=[controller])
    )
    longer = check.lower(slower.qudit("C0"), slower.qudit("A01"))
    mode = next(r for r in longer.exposure if names[r.qudit] == "C0")
    print(
        f"{feedback_ns} ns of feedback: {float(longer.duration):g} ns, "
        f"storage decay {mode.decay:.2e}"
    )

# Prints:
#   100 ns of feedback: 880 ns, storage decay 8.36e-03
#   400 ns of feedback: 1180 ns, storage decay 1.13e-02


# %% Many rounds
@pulse.kernel
def rounds_of(rounds: int, mode, aux):
    for _ in range(rounds):
        check(mode, aux)


many = rounds_of.lower(100, storage, ancilla)
for row in many.exposure:
    if names[row.qudit] == "C0":
        at_least_once = 1 - (1 - row.decay) ** row.rounds
        print(
            f"C0, loop {row.loop}: {row.rounds} rounds of "
            f"{row.cycles / system.clock_ghz:g} ns, "
            f"{row.decay:.2e} a round, "
            f"{at_least_once:.2f} at least once"
        )

# Prints:
#   C0, loop None: 1 rounds of 20 ns, 2.00e-04 a round, 0.00 at least once
#   C0, loop 0: 100 rounds of 760 ns, 7.17e-03 a round, 0.51 at least once


# %% Check the idle error against a simulation
import numpy as np

idle_cycles = next(
    r.idle_cycles
    for r in program.exposure
    if names[r.qudit] == "C0"
)
idle_ns = idle_cycles / system.clock_ghz


@pulse.kernel
def hold(mode, wait_ns: float):
    wait(get_drive_line(mode), wait_ns * pulse.ns)


beta, levels = 2.0, 20
amplitudes = np.array(
    [beta**k / math.sqrt(math.factorial(k)) for k in range(levels)]
)
start = amplitudes / np.linalg.norm(amplitudes)
number = np.diag(np.arange(levels, dtype=float))

held = hold.lower(storage, idle_ns)
rho = pulse.simulate(held, initial_state=start).density_matrix
lost = beta**2 - float(np.real(np.trace(rho @ number)))
print(
    f"idle {idle_ns:g} ns: "
    f"n x exposure {beta**2 * held.exposure[0].decay:.4e}, "
    f"simulated {lost:.4e}"
)

# Prints:
#   idle 740 ns: n x exposure 2.9491e-02, simulated 2.9491e-02
