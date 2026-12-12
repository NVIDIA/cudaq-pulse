#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cat held by the two-photon exchange, on the shipped ``cat_chain:1``.

Demonstrates:
  - The shipped cat-qubit system and its ``CatModel``
  - The hold: the pump on the coupling line of the storage and its buffer,
    and a drive of the buffer, with its values passed as kernel arguments
  - The storage brought from vacuum to ``|alpha|^2 = eps_d / g2`` photons,
    keeping its parity but for single-photon loss
  - ``result.code_state``: the cat in its code states ``|+alpha>``, ``|-alpha>``
  - The same hold with the buffer left out (``buffer="eliminated"``)
  - ``pump_fill``: two cats of ``cat_chain:2``, one held while the other
    waits, the waiting one kept held by idle replacement

The system's values are illustrative, of the order the public literature
reports, not those of a device.
"""

import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems.cat import CatModel, pump_fill

# [start system]
system = pulse.quantum_system("cat_chain:1")
storage, buffer = system.qudit("C0"), system.qudit("B0")
print(system.model)

exchange = system.couplings[0].control
assert exchange is not None
G2_HZ = exchange(1.0)  # the pump's g2 at amplitude 1
DRIVE_HZ = 10.0e6  # eps / 2 pi at amplitude 1 on the buffer's line
PHOTONS = 2.0  # the cat to hold: |alpha|^2 = eps_d / g2
BUFFER_AMPLITUDE = -PHOTONS * G2_HZ / DRIVE_HZ  # the sign puts alpha on the real axis
# [end system]


# [start hold]
@pulse.kernel
def hold(storage, buffer, pump: float, buffer_drive: float, duration):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)
    pump_line = get_coupling_line(storage, buffer)
    sync(storage_line, buffer_line, pump_line)
    drive(pump_line, square(duration, pump), tone=pump_line.tone)
    drive(buffer_line, square(duration, buffer_drive))


def storage_photons_and_parity(result, index):
    """The storage's mean photon number and photon-number parity."""
    expected = result.density_matrix
    dims = result.dims
    mode = result.qudits.index(index)
    rho = np.asarray(expected).reshape(dims[::-1] * 2)
    keep = len(dims) - 1 - mode
    axes = [k for k in range(len(dims)) if k != keep]
    for k in sorted(axes, reverse=True):
        rho = np.trace(rho, axis1=k, axis2=k + rho.ndim // 2)
    n = np.arange(dims[mode])
    return float(np.real(np.trace(rho @ np.diag(n)))), float(
        np.real(np.trace(rho @ np.diag((-1.0) ** n)))
    )


# The model's code states for this cat size.
held_system = system.replace(model=CatModel(cats={0: 1}, photons=PHOTONS, levels={0: 16, 1: 4}))
s0, b0 = held_system.qudit("C0"), held_system.qudit("B0")
held = pulse.simulate(hold, s0, b0, 1.0, BUFFER_AMPLITUDE, 1 * pulse.us)
photons, parity = storage_photons_and_parity(held, 0)
state = held.code_state(s0)
print(f"buffer amplitude {BUFFER_AMPLITUDE:g}: {photons:.3f} photons, parity {parity:.3f}")
print(f"code states: leakage {state.leakage:.4f}, coherence {state.density_matrix[0, 1].real:.3f}")
# [end hold]

# After 1 us the cat is within a few per cent of its size; the buffer holds
# back a few per cent more at kappa_b / g2 = 10.
assert abs(photons - PHOTONS) < 0.15
# Two-photon processes keep the parity; single-photon loss flips it.
kappa_1 = 1.0 / (system.physical_qudits[0].t1_us * 1e3)  # per ns
assert 1.0 >= parity >= math.exp(-2 * kappa_1 * PHOTONS * 1000) - 0.01
# The even cat: in its two code states, an equal superposition of them.
assert state.leakage < 0.01
assert abs(state.density_matrix[0, 0].real - 0.5) < 0.01

# [start eliminated]
reduced_system = system.replace(
    model=CatModel(cats={0: 1}, photons=PHOTONS, levels={0: 16, 1: 4}, buffer="eliminated")
)
e0, f0 = reduced_system.qudit("C0"), reduced_system.qudit("B0")
reduced = pulse.simulate(hold, e0, f0, 1.0, BUFFER_AMPLITUDE, 1 * pulse.us)
reduced_photons, reduced_parity = storage_photons_and_parity(reduced, 0)
print(f"buffer left out: levels {reduced.dims}, {reduced_photons:.3f} photons")
# [end eliminated]

assert reduced.dims == (16,)
assert abs(reduced_photons - photons) < 0.1
assert abs(reduced_parity - parity) < 0.02

# [start fill]
two = pulse.quantum_system("cat_chain:2")
two = two.replace(
    model=CatModel(
        cats={0: 1, 2: 3},
        photons=PHOTONS,
        levels={0: 16, 1: 4, 2: 16, 3: 4, 4: 2},
        buffer="eliminated",
    )
)
cats = [two.qudit(label) for label in ("C0", "B0", "C1", "B1")]


@pulse.kernel
def in_turn(s0, b0, s1, b1):
    d0, d1 = get_drive_line(s0), get_drive_line(s1)
    hold(s0, b0, 1.0, BUFFER_AMPLITUDE, 1 * pulse.us)
    hold(s1, b1, 1.0, BUFFER_AMPLITUDE, 1 * pulse.us)
    sync(d0, d1)
    # Cat 1 is held for 2 us more while cat 0 waits.
    hold(s1, b1, 1.0, BUFFER_AMPLITUDE, 2 * pulse.us)
    sync(d0, d1)


compiled = pulse.compile(in_turn, schedule="asap")
rule = pulse.IdleReplacement(
    pump_fill(two), threshold=100 * pulse.ns, qudits=[cats[0]], leading=True, trailing=True
)
left = pulse.simulate(compiled.lower(*cats)).code_state(cats[0])
kept = pulse.simulate(compiled.replace_idle(rule).lower(*cats)).code_state(cats[0])
print(f"C0 waiting 2 us: leakage {left.leakage:.4f} left alone, {kept.leakage:.4f} with pump_fill")
# [end fill]

# Left alone, the storage's Kerr and photon loss take the cat out of its
# code states; held by the fill, it stays there.
assert left.leakage > 0.1
assert kept.leakage < 0.01
