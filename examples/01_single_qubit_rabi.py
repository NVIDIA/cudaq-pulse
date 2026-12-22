# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-qubit Rabi oscillation.

Drives a qubit with a square pulse of varying amplitude and simulates every
amplitude on the CPU, in one call with an array of amplitudes, to trace out
the Rabi oscillation. The simplest
end-to-end example: qudit handles from a quantum system, a float parameter that stays
symbolic across a sweep, durations as times with units, and the same kernel
compiled for a pinned quantum system and for a quantum system with another clock.
"""

import cudaq_pulse as pulse
import numpy as np


@pulse.kernel
def rabi(qudit, duration, amplitude: float):
    """Drive *qudit* with a square pulse."""
    drive_line = get_drive_line(qudit)
    drive(drive_line, square(duration, amplitude))


@pulse.kernel
def rabi_with_readout(qudit, duration, amplitude, readout_duration):
    """Rabi experiment with measurement — the full circuit."""
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    drive(drive_line, square(duration, amplitude))

    sync(drive_line, readout_line)
    readout(readout_line, square(readout_duration, 0.05))


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    qudit = qs.qudits[0]
    duration = 50 * pulse.ns
    readout_duration = 500 * pulse.ns

    print("=== Compiled for the qubit's quantum system ===")
    scheduled = rabi.lower(qudit, duration, 0.5)
    print(scheduled.mlir())
    m = scheduled.metrics
    print(f"  {m.op_count} ops, compiled in {m.total_ms:.2f} ms")

    print("\n=== Amplitude sweep (Rabi oscillation, CPU simulation) ===")
    # Pinning the quantum system compiles for it ahead of the call.
    sweep = pulse.compile(rabi, quantum_system=qs)
    amplitudes = np.array([0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12])
    # An array for a float parameter sweeps it: one call, one result per
    # amplitude, and level_population reads them all as an array.
    p1s = pulse.simulate(sweep, qudit, duration, amplitudes).level_population(1)
    populations = dict(zip(amplitudes.tolist(), p1s.tolist(), strict=True))
    for amplitude, p1 in populations.items():
        print(f"  amplitude={amplitude:.2f}: P(1) = {p1:.3f}")
    print(f"  compiled {sweep.cache_info().compiled} time(s) for the whole sweep")

    # Check the claims printed above, so a regression fails the example
    # instead of printing a wrong curve.
    peak = max(populations, key=lambda a: populations[a])
    lowest = min(populations, key=lambda a: populations[a])
    assert peak == 0.06, f"Rabi peak expected at amplitude 0.06, found {peak:.2f}"
    assert populations[peak] > 0.95, (
        f"Rabi peak P(1) expected above 0.95, found {populations[peak]:.3f}"
    )
    assert lowest in (0.0, 0.12), (
        f"Rabi minimum expected at amplitude 0.0 or 0.12, found {lowest:.2f}"
    )
    assert sweep.cache_info().compiled == 1, (
        f"the sweep should compile once, compiled {sweep.cache_info().compiled} times"
    )

    print("\n=== The same kernel on a quantum system with a 1 GHz clock ===")
    slow = pulse.quantum_system("transmon_surface17", clock_ghz=1.0)
    cycles_by_ghz = {}
    for quantum_system in (qs, slow):
        scheduled = rabi.lower(quantum_system.qudits[0], duration, 0.5)
        cycles = scheduled.schedule[0].duration_cycles
        cycles_by_ghz[quantum_system.clock_ghz] = cycles
        print(f"  {quantum_system.clock_ghz:g} GHz: {duration} is {cycles} cycles")

    # The same duration takes twice the cycles on a clock twice as fast.
    assert cycles_by_ghz == {2.0: 100, 1.0: 50}, (
        f"50 ns should be 100 cycles at 2 GHz and 50 at 1 GHz, got {cycles_by_ghz}"
    )

    print("\n=== With readout ===")
    scheduled = rabi_with_readout.lower(qudit, duration, 0.5, readout_duration)
    print(scheduled.mlir())
    m = scheduled.metrics
    print(f"  {m.op_count} ops, compiled in {m.total_ms:.2f} ms")
