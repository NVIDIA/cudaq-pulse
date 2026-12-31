#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rabi oscillation on qubit D5 using the 17-qubit transmon quantum system.

Demonstrates:
  - Loading the pre-defined transmon quantum system
  - Using the quantum system's X calibration, the published single-qubit pulse
    (40 ns DRAG, sigma = 10 ns), from get_calibration
  - Sweeping the pulse amplitude scale across 21 points with pulse.simulate
  - Compiling (default passes, ALAP schedule) a single-qubit
    pulse program
  - Lowering it to the operator (QOp) dialect the simulator consumes
"""

import shutil
import subprocess

import cudaq_pulse as pulse

qs = pulse.quantum_system("transmon_surface17")
qudit_idx = 4  # D5 -- central data qubit

qudit_d5 = qs.physical_qudits[qudit_idx]

print(f"Quantum system: {qs.name} ({len(qs.physical_qudits)} qudits)")
print(f"Qubit {qudit_d5.label} (idx {qudit_idx}):")
print(f"  frequency = {qudit_d5.frequency_hz / 1e9:.3f} GHz")
if qudit_d5.anharmonicity_hz is not None:
    print(f"  anharmonicity = {qudit_d5.anharmonicity_hz / 1e6:.1f} MHz")
print(f"  T1 = {qudit_d5.t1_us:.1f} us, T2* = {qudit_d5.t2_star_us:.1f} us")

# The quantum system's X calibration: the published pulse shape, and (with no
# published amplitude, so amplitudes are rates in rad/ns) the amplitude that
# makes it a pi rotation.
d5 = qs.qudits[qudit_idx]
x = d5.get_calibration(pulse.gates.X)
print(
    f"  DRAG pi pulse: {x.duration_ns:.0f} ns, sigma = {x.sigma_ns:.0f} ns, amp = {x.amplitude:.4f}"
)

rabi_point_count = 21
scales = [2 * i / (rabi_point_count - 1) for i in range(rabi_point_count)]


@pulse.kernel
def rabi_d5(qudit, scale: float):
    drive_line = get_drive_line(qudit)
    pi_pulse = drive_line.get_calibration(pulse.gates.X)
    drive(drive_line, pi_pulse.replace(amplitude=pi_pulse.amplitude * scale))


results = pulse.simulate(rabi_d5, d5, scales, levels=3)
p1 = [res.level_population(1, d5) for res in results]
for scale, pop in zip(scales, p1, strict=True):
    print(f"  scale = {scale:.2f}: P(1) = {pop:.3f}")

assert p1[0] < 0.1, f"expected P(1) near 0 at scale 0, got {p1[0]:.3f}"
assert p1[10] > 0.9, f"expected P(1) near 1 at scale 1, got {p1[10]:.3f}"
assert p1[20] < 0.1, f"expected P(1) near 0 at scale 2, got {p1[20]:.3f}"

scheduled = pulse.compile(rabi_d5, quantum_system=qs).lower(d5, 1.0)
print(f"\nCompiled {scheduled.metrics.op_count} ops, total length = {scheduled.duration:.1f} ns")

# cudaq-pulse-opt, installed with the package, runs any pass on MLIR text.
tool = shutil.which("cudaq-pulse-opt")
if tool is None:
    raise SystemExit(
        "cudaq-pulse-opt is not on PATH; it comes with cudaq-pulse, from the "
        f"cudaq-pulse-tools wheel: pip install cudaq-pulse-tools=={pulse.__version__}"
    )
qop = subprocess.run(
    [tool, "--pulse-to-qop"], input=scheduled.mlir(), capture_output=True, text=True, check=True
).stdout
print(f"Operator program: {qop.count('qop.callback_scalar')} time-dependent drive terms")
