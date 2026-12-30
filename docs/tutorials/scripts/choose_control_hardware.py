# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Choose Control Hardware for a Chip: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/transmons/tutorials/choose_control_hardware.html

Generated from docs/targets/transmons/tutorials/choose_control_hardware.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The chip
import math

import numpy as np

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems import Coupling, DispersiveReadout, PhysicalQudit


D = 7
data = {(i, j): k for k, (i, j) in enumerate((i, j) for j in range(D) for i in range(D))}
plaquettes = []
for x in range(-1, D):
    for y in range(-1, D):
        corners = [(x + a, y + b) for b in (0, 1) for a in (0, 1) if 0 <= x + a < D and 0 <= y + b < D]
        kind = "X" if (x + y) % 2 == 0 else "Z"
        edge = (kind == "X" and y in (-1, D - 1)) or (kind == "Z" and x in (-1, D - 1))
        if len(corners) == 4 or (len(corners) == 2 and edge):
            plaquettes.append((kind, [data[c] for c in corners]))
n_data = len(data)
n = n_data + len(plaquettes)
print(n_data, len(plaquettes))  # 49 48

rng = np.random.default_rng(7)
qudits = {}
for k in range(n):
    f = (5.4e9 if k < n_data else 6.1e9) + 40e6 * rng.standard_normal()
    qudits[k] = PhysicalQudit(k, f, 80.0, 60.0, anharmonicity_hz=-2.4e8,
                              readout=DispersiveReadout(frequency_hz=6.8e9 + 75e6 * (k % 8), dispersive_shift_hz=-1.0e6))
couplings = [Coupling((n_data + a, q), strength_hz=4.0e6) for a, (_, corners) in enumerate(plaquettes) for q in corners]
chip = pulse.quantum_system(name="d7", qudits=qudits, couplings=couplings)
print(len(chip.physical_qudits), len(chip.couplings))  # 97 168


# %% One round of the code
layers = [[], [], [], []]
for a, (kind, corners) in enumerate(plaquettes):
    if kind == "Z" and len(corners) == 4:
        corners = [corners[i] for i in (0, 2, 1, 3)]
    for layer, q in enumerate(corners):
        layers[layer].append((n_data + a, q) if kind == "X" else (q, n_data + a))
steps, offsets = [], []
for layer in layers:
    for c, t in layer:
        steps += [c, t]
        offsets.append(qudits[t].frequency_hz - qudits[c].frequency_hz)


@pulse.kernel
def syndrome_rounds(qs: list[pulse.Qudit], n_data: int, steps: list[int], offsets: list[float], rounds: int):
    drives = [get_drive_line(q) for q in qs]
    reads = [get_readout_line(q) for q in qs[n_data:]]
    for r in range(rounds):
        for a in range(len(reads)):
            drive(drives[n_data + a], gaussian(40, 0.25, 10.0))
        for k in range(len(offsets)):
            control = drives[steps[2 * k]]
            shift_frequency(control.tone, offsets[k])
            drive(control, gaussian_square(400, 0.1, 20.0, 300))
            shift_frequency(control.tone, -offsets[k])
        for a in range(len(reads)):
            drive(drives[n_data + a], gaussian(40, 0.25, 10.0))
        sync(*drives, *reads)
        outcomes = [readout(line, square(1000, 0.1)) for line in reads]
        sync(*drives, *reads)
        for a in range(len(reads)):
            if outcomes[a]:
                drive(drives[n_data + a], gaussian(40, 0.5, 10.0))


# %% Control systems from the same parts
def layout(channels, drive_group=1, readout_group=1, feedback_ns=200.0, whole_blocks=False):
    lines = [("drive", list(range(s, min(n, s + drive_group)))) for s in range(0, n, drive_group)]
    lines += [("readout", list(range(s, min(n, s + readout_group)))) for s in range(0, n, readout_group)]
    lines.sort(key=lambda kv: (kv[1][0], kv[0]))
    boxes = [lines[s : s + channels] for s in range(0, len(lines), channels)]
    if whole_blocks:
        size = math.lcm(drive_group, readout_group)
        boxes = [[]]
        for start in range(0, n, size):
            block = [kv for kv in lines if start <= kv[1][0] < start + size]
            if len(boxes[-1]) + len(block) > channels:
                boxes.append([])
            boxes[-1].extend(block)
    controllers = []
    for box in boxes:
        drives = [DriveLine(q[0]) if len(q) == 1 else DriveLine(q, max_concurrent_tones=len(q)) for k, q in box if k == "drive"]
        reads = [ReadoutLine(q[0]) if len(q) == 1 else ReadoutLine(q, max_concurrent_tones=len(q)) for k, q in box if k == "readout"]
        controllers.append(pulse.Controller(drive_lines=drives, readout_lines=reads,
                                            feedback_latency_cycles=round(feedback_ns * 2), peer_latency_cycles=600))
    control = pulse.ControlSystem(controllers=controllers, reference_clock_ghz=0.01 if len(controllers) > 1 else None)
    return control, len(lines), len(controllers), len(controllers) * channels


def round_ns(knobs):
    control, lines, boxes, channels = layout(**knobs)
    system = chip.replace(control_system=control)
    qs = [system.qudits[i] for i in range(n)]
    one = pulse.compile(syndrome_rounds, quantum_system=system).lower(qs, n_data, steps, offsets, 1)
    return one.duration / pulse.ns, lines, boxes, channels


layouts = {
    "a line per qubit, 16-channel": dict(channels=16),
    "drives x4, readout x8, 16-channel": dict(channels=16, drive_group=4, readout_group=8),
    "drives x4, readout x8, 32-channel": dict(channels=32, drive_group=4, readout_group=8),
}
for name, knobs in layouts.items():
    ns, lines, boxes, channels = round_ns(knobs)
    print(f"{name}: {lines} lines, {boxes} controllers, {channels} channels, round {ns:.0f} ns")
# a line per qubit, 16-channel: 194 lines, 13 controllers, 208 channels, round 1560 ns
# drives x4, readout x8, 16-channel: 38 lines, 3 controllers, 48 channels, round 1860 ns
# drives x4, readout x8, 32-channel: 38 lines, 2 controllers, 64 channels, round 1860 ns


# %% Close the loop
for name in list(layouts)[1:]:
    ns, lines, boxes, channels = round_ns(dict(layouts[name], whole_blocks=True))
    print(f"{name}, whole blocks: {lines} lines, {boxes} controllers, {channels} channels, round {ns:.0f} ns")
# drives x4, readout x8, 16-channel, whole blocks: 38 lines, 3 controllers, 48 channels, round 1560 ns
# drives x4, readout x8, 32-channel, whole blocks: 38 lines, 2 controllers, 64 channels, round 1560 ns


ns, *_ = round_ns(dict(layouts["drives x4, readout x8, 16-channel"], whole_blocks=True, feedback_ns=500.0))
print(f"{ns:.0f} ns")  # 1860 ns
