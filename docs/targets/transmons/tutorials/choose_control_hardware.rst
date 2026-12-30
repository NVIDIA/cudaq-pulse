..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Choose Control Hardware for a Chip
==================================

.. meta::
   :description: Compare control systems for a transmon chip by compiling the same pulse program and inspecting its timing and channel use.

Before control electronics are bought, a chip's programs can be compiled
for each control system that could drive it. The compile says how many
lines, controllers and channels each one needs, how long a round of the
program takes on it, and what it refuses. This tutorial does that for a
distance-7 surface-code patch, 97 transmons, then shows the same on a chip
of 1249 transmons imported from its circuit model.

What you'll learn:

- how to write one syndrome round as a kept loop with conditional resets;
- how to build control systems of multiplexed drive lines and shared
  readout feedlines from the same parts;
- how the compile shows the cost of a measured ``if`` that crosses
  controllers, and how to remove it;
- how the comparison scales to a thousand qubits.

All the code on this page runs as is, with no circuit-modeling package; the
last section shows the same calls on a chip imported from scqubits, with
what they printed. The code that runs is also one Python script,
:download:`choose_control_hardware.py <../../../tutorials/scripts/choose_control_hardware.py>`.

The chip
--------

A rotated distance-7 patch: 49 data qubits on a 7 by 7 grid, and an ancilla
in each plaquette, coupled to the data qubits at its corners (two at the
boundary). Each qubit has its own readout resonator. Here the frequencies
are spread as a design would spread them; :doc:`import_scqubits` builds the
same kind of chip from a circuit model.

.. code-block:: python

   import math

   import numpy as np

   import cudaq_pulse as pulse
   from cudaq_pulse.controller import DriveLine, ReadoutLine
   from cudaq_pulse.quantum_systems import Coupling, DispersiveReadout, PhysicalQudit

.. code-block:: python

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

One round of the code
---------------------

An ancilla is entangled with its data qubits by cross-resonance pulses: the
control's drive line, its tone moved to the target's frequency. X ancillas
control their data qubits and data qubits control Z ancillas, in four
layers:

.. code-block:: python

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

A round: basis pulses on the ancillas, the four layers, basis pulses again,
a readout of every ancilla, and a reset of each ancilla that reads 1. The
loop over rounds is kept, not unrolled, whatever its count:

.. code-block:: python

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

Control systems from the same parts
-----------------------------------

A control system is controllers, each with a number of channels, and lines
on those channels. ``layout`` builds one: a drive line per
``drive_group`` qubits (frequency-multiplexed, all at once), a readout line
per ``readout_group`` qubits, lines placed on controllers in qubit order.
Feedback inside a controller takes 200 ns; a measured ``if`` whose readout
and drive sit on different controllers waits 300 ns more for the peer link.
With ``whole_blocks``, a controller takes only whole blocks of qubits whose
drive and readout lines it holds:

.. code-block:: python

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

Compile one round on each:

.. code-block:: python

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

A line per qubit gives the shortest round, 1560 ns: 20 ns of basis pulses,
800 ns for an X ancilla's four cross-resonance pulses on its own line,
20 ns, the 500 ns readout, 200 ns of feedback and the 20 ns reset. Sharing
lines cuts 208 channels to 48, but its rounds are 300 ns longer: placed in
qubit order, some ancilla's readout line landed on another controller than
its drive line, and its reset waits for the peer link.

Close the loop
--------------

Pack each controller with whole blocks of qubits, and compile again:

.. code-block:: python

   for name in list(layouts)[1:]:
       ns, lines, boxes, channels = round_ns(dict(layouts[name], whole_blocks=True))
       print(f"{name}, whole blocks: {lines} lines, {boxes} controllers, {channels} channels, round {ns:.0f} ns")
   # drives x4, readout x8, 16-channel, whole blocks: 38 lines, 3 controllers, 48 channels, round 1560 ns
   # drives x4, readout x8, 32-channel, whole blocks: 38 lines, 2 controllers, 64 channels, round 1560 ns

The shared lines now give the shortest round on 48 channels instead of
208. What a slower controller would cost is one more compile:

.. code-block:: python

   ns, *_ = round_ns(dict(layouts["drives x4, readout x8, 16-channel"], whole_blocks=True, feedback_ns=500.0))
   print(f"{ns:.0f} ns")  # 1860 ns

300 ns more feedback is 300 ns more a round: the reset is on the round's
critical path.

A thousand qubits
-----------------

The same comparison on a distance-25 patch, 1249 tunable transmons, each
with its own readout resonator, described in scqubits and imported in one
call (scqubits 5.0; not run with the page). ``check_validity=False`` keeps
scqubits from building each interaction's full operator on a space this
large:

.. code-block:: python
   :class: fragment

   import numpy as np
   import scqubits as scq
   import cudaq_pulse as pulse

   D = 25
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

   rng = np.random.default_rng(7)
   qubits = [scq.TunableTransmon(EJmax=(20.0 if k < n_data else 25.0) * (1 + 0.01 * rng.standard_normal()),
                                 EC=0.2 * (1 + 0.02 * rng.standard_normal()), d=0.3, flux=0.0, ng=0.0,
                                 ncut=15, truncated_dim=3) for k in range(n)]
   resonators = [scq.Oscillator(E_osc=6.8 + 0.6 * (k % 8) / 8, truncated_dim=2) for k in range(n)]
   space = scq.HilbertSpace([*qubits, *resonators])
   for k in range(n):
       x = resonators[k].annihilation_operator() + resonators[k].creation_operator()
       space.add_interaction(check_validity=False, g_strength=0.05, op1=qubits[k].n_operator, op2=(x, resonators[k]))
   for a, (_, corners) in enumerate(plaquettes):
       for q in corners:
           space.add_interaction(check_validity=False, g_strength=0.004, op1=qubits[n_data + a].n_operator, op2=qubits[q].n_operator)

   chip = pulse.QuantumSystem.from_spectrum(space, name="d25", t1_us=100.0, t2_star_us=80.0)
   print(f"{len(chip.physical_qudits)} qudits, {len(chip.couplings)} couplings, every qudit read out: "
         f"{all(q.readout is not None for q in chip.physical_qudits.values())}")

.. code-block:: text
   :class: output

   1249 qudits, 2400 couplings, every qudit read out: True

With this ``chip`` and ``D = 25``, the steps, the kernel and ``layout``
above, unchanged, give:

.. code-block:: python
   :class: fragment

   for name, knobs in layouts.items():
       ns, lines, boxes, channels = round_ns(dict(knobs, whole_blocks=name != "a line per qubit, 16-channel"))
       print(f"{name}: {lines} lines, {boxes} controllers, {channels} channels, round {ns:.0f} ns")

.. code-block:: text
   :class: output

   a line per qubit, 16-channel: 2498 lines, 157 controllers, 2512 channels, round 1560 ns
   drives x4, readout x8, 16-channel: 470 lines, 32 controllers, 512 channels, round 1560 ns
   drives x4, readout x8, 32-channel: 470 lines, 16 controllers, 512 channels, round 1560 ns

The same patch drawn in Quantum Metal, its capacitance tiled from one
unit cell's electrostatics (:doc:`import_quantum_metal`), imports at
distance 17 as 577 pockets and their readout pads, with every coupling
above 1 MHz (9543), and its round on each of these layouts is the same
1560 ns.

Where to go next
----------------

- :doc:`control_systems` covers controllers, lines and their limits.
- :doc:`../../../user_guide/hardware_composition` builds controllers from
  their parts.
- :doc:`../../../user_guide/device_models` lists every rule of the import.
