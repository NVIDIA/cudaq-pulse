..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Transmon Target
===================

.. meta::
   :description: The transmon target: levels, drive and readout lines, single-qubit and CZ gates as pulses, a surface-code check, and how each maps onto CUDA-Q Pulse.

A *transmon* is a superconducting circuit whose lowest levels are not
evenly spaced, so a microwave pulse at one transition drives that
transition alone. It is the first target CUDA-Q Pulse is built for: the
shipped system |t-system| is a chip of transmons, and most tutorials run on
it. This page describes the device and the lines a kernel drives, its
levels, its gates as pulses, one check of the surface code, how a program
on it is simulated, and how each part maps onto the library.
:doc:`transmon_surface17` gives the shipped system's own numbers and
tables; :doc:`../cat_qubits/target` is the second target.

.. include:: target.inc

.. include:: status.inc

Every number on this page is read from |t-system| and from the page's own
kernels by ``docs/targets/transmons/figures/target.py``, and
``tests/test_transmon_surface17_page.py`` fails when the page and the
system differ.

What it is
----------

.. themed-figure:: figures/transmon_device.svg
   :alt: One transmon, a qudit of a few levels, and the lines into it. Its drive line comes in from the left. Below it, a readout resonator is joined to it by a dispersive shift and sits on a feedline, which the readout line feeds. To its right, a neighbour transmon is joined to it by a coupling, an exchange g. From above, its flux line, which a kernel drives as the qudit's coupling line.
   :width: 100%

   One transmon and its lines.

One transmon is one qudit of the quantum system:

- its **drive line** carries microwave pulses at its transitions. A pulse's
  envelope and the phase of its tone say how the qudit turns;
- its **readout resonator** has a frequency that moves with the qudit's
  level (a dispersive shift). A pulse on the **readout line** at the
  resonator's frequency, through the feedline the resonator sits on,
  reads the level out. The chip's resonators are at |t-f-readout|;
- a **coupling** joins it to each neighbour, an exchange that is always on
  in the model: |t-exchange| across the |t-couplings| couplings of
  |t-system|;
- its **flux line** moves its frequency, which is how the chip makes a
  ``CZ``. A kernel drives it as the qudit's coupling line
  (``get_coupling_line(q)``), and the CPU simulation moves the qudit's
  frequency with the pulse. The calibrated ``CZ`` sends no pulse and holds
  its slot in a schedule; a ``CZ`` kept as a calibration definition drives
  the flux lines (below).

``pulse.quantum_system`` loads the shipped system, and its model says how
each qudit is simulated:

.. lang-only:: rust

   The Rust examples load the inline Surface-17 description for the physical
   model and labels, and the exported Surface-17 target for the calibrated
   drive and readout pulses.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import TransmonModel

   system = pulse.quantum_system("transmon_surface17")
   d5 = system.qudit("D5")
   qudit = system.physical_qudits[d5.index]

   model = system.model
   assert isinstance(model, TransmonModel)
   print(model)
   print(model.levels_of(d5.index), "levels simulated")

.. rust-code:: targets/transmons/target.rs
   :region: model

.. code-block:: text
   :class: output

   TransmonModel()
   3 levels simulated

.. rust-output::

   Transmon
   3 levels simulated

Its levels
----------

.. themed-figure:: figures/transmon_levels.svg
   :alt: The four lowest levels of D5 of transmon_surface17, drawn at their energies. The 0-1 transition, at 3.895 GHz, is the qubit: X, X90, Y and Y90 drive it. The 1-2 transition is lower, at 3.709 GHz, by the anharmonicity of -186 MHz; the X of the 1-2 transition drives it. The 2-3 transition is at 3.523 GHz. The simulation holds the 3 lowest levels, drawn solid; the level above them is dashed.
   :width: 100%

   The lowest levels of one qudit of the shipped system.

The levels of a transmon come closer together as they go up: each
transition is lower than the one below it by the *anharmonicity*. On
|t-shown| the qubit's transition, 0-1, is at |t-f01|, and the 1-2
transition at |t-f12|, an anharmonicity of |t-anharmonicity|. Across the
chip the 0-1 transitions are at |t-f-qudits| and the anharmonicities
|t-anharmonicities|.

The model gives each qudit its energies:

.. code-block:: python

   energies = model.energies_hz(qudit, 4)
   for n in range(3):
       print(f"{n}-{n + 1}: {(energies[n + 1] - energies[n]) / 1e9:.3f} GHz")

.. rust-code:: targets/transmons/target.rs
   :region: transitions

.. code-block:: text
   :class: output

   0-1: 3.895 GHz
   1-2: 3.709 GHz
   2-3: 3.523 GHz

A simulation holds |t-levels| levels of each transmon, the qubit's two and
the one above them, so a drive at the 0-1 transition can leak to the
second excited level, and the ``X`` of the 1-2 transition, |t-x12-ns|
long, brings it back.

The gates, and how each is driven
---------------------------------

.. list-table:: The gate set
   :header-rows: 1
   :widths: 18 52 30

   * - Gate
     - How it is driven
     - Calibration
   * - ``X``, ``Y``
     - A half turn: a DRAG pulse of |t-x-ns| (sigma |t-x-sigma|) on the
       drive line at the 0-1 transition. ``Y`` is the same pulse a quarter
       turn later in phase.
     - ``DragPulse``
   * - ``X90``, ``Y90``
     - A quarter turn: ``X`` at half its amplitude.
     - ``DragPulse``
   * - ``Z``, ``S``, ``T``
     - A phase change of the drive tone: every later pulse on the line is
       turned by it. It takes no time.
     - none: ``shift_phase``
   * - ``X`` of the 1-2 transition
     - A DRAG pulse of |t-x12-ns| at the 1-2 transition, for a qudit that
       leaked.
     - ``DragPulse``
   * - ``READOUT``
     - A pulse of |t-readout-ns| on the readout line, at the resonator's
       frequency.
     - ``ReadoutPulse``
   * - ``CZ``
     - On the chip, a flux pulse on one qudit of a coupled pair. Here a slot
       of |t-cz-ns|, its buffers of |t-cz-buffer-ns| included, that both
       qudits wait through: no pulse is sent, so the slot has the right
       length and does not entangle. A definition that drives the flux
       lines entangles them (below).
     - ``FluxCZ``; ``transmon_surface17_flux_cz()``

Each line gives the calibrated pulses of its own qudit, and a coupling
gives its ``CZ``. This kernel drives a coupled pair through the gate set:
an ``X`` on a data qudit, an ``X90`` and an ``S`` on its auxiliary, the
pair's ``CZ`` slot, and a readout of the auxiliary. The ``CZ``'s length is
an argument:

.. code-block:: python

   import math


   @pulse.kernel
   def gate_set(aux, data, cz_ns: float):
       a = get_drive_line(aux)
       d = get_drive_line(data)
       r = get_readout_line(aux)
       drive(d, d.get_calibration(pulse.gates.X))
       drive(a, a.get_calibration(pulse.gates.X90))
       shift_phase(a.tone, math.pi / 2)      # S: a phase change of the tone
       sync(a, d)
       wait(a, cz_ns * pulse.ns)             # the CZ's slot, on both qudits
       wait(d, cz_ns * pulse.ns)
       sync(a, d, r)
       return readout(r, r.get_calibration(pulse.gates.READOUT))


   x1, d2 = system.qudit("X1"), system.qudit("D2")
   cz = system.coupling(x1, d2).get_calibration(pulse.gates.CZ)
   pair_schedule = gate_set.lower(x1, d2, cz.duration_ns)
   for event in pair_schedule.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)
   print(pair_schedule.duration)

.. rust-code:: targets/transmons/target.rs
   :region: gate_set

.. code-block:: text
   :class: output

   drive 0 80
   drive 0 80
   wait 80 196
   wait 80 196
   readout 276 400
   338 ns

The schedule counts cycles of the |t-clock| clock. The compiler lays the
kernel out as the figure shows:

.. themed-figure:: figures/transmon_gates.svg
   :alt: The schedule of the page's gate kernel on X1 and D2, 338 ns long. Both drive lines start with a pulse of 40 ns: X on D2 and X90 on X1. At its end the drive tone of X1 turns by +π/2, which takes no time. Then both lines wait 98 ns, the CZ's slot, with no pulse. Last, the readout of X1, from 138 to 338 ns.
   :width: 100%

   The gate kernel as the compiler schedules it: |t-gates-ns| in all.

The lines a kernel takes
------------------------

A kernel reaches a transmon through three lines of
:doc:`../../user_guide/quantum_systems`:

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - Line
     - What a pulse on it does
     - Today
   * - ``get_drive_line(q)``, its drive line
     - Turns the qudit at its 0-1 or 1-2 transition; a phase change of its
       tone is a ``Z`` gate
     - Built
   * - ``get_readout_line(q)``, its readout line
     - Reads its level through the resonator
     - Built
   * - ``get_coupling_line(q)``, its flux line
     - Moves its frequency, through its ``tuning``: a real waveform at
       baseband, in flux quanta, with no tone
     - Built, simulated on the CPU

A flux CZ on the coupling lines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The calibrated ``CZ`` holds a slot. A ``CZ`` that drives the flux lines is a
definition of the calibration database: Pulse MLIR the quantum system keeps
by name, and a shot calls. ``transmon_surface17_flux_cz()`` gives the
chip's: the data qudit's coupling line ramps it smoothly to the pair's
interaction frequency and back, with a net-zero pulse, and the auxiliary's
parks it so that its 1-2 transition is there too. Every amplitude, length
and phase correction of it is a named value of the pair:

.. code-block:: python

   from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz

   with_cz = system.replace(mlir_definitions={"cz": transmon_surface17_flux_cz()})
   print(sorted(with_cz.mlir_definitions))

.. rust-code:: targets/transmons/target.rs
   :region: definition

.. code-block:: text
   :class: output

   ['cz']

.. rust-output::

   ["cz"]

:doc:`tutorials/flux_cz` loads it on X2 and D4, sets its phase
corrections, and reads its error as a ``CZ`` from the simulation's ``gate_error``,
with the qudits' decay and without it.

One check of the surface code
-----------------------------

The surface code checks the parity of the data qudits around each
auxiliary. A ``Z`` check gives its auxiliary a quarter turn, runs a ``CZ``
with each of its data qudits in the order the chip's steps give, gives it
the same quarter turn again and reads it out. Each data qudit in ``|1>``
flips the auxiliary's phase, so an even parity of the data leaves the two
quarter turns adding to a half turn, and the auxiliary reads ``1``; an odd
parity undoes the first quarter turn, and it reads ``0``. ``CZ_LAYERS`` holds
the chip's steps:

.. code-block:: python

   from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS

   z2 = system.qudit("Z2")
   partners = [system.qudits[d] for layer in CZ_LAYERS for a, d in layer if a == z2.index]
   print([system.physical_qudits[p.index].label for p in partners])


   @pulse.kernel
   def z_check(aux, d_a, d_b, d_c, d_d, cz_ns: float):
       a = get_drive_line(aux)
       r = get_readout_line(aux)
       quarter = a.get_calibration(pulse.gates.X90)
       drive(a, quarter)
       for data in (d_a, d_b, d_c, d_d):
           d = get_drive_line(data)
           sync(a, d)
           wait(a, cz_ns * pulse.ns)
           wait(d, cz_ns * pulse.ns)
           sync(a, d)
       drive(a, quarter)
       sync(a, r)
       return readout(r, r.get_calibration(pulse.gates.READOUT))


   d_a, d_b, d_c, d_d = partners
   check_schedule = z_check.lower(z2, d_a, d_b, d_c, d_d, cz.duration_ns)
   print(check_schedule.duration)

.. rust-code:: targets/transmons/target.rs
   :region: z_check

.. code-block:: text
   :class: output

   ['D5', 'D8', 'D4', 'D7']
   672 ns

.. rust-output::

   ["D5", "D8", "D4", "D7"]
   672 ns

.. themed-figure:: figures/transmon_check.svg
   :alt: The schedule of the page's check kernel, 672 ns long, on the drive lines of the auxiliary Z2 and its data qudits D5, D8, D4 and D7, and the readout line of Z2. Z2 gets an X90 of 40 ns, then a CZ slot of 98 ns with each data qudit in turn, from left to right, the two lines waiting together with no pulse; then a second X90, and its readout from 472 to 672 ns.
   :width: 100%

   One ``Z`` check as the compiler schedules it: |t-check-ns| in all.

A round of the code runs every check of the chip at once, in the chip's
steps; :doc:`transmon_surface17` draws the whole round as
:example:`transmon/transmon_surface17_surface_code_cycle.py` compiles it.

How it is simulated
-------------------

.. themed-figure:: figures/transmon_simulation_path.svg
   :alt: A flow from left to right, then down. A kernel, compiled and scheduled, is simulated on only the qudits it uses, with 3 levels each, as a density matrix that decays with T1 and T2 star and evolves under the couplings. The density matrix is evolved on a CPU, by the NumPy reference, or on a GPU, by cuDensityMat, a research preview. A readout is ideal, or goes through the calibrated errors; a pulse on a coupling line moves its qudit's frequency on the CPU.
   :width: 100%

   How a program on the transmon target is simulated.

The simulators evolve the model, not a device. A program is simulated on
the qudits it gets a line on and no others, |t-levels| levels each, as a
density matrix: each qudit in a rotating reference of its own, its drive
in the rotating-wave approximation, its decay at its T1 and its dephasing
at its T2* (or its echo T2), the couplings between its qudits as exchange.
``pulse.simulate`` evolves it on a CPU with the NumPy reference, or on a
GPU with cuDensityMat (a research preview, :doc:`../../user_guide/gpu_execution`).
A readout is a measurement at the end of its pulse: ideal by default, and
through the qudit's calibrated errors with ``readout="model"``. "Physical
Model" in :doc:`../../simulation/index` gives every term.

How it maps onto the library
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 46 24

   * - The device
     - In the library
     - Today
   * - A transmon
     - A ``PhysicalQudit`` with its ``frequency_hz`` and
       ``anharmonicity_hz``, under ``TransmonModel``
     - Built
   * - Its decay and dephasing
     - ``t1_us``, ``t2_star_us``, ``t2_echo_us``
     - Built
   * - Its drive line and its pulses
     - ``get_drive_line(q)``; ``DragPulse`` calibrations for ``X``, ``X90``
       and the 1-2 transition
     - Built
   * - Its readout resonator and readout line
     - ``readout`` of the qudit; ``get_readout_line(q)``; a
       ``ReadoutPulse`` calibration
     - Built
   * - A coupling between two transmons
     - ``Coupling``, its exchange ``strength_hz``; a ``FluxCZ`` calibration
     - Built
   * - The flux line
     - ``tuning`` of the qudit (a ``FluxTuning`` from the calibration);
       ``get_coupling_line(q)``; the calibrated ``CZ`` a wait of its slot,
       ``transmon_surface17_flux_cz()`` a definition that drives the line
     - Built, simulated on the CPU
   * - The shipped systems
     - ``pulse.quantum_system("transmon_surface17")``, and
       ``transmon_lattice:N``, a lattice made when its name is looked up;
       ``pulse.systems.transmon_surface17()`` and
       ``pulse.systems.transmon_lattice(n)`` build the same systems
     - Built

:doc:`../../user_guide/quantum_systems` describes these classes for a device
of your own, and :doc:`tutorials/own_quantum_system` builds one from
measured numbers.
