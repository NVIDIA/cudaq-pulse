..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Sizing a Simulation Before It Runs
==================================

.. meta::
   :description: Size a pulse-level simulation before it runs: qudits and levels, state memory, integration steps and measurement branches, on a CPU or an NVIDIA GPU.

Before ``pulse.simulate()`` runs, the compiled program already says how
large its simulation is: which qudits it holds and how many levels each,
how much memory its state takes, how many steps it integrates and how many
branches its measurements open. This tutorial works those out for a round
of a check, measures a few small simulations, and works out what a CPU, a
GPU and a state vector hold.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The code runs on the shipped quantum system ``transmon_surface17``:
      the round measures the Z check of its ancilla Z2 on four data
      qubits. :doc:`../targets/transmons/target` describes the target.

      All the code of this tab is also one Python script,
      :download:`simulation_size-transmons.py <scripts/simulation_size-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code runs on a quantum system built in Python with
      ``OscillatorModel``: a storage mode and a transmon ancilla that reads
      its photon-number parity. The target is in development:
      :doc:`../targets/cat_qubits/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`simulation_size-cat-qubits.py <scripts/simulation_size-cat-qubits.py>`.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The code runs on quantum systems built in Python with
      ``NeutralAtomModel``: atoms in a row at sites 3 µm apart, each read out by
      fluorescence imaging. The target is in development:
      :doc:`../targets/neutral_atoms/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`simulation_size-neutral-atoms.py <scripts/simulation_size-neutral-atoms.py>`.

What you'll learn:

- which qudits a simulation holds, and how large its state is;
- how many steps it integrates and how many branches it follows;
- how long small simulations take, and how that grows;
- how much a GPU's memory holds, and how much less a state vector takes
  than a density matrix.

What is simulated
-----------------

A simulation holds only the qudits the program drives or measures,
``program.qudits``, each with the levels its system's model gives it
(``system.model.levels_of(q)``). The state is a density matrix: for a
dimension ``D``, the product of the levels, it holds ``D * D`` complex
numbers of 16 bytes.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems import SimulationModel
         from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS

         system = pulse.quantum_system("transmon_surface17")
         names = {q.index: q.label for q in system.physical_qudits.values()}
         ancilla = system.qudit("Z2")
         data = [
             system.qudit(names[d])
             for layer in CZ_LAYERS
             for a, d in layer
             if a == ancilla.index
         ]
         cz_ns = max(
             c.get_calibration(pulse.gates.CZ).duration_ns
             for c in system.couplings
         )


         @pulse.kernel
         def check(ancilla, *data):
             a = get_drive_line(ancilla)
             r = get_readout_line(ancilla)
             lines = [get_drive_line(q) for q in data]
             half = a.get_calibration(pulse.gates.X90)

             drive(a, half)
             for line in lines:
                 sync(a, line)
                 wait(a, cz_ns * pulse.ns)
                 wait(line, cz_ns * pulse.ns)
                 sync(a, line)
             drive(a, half)
             for line in lines:
                 drive(line, line.get_calibration(pulse.gates.X))
             sync(a, r)
             readout(r, r.get_calibration(pulse.gates.READOUT))


         program = check.lower(ancilla, *data)
         model = system.model
         assert isinstance(model, SimulationModel)
         dims = [model.levels_of(q) for q in program.qudits]
         dimension = math.prod(dims)

         print([names[q] for q in program.qudits], dims)
         print(dimension, "dimensions,", 16 * dimension**2 / 1e6, "MB")

      .. rust-code:: tutorials/simulation_size.rs
         :region: transmon_register

      .. code-block:: text
         :class: output

         ['D4', 'D5', 'D7', 'D8', 'Z2'] [3, 3, 3, 3, 3]
         243 dimensions, 0.944784 MB

      .. rust-output::

         ["D4", "D5", "D7", "D8", "Z2"] [3, 3, 3, 3, 3]
         243 dimensions, 0.944784 MB

      The whole chip, all 17 qudits, would be a dimension of ``3**17``:

      .. code-block:: python

         print(f"{16 * (3**17) ** 2 / 1e15:,.0f} PB")  # 267 PB

      .. rust-code:: tutorials/simulation_size.rs
         :region: full_chip

      .. rust-output::

         267 PB

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The shipped two-cat system: the storage ``C0`` and the ancilla
      ``A01`` that reads its parity. The round displaces the storage and
      reads its parity through the ancilla:

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems.cat import CatModel

         system = pulse.quantum_system("cat_chain:2")
         model = system.model
         assert isinstance(model, CatModel)
         names = {q.index: q.label for q in system.physical_qudits.values()}
         quarter_ns, wait_ns = 20.0, 480.0
         # A quarter turn of the ancilla: amplitude times scale times time.
         scale = system.drive_amplitude_scale(system.qudit("A01").index)
         quarter_rate = (math.pi / 2) / quarter_ns / scale


         def with_storage_levels(levels, buffer="modeled"):
             """cat_chain:2 with the storage C0 cut off at *levels*."""
             model = system.model
             assert isinstance(model, CatModel)
             kept = {q: model.levels_of(q) for q in system.physical_qudits}
             return system.replace(
                 model=CatModel(
                     cats=model.cats,
                     photons=model.photons,
                     levels={**kept, 0: levels},
                     buffer=buffer,
                 )
             )


         @pulse.kernel
         def check(mode, aux):
             s = get_drive_line(mode)
             d = get_drive_line(aux)
             r = get_readout_line(aux)
             quarter = square(quarter_ns * pulse.ns, quarter_rate)

             drive(s, square(40 * pulse.ns, 0.05))
             drive(d, quarter)
             sync(s, d)
             wait(d, wait_ns * pulse.ns)
             drive(d, quarter)
             sync(s, d, r)
             readout(r, square(200 * pulse.ns, 0.05))


         program = check.lower(system.qudit("C0"), system.qudit("A01"))
         dims = [model.levels_of(q) for q in program.qudits]
         dimension = math.prod(dims)

         print([names[q] for q in program.qudits], dims)
         print(dimension, "dimensions,", 16 * dimension**2 / 1e6, "MB")

      .. rust-code:: tutorials/simulation_size.rs
         :region: cat_register

      .. code-block:: text
         :class: output

         ['C0', 'A01'] [20, 2]
         40 dimensions, 0.0256 MB

      .. rust-output::

         ["C0", "A01"] [20, 2]
         40 dimensions, 0.0256 MB

      The storage's levels are a cut-off you choose. Its photon number
      must stay well below it: a coherent state of mean photon number 9
      already needs about 20 levels.

      The round leaves the buffer ``B0`` alone, so it is not simulated. A
      cat held by the pump drives the buffer and its coupling line too, and
      the buffer joins the register, unless the model leaves it out
      (``CatModel(..., buffer="eliminated")``, valid while the buffer loses
      its photons much faster than the pump moves them):

      .. code-block:: python

         control, photons = system.couplings[0].control, model.photons
         assert control is not None and isinstance(photons, float)  # one cat, one size
         g2_hz = control(1.0)  # the pump at amplitude 1
         # eps / 2 pi at amplitude 1
         drive_hz = system.drive_amplitude_scale(system.qudit("B0").index) / 2 / (2 * math.pi) * 1e9
         buffer_amplitude = -photons * g2_hz / drive_hz


         @pulse.kernel
         def hold(mode, buffer, pump: float, buffer_drive: float, duration):
             mode_line, buffer_line = get_drive_line(mode), get_drive_line(buffer)
             pump_line = get_coupling_line(mode, buffer)
             sync(mode_line, buffer_line, pump_line)
             drive(pump_line, square(duration, pump), tone=pump_line.tone)
             drive(buffer_line, square(duration, buffer_drive))


         c0, b0 = system.qudit("C0"), system.qudit("B0")
         held = hold.lower(c0, b0, 1.0, buffer_amplitude, 200 * pulse.ns)
         held_dims = [model.levels_of(q) for q in held.qudits]
         print("buffer modeled:", [names[q] for q in held.qudits], held_dims)

      .. rust-code:: tutorials/simulation_size.rs
         :region: cat_buffer

      .. code-block:: text
         :class: output

         buffer modeled: ['C0', 'B0'] [20, 4]

      .. rust-output::

         buffer modeled: ["C0", "B0"] [20, 4]

      With an eliminated buffer, the model simulates the storage alone.

      .. code-block:: python

         reduced = with_storage_levels(20, buffer="eliminated")
         r0, r1 = reduced.qudit("C0"), reduced.qudit("B0")
         eliminated = pulse.simulate(
             hold, r0, r1, 1.0, buffer_amplitude, 200 * pulse.ns
         )
         print("buffer eliminated:", list(eliminated.dims))

      .. rust-code:: pending

      .. code-block:: text
         :class: output

         buffer eliminated: [20]

      .. lang-only:: rust

         The eliminated case needs the cat model to derive the
         storage's effective drive and two-photon loss from the pump
         and buffer drive.

      What to notice: with the buffer modeled, the hold's register is the
      storage and its buffer; left out, it is the storage alone, with the
      buffer's effect on it as a loss of photon pairs. The other cat
      programs of this page leave the buffer alone, so it is in none of
      their registers.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
         from cudaq_pulse.quantum_systems.neutral_atom import (
             FluorescenceReadout,
             NeutralAtomModel,
         )

         model = NeutralAtomModel(c6_hz_um6=862.69e9)


         def atom_row(n, spacing_um=3.0):
             """*n* atoms in a row, *spacing_um* apart."""
             return pulse.quantum_system(
                 name="atom-row",
                 qudits={
                     k: PhysicalQudit(
                         k,
                         None,
                         t1_us=150.0,
                         t2_star_us=4.0,
                         label=f"A{k + 1}",
                         drive=Drive(
                             amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
                         ),
                         readout=FluorescenceReadout(
                             error_1to0=0.02, error_0to1=0.01
                         ),
                         site=k,
                     )
                     for k in range(n)
                 },
                 sites=[(spacing_um * k, 0.0) for k in range(n)],
                 model=model,
                 clock_ghz=1.0,
             )


         @pulse.kernel
         def check(a, b):
             da, db = get_drive_line(a), get_drive_line(b)
             ra, rb = get_readout_line(a), get_readout_line(b)
             drive(da, square(250 * pulse.ns, 1.0))
             drive(db, square(250 * pulse.ns, 1.0))
             sync(da, db, ra, rb)
             readout(ra, square(10 * pulse.us, 0.1))
             readout(rb, square(10 * pulse.us, 0.1))


         system = atom_row(2)
         names = {q.index: q.label for q in system.physical_qudits.values()}
         program = check.lower(*system.qudits)
         dims = [model.levels_of(q) for q in program.qudits]
         dimension = math.prod(dims)

         print([names[q] for q in program.qudits], dims)
         print(dimension, "dimensions,", 16 * dimension**2, "bytes")

      .. rust-code:: tutorials/simulation_size.rs
         :region: atom_register

      .. code-block:: text
         :class: output

         ['A1', 'A2'] [2, 2]
         4 dimensions, 256 bytes

      .. rust-output::

         ["A1", "A2"] [2, 2]
         4 dimensions, 256 bytes

      An atom of this model has two levels, ground and Rydberg, so ``n`` atoms
      are a dimension of ``2 ** n``.

How many steps
--------------

.. lang-only:: rust

   In the Rust examples, the step counts use the fixed ``dt_ns`` values
   supplied to the simulator. The neutral-atom examples set the pair
   shifts explicitly and choose the step from their sum.

``simulate`` integrates the state in steps of 0.05 ns, or shorter when the
simulation holds a faster frequency (its ``dt_ns`` says when). So a
program of length ``T`` takes at least ``T / 0.05 ns`` steps where the
steps are fixed: given a ``dt_ns``, or on a register of at most 4 levels in
all. On a larger register, without a ``dt_ns``, the CPU backend takes
longer steps where an error estimate allows them and they cost less (its
``dt_ns`` says how). Given an ``accuracy``, a register of at most 4 levels
in all may also take longer steps on its shaped stretches (its
``accuracy`` says how); the counts below are then an upper bound:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         steps = math.ceil(float(program.duration) / 0.05)
         print(float(program.duration), "ns:", steps, "steps or more")

      .. rust-code:: tutorials/simulation_size.rs
         :region: transmon_steps

      .. code-block:: text
         :class: output

         672.0 ns: 13440 steps or more

      .. rust-output::

         672.0 ns: 13440 steps at 0.05 ns

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         steps = math.ceil(float(program.duration) / 0.05)
         print(float(program.duration), "ns:", steps, "steps or more")

      .. rust-code:: tutorials/simulation_size.rs
         :region: cat_steps

      .. code-block:: text
         :class: output

         740.0 ns: 14800 steps or more

      .. rust-output::

         740.0 ns: 14800 steps at 0.05 ns

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The model shortens the step further: the state with every atom in its
      Rydberg level turns at the sum of all the pair terms, ``C6 / r ** 6`` for
      each pair ``r`` apart (``system.model.interaction_hz(r)``), and the
      default step is a twentieth of that period or less when that is
      shorter than 0.05 ns, rounded down to a whole fraction of a clock
      cycle. So the steps grow with the atoms even at a fixed length:

      .. code-block:: python

         def step_ns(system, qudits):
             """The default step: 0.05 ns, or 20 steps per period of the sum
             of the pair terms, as a whole fraction of a clock cycle."""
             sites = [
                 system.sites[system.physical_qudits[q].site] for q in qudits
             ]
             pairs = sum(
                 system.model.interaction_hz(math.dist(sites[i], sites[j]))
                 for i in range(len(sites))
                 for j in range(i + 1, len(sites))
             )
             step = 0.05 if pairs == 0 else min(0.05, 1e9 / (20 * pairs))
             cycle = 1 / system.clock_ghz
             return cycle / math.ceil(cycle / step - 1e-9)


         step = step_ns(system, program.qudits)
         steps = math.ceil(float(program.duration) / step)
         print(
             f"{float(program.duration):g} ns at {step:.4f} ns a step: "
             f"{steps} steps"
         )

      .. rust-code:: tutorials/simulation_size.rs
         :region: atom_steps

      .. code-block:: text
         :class: output

         10250 ns at 0.0417 ns a step: 246000 steps

      .. rust-output::

         10250 ns at 0.0417 ns a step: 246000 steps

How many branches
-----------------

By default a simulation follows every outcome of every measurement:
a readout of a qudit of ``d`` levels splits each path into ``d``, so ``n``
readouts give up to ``d ** n`` paths. ``branches="sampled"`` follows only
the outcomes ``shots_count`` shots draw, at most one path per shot. Count
them on readouts alone, at 2 levels:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         @pulse.kernel
         def read_all(qudits):
             for qudit in qudits:
                 drive_line = get_drive_line(qudit)
                 line = get_readout_line(qudit)
                 drive(drive_line, drive_line.get_calibration(pulse.gates.X90))
                 sync(drive_line, line)
                 readout(line, line.get_calibration(pulse.gates.READOUT))


         for n in (1, 2, 3):
             every = pulse.simulate(read_all, system.qudits[0:n], levels=2)
             print(n, "readouts:", len(every.branches), "branches")

      .. rust-code:: tutorials/simulation_size.rs
         :region: transmon_branches

      .. code-block:: text
         :class: output

         1 readouts: 2 branches
         2 readouts: 4 branches
         3 readouts: 8 branches

      .. rust-output::

         1 readouts: 2 branches
         2 readouts: 4 branches
         3 readouts: 8 branches

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         @pulse.kernel
         def reads(aux, n: int):
             r = get_readout_line(aux)
             d = get_drive_line(aux)
             for _ in range(n):
                 drive(d, square(quarter_ns * pulse.ns, quarter_rate))
                 sync(d, r)
                 readout(r, square(200 * pulse.ns, 0.05))
                 sync(d, r)


         for n in (1, 2, 3):
             every = pulse.simulate(reads, system.qudit("A01"), n)
             print(n, "readouts:", len(every.branches), "branches")

      .. rust-code:: tutorials/simulation_size.rs
         :region: cat_branches

      .. code-block:: text
         :class: output

         1 readouts: 2 branches
         2 readouts: 4 branches
         3 readouts: 8 branches

      .. rust-output::

         1 readouts: 2 branches
         2 readouts: 4 branches
         3 readouts: 8 branches

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         @pulse.kernel
         def reads(a, n: int):
             d = get_drive_line(a)
             r = get_readout_line(a)
             for _ in range(n):
                 drive(d, square(125 * pulse.ns, 1.0))
                 sync(d, r)
                 readout(r, square(10 * pulse.us, 0.1))
                 sync(d, r)


         for n in (1, 2, 3):
             every = pulse.simulate(reads, system.qudits[0], n)
             print(n, "readouts:", len(every.branches), "branches")

      .. rust-code:: tutorials/simulation_size.rs
         :region: atom_branches

      .. code-block:: text
         :class: output

         1 readouts: 2 branches
         2 readouts: 4 branches
         3 readouts: 8 branches

      .. rust-output::

         1 readouts: 2 branches
         2 readouts: 4 branches
         3 readouts: 8 branches

What to notice: the paths double with each readout here. A loop of
readouts, as in rounds of error correction, takes ``branches="sampled"``
and a ``shots_count``.

.. lang-only:: rust

   The Rust examples use ideal readout and count the completed branches
   in the simulation result.

How long it takes
-----------------

Time a few small simulations on your machine. The work of a step grows
faster than ``D * D``, as each step multiplies matrices of that size:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      Drive a π pulse on 1 to 4 of the chip's qudits at once, with 2 and 3
      levels each:

      .. code-block:: python

         import time


         @pulse.kernel
         def flip_all(qudits):
             for qudit in qudits:
                 line = get_drive_line(qudit)
                 drive(line, line.get_calibration(pulse.gates.X))


         def time_flips(k, levels):
             flips = flip_all.lower(system.qudits[0:k])
             started = time.perf_counter()
             pulse.simulate(flips, levels=levels)
             seconds = time.perf_counter() - started
             print(
                 f"{k} qudits of {levels} levels, "
                 f"D = {levels**k}: {seconds:.3f} s"
             )


         for levels, count in ((2, 4), (3, 3)):
             for k in range(1, count + 1):
                 time_flips(k, levels)

      .. rust-code:: tutorials/simulation_size.rs
         :region: transmon_timing

      .. rust-output::

         1 qudits of 2 levels, D = 2: evolved
         2 qudits of 2 levels, D = 4: evolved
         3 qudits of 2 levels, D = 8: evolved
         4 qudits of 2 levels, D = 16: evolved
         1 qudits of 3 levels, D = 3: evolved
         2 qudits of 3 levels, D = 9: evolved
         3 qudits of 3 levels, D = 27: evolved

      Four three-level qudits make an 81-level register. This case needs
      a CPU backend with room for the larger register.

      .. code-block:: python

         time_flips(4, 3)

      .. rust-code:: pending

      On a 128-core x86-64 Linux host with ``OMP_NUM_THREADS=2``, Python
      3.12 and this page's build, on 2026-12-05, it printed (each a 40 ns
      program, 800 steps):

      .. list-table::
         :header-rows: 1
         :widths: 20 20 20 20

         * - Qudits
           - Levels
           - D
           - Seconds
         * - 1
           - 2
           - 2
           - 0.002
         * - 2
           - 2
           - 4
           - 0.014
         * - 3
           - 2
           - 8
           - 0.082
         * - 4
           - 2
           - 16
           - 0.171
         * - 1
           - 3
           - 3
           - 0.006
         * - 2
           - 3
           - 9
           - 0.075
         * - 3
           - 3
           - 27
           - 0.367
         * - 4
           - 3
           - 81
           - 5.453

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      Displace the storage for 40 ns and let it idle for 250 ns, at
      cut-offs of 10 to 80 levels:

      .. code-block:: python

         import time


         @pulse.kernel
         def displace(mode):
             line = get_drive_line(mode)
             drive(line, square(40 * pulse.ns, 0.4))
             wait(line, 250 * pulse.ns)


         def time_storage(levels):
             mode = with_storage_levels(levels).qudit("C0")
             started = time.perf_counter()
             pulse.simulate(displace, mode)
             seconds = time.perf_counter() - started
             print(f"{levels} levels: {seconds:.3f} s")


         for levels in (10, 20, 40):
             time_storage(levels)

      .. rust-code:: tutorials/simulation_size.rs
         :region: cat_timing

      .. rust-output::

         10 levels: evolved
         20 levels: evolved
         40 levels: evolved

      A storage cutoff of 80 needs a CPU backend with room for the
      larger register.

      .. code-block:: python

         time_storage(80)

      .. rust-code:: pending

      On a 128-core x86-64 Linux host with ``OMP_NUM_THREADS=2``, Python
      3.12 and this page's build, on 2026-12-10, it printed (a 290 ns
      program, 5,800 steps):

      .. list-table::
         :header-rows: 1
         :widths: 30 30 30

         * - Storage levels
           - D
           - Seconds
         * - 10
           - 10
           - 0.005
         * - 20
           - 20
           - 0.129
         * - 40
           - 40
           - 2.215
         * - 80
           - 80
           - 12.968

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Drive 1 to 5 atoms of a row at once for 250 ns:

      .. code-block:: python

         import time


         @pulse.kernel
         def drive_all(qudits):
             for qudit in qudits:
                 drive(get_drive_line(qudit), square(250 * pulse.ns, 1.0))


         for k in (1, 2, 3, 4, 5):
             row_of = atom_row(k)
             driven = drive_all.lower(row_of.qudits[0:k])
             steps = math.ceil(250 / step_ns(row_of, driven.qudits))
             started = time.perf_counter()
             pulse.simulate(driven)
             seconds = time.perf_counter() - started
             print(f"{k} atoms, D = {2**k}, {steps} steps: {seconds:.3f} s")

      .. rust-code:: tutorials/simulation_size.rs
         :region: atom_timing

      .. rust-output::

         1 atoms, D = 2, 5000 steps: evolved
         2 atoms, D = 4, 6000 steps: evolved
         3 atoms, D = 8, 12000 steps: evolved
         4 atoms, D = 16, 18000 steps: evolved
         5 atoms, D = 32, 24000 steps: evolved

      On a 128-core x86-64 Linux host with ``OMP_NUM_THREADS=2``, Python
      3.12 and this page's build, on 2026-12-05, it printed:

      .. list-table::
         :header-rows: 1
         :widths: 25 25 25 25

         * - Atoms
           - D
           - Steps
           - Seconds
         * - 1
           - 2
           - 5,000
           - 0.003
         * - 2
           - 4
           - 6,000
           - 0.007
         * - 3
           - 8
           - 12,000
           - 0.017
         * - 4
           - 16
           - 18,000
           - 0.062
         * - 5
           - 32
           - 24,000
           - 1.328

.. lang-only:: rust

   Run the example with ``--measure`` to print your machine's times.
   The Rust CPU propagator supports a register of up to 64 levels.

   .. code-block:: bash

      cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets --example tutorials--simulation_size -- --measure

These are one machine's times, not a promise: they move with the machine,
its load and the number of threads NumPy uses. At the largest sizes in
each table the time grows faster than ``D * D``: fifteenfold from 27 to 81
dimensions, where ``D * D`` grows ninefold, and sixfold from 40 to 80,
where it grows fourfold.

On a GPU
--------

``backend="gpu"`` evolves the same density matrix with cuDensityMat on an
NVIDIA GPU (:doc:`../user_guide/gpu_execution`). The state alone takes
``16 * D * D`` bytes of the GPU's memory, and the integrator needs room of
its own beside it, which this page does not measure: the host that ran it
has no GPU. From sizes alone:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         gpu_bytes = 80e9
         for levels in (2, 3):
             most = max(
                 k for k in range(1, 30) if 16 * (levels**k) ** 2 <= gpu_bytes
             )
             print(
                 f"{levels} levels: up to {most} qudits in 80 GB, "
                 "the state alone"
             )

      .. rust-code:: tutorials/simulation_size.rs
         :region: transmon_gpu

      .. code-block:: text
         :class: output

         2 levels: up to 16 qudits in 80 GB, the state alone
         3 levels: up to 10 qudits in 80 GB, the state alone

      .. rust-output::

         2 levels: up to 16 qudits in 80 GB, the state alone
         3 levels: up to 10 qudits in 80 GB, the state alone

      .. themed-figure:: figures/simulation_size_qudits.svg
         :alt: The memory a simulation's state takes against the number of transmons simulated, 1 to 17, on a log axis: a density matrix of 16 * D * D bytes at 3 levels and at 2, and a state vector of 16 * D bytes at 3, beside 16 GB and 80 GB. The density matrix of the round's 5 qudits at 3 levels takes 0.94 MB; 80 GB holds up to 10 qudits at 3 levels and 16 at 2; the whole chip of 17 at 3 levels would take 267 PB, and its state vector 2.07 GB.
         :width: 100%

         The memory of the state against the transmons simulated, from sizes alone.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         gpu_bytes = 80e9
         most = max(
             n for n in range(2, 100_000) if 16 * (2 * n) ** 2 <= gpu_bytes
         )
         print(
             f"a storage mode of up to {most:,} levels with its ancilla in 80 GB"
         )

      .. rust-code:: tutorials/simulation_size.rs
         :region: cat_gpu

      .. code-block:: text
         :class: output

         a storage mode of up to 35,355 levels with its ancilla in 80 GB

      .. rust-output::

         a storage mode of up to 35355 levels with its ancilla in 80 GB

      .. themed-figure:: figures/simulation_size_modes.svg
         :alt: The memory of the state of a storage mode and its two-level ancilla against the storage's cut-off, 10 to 40,960 levels, on log axes: a density matrix of 16 * D * D bytes and a state vector of 16 * D, beside 16 GB and 80 GB. At 20 levels the density matrix takes 25.6 kB; 80 GB holds a cut-off of up to 35,355 levels.
         :width: 100%

         The memory of the state against the storage's cut-off, from sizes alone.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The atoms' model runs on the CPU only, and says so:

      .. code-block:: python

         try:
             pulse.simulate(program, backend="gpu")
         except pulse.UnsupportedError as error:
             print(str(error).split(";")[0])

      .. rust-code:: pending

      .. code-block:: text
         :class: output

         NeutralAtomModel simulates on the CPU only

      .. lang-only:: rust

         This diagnostic needs model-aware backend selection for neutral
         atoms in Rust.

      Its state would take ``16 * D * D`` bytes all the same: 80 GB holds up to
      16 atoms, ``2 ** 16`` dimensions.

A state vector instead
----------------------

A pure state, a vector of ``D`` amplitudes, takes ``16 * D`` bytes, not
``16 * D * D``. Quantum trajectories evolve such vectors, one per shot,
with jumps for decay, and average them. The library simulates density
matrices, and trajectories for a cat-qubit register above its model's
``dense_up_to`` levels with the buffers modeled (the status table, on
:doc:`../targets/cat_qubits/target`). What a vector would take:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         chip_vector = 16 * 3**17
         print(f"{chip_vector / 1e9:.2f} GB")  # 2.07 GB, for the 17-qudit chip

      .. rust-code:: tutorials/simulation_size.rs
         :region: transmon_vector

      .. rust-output::

         2.07 GB

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         print(
             16 * dimension, "bytes"
         )  # 640 bytes, for the mode and its ancilla

      .. rust-code:: tutorials/simulation_size.rs
         :region: cat_vector

      .. rust-output::

         640 bytes

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         print(f"{16 * 2**20 / 1e6:.2f} MB")  # 16.78 MB, for 20 atoms

      .. rust-code:: tutorials/simulation_size.rs
         :region: atom_vector

      .. rust-output::

         16.78 MB

Where to go next
----------------

- "How large and how long" in :doc:`../simulation/index` says what the
  documentation states about size, and :doc:`../user_guide/gpu_execution`
  what the GPU backend runs.
- :doc:`../targets/transmons/tutorials/gpu_simulation` runs a coupled pair
  on the CPU and on a GPU.
- :doc:`schedule_resources` reads what the same round takes of its lines,
  before anything is simulated.
