..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Several Qubits: Registers, Sync and Scheduling
==============================================

.. meta::
   :description: Program several qubits with CUDA-Q Pulse: pass registers of qudits to a pulse kernel, align pulses in time with sync, and choose a scheduling policy.

Programs on more than one qudit need two things a single-qudit program
doesn't: a way to pass a group of qudits to a kernel, and a way to say
which pulses must line up in time.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The code runs on the shipped quantum system ``transmon_surface17``:
      its data qubits make the register, and a qubit and its ancilla are
      the coupled pair. :doc:`../targets/transmons/target` describes the
      target.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`several_qubits-transmons.py <scripts/several_qubits-transmons.py>`.

      .. lang-only:: rust

         Run the Rust example with its exported target from the repository root.

         .. code-block:: bash

            cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets \
                --example tutorials--several_qubits-transmons

         Source files for the example are the
         :download:`Rust kernel <../rust/tutorials/several_qubits-transmons.rs>`,
         :download:`schedule helpers <../rust/tutorials/support/several_qubits.rs>`
         and :download:`compile target <../rust/targets/transmon_surface17.json>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code runs on the shipped quantum system ``cat_chain:3``: the
      storage modes of its three cats make the register, and a storage
      mode and the transmon ancilla next to it are the coupled pair. The
      target is in development: :doc:`../targets/cat_qubits/target` says
      what of it runs today.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`several_qubits-cat-qubits.py <scripts/several_qubits-cat-qubits.py>`.

      .. lang-only:: rust

         Run the Rust example with its exported target from the repository root.

         .. code-block:: bash

            cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets \
                --example tutorials--several_qubits-cat-qubits

         Source files for the example are the
         :download:`Rust kernel <../rust/tutorials/several_qubits-cat-qubits.rs>`,
         :download:`schedule helpers <../rust/tutorials/support/several_qubits.rs>`
         and :download:`compile target <../rust/targets/cat_chain_3.json>`.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The code runs on atoms built in Python with ``NeutralAtomModel``: three
      atoms at sites far apart make the register, and two atoms under one
      global laser are the coupled pair. The target is in development:
      :doc:`../targets/neutral_atoms/target` says what of it runs today.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`several_qubits-neutral-atoms.py <scripts/several_qubits-neutral-atoms.py>`.

      .. lang-only:: rust

         Run the Rust example with its exported target from the repository root.

         .. code-block:: bash

            cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets \
                --example tutorials--several_qubits-neutral-atoms

         Source files for the example are the
         :download:`Rust kernel <../rust/tutorials/several_qubits-neutral-atoms.rs>`,
         :download:`schedule helpers <../rust/tutorials/support/several_qubits.rs>`
         and :download:`compile target <../rust/targets/three_atoms.json>`.

What you'll learn:

- how to drive a register of qudits in parallel;
- how ``sync`` lines pulses up across lines;
- how two scheduling policies place the same pulses;
- how a coupled neighbour shifts a qudit's frequency.

A register of qubits
--------------------

Slicing the quantum system's qudits gives a *register*, which a kernel
iterates like a list.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      Take D1, D2 and D3, and a kernel that drives a π pulse on each qubit
      of the register:

      .. code-block:: python

         import cudaq_pulse as pulse

         system = pulse.quantum_system("transmon_surface17")
         data = system.qudits[0:3]


         @pulse.kernel
         def flip_all(qudits):
             for qudit in qudits:
                 drive_line = get_drive_line(qudit)
                 flip = drive_line.get_calibration(pulse.gates.X)
                 drive(drive_line, flip)

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: register

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      ``cat_chain:3`` is three cats, each a storage mode (``C0``, ``C1``,
      ``C2``) and its buffer (``B0``, ``B1``, ``B2``), with an ancilla
      between neighbours. A program that leaves the buffers and the pumps
      alone simulates the storages alone, and three storages of 8 levels
      each are a register of 512 levels. With the buffers left out of the
      model (``buffer="eliminated"``), such a register is simulated as one
      density matrix in well under a second. The storages are every other
      qudit from 0:

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems.cat import CatModel

         chain = pulse.quantum_system("cat_chain:3")
         model = chain.model
         assert isinstance(model, CatModel)
         levels = {q: 8 if q in model.cats else model.levels_of(q) for q in chain.physical_qudits}
         model = CatModel(cats=model.cats, photons=model.photons, levels=levels, buffer="eliminated")
         system = chain.replace(model=model)
         storages = system.qudits[0:6:2]
         print([system.physical_qudits[q.index].label for q in storages])

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: target

      .. code-block:: text
         :class: output

         ['C0', 'C1', 'C2']

      .. rust-output::

         storage carrier IDs: [0, 2, 4]

      A kernel that displaces each mode of the register by one photon on
      average, ``|beta| = A s T / 2 = 1`` at the drive scale ``s``:

      .. code-block:: python

         scale = system.drive_amplitude_scale(storages[0].index)
         amplitude = 2 * 1.0 / (scale * 20)


         @pulse.kernel
         def displace_all(storages, amplitude: float):
             for qudit in storages:
                 drive_line = get_drive_line(qudit)
                 drive(drive_line, square(20 * pulse.ns, amplitude))

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: register

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Build three atoms, A1, A2 and A3, at sites 20 µm apart in a row, each
      with its own laser line, and a kernel that drives a π pulse on each atom
      of the register. The numbers are illustrative, not those of a device:

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
         from cudaq_pulse.quantum_systems.neutral_atom import (
             FluorescenceReadout,
             NeutralAtomModel,
         )

         system = pulse.quantum_system(
             name="three-atoms",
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
                 for k in range(3)
             },
             sites=[(0.0, 0.0), (20.0, 0.0), (40.0, 0.0)],
             model=NeutralAtomModel(c6_hz_um6=862.69e9),
             clock_ghz=1.0,
         )
         data = system.qudits[0:3]


         @pulse.kernel
         def flip_all(qudits):
             for qudit in qudits:
                 drive(get_drive_line(qudit), square(250 * pulse.ns, 1.0))

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: register

The loop runs while the kernel compiles, once per qudit. Lower it to see
when each pulse is driven:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         scheduled = flip_all.lower(data)

         print(f"{'kind':6} {'qudit':>5} {'start':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             print(f"{event.kind:6} {event.qudit:>5} {start:>6}")

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: schedule

      .. code-block:: text
         :class: output

         kind   qudit  start
         drive      0      0
         drive      1      0
         drive      2      0

      .. themed-figure:: figures/register_parallel.svg
         :alt: Timeline of flip_all on 3 drive lines, D1 drive, D2 drive, D3 drive. Each plays its own calibrated pi pulse, all from 0 to 40 ns.
         :width: 100%

         ``flip_all`` on D1, D2 and D3.

      What to notice: each qubit has its own drive line, so the three π
      pulses are driven at the same time.

      Each line uses its own qubit's calibrated pulse, since every qubit
      has its own frequency and drive strength:

      .. code-block:: python

         result = pulse.simulate(flip_all, data)
         for qudit in data:
             label = system.physical_qudits[qudit.index].label
             excited = result.level_populations(qudit)[1]
             print(f"{label} excited: {excited:.3f}")

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: excited

      .. code-block:: text
         :class: output

         D1 excited: 0.978
         D2 excited: 0.992
         D3 excited: 0.984

      The simulation holds only the qubits the program uses: a
      27-dimensional space for three three-level transmons. The other 14
      qubits stay out of it, in their ground state.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         scheduled = displace_all.lower(storages, amplitude)

         print(f"{'kind':6} {'qudit':>5} {'start':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             print(f"{event.kind:6} {event.qudit:>5} {start:>6}")

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: schedule

      .. code-block:: text
         :class: output

         kind   qudit  start
         drive      0      0
         drive      2      0
         drive      4      0

      .. themed-figure:: figures/register_modes.svg
         :alt: Timeline of displace_all on 3 drive lines, C0 drive, C1 drive, C2 drive. Each plays the same square pulse, all from 0 to 20 ns.
         :width: 100%

         ``displace_all`` on C0, C1 and C2.

      What to notice: each storage mode has its own drive line, so the
      three pulses are driven at the same time.

      Each mode ends in a coherent state of one photon on average:

      .. code-block:: python

         result = pulse.simulate(displace_all, storages, amplitude)
         print("levels simulated:", result.dims)
         for qudit in storages:
             label = system.physical_qudits[qudit.index].label
             levels = result.level_populations(qudit)
             photons = sum(n * population for n, population in enumerate(levels))
             print(f"{label} mean photon number: {photons:.3f}")

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: photons

      .. code-block:: text
         :class: output

         levels simulated: (8, 8, 8)
         C0 mean photon number: 1.000
         C1 mean photon number: 1.000
         C2 mean photon number: 1.000

      .. rust-output::

         levels simulated: [8, 8, 8]
         C0 mean photon number: 1.000
         C1 mean photon number: 1.000
         C2 mean photon number: 1.000

      The simulation holds the three storages the program uses, 8 levels
      each: a 512-dimensional space. Their buffers are not in it.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         scheduled = flip_all.lower(data)

         print(f"{'kind':6} {'qudit':>5} {'start':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             print(f"{event.kind:6} {event.qudit:>5} {start:>6}")

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: schedule

      .. code-block:: text
         :class: output

         kind   qudit  start
         drive      0      0
         drive      1      0
         drive      2      0

      .. themed-figure:: figures/atom_register.svg
         :alt: Timeline of flip_all on 3 laser lines, A1 drive, A2 drive, A3 drive. Each drives a square pi pulse, all from 0 to 250 ns.
         :width: 100%

         ``flip_all`` on A1, A2 and A3.

      What to notice: each atom has its own laser line here, so the three
      π pulses are driven at the same time.

      Each atom ends close to its Rydberg level:

      .. code-block:: python

         result = pulse.simulate(flip_all, data)
         for qudit in data:
             label = system.physical_qudits[qudit.index].label
             rydberg = result.level_populations(qudit)[1]
             print(f"{label} Rydberg: {rydberg:.3f}")

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: rydberg

      .. code-block:: text
         :class: output

         A1 Rydberg: 0.984
         A2 Rydberg: 0.984
         A3 Rydberg: 0.984

      .. themed-figure:: figures/atom_sites.svg
         :alt: The atoms A1, A2, A3 at their sites, 20 µm apart in a row, each drawn with its blockade radius at the 2 MHz Rabi rate, 8.7 µm: no atom is inside another's radius.
         :width: 100%

         The three atoms at their sites, each with its blockade radius.

      What to notice: the atoms sit well outside each other's blockade
      radius, so each flips as if it were alone. Closer together, they would
      not: see the coupled pair below.

Line pulses up with sync
------------------------

Pulses on different lines are independent until ``sync`` ties them
together. Every line it names waits for the latest of them.

Here one qudit gets three pulses and the other one, and both are read out
together afterwards. The kernel finds its lines and pulses, drives the
pulses, lines everything up, and reads both qudits:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         @pulse.kernel
         def uneven(first, second):
             first_drive = get_drive_line(first)
             second_drive = get_drive_line(second)
             first_readout = get_readout_line(first)
             second_readout = get_readout_line(second)
             first_flip = first_drive.get_calibration(pulse.gates.X)
             second_flip = second_drive.get_calibration(pulse.gates.X)
             first_measure = first_readout.get_calibration(pulse.gates.READOUT)
             second_measure = second_readout.get_calibration(pulse.gates.READOUT)

             for _ in range(3):
                 drive(first_drive, first_flip)
             drive(second_drive, second_flip)

             # Both readouts start after the last pulse.
             sync(first_drive, second_drive, first_readout, second_readout)
             readout(first_readout, first_measure)
             readout(second_readout, second_measure)

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: sync

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      A readout of a storage mode counts its photons:

      .. code-block:: python

         @pulse.kernel
         def uneven(first, second, amplitude: float):
             first_drive = get_drive_line(first)
             second_drive = get_drive_line(second)
             first_readout = get_readout_line(first)
             second_readout = get_readout_line(second)
             push = square(20 * pulse.ns, amplitude)
             count = square(200 * pulse.ns, 0.05)

             for _ in range(3):
                 drive(first_drive, push)
             drive(second_drive, push)

             # Both readouts start after the last pulse.
             sync(first_drive, second_drive, first_readout, second_readout)
             readout(first_readout, count)
             readout(second_readout, count)

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: sync

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      An image reads an atom by fluorescence:

      .. code-block:: python

         @pulse.kernel
         def uneven(first, second):
             first_drive = get_drive_line(first)
             second_drive = get_drive_line(second)
             first_readout = get_readout_line(first)
             second_readout = get_readout_line(second)
             flip = square(250 * pulse.ns, 1.0)
             image = square(10 * pulse.us, 0.1)

             for _ in range(3):
                 drive(first_drive, flip)
             drive(second_drive, flip)

             # Both images start after the last pulse.
             sync(first_drive, second_drive, first_readout, second_readout)
             readout(first_readout, image)
             readout(second_readout, image)

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: sync

Two scheduling policies
-----------------------

Where should the second qudit's single pulse go: at the start, or just
before the readouts?

- By default, the compiler schedules every operation as late as possible
  (``"alap"``), which keeps a qudit's state fresh until it is measured.
- ``schedule="asap"`` places operations as early as possible instead.

Compile with each and find the second qudit's pulse:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         for policy in ("alap", "asap"):
             compiled = pulse.compile(uneven, schedule=policy)
             program = compiled.lower(data[0], data[1])
             starts = []
             for event in program.schedule:
                 if event.qudit == 1 and event.kind == "drive":
                     starts.append(event.start_cycles)
             print(f"{policy}: second qubit's pulse at cycle {starts}")

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: policies

      .. code-block:: text
         :class: output

         alap: second qubit's pulse at cycle [160]
         asap: second qubit's pulse at cycle [0]

      .. themed-figure:: figures/alap_asap.svg
         :alt: Two timelines of the uneven kernel on D1 and D2. D1 plays three pi pulses and D2 one, and both readouts start at 120 ns. As late as possible, D2's pulse plays from 80 ns, right before the readouts; as early as possible, from 0 ns, and D2 then idles until it is measured.
         :width: 100%

         ``uneven`` under both policies, in nanoseconds of the 2 GHz clock.

      What to notice:

      - only the second qubit's π pulse moves;
      - as late as possible, it is driven right before the readouts at
        cycle 240;
      - as early as possible, the qubit then idles, and decays, for 160
        cycles before it is measured.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         for policy in ("alap", "asap"):
             compiled = pulse.compile(uneven, schedule=policy)
             program = compiled.lower(storages[0], storages[1], amplitude)
             starts = []
             for event in program.schedule:
                 if event.qudit == storages[1].index and event.kind == "drive":
                     starts.append(event.start_cycles)
             print(f"{policy}: second mode's pulse at cycle {starts}")

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: policies

      .. code-block:: text
         :class: output

         alap: second mode's pulse at cycle [40]
         asap: second mode's pulse at cycle [0]

      .. themed-figure:: figures/alap_asap_modes.svg
         :alt: Two timelines of the uneven kernel on the storage modes C0 and C1. C0 gets three pulses and C1 one, and both readouts start at 60 ns. As late as possible, C1's pulse starts at 40 ns, right before the readouts; as early as possible, at 0 ns, and C1 then idles until it is measured.
         :width: 100%

         ``uneven`` under both policies, in nanoseconds of the 1 GHz clock.

      What to notice:

      - only the second mode's pulse moves;
      - as late as possible, it is driven right before the readouts at
        cycle 60;
      - as early as possible, the mode then idles for 40 cycles before it
        is measured; a storage mode with a ``t1_us`` loses photons while
        it waits.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         for policy in ("alap", "asap"):
             compiled = pulse.compile(uneven, schedule=policy)
             program = compiled.lower(data[0], data[1])
             starts = []
             for event in program.schedule:
                 if event.qudit == 1 and event.kind == "drive":
                     starts.append(event.start_cycles)
             print(f"{policy}: second atom's pulse at cycle {starts}")

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: policies

      .. code-block:: text
         :class: output

         alap: second atom's pulse at cycle [500]
         asap: second atom's pulse at cycle [0]

      .. themed-figure:: figures/atom_alap_asap.svg
         :alt: Two timelines of the uneven kernel on the atoms A1 and A2. A1 is driven with three pi pulses and A2 with one, and both images start at 750 ns, cut at the right edge. As late as possible, A2's pulse starts at 500 ns, right before the images; as early as possible, at 0 ns, and A2 then waits in its Rydberg level until it is imaged.
         :width: 100%

         ``uneven`` under both policies, in nanoseconds of the 1 GHz clock, the images cut short.

      What to notice: only the second atom's pulse moves; as early as
      possible, its Rydberg level then decays while it waits to be imaged.

Two coupled qubits
------------------

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      D1 isn't coupled to D2 or D3, but it is coupled to the ancilla X2,
      through an exchange interaction of a few megahertz:

      .. code-block:: python

         x2 = system.qudit("X2")
         coupling = system.coupling(data[0], x2)
         assert coupling.strength_hz is not None  # None: not measured yet
         idle_zz_hz = system.calibration.idle_zz_hz("X2-D1")

         print(f"g / 2π:  {coupling.strength_hz / 1e6:.2f} MHz")
         print(f"idle ZZ: {idle_zz_hz / 1e3:.2f} kHz")

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: coupling

      .. code-block:: text
         :class: output

         g / 2π:  5.69 MHz
         idle ZZ: -5.94 kHz

      Because of the coupling, D1's frequency depends slightly on whether
      X2 is excited, by about 6 kHz. This is the residual ZZ interaction,
      an error source for every gate driven next to a busy neighbour.

      .. themed-figure:: figures/zz_shift.svg
         :alt: D1's 0-1 frequency with its neighbour X2 in its ground state and excited. Through their 5.69 MHz coupling, exciting X2 moves D1 by -5.94 kHz, the residual ZZ shift.
         :width: 80%

         D1's frequency with X2 in each state.

      What to notice: the shift is a few kilohertz, a millionth of D1's
      frequency, yet it adds up over a long wait.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      A storage mode is coupled to its ancilla, a transmon: the mode's
      frequency depends on the transmon's level, and moves by chi between
      the transmon in ``|0>`` and in ``|1>``. In ``cat_chain``, each
      ancilla sits between two cats, and each of the two storages moves
      it by chi per photon. The system states chi directly, as a
      ``residual_zz`` entry: ``chi = E11 - E10 - E01 + E00`` of the pair
      (part of the literature calls half of it chi):

      .. code-block:: python

         ancilla = system.qudit("A01")
         for entry in system.residual_zz:
             a, b = (system.physical_qudits[q].label for q in entry.qudits)
             print(f"{a} shifts {b}: {entry.rate_hz / 1e6:g} MHz per photon")
         chi = system.residual_zz[0].rate_hz

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: chi

      .. code-block:: text
         :class: output

         C0 shifts A01: 1 MHz per photon
         C1 shifts A01: 1 MHz per photon
         C1 shifts A12: 1 MHz per photon
         C2 shifts A12: 1 MHz per photon

      What to notice: the shift is megahertz, not kilohertz: here it is
      wanted, as the way an ancilla reads a cat's photon-number parity.
      :example:`cat/dispersive_shift.py` works out where such a chi comes
      from, the exchange of a mode and a detuned transmon.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Two atoms in their Rydberg level push each other apart in energy, by the
      van der Waals interaction ``C6 / r^6``. Closer than the *blockade
      radius*, where the interaction is above the laser's Rabi rate, one
      global laser cannot excite both. Put two atoms on one drive line that
      reaches both:

      .. literalinclude:: ../../examples/neutral_atom/van_der_waals_blockade.py
         :language: python
         :start-after: # [start system]
         :end-before: # [end system]

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: blockade_system

      .. code-block:: text
         :class: output

         blockade radius at 1 MHz: 9.76 um

      .. themed-figure:: figures/atom_interaction.svg
         :alt: The interaction of two atoms in their Rydberg level against their distance, from 3 to 30 µm on log scales, falling as the sixth power of the distance, and the laser's Rabi rate of 1 MHz. They cross at the blockade radius, 9.76 µm. At 5 µm the interaction is 55.2122 MHz and at 20 µm the interaction is 0.0135 MHz.
         :width: 80%

         The interaction of two atoms in their Rydberg level against their distance, and the laser's Rabi rate.

      A collective π pulse, at 5 µm and at 20 µm, checked against the same
      Hamiltonian in numpy:

      .. literalinclude:: ../../examples/neutral_atom/van_der_waals_blockade.py
         :language: python
         :start-after: # [start blockade]
         :end-before: # [end blockade]

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: blockade

      .. code-block:: text
         :class: output

          5.0 um (V =   55.2122 MHz): one excited 1.000, both 0.0002
         20.0 um (V =    0.0135 MHz): one excited 0.315, both 0.6463

      .. themed-figure:: figures/atom_blockade_distance.svg
         :alt: The pair of atoms after a collective pi pulse of 354 ns from both in the ground level, against their distance from 3 to 20 µm: the population with one atom excited (circles, solid) and with both (squares, dashed). Well inside the blockade radius of 9.76 µm, up to 7 µm, one atom is excited with at least 0.987 and both with at most 0.011; at 20 µm, 0.315 and 0.646.
         :width: 100%

         The pair after the collective π pulse, against the distance between the atoms.

      What to notice: inside the blockade radius the pair holds one
      excitation, shared by the two atoms, and almost never two; far outside
      it each atom flips on its own. The interaction is megahertz here, not
      the kilohertz of a residual coupling: on atoms it is the entangling
      resource.

A Ramsey sequence sees it
-------------------------

A Ramsey sequence can see the shift: compare the qudit's phase with its
neighbour in its ground state and excited.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      Excite X2 first or don't, and compare. The kernel takes both qubits
      and the wait. It sets the neighbour's state, then drives the two π/2
      pulses of the Ramsey sequence around the wait:

      .. code-block:: python

         @pulse.kernel
         def ramsey_next_to(qubit, neighbour, excite: int, tau_ns: float):
             qubit_drive = get_drive_line(qubit)
             neighbour_drive = get_drive_line(neighbour)
             qubit_readout = get_readout_line(qubit)
             half_flip = qubit_drive.get_calibration(pulse.gates.X90)
             neighbour_flip = neighbour_drive.get_calibration(pulse.gates.X)
             measurement = qubit_readout.get_calibration(pulse.gates.READOUT)

             if excite:
                 drive(neighbour_drive, neighbour_flip)
             sync(qubit_drive, neighbour_drive)

             drive(qubit_drive, half_flip)
             wait(qubit_drive, tau_ns * pulse.ns)
             drive(qubit_drive, half_flip)
             sync(qubit_drive, qubit_readout)
             return readout(qubit_readout, measurement)

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: ramsey

      The ``excite`` argument is an integer, so the kernel compiles once
      for each value, and the ``if`` is decided while compiling, not during
      the shot.

      .. themed-figure:: figures/ramsey_neighbour.svg
         :alt: Timeline of the Ramsey kernel on D1 next to X2, with X2 excited and a 10 microsecond wait cut short. X2's pi pulse plays first; then D1 plays a pi/2 pulse, waits, plays a second pi/2 pulse and is read out.
         :width: 100%

         The kernel with X2 excited and a 10 µs wait, cut short.

      What to notice: X2's π pulse comes first, so D1's wait happens next
      to an excited neighbour.

      Compare the two cases after 10 µs:

      .. code-block:: python

         for excite in (0, 1):
             result = pulse.simulate(
                 ramsey_next_to,
                 data[0],
                 x2,
                 excite,
                 10_000.0,
             )
             excited = result.level_populations(data[0])[1]
             neighbour = "X2 excited" if excite else "X2 in ground"
             print(f"{neighbour:12}  D1 excited: {excited:.3f}")

      .. rust-code:: tutorials/several_qubits-transmons.rs
         :region: ramsey_excited

      .. code-block:: text
         :class: output

         X2 in ground  D1 excited: 0.845
         X2 excited    D1 excited: 0.829

      After 10 µs, D1's excited-state population differs by about 0.02
      with its neighbour. That comes from a phase difference of about 0.37
      radians: 6 kHz over 10 µs. With X2 in its ground state D1 keeps in
      step with its drive line, which is tuned to D1's frequency with its
      couplings included; what remains is the decay of the wait.

      .. themed-figure:: figures/zz_ramsey.svg
         :alt: D1's excited-state population against the Ramsey wait, from 0 to 20 microseconds, with its neighbour X2 in its ground state and excited. The two curves start together and separate as the wait grows, by 0.03 at 20 microseconds.
         :width: 100%

         Ramsey on D1 with its neighbour X2 in the ground state or excited.

      What to notice: the curves start together and separate as the ZZ
      shift accumulates phase.

      For larger groups of coupled qubits,
      :doc:`../targets/transmons/tutorials/gpu_simulation` runs the same
      programs on an NVIDIA GPU.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      Start the mode ``C0`` in ``(|0> + |1>) / sqrt(2)`` photons and the
      ancilla ``A01`` in ``|0>`` or ``|1>``, given as the initial state, and
      let the pair idle for 200 ns. The mode's coherence then turns by
      ``2π χ T`` more with the ancilla in ``|1>``, and the difference of
      the two phases, over ``2π T``, is chi:

      .. code-block:: python

         import cmath

         import numpy as np


         @pulse.kernel
         def idle(mode, aux, wait_ns: float):
             wait(get_drive_line(mode), wait_ns * pulse.ns)
             wait(get_drive_line(aux), wait_ns * pulse.ns)


         mode, wait_ns = storages[0], 200.0
         size = model.levels_of(mode.index)
         phases = []
         for k in (0, 1):
             # The register is (C0, A01); the state's index counts C0 fastest.
             psi = np.zeros(2 * size, dtype=complex)
             psi[k * size] = psi[k * size + 1] = 1.0 / math.sqrt(2.0)
             rho = pulse.simulate(
                 idle, mode, ancilla, wait_ns, initial_state=psi
             ).density_matrix
             phases.append(cmath.phase(rho[k * size, k * size + 1]))
         chi_ramsey = (phases[1] - phases[0]) / (2 * math.pi * wait_ns * 1e-9)
         print(f"chi, residual_zz:      {chi / 1e6:.4f} MHz")
         print(f"chi, simulated Ramsey: {chi_ramsey / 1e6:.4f} MHz")
         assert abs(chi_ramsey / chi - 1) < 1e-3

      .. rust-code:: tutorials/several_qubits-cat-qubits.rs
         :region: ramsey

      .. code-block:: text
         :class: output

         chi, residual_zz:      1.0000 MHz
         chi, simulated Ramsey: 1.0000 MHz

      What to notice: the Ramsey finds the system's chi: the simulator
      evolves the shift the ``residual_zz`` entry states, with the storage
      and the ancilla each at its own T1 and T2, which take the coherence's
      size down and leave its phase alone.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The blockade changes how fast the pair turns: from both atoms in the
      ground level, the global laser drives the pair to one shared excitation
      ``√2`` times faster than it drives one atom. Fit the rate:

      .. literalinclude:: ../../examples/neutral_atom/van_der_waals_blockade.py
         :language: python
         :start-after: # [start rate]
         :end-before: # [end rate]

      .. rust-code:: tutorials/several_qubits-neutral-atoms.rs
         :region: collective_rate

      .. code-block:: text
         :class: output

         collective rate / one atom's rate: 1.4141 (sqrt(2) = 1.4142)

      .. themed-figure:: figures/atom_global_laser.svg
         :alt: Timeline of the laser kernel on the pair of atoms: one square pulse from 0 to 354 ns on the one drive line that reaches both atoms.
         :width: 100%

         The global laser's kernel on the pair: one pulse, on one line that reaches both atoms.

      .. themed-figure:: figures/atom_collective_rabi.svg
         :alt: The population of the blockaded pair with one atom excited, at 5 µm, against the laser's duration from 20 to 1200 ns, simulated, with the fitted oscillation at 1.4141 times one atom's rate, close to the square root of 2, and, dashed, one atom's own oscillation for comparison: the pair turns faster.
         :width: 100%

         The population with one atom excited against the laser's duration, at 5 µm.

      What to notice: the blockaded pair turns at ``√2`` times one atom's rate,
      and the simulated points follow that curve, not one atom's.

Where to go next
----------------

On transmons:

- :example:`07_multi_qubit_sync.py` builds programs on registers, with
  ``sync`` barriers between groups of lines.
- :example:`10_scheduling_comparison.py` compares as-late-as-possible,
  as-early-as-possible and resource-constrained schedules of one kernel.
- :example:`18_per_kernel_schedules.py` gives each kernel of a stabilizer
  cycle its own scheduling policy.
- :example:`02_two_qubit_cross_resonance.py` builds an illustrative two-qubit
  gate; its pulse amplitudes are not calibrated for this system.
- :example:`17_ghz_state_prep.py` calibrates cross-resonance pulses on the
  connected path 0 to 10 to 1 in the two-level model, then checks the
  populations and coherence of the three-qubit GHZ state.

On cat qubits:

- :example:`cat/dispersive_shift.py` works out the chi of a storage mode
  and its ancilla from their exchange, checked against the exact energies.
- :example:`cat/photon_number_parity.py` reads a cat's photon-number
  parity through an ancilla, as :doc:`measure_and_react` does.

For the details, :doc:`../user_guide/kernels` covers registers, and
:doc:`../user_guide/compilation` what each annotation makes static.
