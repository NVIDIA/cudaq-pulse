..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Measure and React
=================

A readout's outcome can decide what a program drives next, during the same
shot. This tutorial builds an active reset: measure a qudit, and flip it
back only if it was found excited.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The qubit is measured in a superposition and reset. The code runs on
      the shipped quantum system ``transmon_surface17``;
      :doc:`../targets/transmons/target` describes the target.

      All the code of this tab is also one Python script,
      :download:`measure_and_react-transmons.py <scripts/measure_and_react-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      A cat qubit is measured through its ancilla, a transmon: the ancilla
      reads the storage mode's photon-number parity, and is then reset for
      the next measurement. The code runs on a storage mode and an ancilla
      built in Python with ``OscillatorModel``; the cat itself is not held
      by a stabilization, which is planned. The target is in development:
      :doc:`../targets/cat_qubits/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`measure_and_react-cat-qubits.py <scripts/measure_and_react-cat-qubits.py>`.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      An atom is measured by fluorescence imaging and reset with the laser.
      The code runs on an atom built in Python with ``NeutralAtomModel``. The
      model's imaging leaves the atom in its level; an atom lost while it is
      imaged is not modelled yet. The target is in development:
      :doc:`../targets/neutral_atoms/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`measure_and_react-neutral-atoms.py <scripts/measure_and_react-neutral-atoms.py>`.

What you'll learn:

- how to take shots and read their outcomes;
- how an ``if`` on a readout becomes a branch the controller takes;
- how the simulator follows every outcome at once;
- where the conditional pulse sits in the schedule.

Outcomes and shots
------------------

First, prepare a state whose readout is a coin toss, and read it out.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      Put a qubit halfway between its two states. Pick the quantum
      system's first qubit. The kernel drives a calibrated π/2 pulse on
      it, then the calibrated readout:

      .. code-block:: python

         import numpy as np

         import cudaq_pulse as pulse

         system = pulse.quantum_system("transmon_surface17")
         qubit = system.qudits[0]


         @pulse.kernel
         def measure_superposition(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             half_flip = drive_line.get_calibration(pulse.gates.X90)
             measurement = readout_line.get_calibration(pulse.gates.READOUT)

             drive(drive_line, half_flip)
             sync(drive_line, readout_line)
             return readout(readout_line, measurement)

      Both pulses come from the quantum system, so the kernel holds no
      pulse parameters of its own.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      Build a storage mode of 20 levels and a two-level ancilla whose
      frequency moves by chi = 1 MHz per photon (a ``residual_zz`` entry).
      The numbers are illustrative, not those of a device:

      .. code-block:: python

         import math

         import numpy as np

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems import (
             MicrowaveDrive,
             OscillatorModel,
             PhysicalQudit,
             ResidualZZ,
         )

         system = pulse.quantum_system(
             name="mode-and-ancilla",
             qudits={
                 0: PhysicalQudit(
                     0,
                     4.0e9,
                     100.0,
                     200.0,
                     label="storage",
                     drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                 ),
                 1: PhysicalQudit(
                     1,
                     5.0e9,
                     20.0,
                     20.0,
                     anharmonicity_hz=-200.0e6,
                     label="ancilla",
                     drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                 ),
             },
             residual_zz=[ResidualZZ((0, 1), 1.0e6)],
             model=OscillatorModel(levels={0: 20, 1: 2}),
         )
         storage, ancilla = system.qudit("storage"), system.qudit("ancilla")

      The kernel displaces the storage into a coherent state of 2.25
      photons, which holds even and odd photon numbers in near equal
      parts. It then reads the parity through the ancilla: a quarter turn
      of the ancilla, a wait while each photon turns its phase by chi, a
      second quarter turn and a readout. After the whole ``1 / (2 chi)``,
      an even photon number leaves the ancilla in ``|1>`` and an odd one
      in ``|0>``:

      .. code-block:: python

         @pulse.kernel
         def measure_parity(mode, aux):
             storage_drive = get_drive_line(mode)
             ancilla_drive = get_drive_line(aux)
             ancilla_readout = get_readout_line(aux)
             push = square(20 * pulse.ns, 0.15)
             quarter_turn = square(20 * pulse.ns, (math.pi / 2) / 20)
             measurement = square(200 * pulse.ns, 0.05)

             drive(storage_drive, push)
             sync(storage_drive, ancilla_drive)
             drive(ancilla_drive, quarter_turn)
             wait(ancilla_drive, 480 * pulse.ns)
             drive(ancilla_drive, quarter_turn)
             sync(ancilla_drive, ancilla_readout)
             return readout(ancilla_readout, measurement)

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Put an atom halfway between its ground and Rydberg levels. Build one
      atom at a site, driven at a Rabi rate of 2 MHz at amplitude 1, so a
      125 ns pulse is a π/2 pulse. The kernel drives it, then images the atom:

      .. code-block:: python

         import math

         import numpy as np

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
         from cudaq_pulse.quantum_systems.neutral_atom import (
             FluorescenceReadout,
             NeutralAtomModel,
         )

         system = pulse.quantum_system(
             name="one-atom",
             qudits={
                 0: PhysicalQudit(
                     0,
                     None,
                     t1_us=150.0,
                     t2_star_us=4.0,
                     drive=Drive(
                         amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
                     ),
                     readout=FluorescenceReadout(
                         error_1to0=0.02, error_0to1=0.01
                     ),
                     site=0,
                 )
             },
             sites=[(0.0, 0.0)],
             model=NeutralAtomModel(c6_hz_um6=862.69e9),
             clock_ghz=1.0,
         )
         qubit = system.qudits[0]


         @pulse.kernel
         def measure_superposition(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)

             drive(drive_line, square(125 * pulse.ns, 1.0))
             sync(drive_line, readout_line)
             return readout(readout_line, square(10 * pulse.us, 0.1))

Take 1000 shots. The ``seed`` makes them repeatable:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         result = pulse.simulate(
             measure_superposition,
             qubit,
             shots_count=1000,
             seed=7,
         )
         records = np.asarray(result.records)

         print("first five shots:", records[:5, 0].tolist())
         print("fraction that read 1:", records.mean())

      .. code-block:: text
         :class: output

         first five shots: [1, 0, 0, 1, 1]
         fraction that read 1: 0.496

      What to notice: ``records`` has one row per shot and one column per
      readout, and about half of the shots read 1, as a π/2 pulse should
      give.

      .. themed-figure:: figures/superposition_shots.svg
         :alt: The 1000 shots of measure_superposition, one square per shot in the order they were taken, 100 to a row. 496 read 1 and 504 read 0, with no pattern in which do.
         :width: 100%

         The same 1000 shots, one square each. The squares that stand out
         read 1.

      What to notice: each shot is a coin toss. Only the share that read 1
      is fixed by the pulse.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         result = pulse.simulate(
             measure_parity,
             storage,
             ancilla,
             shots_count=1000,
             seed=7,
         )
         records = np.asarray(result.records)

         print("first five shots:", records[:5, 0].tolist())
         print("fraction that read 1:", records.mean())

      .. code-block:: text
         :class: output

         first five shots: [1, 1, 1, 1, 1]
         fraction that read 1: 0.5

      What to notice: ``records`` has one row per shot and one column per
      readout, and half of the shots read 1, an even photon number: a
      coherent state of ``|beta|^2`` photons is even with probability
      ``(1 + e^(-2 |beta|^2)) / 2``, 0.506 here. Each shot is a coin toss,
      and a run of five alike is no surprise; only the share that read 1
      is fixed by the state.

      .. themed-figure:: figures/parity_shots.svg
         :alt: The 1000 shots of measure_parity, one square per shot in the order they were taken, 100 to a row. 500 read 1 and 500 read 0, with no pattern in which do.
         :width: 100%

         The same 1000 shots, one square each. The squares that stand out
         read 1, an even photon number.

      .. themed-figure:: figures/parity_photons.svg
         :alt: The population of each photon number of the storage mode in measure_parity, from 0 to 9, even numbers as solid bars and odd numbers hatched. The coherent state of 2.23 photons on average is spread over both parities, 0.506 of it on even numbers, so the parity readout is close to a coin toss.
         :width: 100%

         The photon numbers of the storage mode, even and odd.

      What to notice: the coherent state spreads over even and odd photon
      numbers in near equal parts, which is why the parity readout is a
      coin toss here. An even or odd cat reads one way almost every time:
      in :doc:`../targets/cat_qubits/tutorials/storage_mode`, the ancilla
      reads 1 on the even cat with probability 0.998 and on the odd cat
      with probability 0.002.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         result = pulse.simulate(
             measure_superposition,
             qubit,
             shots_count=1000,
             seed=7,
         )
         records = np.asarray(result.records)

         print("first five shots:", records[:5, 0].tolist())
         print("fraction that read 1:", records.mean())

      .. code-block:: text
         :class: output

         first five shots: [1, 1, 0, 1, 1]
         fraction that read 1: 0.463

      .. themed-figure:: figures/atom_superposition_shots.svg
         :alt: The 1000 shots of measure_superposition on the atom, one square per shot in the order they were taken, 100 to a row. 463 read 1, the Rydberg level, and 537 read 0, with no pattern in which do.
         :width: 100%

         The same 1000 shots, one square each. The squares that stand out read 1, the Rydberg level.

      What to notice: a little under half of the shots find the atom in its
      Rydberg level: the π/2 pulse makes it half and half, and the Rydberg
      level decays a little during the 10 µs image. Each shot is a coin
      toss.

Branch on the outcome
---------------------

Next, use the outcome inside the same shot.

An ``if`` on a readout's result stays in the compiled program, as a branch
the controller takes while the shot runs.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      This kernel resets the qubit whatever state it was in, then reads it
      again to check. It starts like ``measure_superposition``, then
      reacts to the outcome and reads the qubit again:

      .. code-block:: python

         @pulse.kernel
         def active_reset(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             flip = drive_line.get_calibration(pulse.gates.X)
             half_flip = drive_line.get_calibration(pulse.gates.X90)
             measurement = readout_line.get_calibration(pulse.gates.READOUT)

             drive(drive_line, half_flip)
             sync(drive_line, readout_line)
             outcome = readout(readout_line, measurement)

             sync(drive_line, readout_line)
             if outcome:
                 drive(drive_line, flip)

             sync(drive_line, readout_line)
             return readout(readout_line, measurement)

      What to notice: the π pulse inside the ``if`` is driven only on the
      shots whose first readout read 1.

      Run it and average each readout over the shots:

      .. code-block:: python

         result = pulse.simulate(
             active_reset,
             qubit,
             shots_count=1000,
             seed=7,
         )
         records = np.asarray(result.records)
         first, second = records.mean(axis=0)

         print(f"first readout read 1:  {first:.3f}")
         print(f"second readout read 1: {second:.3f}")
         print(f"ground state at the end: {result.level_population(0):.3f}")

      .. code-block:: text
         :class: output

         first readout read 1:  0.496
         second readout read 1: 0.002
         ground state at the end: 0.999

      .. themed-figure:: figures/reset_outcomes.svg
         :alt: The share of the active reset's 1000 shots that read 1: 0.496 at the first readout, after the pi/2 pulse, and 0.002 at the second, after the conditional pi pulse.
         :width: 100%

         The shots that read 1, before and after the reset.

      What to notice:

      - the first readout reads 1 in about half of the shots;
      - the second reads 1 in fewer than one shot in 300, so the reset
        works whichever outcome came first;
      - 99.9% of the population ends in the ground state.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The next parity measurement needs the ancilla in ``|0>`` again. This
      kernel measures the parity, flips the ancilla back if it read 1,
      then reads the ancilla again to check:

      .. code-block:: python

         @pulse.kernel
         def parity_and_reset(mode, aux):
             storage_drive = get_drive_line(mode)
             ancilla_drive = get_drive_line(aux)
             ancilla_readout = get_readout_line(aux)
             push = square(20 * pulse.ns, 0.15)
             quarter_turn = square(20 * pulse.ns, (math.pi / 2) / 20)
             flip = square(20 * pulse.ns, math.pi / 20)
             measurement = square(200 * pulse.ns, 0.05)

             drive(storage_drive, push)
             sync(storage_drive, ancilla_drive)
             drive(ancilla_drive, quarter_turn)
             wait(ancilla_drive, 480 * pulse.ns)
             drive(ancilla_drive, quarter_turn)
             sync(ancilla_drive, ancilla_readout)
             outcome = readout(ancilla_readout, measurement)

             sync(ancilla_drive, ancilla_readout)
             if outcome:
                 drive(ancilla_drive, flip)

             sync(ancilla_drive, ancilla_readout)
             return readout(ancilla_readout, measurement)

      What to notice: the π pulse inside the ``if`` is driven only on the
      shots whose parity readout read 1.

      Run it and average each readout over the shots:

      .. code-block:: python

         result = pulse.simulate(
             parity_and_reset,
             storage,
             ancilla,
             shots_count=1000,
             seed=7,
         )
         records = np.asarray(result.records)
         first, second = records.mean(axis=0)

         print(f"parity readout read 1:  {first:.3f}")
         print(f"second readout read 1:  {second:.3f}")
         print(
             "ancilla in |0> at the end: "
             f"{result.level_populations(ancilla)[0]:.3f}"
         )

      .. code-block:: text
         :class: output

         parity readout read 1:  0.500
         second readout read 1:  0.004
         ancilla in |0> at the end: 0.994

      What to notice:

      - the parity readout reads 1 in about half of the shots;
      - the second reads 1 in fewer than one shot in 200, so the ancilla is
        ready for the next parity measurement whichever parity it found;
      - 99.4% of the ancilla's population ends in ``|0>``.

      .. themed-figure:: figures/parity_reset_outcomes.svg
         :alt: The share of the parity measurement and reset's 1000 shots that read 1: 0.500 at the first readout, which reads the storage mode's parity, and 0.004 at the second, after the conditional pi pulse.
         :width: 100%

         The shots that read 1, before and after the reset.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      This kernel resets the atom to its ground level whatever it was found
      in, then images it again to check:

      .. code-block:: python

         @pulse.kernel
         def active_reset(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             image = square(10 * pulse.us, 0.1)

             drive(drive_line, square(125 * pulse.ns, 1.0))
             sync(drive_line, readout_line)
             outcome = readout(readout_line, image)

             sync(drive_line, readout_line)
             if outcome:
                 drive(drive_line, square(250 * pulse.ns, 1.0))

             sync(drive_line, readout_line)
             return readout(readout_line, image)

      What to notice: the π pulse inside the ``if`` is driven only on the
      shots whose first image found the atom in its Rydberg level.

      Run it and average each image over the shots:

      .. code-block:: python

         result = pulse.simulate(
             active_reset,
             qubit,
             shots_count=1000,
             seed=7,
         )
         records = np.asarray(result.records)
         first, second = records.mean(axis=0)

         print(f"first image read 1:  {first:.3f}")
         print(f"second image read 1: {second:.3f}")
         print(f"ground level at the end: {result.level_population(0):.3f}")

      .. code-block:: text
         :class: output

         first image read 1:  0.463
         second image read 1: 0.005
         ground level at the end: 0.993

      .. themed-figure:: figures/atom_reset_outcomes.svg
         :alt: The share of the atom's active reset's 1000 shots that read 1: 0.463 at the first image, after the pi/2 pulse, and 0.005 at the second, after the conditional pi pulse.
         :width: 100%

         The shots that read 1, before and after the reset.

      What to notice: the second image reads 1 in about one shot in 200, so
      the reset works whichever outcome came first, and 99.3% of the
      population ends in the ground level.

How the simulator follows both outcomes
---------------------------------------

The simulator doesn't pick one outcome per shot and run the program again.
It follows every outcome of every readout as a *branch* with its
probability, and samples the shots from those branches afterwards.

Print the likely branches:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         for branch in result.branches:
             if branch.probability < 0.01:
                 continue
             probability = round(branch.probability, 3)
             print(f"readouts {branch.levels}: {probability}")

      .. code-block:: text
         :class: output

         readouts (0, 0): 0.505
         readouts (1, 0): 0.494

      Each branch's ``levels`` are what its readouts found. Both likely
      branches end with a second readout of 0.

      The branches the loop skips hold the rare paths: a qubit that
      decayed, or leaked to level 2, during a readout. Because every branch
      is followed, the final state is the exact average over shots, not an
      estimate from a sample.

      .. themed-figure:: figures/reset_branches.svg
         :alt: The branches of the active reset's simulation, by the outcome of each readout: first read 0 with probability 0.505; first read 1 with probability 0.494; first read 2 with probability 7e-4. Every likely branch reads 0 the second time; 0 then 0: 0.505, 0 then 1: 1e-4, 0 then 2: 3e-8, 1 then 0: 0.494, 1 then 1: 4e-4, 1 then 2: 7e-5, 2 then 0: 1e-6, 2 then 1: 1e-5, 2 then 2: 7e-4.
         :width: 100%

         Every branch of the active reset. Line widths follow the
         probabilities: the two thick paths are the ones the loop prints.

      What to notice: the faint paths are the decays and leaks, each below
      one shot in a thousand.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         for branch in result.branches:
             if branch.probability < 0.01:
                 continue
             probability = round(branch.probability, 3)
             print(f"readouts {branch.levels}: {probability}")

      .. code-block:: text
         :class: output

         readouts (0, 0): 0.5
         readouts (1, 0): 0.494

      Each branch's ``levels`` are what its readouts found, here the
      ancilla's. Both likely branches end with a second readout of 0.

      .. themed-figure:: figures/parity_reset_branches.svg
         :alt: The branches of the parity measurement and reset's simulation, by the outcome of each readout: first read 0 with probability 0.500; first read 1 with probability 0.500. Every likely branch reads 0 the second time, 0 then 0: 0.500, 1 then 0: 0.494; the rest, 1 then 1: 0.006.
         :width: 100%

         Every branch of the parity measurement and reset. Line widths
         follow the probabilities: the two thick paths are the ones the loop
         prints.

      The branches the loop skips hold the rare paths, such as an ancilla
      that decayed during the wait. Because every branch is followed, the
      final state is the exact average over shots, not an estimate from a
      sample.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         for branch in result.branches:
             if branch.probability < 0.01:
                 continue
             probability = round(branch.probability, 3)
             print(f"images {branch.levels}: {probability}")

      .. code-block:: text
         :class: output

         images (0, 0): 0.537
         images (1, 0): 0.456

      .. themed-figure:: figures/atom_reset_branches.svg
         :alt: The branches of the atom's active reset, by the outcome of each image: first read 0 with probability 0.537; first read 1 with probability 0.463. Then: 0 then 0: 0.537, 1 then 0: 0.456, 1 then 1: 0.007.
         :width: 100%

         Every branch of the atom's active reset. Line widths follow the probabilities.

      Each branch's ``levels`` are what its images found.

See the branch in the schedule
------------------------------

Finally, look at where the scheduler puts the conditional pulse.

Lower the kernel and list its events, in cycles of the quantum system's
clock:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         scheduled = active_reset.lower(qubit)

         print(f"{'kind':8} {'start':>6} {'length':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {start:>6} {length:>6}")

      .. code-block:: text
         :class: output

         kind      start length
         drive         0     80
         readout      80    600
         drive       680     80
         readout     760    600

      The drive at cycle 680 is driven only on the shots whose first
      readout read 1. On the other shots, its line idles for the same 80
      cycles.

      .. themed-figure:: figures/reset_timeline.svg
         :alt: Timeline of the active reset on D1's drive and readout lines. A pi/2 pulse, a 300 ns readout, then a pi pulse from 340 to 380 ns that plays only if the readout read 1, and a second readout from 380 ns that starts at the same time either way.
         :width: 100%

         The schedule of the active reset, in nanoseconds. The dashed π
         pulse is driven only when the first readout reads 1.

      What to notice: the second readout starts at cycle 760 on every
      shot, so the program's timing doesn't depend on the outcome.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         scheduled = parity_and_reset.lower(storage, ancilla)

         print(f"{'kind':8} {'qudit':>5} {'start':>6} {'length':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {event.qudit:>5} {start:>6} {length:>6}")

      .. code-block:: text
         :class: output

         kind     qudit  start length
         drive        0      0     40
         drive        1     40     40
         wait         1     80    960
         drive        1   1040     40
         readout      1   1080    400
         drive        1   1480     40
         readout      1   1520    400

      Qudit 0 is the storage mode and qudit 1 the ancilla. The ancilla's
      drive at cycle 1480 is driven only on the shots whose parity readout
      read 1. On the other shots, its line idles for the same 40 cycles,
      and the second readout starts at cycle 1520 on every shot, so the
      program's timing doesn't depend on the outcome.

      .. themed-figure:: figures/parity_reset_timeline.svg
         :alt: Timeline of the parity measurement and reset on the storage mode's drive line and the ancilla's drive and readout lines. A push displaces the mode; the ancilla plays a pi/2 pulse, waits 480 ns, plays a second pi/2 pulse and is read out for 200 ns; then a pi pulse from 740 to 760 ns plays only if that readout read 1, and a second readout from 760 ns starts at the same time either way.
         :width: 100%

         The schedule of the parity measurement and reset, in nanoseconds.
         The dashed π pulse is driven only when the parity readout reads 1.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         scheduled = active_reset.lower(qubit)

         print(f"{'kind':8} {'start':>6} {'length':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {start:>6} {length:>6}")

      .. code-block:: text
         :class: output

         kind      start length
         drive         0    125
         readout     125  10000
         drive     10125    250
         readout   10375  10000

      .. themed-figure:: figures/atom_reset_timeline.svg
         :alt: Timeline of the atom's active reset on its laser and readout lines. A pi/2 pulse, a 10 microsecond image, then a pi pulse from 10125 to 10375 ns that is driven only if the image read 1, and a second image from 10375 ns that starts at the same time either way. The laser pulses are short beside the images.
         :width: 100%

         The schedule of the atom's active reset, in nanoseconds, the images cut short. The dashed π pulse is driven only when the first image reads 1.

      What to notice: the second image starts at the same cycle on every shot,
      so the program's timing doesn't depend on the outcome.

With a controller's feedback latency
------------------------------------

In that schedule the conditional drive starts on the very cycle the readout
ends. No electronics can do that: turning an outcome into a pulse takes
time. The schedule is that tight because this QPU has no control system
attached, so nothing says how long the feedback takes.

Attach one. A controller's feedback latency is the time from the end of a
readout to the first pulse that can depend on its outcome. Give it 200 ns,
and compile the same kernel again:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      200 ns is 400 cycles of the 2 GHz clock:

      .. code-block:: python

         controller = pulse.Controller(feedback_latency_cycles=400)
         control_system = pulse.ControlSystem(controllers=[controller])
         controlled = system.replace(control_system=control_system)

         compiled = pulse.compile(active_reset, quantum_system=controlled)
         delayed = compiled.lower(controlled.qudits[0])

         print(f"{'kind':8} {'start':>6} {'length':>6}")
         for event in delayed.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {start:>6} {length:>6}")

      .. code-block:: text
         :class: output

         kind      start length
         drive         0     80
         readout      80    600
         drive      1080     80
         readout    1160    600

      The conditional drive moved from cycle 680 to cycle 1080, the 400
      cycles of feedback latency after the readout ends at 680. The second
      readout moved with it.

      The qubit waits for the decision, and a qubit that read 1 decays
      while it waits. Compare the two schedules:

      .. code-block:: python

         for name, program in (
             ("no control system", scheduled),
             ("200 ns feedback", delayed),
         ):
             ground = pulse.simulate(program).level_population(0)
             print(f"{name:18} ground state at the end: {ground:.4f}")

      .. code-block:: text
         :class: output

         no control system  ground state at the end: 0.9987
         200 ns feedback    ground state at the end: 0.9952

      What to notice: the latency costs 200 ns and about 0.4% of the
      reset, with no change to the kernel.
      :doc:`../targets/transmons/tutorials/control_systems` compares
      control systems this way, with several controllers and the links
      between them.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      200 ns is 400 cycles of this quantum system's 2 GHz clock:

      .. code-block:: python

         controller = pulse.Controller(feedback_latency_cycles=400)
         control_system = pulse.ControlSystem(controllers=[controller])
         controlled = system.replace(control_system=control_system)

         compiled = pulse.compile(parity_and_reset, quantum_system=controlled)
         delayed = compiled.lower(
             controlled.qudit("storage"), controlled.qudit("ancilla")
         )

         print(f"{'kind':8} {'qudit':>5} {'start':>6} {'length':>6}")
         for event in delayed.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {event.qudit:>5} {start:>6} {length:>6}")

      .. code-block:: text
         :class: output

         kind     qudit  start length
         drive        0      0     40
         drive        1     40     40
         wait         1     80    960
         drive        1   1040     40
         readout      1   1080    400
         drive        1   1880     40
         readout      1   1920    400

      The conditional drive moved from cycle 1480 to cycle 1880, the 400
      cycles of feedback latency after the parity readout ends at 1480.
      The second readout moved with it.

      The ancilla waits for the decision, and an ancilla that read 1
      decays while it waits. Compare the two schedules:

      .. code-block:: python

         for name, program in (
             ("no control system", scheduled),
             ("200 ns feedback", delayed),
         ):
             ready = pulse.simulate(program).level_populations(1)[0]
             print(f"{name:18} ancilla in |0> at the end: {ready:.4f}")

      .. code-block:: text
         :class: output

         no control system  ancilla in |0> at the end: 0.9941
         200 ns feedback    ancilla in |0> at the end: 0.9894

      What to notice: the latency costs 200 ns and about 0.5% of the
      reset, with no change to the kernel. On a cat qubit the storage mode waits
      too, and each photon it loses in that time flips its parity.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      200 ns is 200 cycles of this quantum system's 1 GHz clock:

      .. code-block:: python

         controller = pulse.Controller(feedback_latency_cycles=200)
         control_system = pulse.ControlSystem(controllers=[controller])
         controlled = system.replace(control_system=control_system)

         compiled = pulse.compile(active_reset, quantum_system=controlled)
         delayed = compiled.lower(controlled.qudits[0])

         print(f"{'kind':8} {'start':>6} {'length':>6}")
         for event in delayed.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {start:>6} {length:>6}")

         for name, program in (
             ("no control system", scheduled),
             ("200 ns feedback", delayed),
         ):
             ground = pulse.simulate(program).level_population(0)
             print(f"{name:18} ground level at the end: {ground:.4f}")

      .. code-block:: text
         :class: output

         kind      start length
         drive         0    125
         readout     125  10000
         drive     10325    250
         readout   10575  10000
         no control system  ground level at the end: 0.9932
         200 ns feedback    ground level at the end: 0.9926

      What to notice: the conditional drive waits 200 cycles more for the
      decision, and an atom in its Rydberg level dephases and decays a little
      while it waits.

Where to go next
----------------

On transmons:

- :example:`08_readout_and_branching.py` prints the MLIR of a readout and of
  the active reset's branch.
- :example:`12_error_detection.py` shows what the verifier reports for
  malformed Pulse MLIR.
- :example:`25_precompiled_branches.py` compiles the next program of an
  adaptive experiment for each outcome ahead of time.
- :doc:`../targets/transmons/tutorials/classical_calls` sends a readout to a
  classical function and branches on its answer.

On cat qubits:

- :example:`cat/photon_number_parity.py` reads the parity of an even cat,
  an odd cat and a coherent state, and drives a cat's ``X`` as a phase
  change of the storage tone.
- :doc:`../targets/cat_qubits/target` describes how a stabilized cat is
  measured and corrected, as planned.

For the details, :doc:`../user_guide/kernels` lists the conditions a branch
can test, and :doc:`../user_guide/compilation` what a kernel call returns.
