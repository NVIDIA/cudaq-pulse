..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

A Rabi Chevron: Sweeping Two Values
===================================

.. meta::
   :description: Simulate a Rabi chevron in Python: sweep a drive pulse's amplitude and detuning over a grid and read the excited-state population with one simulate call.

A Rabi chevron drives a qubit at a range of amplitudes and, for each, at a
range of detunings from its frequency. On resonance the population turns
fully over at the π amplitude; off resonance it turns faster but less far,
and the excited-state population over the two values draws a chevron. This
tutorial simulates the whole grid with one call of ``pulse.simulate``.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The code drives the first qubit of the shipped quantum system
      ``transmon_surface17`` with a 32 ns Gaussian pulse.
      :doc:`../targets/transmons/target` describes the target.

      All the code of this tab is also one Python script,
      :download:`rabi_chevron-transmons.py <scripts/rabi_chevron-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code drives the transmon ancilla ``A01`` of the shipped quantum
      system ``cat_chain:2``, the qubit between its two cats that reads
      their joint parity, with a 25 ns square pulse. The target is in
      development: :doc:`../targets/cat_qubits/target` says what of it
      runs today.

      All the code of this tab is also one Python script,
      :download:`rabi_chevron-cat-qubits.py <scripts/rabi_chevron-cat-qubits.py>`.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The code drives one atom, built in Python with ``NeutralAtomModel``
      as in :doc:`first_pulse_program`, with a 250 ns square laser pulse.
      The target is in development: :doc:`../targets/neutral_atoms/target`
      says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`rabi_chevron-neutral-atoms.py <scripts/rabi_chevron-neutral-atoms.py>`.

What you'll learn:

- how two arrays from ``np.meshgrid`` sweep two parameters of one kernel;
- how to read the grid of results, and one member of it;
- that a member of the sweep is the simulation of its values alone.

:doc:`first_pulse_program` comes first: it writes the Rabi kernel this
page extends, and sweeps one amplitude.

The kernel
----------

The kernel takes the two values as ``float`` parameters: the pulse's
amplitude, and a frequency change of the drive's tone before the pulse,
which detunes the drive from the qubit:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         import numpy as np

         import cudaq_pulse as pulse

         qs = pulse.quantum_system("transmon_surface17")
         qubit = qs.qudits[0]


         @pulse.kernel
         def chevron(qudit, amplitude: float, detuning_hz: float):
             drive_line = get_drive_line(qudit)
             shift_frequency(drive_line.tone, detuning_hz)
             drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The storage mode that holds a cat draws no chevron. It is a linear
      resonator: a drive displaces it into a coherent state, which never
      puts more than 1/e of the population in its level 1, at any
      amplitude. What a π pulse turns over on this target is the transmon
      ancilla, which the model simulates with two levels.

      ``A01`` has no X calibration to start from, so the π pulse comes
      from its Rabi rate. At amplitude 1 its drive turns it by
      ``amplitude_scale_rad_per_ns`` radians each nanosecond, so a square
      pulse of ``π / amplitude_scale_rad_per_ns`` nanoseconds at
      amplitude 1 is a π pulse:

      .. code-block:: python

         import math

         import numpy as np

         import cudaq_pulse as pulse

         system = pulse.quantum_system("cat_chain:2")
         qubit = system.qudit("A01")
         ancilla = system.physical_qudits[qubit.index]
         model = system.model
         assert isinstance(model, pulse.quantum_systems.SimulationModel)
         assert ancilla.drive is not None
         assert ancilla.drive.amplitude_scale_rad_per_ns is not None
         scale: float = ancilla.drive.amplitude_scale_rad_per_ns
         print(ancilla.label, "levels:", model.levels_of(qubit.index))
         print(f"π pulse at amplitude 1: {math.pi / scale:.1f} ns")


         @pulse.kernel
         def chevron(qudit, amplitude: float, detuning_hz: float):
             drive_line = get_drive_line(qudit)
             shift_frequency(drive_line.tone, detuning_hz)
             drive(drive_line, square(25 * pulse.ns, amplitude))

      .. code-block:: text
         :class: output

         A01 levels: 2
         π pulse at amplitude 1: 25.0 ns

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The atom of :doc:`first_pulse_program`, two levels driven at a Rabi
      rate of 2 MHz at amplitude 1. No calibration ships for it, so the π
      pulse comes from that rate, as for any drive: at amplitude 1 the
      laser turns the atom by ``amplitude_scale_rad_per_ns`` radians each
      nanosecond, so a square pulse of ``π / amplitude_scale_rad_per_ns``
      nanoseconds at amplitude 1 is a π pulse:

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
         laser = system.physical_qudits[0].drive
         assert laser is not None
         assert laser.amplitude_scale_rad_per_ns is not None
         scale: float = laser.amplitude_scale_rad_per_ns
         print(f"π pulse at amplitude 1: {math.pi / scale:.1f} ns")


         @pulse.kernel
         def chevron(qudit, amplitude: float, detuning_hz: float):
             drive_line = get_drive_line(qudit)
             shift_frequency(drive_line.tone, detuning_hz)
             drive(drive_line, square(250 * pulse.ns, amplitude))

      .. code-block:: text
         :class: output

         π pulse at amplitude 1: 250.0 ns

The grid
--------

``np.meshgrid`` makes the grid: two arrays of one shape, 17 amplitudes by
9 detunings, which pair up member for member. Give them to
``pulse.simulate`` where the kernel takes one amplitude and one detuning:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         amplitudes = np.linspace(0.0, 0.32, 17)
         detunings_hz = np.linspace(-20e6, 20e6, 9)
         grid_amplitudes, grid_detunings = np.meshgrid(
             amplitudes, detunings_hz, indexing="ij"
         )

         grid = pulse.simulate(chevron, qubit, grid_amplitudes, grid_detunings)
         print(grid)
         print("compilations:", chevron.cache_info().compiled)

      .. code-block:: text
         :class: output

         <SweepResult of 153 members, shape (17, 9), qudits (0,), dims (3,)>
         compilations: 1

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         amplitudes = np.linspace(0.0, 2.0, 17)
         detunings_hz = np.linspace(-40e6, 40e6, 9)
         grid_amplitudes, grid_detunings = np.meshgrid(
             amplitudes, detunings_hz, indexing="ij"
         )

         grid = pulse.simulate(chevron, qubit, grid_amplitudes, grid_detunings)
         print(grid)
         print("compilations:", chevron.cache_info().compiled)

      .. code-block:: text
         :class: output

         <SweepResult of 153 members, shape (17, 9), qudits (4,), dims (2,)>
         compilations: 1

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         amplitudes = np.linspace(0.0, 2.0, 17)
         detunings_hz = np.linspace(-4e6, 4e6, 9)
         grid_amplitudes, grid_detunings = np.meshgrid(
             amplitudes, detunings_hz, indexing="ij"
         )

         grid = pulse.simulate(chevron, qubit, grid_amplitudes, grid_detunings)
         print(grid)
         print("compilations:", chevron.cache_info().compiled)

      .. code-block:: text
         :class: output

         <SweepResult of 153 members, shape (17, 9), qudits (0,), dims (2,)>
         compilations: 1

The kernel compiled once; each of the 153 members bound its own two values.
The members ran together on the CPU, their states stacked, as
:ref:`simulation-sweeps` describes.

Reading the grid
----------------

Every reader of the result gives an array of the grid's shape: a row per
amplitude and a column per detuning. Every fourth amplitude:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         excited = grid.level_population(1)
         print(excited.shape)
         print(excited[::4].round(2))

      .. code-block:: text
         :class: output

         (17, 9)
         [[0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.02]
          [0.21 0.3  0.39 0.45 0.48 0.46 0.4  0.31 0.22]
          [0.34 0.53 0.73 0.9  0.97 0.95 0.82 0.63 0.43]
          [0.09 0.2  0.34 0.47 0.56 0.56 0.49 0.37 0.23]
          [0.08 0.05 0.02 0.02 0.03 0.03 0.03 0.02 0.02]]

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         excited = grid.level_population(1)
         print(excited.shape)
         print(excited[::4].round(2))

      .. code-block:: text
         :class: output

         (17, 9)
         [[0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
          [0.   0.04 0.19 0.4  0.5  0.4  0.19 0.04 0.  ]
          [0.03 0.03 0.32 0.77 1.   0.77 0.32 0.03 0.03]
          [0.18 0.02 0.06 0.34 0.5  0.34 0.06 0.02 0.18]
          [0.46 0.32 0.11 0.01 0.   0.01 0.11 0.32 0.46]]

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         excited = grid.level_population(1)
         print(excited.shape)
         print(excited[::4].round(2))

      .. code-block:: text
         :class: output

         (17, 9)
         [[0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
          [0.   0.04 0.19 0.39 0.49 0.39 0.19 0.04 0.  ]
          [0.03 0.04 0.32 0.77 0.98 0.77 0.32 0.04 0.03]
          [0.18 0.04 0.08 0.35 0.5  0.35 0.08 0.04 0.18]
          [0.46 0.32 0.12 0.03 0.02 0.03 0.12 0.32 0.46]]


The middle column is on resonance. Take its π amplitude, and read that row
across the detunings:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         on_resonance = excited[:, 4]
         best = int(np.argmax(on_resonance))
         print(f"π amplitude {amplitudes[best]:.2f}: P(1) {on_resonance[best]:.3f}")
         for detuning_hz, p in zip(detunings_hz, excited[best], strict=True):
             print(f"  {detuning_hz / 1e6:+3.0f} MHz: P(1) {p:.3f}")
         assert np.argmax(excited[best]) == 4
         assert excited[best, 0] < 0.5 and excited[best, -1] < 0.5

      .. code-block:: text
         :class: output

         π amplitude 0.16: P(1) 0.973
           -20 MHz: P(1) 0.335
           -15 MHz: P(1) 0.532
           -10 MHz: P(1) 0.734
            -5 MHz: P(1) 0.896
            +0 MHz: P(1) 0.973
            +5 MHz: P(1) 0.945
           +10 MHz: P(1) 0.821
           +15 MHz: P(1) 0.634
           +20 MHz: P(1) 0.432

      What to notice: the row is not symmetric. The transmon's third level
      shifts its transition while the pulse drives it, so a drive above the
      qubit's frequency stays closer to resonance than one as far below. With
      two levels the chevron is symmetric; the same grid shows it:

      .. code-block:: python

         two = pulse.simulate(
             chevron, qubit, grid_amplitudes, grid_detunings, levels=2
         ).level_population(1)
         print(two[best].round(3))
         assert np.allclose(two, two[:, ::-1], atol=1e-9)

      .. code-block:: text
         :class: output

         [0.389 0.588 0.782 0.925 0.977 0.925 0.782 0.588 0.389]

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         on_resonance = excited[:, 4]
         best = int(np.argmax(on_resonance))
         print(f"π amplitude {amplitudes[best]:.2f}: P(1) {on_resonance[best]:.3f}")
         for detuning_hz, p in zip(detunings_hz, excited[best], strict=True):
             print(f"  {detuning_hz / 1e6:+3.0f} MHz: P(1) {p:.3f}")
         assert on_resonance[best] > 0.9
         assert np.argmax(excited[best]) == 4
         assert excited[best, 0] < 0.5 and excited[best, -1] < 0.5

      .. code-block:: text
         :class: output

         π amplitude 1.00: P(1) 1.000
           -40 MHz: P(1) 0.026
           -30 MHz: P(1) 0.029
           -20 MHz: P(1) 0.317
           -10 MHz: P(1) 0.773
            +0 MHz: P(1) 1.000
           +10 MHz: P(1) 0.773
           +20 MHz: P(1) 0.317
           +30 MHz: P(1) 0.029
           +40 MHz: P(1) 0.026

      What to notice: the row is symmetric. The ancilla has two levels and no third
      to shift its transition, so a drive as far above its frequency as below
      turns it over alike:

      .. code-block:: python

         assert np.allclose(excited, excited[:, ::-1], atol=1e-9)

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         on_resonance = excited[:, 4]
         best = int(np.argmax(on_resonance))
         print(f"π amplitude {amplitudes[best]:.2f}: P(1) {on_resonance[best]:.3f}")
         for detuning_hz, p in zip(detunings_hz, excited[best], strict=True):
             print(f"  {detuning_hz / 1e6:+3.0f} MHz: P(1) {p:.3f}")
         assert on_resonance[best] > 0.9
         assert np.argmax(excited[best]) == 4
         assert excited[best, 0] < 0.5 and excited[best, -1] < 0.5

      .. code-block:: text
         :class: output

         π amplitude 1.00: P(1) 0.984
            -4 MHz: P(1) 0.034
            -3 MHz: P(1) 0.043
            -2 MHz: P(1) 0.325
            -1 MHz: P(1) 0.766
            +0 MHz: P(1) 0.984
            +1 MHz: P(1) 0.766
            +2 MHz: P(1) 0.325
            +3 MHz: P(1) 0.043
            +4 MHz: P(1) 0.034

      What to notice: the row is symmetric. The atom has two levels and no third
      to shift its transition, so a drive as far above its frequency as below
      turns it over alike:

      .. code-block:: python

         assert np.allclose(excited, excited[:, ::-1], atol=1e-9)


One member
----------

Indexed by a row and a column, the grid gives one member's
``SimulationResult``: the same simulation ``pulse.simulate`` gives for its
two values alone.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         member = grid[best, 2]
         alone = pulse.simulate(chevron, qubit, amplitudes[best], detunings_hz[2])
         print(member)
         difference = abs(member.level_population(1) - alone.level_population(1))
         print("the member is the simulation alone:", difference < 1e-12)
         assert difference < 1e-12

      .. code-block:: text
         :class: output

         <SimulationResult qudits (0,), dims (3,), 0 measurements, 1 branch, no records, 0.0 to 32.0 ns>
         the member is the simulation alone: True

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         member = grid[best, 2]
         alone = pulse.simulate(chevron, qubit, amplitudes[best], detunings_hz[2])
         print(member)
         difference = abs(member.level_population(1) - alone.level_population(1))
         print("the member is the simulation alone:", difference < 1e-12)
         assert difference < 1e-12

      .. code-block:: text
         :class: output

         <SimulationResult qudits (4,), dims (2,), 0 measurements, 1 branch, no records, 0.0 to 25.0 ns>
         the member is the simulation alone: True

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         member = grid[best, 2]
         alone = pulse.simulate(chevron, qubit, amplitudes[best], detunings_hz[2])
         print(member)
         difference = abs(member.level_population(1) - alone.level_population(1))
         print("the member is the simulation alone:", difference < 1e-12)
         assert difference < 1e-12

      .. code-block:: text
         :class: output

         <SimulationResult qudits (0,), dims (2,), 0 measurements, 1 branch, no records, 0.0 to 250.0 ns>
         the member is the simulation alone: True


The same grid, and a row of it
------------------------------

The arrays broadcast as NumPy broadcasts a ufunc's arguments, so a column
of amplitudes against a row of detunings makes the same grid without
``np.meshgrid``, and one amplitude against the detunings makes one row:

.. code-block:: python

   same = pulse.simulate(chevron, qubit, amplitudes[:, None], detunings_hz)
   row = pulse.simulate(chevron, qubit, amplitudes[best], detunings_hz)
   print(same.shape, row.shape)
   assert np.allclose(same.level_population(1), excited, atol=1e-12)
   assert np.allclose(row.level_population(1), excited[best], atol=1e-12)

.. code-block:: text
   :class: output

   (17, 9) (9,)

Arrays that do not broadcast are refused, with each swept parameter's
shape:

.. code-block:: python

   try:
       pulse.simulate(chevron, qubit, amplitudes, detunings_hz)
   except pulse.InvalidValueError as error:
       print(error)

.. code-block:: text
   :class: output

   the swept arguments do not broadcast together: amplitude (17,), detuning_hz (9,). Arrays broadcast as NumPy's do: give arrays of the same shape, or a grid from np.meshgrid (or a[:, None] against b) to sweep every pair

Where to go next
----------------

- :ref:`simulation-sweeps`: what sweeps and what stays fixed, ``list[float]``
  parameters, and what runs together on the CPU and on a GPU.
- :doc:`../targets/transmons/tutorials/coherence`: T1, Ramsey and echo on a
  transmon, each a sweep of a wait.
- :doc:`../targets/cat_qubits/tutorials/storage_mode`: a storage mode driven
  into a coherent state, and the ancilla that reads its parity.
- :doc:`simulation_size`: the size of a simulation before it runs.
