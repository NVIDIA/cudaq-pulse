..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

A Rabi Chevron: Sweeping Two Values
===================================

A Rabi chevron drives a qubit at a range of amplitudes and, for each, at a
range of detunings from its frequency. On resonance the population turns
fully over at the π amplitude; off resonance it turns faster but less far,
and the excited-state population over the two values draws a chevron. This
tutorial simulates the whole grid with one call of ``pulse.simulate``.

What you'll learn:

- how two arrays from ``np.meshgrid`` sweep two parameters of one kernel;
- how to read the grid of results, and one member of it;
- that a member of the sweep is the simulation of its values alone.

All the code on this page is also one Python script,
:download:`rabi_chevron.py <../../../tutorials/scripts/rabi_chevron.py>`.
:doc:`../../../tutorials/first_pulse_program` comes first: it writes the
Rabi kernel this page extends, and sweeps one amplitude.

The kernel
----------

The kernel takes the two values as ``float`` parameters: the pulse's
amplitude, and a frequency change of the drive's tone before the pulse,
which detunes the drive from the qubit:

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

The grid
--------

``np.meshgrid`` makes the grid: two arrays of one shape, 17 amplitudes by
9 detunings, which pair up member for member. Give them to
``pulse.simulate`` where the kernel takes one amplitude and one detuning:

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

The kernel compiled once; each of the 153 members bound its own two values.
The members ran together on the CPU, their states stacked, as
:ref:`simulation-sweeps` describes.

Reading the grid
----------------

Every reader of the result gives an array of the grid's shape: a row per
amplitude and a column per detuning. Every fourth amplitude:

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

The middle column is on resonance. Take its π amplitude, and read that row
across the detunings:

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

One member
----------

Indexed by a row and a column, the grid gives one member's
``SimulationResult``: the same simulation ``pulse.simulate`` gives for its
two values alone.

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
- :doc:`coherence`: T1, Ramsey and echo, each a sweep of a wait.
- :doc:`../../../tutorials/simulation_size`: the size of a simulation before
  it runs.
