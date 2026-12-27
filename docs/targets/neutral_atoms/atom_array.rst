..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The atom_array Quantum System
=============================

.. meta::
   :description: atom_array, a row or grid of neutral atoms in optical tweezers: its sites, Rydberg interaction, coherence and imaging, addressing and a control system.

``atom_array:N`` is the neutral-atom quantum system that comes with CUDA-Q
Pulse: N atoms held in optical tweezers, in a row or, as
``atom_array:N:grid``, on a square grid. Each atom is a qubit of its ground
level and a Rydberg level, and two atoms interact when both are in the
Rydberg level. This page shows its sites, its interaction, its coherence
and imaging, how a program addresses it, and a control system for it.

Its values are illustrative, of the order the public literature reports
for arrays of rubidium atoms. They are not those of a device: the system
says so in its ``attribution``. Every number on this page is printed by
the code above it, and ``tests/test_atom_array_page.py`` fails when the
page and the system differ.

What it is
----------

``pulse.quantum_system`` builds it from its name, with the number of atoms
after the colon. ``pulse.systems.atom_array(4)`` builds the
same system. Each atom is a qudit with a label and the site it starts at:

.. lang-only:: rust

   The row example loads an inline quantum-system definition with site
   positions, the van der Waals coefficient, and fluorescence readout.
   The grid and shared-laser examples read Python-exported targets.
   The CPU simulator takes the coherence times, imaging probabilities
   and pair interaction as explicit inputs.

.. code-block:: python

   import math

   import cudaq_pulse as pulse

   system = pulse.quantum_system("atom_array:4")
   print(system.name, f"{system.clock_ghz:g} GHz clock")
   atoms = system.physical_qudits.values()
   for qudit, (x, y) in zip(atoms, system.sites, strict=True):
       print(f"{qudit.label}: site {qudit.site} at ({x:g}, {y:g}) um")

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: row

.. code-block:: text
   :class: output

   atom_array:4 1 GHz clock
   A0: site 0 at (0, 0) um
   A1: site 1 at (5, 0) um
   A2: site 2 at (10, 0) um
   A3: site 3 at (15, 0) um

.. rust-output::

   inline_atom_array 1 GHz clock
   A0: site 0 at (0, 0) um
   A1: site 1 at (5, 0) um
   A2: site 2 at (10, 0) um
   A3: site 3 at (15, 0) um

On a grid the sites fill rows of the grid's side, one after the other:

.. code-block:: python

   grid = pulse.quantum_system("atom_array:5:grid")
   print(grid.sites)

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: grid

.. code-block:: text
   :class: output

   ((0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (0.0, 5.0), (5.0, 5.0))

.. rust-output::

   [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [0.0, 5.0], [5.0, 5.0]]

How two atoms interact
----------------------

The system is simulated by ``NeutralAtomModel``. Two atoms both in their
Rydberg level are raised by ``h C6 / r^6`` for ``r`` the distance between
their sites. Closer than the blockade radius, the laser cannot excite
both, and neighbours in the array are that close:

.. code-block:: python

   from cudaq_pulse.quantum_systems.neutral_atom import NeutralAtomModel

   model = system.model
   laser = system.physical_qudits[0].drive
   assert isinstance(model, NeutralAtomModel) and laser is not None
   scale = laser.amplitude_scale_rad_per_ns
   assert scale is not None
   rabi_hz = scale / (2 * math.pi) * 1e9
   print(model)
   print(f"Rabi rate at amplitude 1: {rabi_hz / 1e6:g} MHz")
   print(f"blockade radius: {model.blockade_radius_um(rabi_hz):.2f} um")
   for distance in (5.0, 5.0 * math.sqrt(2), 10.0):
       interaction = model.interaction_hz(distance) / 1e6
       print(f"{distance:.3g} um apart: {interaction:.3f} MHz")

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: interaction

.. code-block:: text
   :class: output

   NeutralAtomModel(c6_hz_um6=862690000000.0)
   Rabi rate at amplitude 1: 2 MHz
   blockade radius: 8.69 um
   5 um apart: 55.212 MHz
   7.07 um apart: 6.902 MHz
   10 um apart: 0.863 MHz

.. rust-output::

   NeutralAtomModel(c6_hz_um6=862690000000.0)
   Rabi rate at amplitude 1: 2 MHz
   blockade radius: 8.69 um
   5.00 um apart: 55.212 MHz
   7.07 um apart: 6.902 MHz
   10.00 um apart: 0.863 MHz

Neighbours are blockaded. On a grid, diagonal neighbours, 7.07 um apart,
are inside the 8.69 um blockade radius too, so each atom inside a grid
blockades the eight around it. Atoms two sites apart in a row or a column
interact at less than the Rabi rate, so a drive of both excites both,
though not quite as it excites two free atoms.

Coherence and imaging
---------------------

Every atom has the same coherence and the same imaging errors:

.. code-block:: python

   atom = system.physical_qudits[0]
   print(f"Rydberg lifetime T1: {atom.t1_us:g} us")
   print(f"ground-Rydberg T2*: {atom.t2_star_us:g} us")
   print(atom.readout)

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: coherence

.. code-block:: text
   :class: output

   Rydberg lifetime T1: 150 us
   ground-Rydberg T2*: 4 us
   FluorescenceReadout(error_1to0=0.02, error_0to1=0.01)

.. rust-output::

   Rydberg lifetime T1: 150 us
   ground-Rydberg T2*: 4 us
   imaging errors P(0|1) = 0.02, P(1|0) = 0.01

A simulation relaxes the Rydberg level with T1 and dephases the two levels
with T2*. Under ``simulate(..., readout="model")`` an image reports an atom
in the Rydberg level as 0 with ``error_1to0``, and one in the ground level
as 1 with ``error_0to1``.

Address it in a program
-----------------------

The system has no control system of its own. Each atom gets a drive line
and a readout line until a program gives one. ``system.qudit`` takes a
label and gives the handle a kernel takes. This kernel drives one atom to
its Rydberg level with a pi pulse and images it:

.. code-block:: python

   @pulse.kernel
   def flip_and_image(atom):
       drive_line = get_drive_line(atom)
       readout_line = get_readout_line(atom)
       drive(drive_line, square(250 * pulse.ns, 1.0))
       sync(drive_line, readout_line)
       return readout(readout_line, square(10 * pulse.us, 0.1))


   a2 = system.qudit("A2")
   scheduled = flip_and_image.lower(a2)
   for event in scheduled.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)


   @pulse.kernel
   def flip(atom):
       drive(get_drive_line(atom), square(250 * pulse.ns, 1.0))


   after_pulse = pulse.simulate(flip, a2).level_population(1)
   after_image = pulse.simulate(flip_and_image, a2).level_population(1)
   decayed = after_pulse * math.exp(-10.0 / atom.t1_us)
   print(f"P(1) after the pulse: {after_pulse:.3f}")
   print(f"P(1) after the image: {after_image:.3f}")
   print(f"{after_pulse:.3f} x exp(-10 us / T1) = {decayed:.3f}")

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: flip_and_image

.. code-block:: text
   :class: output

   drive 0 250
   readout 250 10000
   P(1) after the pulse: 0.984
   P(1) after the image: 0.921
   0.984 x exp(-10 us / T1) = 0.921

The schedule counts cycles of the 1 GHz clock. The pulse leaves the atom
short of its Rydberg level by what the ground-Rydberg coherence dephases
while it drives. Most of the rest is the Rydberg level's decay during the
image: the readout holds the atom for its whole window, and the level
decays with T1 all that time. The same kernel runs on any other atom:
pass another handle.

``level_population`` is the state's population, whatever the readout
mode. ``readout="model"`` changes what the shots report: each image reads
an atom in its Rydberg level as 0 with ``error_1to0``, and one in its
ground level as 1 with ``error_0to1``:

.. code-block:: python

   import numpy as np

   for mode in ("ideal", "model"):
       shots = pulse.simulate(
           flip_and_image, a2, shots_count=4000, seed=7, readout=mode
       )
       read_1 = np.asarray(shots.records).mean()
       print(f'readout="{mode}": {read_1:.3f} of the shots read 1')

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: shots

.. code-block:: text
   :class: output

   readout="ideal": 0.920 of the shots read 1
   readout="model": 0.903 of the shots read 1

.. rust-output::

   readout="ideal": 0.924 of the shots read 1
   readout="model": 0.906 of the shots read 1

.. lang-only:: rust

   Rust uses its own seeded random stream for the shot counts.

A control system for it
-----------------------

An atom array is driven by a laser that lights every atom at once and
imaged by one camera. In the library they are one drive line that reaches
every atom (``broadcast=True``) and one readout line that reaches every
atom. Given that control system, one pulse of the global laser on a pair of
neighbours leaves one excitation shared by the two, as the blockade says:

.. code-block:: python

   from cudaq_pulse.controller import DriveLine, ReadoutLine

   pair = pulse.quantum_system("atom_array:2")
   controller = pulse.Controller(
       clock_ghz=1.0,
       drive_lines=[DriveLine(range(2), broadcast=True)],
       readout_lines=[ReadoutLine(range(2), max_concurrent_tones=2)],
   )
   pair = pair.replace(
       control_system=pulse.ControlSystem(controllers=[controller])
   )


   @pulse.kernel
   def global_laser(atoms, duration):
       drive(get_drive_line(*atoms), square(duration, 1.0))


   collective_pi_ns = round(math.pi / (math.sqrt(2) * scale))
   rho = pulse.simulate(
       global_laser, pair.qudits[0:2], collective_pi_ns * pulse.ns
   ).density_matrix
   one, both = rho[1, 1].real + rho[2, 2].real, rho[3, 3].real
   print(f"{collective_pi_ns} ns: one excited {one:.3f}, both {both:.4f}")

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: global_laser

.. code-block:: text
   :class: output

   177 ns: one excited 0.993, both 0.0007

The pulse is the collective pi pulse of a blockaded pair, which turns
sqrt(2) times faster than one atom: :doc:`target` checks that rate
against an independent propagation. "The control electronics" on
:doc:`target` builds a fuller control system for a row of atoms: the
global laser behind its modulator, a deflector's spot on each atom,
moving tweezers and the camera, and the schedule they execute.

Where the numbers come from
---------------------------

The system carries its source:

.. code-block:: python

   import textwrap

   print(textwrap.fill(system.attribution, width=64))

.. rust-code:: targets/neutral_atoms/atom_array.rs
   :region: attribution

.. code-block:: text
   :class: output

   Illustrative values of the order the public literature reports
   for arrays of 87Rb atoms in optical tweezers: the van der Waals
   C6 of the 70S Rydberg level, sites 5 um apart, a 2 MHz Rabi rate
   at amplitude 1, a Rydberg lifetime of 150 us, a ground-Rydberg
   T2* of 4 us and imaging errors of 2 % and 1 %. Not a device.
.. rust-output::
   :class: abridged

   Illustrative values of the order the public literature reports
   for arrays of 87Rb atoms in optical tweezers: the van der Waals
   C6 of the 70S Rydberg level, sites 5 um apart, a 2 MHz Rabi rate
   at amplitude 1, a Rydberg lifetime of 150 us, a ground-Rydberg
   T2* of 4 us and imaging errors of 2 % and 1 %. Not a device.
