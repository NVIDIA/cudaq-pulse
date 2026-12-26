..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Neutral Atoms
=============

.. meta::
   :description: Pulse-level control of neutral atoms in optical tweezers: ground-level qubits, Rydberg interaction and blockade; what runs today and what comes next.

Atoms held one by one in focused laser beams, a qubit in two of each
atom's ground levels and a Rydberg level above them through which two atoms
interact. The target is in development: an atom's levels and their
carriers, its decay per transition, the blockade of two atoms and the
limits of its drive lines run today, and :doc:`target` says what comes
next. The shipped system ``atom_array:N`` is an array of such atoms, with
illustrative values.

.. list-table:: The pages of this target
   :header-rows: 1
   :widths: 30 70

   * - Page
     - What it gives
   * - :doc:`target`
     - The atom and its lines, each part that runs today shown by an
       example and what it prints, how it maps onto the library, and the
       table of what runs today and what comes next.
   * - :doc:`atom_array`
     - The shipped system ``atom_array:N``: its sites, its interaction, its
       coherence and imaging, how a program addresses it and a control
       system for it, read from the system itself.
   * - Tutorials, below
     - The tutorials that run on this target, under their use cases.
   * - Examples, below
     - The examples of ``examples/neutral_atom/``.

Tutorials
---------

The tutorials of this target, under the use cases of
:doc:`../../tutorials/index`. A use-case tutorial with a tab for each type
of QPU opens here on its neutral-atom tab.

Start
~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/start`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: ../../tutorials/first_pulse_program.html?target=neutral-atoms
      :link-type: url
      :link-alt: Your First Pulse Program

      Install, write one kernel, drive an atom to its Rydberg level, image it and read the schedule

   .. grid-item-card:: Several Qubits: Registers, Sync and Scheduling
      :link: ../../tutorials/several_qubits.html?target=neutral-atoms
      :link-type: url
      :link-alt: Several Qubits: Registers, Sync and Scheduling

      Drive a register of atoms at their sites, line pulses up with sync, compare two schedules, see the Rydberg blockade of a pair

Calibrate a device
~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/calibration`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Coherence: T1, Ramsey and Echo
      :link: ../../tutorials/coherence.html?target=neutral-atoms
      :link-type: url
      :link-alt: Coherence: T1, Ramsey and Echo

      Measure Rydberg decay and Ramsey contrast and refocus the atom with an echo

Run feedback and error correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/feedback_and_error_correction`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Measure and React: Active Qubit Reset
      :link: ../../tutorials/measure_and_react.html?target=neutral-atoms
      :link-type: url
      :link-alt: Measure and React: Active Qubit Reset

      Image an atom, and drive it back to its ground level only if it was found in its Rydberg level

   .. grid-item-card:: Many Rounds: Kept Loops, Periods and Early Exits
      :link: ../../tutorials/many_rounds.html?target=neutral-atoms
      :link-type: url
      :link-alt: Many Rounds: Kept Loops, Periods and Early Exits

      Run a round a thousand times as one loop, hold it to a period and leave it on a readout

Estimate resources
~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/estimate_resources`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: What a Program Takes: Reading a Schedule's Resources
      :link: ../../tutorials/schedule_resources.html?target=neutral-atoms
      :link-type: url
      :link-alt: What a Program Takes: Reading a Schedule's Resources

      Read a round on two atoms: its length, its pulses, each line's busy and idle time and the drives at once

   .. grid-item-card:: Sizing a Simulation Before It Runs
      :link: ../../tutorials/simulation_size.html?target=neutral-atoms
      :link-type: url
      :link-alt: Sizing a Simulation Before It Runs

      Work out the size, steps and branches of a simulation of atoms in a row, and time a few

Simulation
~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/simulate`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: A Rabi Chevron: Sweeping Two Values
      :link: ../../tutorials/rabi_chevron.html?target=neutral-atoms
      :link-type: url
      :link-alt: A Rabi Chevron: Sweeping Two Values

      Sweep an atom's laser pulse in amplitude against detuning in one call, read the grid and one member of it

Examples
--------

The examples of ``examples/neutral_atom/``, each checking its results
against closed forms or the limits it states:

- :example:`neutral_atom/transition_carriers.py`: an atom of three levels,
  each transition driven on a carrier of its own.
- :example:`neutral_atom/decay_per_transition.py`: the Rydberg level's
  decay into both ground levels, and each coherence's dephasing, stated
  transition by transition.
- :example:`neutral_atom/rydberg_blockade.py`: two atoms that meet only in
  their Rydberg levels, driven at once.
- :example:`neutral_atom/van_der_waals_blockade.py`: two atoms at sites
  under one global laser, simulated by ``NeutralAtomModel``: the blockade
  and the collective Rabi rate.
- :example:`neutral_atom/drive_line_slew.py`: a drive line that limits how
  fast its output may change.
- :example:`neutral_atom/control_electronics.py`: the global laser, a
  deflector's spots, moving tweezers and the camera as lines of one
  controller, the schedule they execute and what a backend reads.

.. toctree::
   :hidden:

   target
   atom_array
