..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Cat Qubits
==========

.. meta::
   :description: Pulse-level control of cat qubits: a storage mode stabilized by two-photon loss and read through a transmon ancilla; compiles and simulates today.

A qubit stored in two coherent states of a microwave resonator, held in
place by an engineered loss of photon pairs and read through a transmon
ancilla. The target is in development: a program on its storage, buffer,
pump and ancilla compiles for a control system, is checked against its
controllers' limits and simulates today, and the table on :doc:`target`
says what is planned.

.. list-table:: The pages of this target
   :header-rows: 1
   :widths: 30 70

   * - Page
     - What it gives
   * - :doc:`target`
     - The device and its lines, its two code states, how it is held, its
       errors, its gates as pulses, a program compiled for a controller, a
       round of a repetition code, how it is simulated, and how it maps onto
       the library, with the table of what runs today.
   * - :doc:`cat_chain`
     - The shipped system ``cat_chain:N``: its qudits, the exchange and the
       pump, a held cat, the buffer left out and a control system.
   * - Tutorials, below
     - The tutorials that run on this target, under their use cases.
   * - Examples, below
     - The examples of ``examples/cat/``.

Tutorials
---------

The tutorials of this target, under the use cases of
:doc:`../../tutorials/index`. A use-case tutorial with a tab for each type
of QPU opens here on its cat-qubit tab.

Start
~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/start`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: ../../tutorials/first_pulse_program.html?target=cat-qubits
      :link-type: url
      :link-alt: Your First Pulse Program

      Install, write one kernel, drive a storage mode into a coherent state, count its photons and read the schedule

   .. grid-item-card:: Several Qubits: Registers, Sync and Scheduling
      :link: ../../tutorials/several_qubits.html?target=cat-qubits
      :link-type: url
      :link-alt: Several Qubits: Registers, Sync and Scheduling

      Drive a register of storage modes, line pulses up with sync, compare two schedules, see an ancilla's dispersive shift

Bring up control electronics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/control_electronics`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Compose Your Control Hardware from Parts
      :link: ../../tutorials/compose_control_hardware.html?target=cat-qubits
      :link-type: url
      :link-alt: Compose Your Control Hardware from Parts

      Declare the rack that drives a storage mode and its ancilla from parts, derive its control system and compile a parity round against it

   .. grid-item-card:: Coupling Lines on Your Controller
      :link: ../../tutorials/coupling_lines.html?target=cat-qubits
      :link-type: url
      :link-alt: Coupling Lines on Your Controller

      Fetch a transmon's coupling line or a cat's pump, give its output a peak and a slew in volts, and read what a backend gets

Calibrate a device
~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/calibration`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Coherence: T1, Ramsey and Echo
      :link: ../../tutorials/coherence.html?target=cat-qubits
      :link-type: url
      :link-alt: Coherence: T1, Ramsey and Echo

      Measure photon loss and Ramsey contrast in a storage mode

Run feedback and error correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/feedback_and_error_correction`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Measure and React: Active Qubit Reset
      :link: ../../tutorials/measure_and_react.html?target=cat-qubits
      :link-type: url
      :link-alt: Measure and React: Active Qubit Reset

      Read a storage mode's parity through its ancilla, and reset the ancilla only if it read 1

   .. grid-item-card:: Many Rounds: Kept Loops, Periods and Early Exits
      :link: ../../tutorials/many_rounds.html?target=cat-qubits
      :link-type: url
      :link-alt: Many Rounds: Kept Loops, Periods and Early Exits

      Run a round a thousand times as one loop, hold it to a period and leave it on a readout

Estimate resources
~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/estimate_resources`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: What a Program Takes: Reading a Schedule's Resources
      :link: ../../tutorials/schedule_resources.html?target=cat-qubits
      :link-type: url
      :link-alt: What a Program Takes: Reading a Schedule's Resources

      Read a storage mode's parity round: its length, its pulses, each line's busy and idle time and the drives at once

   .. grid-item-card:: Budgeting a Round's Errors from Coherence and Readout
      :link: ../../tutorials/error_budget.html?target=cat-qubits
      :link-type: url
      :link-alt: Budgeting a Round's Errors from Coherence and Readout

      Budget a parity round's errors on a storage mode and its ancilla, and check the storage's photon loss against a simulation

   .. grid-item-card:: Sizing a Simulation Before It Runs
      :link: ../../tutorials/simulation_size.html?target=cat-qubits
      :link-type: url
      :link-alt: Sizing a Simulation Before It Runs

      Work out the size of a storage mode's simulation against its cut-off, and time a few

Simulation
~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/simulate`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: A Storage Mode and Its Ancilla
      :link: tutorials/storage_mode
      :link-type: doc
      :link-alt: A Storage Mode and Its Ancilla

      Drive and count a storage mode, lose its photons, measure an ancilla's dispersive shift and read a cat's parity (the cat-qubit target, in development)

   .. grid-item-card:: A Rabi Chevron: Sweeping Two Values
      :link: ../../tutorials/rabi_chevron.html?target=cat-qubits
      :link-type: url
      :link-alt: A Rabi Chevron: Sweeping Two Values

      Sweep the drive of a cat chain's transmon ancilla in amplitude against detuning in one call, read the grid and one member of it

Examples
--------

The examples of ``examples/cat/``, each with the parts of the target that
run today and each checking its results against closed forms or numpy:

- :example:`cat/storage_mode_displacement.py`: a storage mode of many
  levels driven into a coherent state, and its photon number read out.
- :example:`cat/storage_mode_loss.py`: single-photon loss keeps a coherent
  state pure and coherent.
- :example:`cat/dispersive_shift.py`: the dispersive shift of a mode by a
  transmon, against an exact diagonalization.
- :example:`cat/photon_number_parity.py`: the photon-number parity of even
  and odd cats read through an ancilla, and ``X`` as a phase change of the
  storage tone.
- :example:`cat/stabilized_cat.py`: a cat held by the two-photon exchange
  on ``cat_chain:1``, brought from vacuum to ``|alpha|^2 = eps_d / g2``
  photons, and two cats of ``cat_chain:2`` kept held by ``pump_fill``.

.. toctree::
   :hidden:

   target
   cat_chain
