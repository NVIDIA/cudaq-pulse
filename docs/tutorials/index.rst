..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Tutorials
=========

.. meta::
   :description: CUDA-Q Pulse tutorials in reading order: first pulse program, Rabi chevron, coherence, active reset, real-time decoding, control electronics and more.

Each tutorial builds one idea from a few short snippets you can run on a
laptop, and ends by pointing to the example files that take it further.
Each page's code is also one Python script you can download from the page.

New here? Start with :doc:`../getting_started`, then
:doc:`first_pulse_program`. After that, go
to the group that matches what you are doing. Inside a group the tutorials are in reading order.

The group "Start" comes before the use cases of
:doc:`the landing page <../index>` and is not one of them. "Extend the
compiler" has no tutorial; it begins at :doc:`../architecture/pipeline`.

Teaching with CUDA-Q Pulse? The tutorials form a sequence that runs on a laptop CPU, and
the :ref:`Challenges <examples-challenges>` are exercises that score
themselves.

A tutorial with a tab for each type of QPU shows each step's code for
every target that runs it; pick the QPU at the top of the page, and the
other tutorials keep the choice. Its card here names each target. Most run on
the transmon target's built-in ``transmon_surface17`` quantum system:
:doc:`../targets/transmons/target` describes the target, and
:doc:`../targets/transmons/transmon_surface17` shows the system's layout,
frequencies and calibrated gates.


Start
-----

For everyone, after :doc:`../getting_started`. Read first:
:doc:`first_pulse_program`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: first_pulse_program
      :link-type: doc
      :link-alt: Your First Pulse Program

      Install, write one kernel, simulate it, sweep its amplitude, take shots and read the schedule

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Several Qubits: Registers, Sync and Scheduling
      :link: several_qubits
      :link-type: doc
      :link-alt: Several Qubits: Registers, Sync and Scheduling

      Drive a register of qudits, line pulses up with sync, compare two schedules, see a coupled neighbour's shift

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

This group has a page of its own: :doc:`by_use_case/start`.

Bring up control electronics
----------------------------

For people who own the FPGA or AWG stack and write the backend that feeds
it. Read first: :doc:`control_electronics`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: From a Kernel to Your Control Electronics
      :link: control_electronics
      :link-type: doc
      :link-alt: From a Kernel to Your Control Electronics

      Describe a control system, compile for it and lower a program to per-channel sequencer instructions

   .. grid-item-card:: Compose Your Control Hardware from Parts
      :link: compose_control_hardware
      :link-type: doc
      :link-alt: Compose Your Control Hardware from Parts

      Declare sequencers, converters, tone banks and cables once, derive the control system, and see a measured link latency in the schedule

      .. card-footer::

         Transmons · Cat Qubits

   .. grid-item-card:: Coupling Lines on Your Controller
      :link: coupling_lines
      :link-type: doc
      :link-alt: Coupling Lines on Your Controller

      Fetch a transmon's coupling line or a cat's pump, give its output a peak and a slew in volts, and read what a backend gets

      .. card-footer::

         Transmons · Cat Qubits

   .. grid-item-card:: One QPU, Several Control Systems
      :link: ../targets/transmons/tutorials/control_systems
      :link-type: doc
      :link-alt: One QPU, Several Control Systems

      Put five control systems under one chip and see what latency and limits cost

      .. card-footer::

         Transmons

   .. grid-item-card:: From Kernel to Controller
      :link: ../targets/transmons/tutorials/kernel_to_controller
      :link-type: doc
      :link-alt: From Kernel to Controller

      Read the exported program, then write, register and validate a small backend

      .. card-footer::

         Transmons

   .. grid-item-card:: Choose Control Hardware for a Chip
      :link: ../targets/transmons/tutorials/choose_control_hardware
      :link-type: doc
      :link-alt: Choose Control Hardware for a Chip

      Lay an imported chip's lines out on control systems of different sizes and read what a syndrome round takes on each

      .. card-footer::

         Transmons

   .. grid-item-card:: Lowering to Your Controller's Instruction Set
      :link: isa_lowering
      :link-type: doc
      :link-alt: Lowering to Your Controller's Instruction Set

      Lower a program to a toy controller's instruction set, one kind of event at a time (experimental)

   .. grid-item-card:: Getting More out of Your Controller's Instruction Set
      :link: isa_limits
      :link-type: doc
      :link-alt: Getting More out of Your Controller's Instruction Set

      See what the compiler does about six controller limits, so a small instruction set is enough (experimental)

   .. grid-item-card:: Checking a Program Against Controller Limits
      :link: ../targets/transmons/tutorials/controller_headroom
      :link-type: doc
      :link-alt: Checking a Program Against Controller Limits

      State a controller's limits, read how much of each a round uses, and what a kept loop and the structured export save

      .. card-footer::

         Transmons

This group has a page of its own: :doc:`by_use_case/control_electronics`.

Calibrate a device
------------------

For people who tune up and characterize qubits. Read first:
:doc:`coherence`.

Today "a device" is the simulated model: these tutorials calibrate the
model of the built-in system, and on hardware the same kernels run through
a backend. The step that puts a measured value back into the system
description is "Follow a recalibration" in :doc:`../targets/transmons/tutorials/own_quantum_system`.
"Idle Replacement" is in this group but is not a calibration step: it
protects a qubit while a neighbour is read out.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Coherence: T1, Ramsey and Echo
      :link: coherence
      :link-type: doc
      :link-alt: Coherence: T1, Ramsey and Echo

      Fit T1 and Ramsey T2* and see how an echo cancels a detuning

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Idle Replacement: Decoupling a Readout's Crosstalk
      :link: ../targets/transmons/tutorials/idle_replacement
      :link-type: doc
      :link-alt: Idle Replacement: Decoupling a Readout's Crosstalk

      Protect a qubit during a neighbour's readout with echo pulses

      .. card-footer::

         Transmons

   .. grid-item-card:: Adaptive Calibration in One Program
      :link: ../targets/transmons/tutorials/adaptive_calibration
      :link-type: doc
      :link-alt: Adaptive Calibration in One Program

      Track a drifting T1 with an estimator that picks each wait during the run

      .. card-footer::

         Transmons

   .. grid-item-card:: A Flux CZ in the Calibration Database
      :link: ../targets/transmons/tutorials/flux_cz
      :link-type: doc
      :link-alt: A Flux CZ in the Calibration Database

      Write a transmon pair's flux CZ as one definition, call it by name, and read its error as a CZ from the simulator

      .. card-footer::

         Transmons

This group has a page of its own: :doc:`by_use_case/calibration`.

Run feedback and error correction
---------------------------------

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators. Read first: :doc:`measure_and_react`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Measure and React: Active Qubit Reset
      :link: measure_and_react
      :link-type: doc
      :link-alt: Measure and React: Active Qubit Reset

      Branch on a readout during a shot: read a qudit out and flip it back only if it read 1

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Many Rounds: Kept Loops, Periods and Early Exits
      :link: many_rounds
      :link-type: doc
      :link-alt: Many Rounds: Kept Loops, Periods and Early Exits

      Run a round a thousand times as one loop, hold it to a period and leave it on a readout

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Calling Classical Code During Quantum Runtime
      :link: ../targets/transmons/tutorials/classical_calls
      :link-type: doc
      :link-alt: Calling Classical Code During Quantum Runtime

      Call a decoder during a shot, with a deadline and a fallback

      .. card-footer::

         Transmons

   .. grid-item-card:: Real-Time Decoding with a Deadline
      :link: ../targets/transmons/tutorials/realtime_decoding
      :link-type: doc
      :link-alt: Real-Time Decoding with a Deadline

      Decode a repetition code's syndrome with a deadline, and fall back to a table when the decoder is late

      .. card-footer::

         Transmons

   .. grid-item-card:: T-State Injection with Repeat-Until-Success
      :link: ../targets/transmons/tutorials/t_state_injection
      :link-type: doc
      :link-alt: T-State Injection with Repeat-Until-Success

      Prepare a T state, measure it by tomography and improve it with a herald

      .. card-footer::

         Transmons

   .. grid-item-card:: Breaking a Feedback Round into Its Stages
      :link: ../targets/transmons/tutorials/round_budget
      :link-type: doc
      :link-alt: Breaking a Feedback Round into Its Stages

      Split a round with a decoder call into its stages, and see what feedback latency and a timeout add

      .. card-footer::

         Transmons

This group has a page of its own: :doc:`by_use_case/feedback_and_error_correction`.

Describe a QPU
--------------

For people with a device of their own. Read first:
:doc:`../targets/transmons/tutorials/own_quantum_system`.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Describe Your Own Quantum System
      :link: ../targets/transmons/tutorials/own_quantum_system
      :link-type: doc
      :link-alt: Describe Your Own Quantum System
      :columns: 12 12 8 8

      Describe qudits, a coupling and calibrated pulses from measured numbers, and save them to a file

      .. card-footer::

         Transmons
   .. grid-item-card:: Import a Chip from Its Circuit Model
      :link: ../targets/transmons/tutorials/import_scqubits
      :link-type: doc
      :link-alt: Import a Chip from Its Circuit Model
      :columns: 12 12 8 8

      Turn a circuit model's levels, matrix elements and couplings into qudits, readouts and couplings, and simulate it

      .. card-footer::

         Transmons

   .. grid-item-card:: Import a Chip from Its Layout
      :link: ../targets/transmons/tutorials/import_quantum_metal
      :link-type: doc
      :link-alt: Import a Chip from Its Layout
      :columns: 12 12 8 8

      Turn a layout's lumped circuit analysis into a chip to program, with each readout resonator on the pad it reads

      .. card-footer::

         Transmons

A device's gates kept as Pulse MLIR in its system file are under
`The calibration database`_ below.

This group has a page of its own: :doc:`by_use_case/describe_a_qpu`.

Estimate resources
------------------

For people who size a program before it runs: what it takes of their
control electronics, of their qubits' coherence, or of a simulator. Read
first: :doc:`schedule_resources`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: What a Program Takes: Reading a Schedule's Resources
      :link: schedule_resources
      :link-type: doc
      :link-alt: What a Program Takes: Reading a Schedule's Resources

      Read a program's length, its pulses, each line's busy and idle time and the drives at once, before it runs

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Checking a Program Against Controller Limits
      :link: ../targets/transmons/tutorials/controller_headroom
      :link-type: doc
      :link-alt: Checking a Program Against Controller Limits

      State a controller's limits, read how much of each a round uses, and what a kept loop and the structured export save

      .. card-footer::

         Transmons

   .. grid-item-card:: Budgeting a Round's Errors from Coherence and Readout
      :link: error_budget
      :link-type: doc
      :link-alt: Budgeting a Round's Errors from Coherence and Readout

      Add each qubit's idle decay and dephasing, readout error and a bound for pulse time into a budget a round, and check it against a simulation

      .. card-footer::

         Transmons · Cat Qubits

   .. grid-item-card:: Breaking a Feedback Round into Its Stages
      :link: ../targets/transmons/tutorials/round_budget
      :link-type: doc
      :link-alt: Breaking a Feedback Round into Its Stages

      Split a round with a decoder call into its stages, and see what feedback latency and a timeout add

      .. card-footer::

         Transmons

   .. grid-item-card:: Sizing a Simulation Before It Runs
      :link: simulation_size
      :link-type: doc
      :link-alt: Sizing a Simulation Before It Runs

      Work out a simulation's dimension, memory, steps and branches before it runs, and time a few small ones

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Performance and Cost
      :link: ../performance
      :link-type: doc
      :link-alt: Performance and Cost

      What a compile costs and what it grows with, what a second call costs, and what checking and exporting a program cost, with the commands that measure them

This group has a page of its own: :doc:`by_use_case/estimate_resources`.

Simulate a device
-----------------

For people who run programs without control electronics; see also
:doc:`../simulation/index`. Read first: :doc:`first_pulse_program`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: first_pulse_program
      :link-type: doc
      :link-alt: Your First Pulse Program

      Install, write one kernel, simulate it, sweep its amplitude, take shots and read the schedule

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Simulating on a GPU
      :link: ../targets/transmons/tutorials/gpu_simulation
      :link-type: doc
      :link-alt: Simulating on a GPU

      Run a coupled pair on the CPU and then on a GPU (research preview)

      .. card-footer::

         Transmons

   .. grid-item-card:: A Rabi Chevron: Sweeping Two Values
      :link: rabi_chevron
      :link-type: doc
      :link-alt: A Rabi Chevron: Sweeping Two Values

      Sweep a drive's amplitude against its detuning in one call, read the grid and one member of it

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: A Storage Mode and Its Ancilla
      :link: ../targets/cat_qubits/tutorials/storage_mode
      :link-type: doc
      :link-alt: A Storage Mode and Its Ancilla

      Drive and count a storage mode, lose its photons, measure an ancilla's dispersive shift and read a cat's parity (the cat-qubit target, in development)

      .. card-footer::

         Cat Qubits

   .. grid-item-card:: Sizing a Simulation Before It Runs
      :link: simulation_size
      :link-type: doc
      :link-alt: Sizing a Simulation Before It Runs

      Work out a simulation's dimension, memory, steps and branches before it runs, and time a few small ones

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

This group has a page of its own: :doc:`by_use_case/simulate`.

The calibration database
------------------------

For people who keep a device's gates as Pulse MLIR in its system file, and
write programs that call them by name. Like "Start", this section is not
one of the use cases. Read first: :doc:`calibration_database`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Keeping a Device's Gates in Its System File
      :link: calibration_database
      :link-type: doc
      :link-alt: Keeping a Device's Gates in Its System File

      Write two gates as kernels, keep them in the system file, load a shot that calls them, then give a gate a new number and a new shape

   .. grid-item-card:: One Gate for Each Qudit
      :link: calibration_database_qudits
      :link-type: doc
      :link-alt: One Gate for Each Qudit

      Give qudits their own numbers through one definition, and a qudit its own gate under a name of its own

   .. grid-item-card:: Reading Out and Branching on Gate Calls
      :link: calibration_database_readouts
      :link-type: doc
      :link-alt: Reading Out and Branching on Gate Calls

      Read a qudit out with a gate call, branch on its measurement, and see the correction wait for the feedback latency

   .. grid-item-card:: Gates on a Controller's Limits and Grids
      :link: calibration_database_limits
      :link-type: doc
      :link-alt: Gates on a Controller's Limits and Grids

      Load one shot on three control systems, and read where the copies made for one drive at a time and a coarser grid put each pulse

This section has a page of its own: :doc:`by_use_case/calibration_database`.

.. toctree::
   :hidden:

   by_use_case/start
   by_use_case/control_electronics
   by_use_case/calibration
   by_use_case/feedback_and_error_correction
   by_use_case/describe_a_qpu
   by_use_case/estimate_resources
   by_use_case/simulate
   by_use_case/calibration_database
