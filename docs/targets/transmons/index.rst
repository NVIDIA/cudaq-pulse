..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Transmons
=========

.. meta::
   :description: Pulse-level control of superconducting transmon qubits: the transmon target, the shipped 17-qubit surface-code system, and transmon tutorials.

Superconducting transmon qudits, each driven through its drive line and
read out through a resonator, coupled to its neighbours. It is the target
the library is built and tested on first: the shipped system
``transmon_surface17`` and most of the tutorials run on it.

.. list-table:: The pages of this target
   :header-rows: 1
   :widths: 30 70

   * - Page
     - What it gives
   * - :doc:`target`
     - The device and its lines, its levels, its gates as pulses, a check of
       the surface code, how it is simulated, and how it maps onto the
       library, with the table of what runs today.
   * - :doc:`transmon_surface17`
     - The shipped system ``transmon_surface17``: its layout, frequencies,
       readout feedlines, coherence, calibrated gates and couplings, read
       from the system itself.
   * - Tutorials, below
     - The tutorials that run on this target, under their use cases.
   * - Examples, below
     - The examples of ``examples/transmon/``.

Tutorials
---------

The tutorials of this target, under the use cases of
:doc:`../../tutorials/index`, in reading order. A use-case tutorial with a
tab for each type of QPU opens here on its transmon tab.

Start
~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/start`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: ../../tutorials/first_pulse_program.html?target=transmons
      :link-type: url
      :link-alt: Your First Pulse Program

      Install, write one kernel, simulate a Rabi oscillation and read the schedule

   .. grid-item-card:: Several Qubits: Registers, Sync and Scheduling
      :link: ../../tutorials/several_qubits.html?target=transmons
      :link-type: url
      :link-alt: Several Qubits: Registers, Sync and Scheduling

      Drive a register of qubits, line pulses up with sync, compare two schedules

Bring up control electronics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/control_electronics`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Compose Your Control Hardware from Parts
      :link: ../../tutorials/compose_control_hardware.html?target=transmons
      :link-type: url
      :link-alt: Compose Your Control Hardware from Parts

      Declare the rack that drives Z2 and D5 from parts, derive its control system and compile a feedback round against it

   .. grid-item-card:: Coupling Lines on Your Controller
      :link: ../../tutorials/coupling_lines.html?target=transmons
      :link-type: url
      :link-alt: Coupling Lines on Your Controller

      Fetch a transmon's coupling line or a cat's pump, give its output a peak and a slew in volts, and read what a backend gets

   .. grid-item-card:: One QPU, Several Control Systems
      :link: tutorials/control_systems
      :link-type: doc
      :link-alt: One QPU, Several Control Systems

      Put five control systems under one chip and see what latency and limits cost

   .. grid-item-card:: From Kernel to Controller
      :link: tutorials/kernel_to_controller
      :link-type: doc
      :link-alt: From Kernel to Controller

      Read the exported program, then write, register and validate a small backend

   .. grid-item-card:: Choose Control Hardware for a Chip
      :link: tutorials/choose_control_hardware
      :link-type: doc
      :link-alt: Choose Control Hardware for a Chip

      Lay an imported chip's lines out on control systems of different sizes and read what a syndrome round takes on each

Calibrate a device
~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/calibration`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Coherence: T1, Ramsey and Echo
      :link: ../../tutorials/coherence.html?target=transmons
      :link-type: url
      :link-alt: Coherence: T1, Ramsey and Echo

      Measure T1, Ramsey fringes and an echo on a simulated qubit

   .. grid-item-card:: Idle Replacement: Decoupling a Readout's Crosstalk
      :link: tutorials/idle_replacement
      :link-type: doc
      :link-alt: Idle Replacement: Decoupling a Readout's Crosstalk

      Protect a qubit during a neighbour's readout with echo pulses

   .. grid-item-card:: Adaptive Calibration in One Program
      :link: tutorials/adaptive_calibration
      :link-type: doc
      :link-alt: Adaptive Calibration in One Program

      Track a drifting T1 with an estimator that picks each wait during the run

   .. grid-item-card:: A Flux CZ in the Calibration Database
      :link: tutorials/flux_cz
      :link-type: doc
      :link-alt: A Flux CZ in the Calibration Database

      Write a transmon pair's flux CZ as one definition, call it by name, and read its error as a CZ from the simulator

Run feedback and error correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/feedback_and_error_correction`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Measure and React: Active Qubit Reset
      :link: ../../tutorials/measure_and_react.html?target=transmons
      :link-type: url
      :link-alt: Measure and React: Active Qubit Reset

      Build an active reset: read a qubit out and flip it back only if it read 1

   .. grid-item-card:: Many Rounds: Kept Loops, Periods and Early Exits
      :link: ../../tutorials/many_rounds.html?target=transmons
      :link-type: url
      :link-alt: Many Rounds: Kept Loops, Periods and Early Exits

      Run a round a thousand times as one loop, hold it to a period and leave it on a readout

   .. grid-item-card:: Calling Classical Code During Quantum Runtime
      :link: tutorials/classical_calls
      :link-type: doc
      :link-alt: Calling Classical Code During Quantum Runtime

      Call a decoder during a shot, with a deadline and a fallback

   .. grid-item-card:: Real-Time Decoding with a Deadline
      :link: tutorials/realtime_decoding
      :link-type: doc
      :link-alt: Real-Time Decoding with a Deadline

      Decode a repetition code's syndrome with a deadline, and fall back to a table when the decoder is late

   .. grid-item-card:: T-State Injection with Repeat-Until-Success
      :link: tutorials/t_state_injection
      :link-type: doc
      :link-alt: T-State Injection with Repeat-Until-Success

      Prepare a T state, measure it by tomography and improve it with a herald

Describe a QPU
~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/describe_a_qpu`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Describe Your Own Quantum System
      :link: tutorials/own_quantum_system
      :link-type: doc
      :link-alt: Describe Your Own Quantum System

      Describe qudits, a coupling and calibrated pulses from measured numbers, and save them to a file

   .. grid-item-card:: Import a Chip from Its Circuit Model
      :link: tutorials/import_scqubits
      :link-type: doc
      :link-alt: Import a Chip from Its Circuit Model

      Turn a circuit model's levels, matrix elements and couplings into qudits, readouts and couplings, and simulate it

   .. grid-item-card:: Import a Chip from Its Layout
      :link: tutorials/import_quantum_metal
      :link-type: doc
      :link-alt: Import a Chip from Its Layout

      Turn a layout's lumped circuit analysis into a chip to program, with each readout resonator on the pad it reads

Estimate resources
~~~~~~~~~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/estimate_resources`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: What a Program Takes: Reading a Schedule's Resources
      :link: ../../tutorials/schedule_resources.html?target=transmons
      :link-type: url
      :link-alt: What a Program Takes: Reading a Schedule's Resources

      Read a parity round's length, its pulses, each line's busy and idle time and the drives at once, before it runs

   .. grid-item-card:: Checking a Program Against Controller Limits
      :link: tutorials/controller_headroom
      :link-type: doc
      :link-alt: Checking a Program Against Controller Limits

      State a controller's limits, read how much of each a round uses, and what a kept loop and the structured export save

   .. grid-item-card:: Budgeting a Round's Errors from Coherence and Readout
      :link: ../../tutorials/error_budget.html?target=transmons
      :link-type: url
      :link-alt: Budgeting a Round's Errors from Coherence and Readout

      Add each qubit's idle decay and dephasing, readout error and a bound for pulse time into a budget a round, and check it against a simulation

   .. grid-item-card:: Breaking a Feedback Round into Its Stages
      :link: tutorials/round_budget
      :link-type: doc
      :link-alt: Breaking a Feedback Round into Its Stages

      Split a round with a decoder call into its stages, and see what feedback latency and a timeout add

   .. grid-item-card:: Sizing a Simulation Before It Runs
      :link: ../../tutorials/simulation_size.html?target=transmons
      :link-type: url
      :link-alt: Sizing a Simulation Before It Runs

      Work out the dimension, memory, steps and branches of a round's simulation before it runs, and time a few small ones

Simulation
~~~~~~~~~~

All of this use case: :doc:`../../tutorials/by_use_case/simulate`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Simulating on a GPU
      :link: tutorials/gpu_simulation
      :link-type: doc
      :link-alt: Simulating on a GPU

      Run a coupled pair on the CPU and then on a GPU (research preview)

   .. grid-item-card:: A Rabi Chevron: Sweeping Two Values
      :link: ../../tutorials/rabi_chevron.html?target=transmons
      :link-type: url
      :link-alt: A Rabi Chevron: Sweeping Two Values

      Sweep a drive's amplitude against its detuning in one call, read the grid and one member of it

Examples
--------

- :example:`transmon/import_scqubits_device.py` imports a circuit spectrum and
  simulates a four-level transmon.
- :example:`transmon/import_metal_device.py` imports a labeled capacitance
  matrix and simulates a pulse on the resulting coupled device.

Examples using ``transmon_surface17``:

- :example:`transmon/transmon_surface17_rabi.py`: a Rabi drive, lowered to
  the operator (QOp) dialect the simulator consumes.
- :example:`transmon/transmon_surface17_surface_code_cycle.py`: the
  timeline of one surface-code cycle, which :doc:`target` and
  :doc:`transmon_surface17` draw.
- :example:`transmon/transmon_surface17_multiplexed_readout.py`: one
  readout feedline shared by four qudits.
- :example:`transmon/transmon_surface17_full_pipeline.py`: each stage of
  the lowering, Pulse, QOp and LLVM IR.
- :example:`transmon/transmon_surface17_evolve_gpu.py`: the same
  simulation on a GPU.
- :example:`transmon/transmon_surface17_memory_gadgets.py`: a distance-3
  surface-code memory experiment as three pulse gadgets, each gate
  described once and given its pulses by a calibration passed as a kernel
  argument.
- :example:`transmon/transmon_surface17_flux_cz.py`: a flux CZ written as
  a kernel and kept in the system's calibrations, with net-zero flux pulses
  on the coupling lines and a phase correction of each drive tone.
- :example:`transmon/transmon_surface17_flux_cz_call.py`: the same CZ
  kernel called from a shot by a name of its own, ``system.gate("cz")``.

The numbered examples of :doc:`../../examples` use ``transmon_surface17``
too, where they need a device.

.. toctree::
   :hidden:

   target
   transmon_surface17
