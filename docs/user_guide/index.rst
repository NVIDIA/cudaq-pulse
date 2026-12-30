..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

User Guide
==========

.. meta::
   :description: The CUDA-Q Pulse user guide: describe your hardware, write pulse kernels, compile and schedule them, lower them to electronics, measure and feed back.

The guide explains each part of CUDA-Q Pulse in depth and is where to look
something up; start with :doc:`kernels`. It follows the order of the work: describe your hardware,
write kernels, compile and schedule them, lower them to your electronics,
and measure and feed back. If you would rather learn by doing, the
:doc:`../tutorials/index` teach the same subjects step by step.

The groups below are the steps of that work, not the six use cases of
:doc:`the landing page <../index>`; :doc:`../use_cases` lists the guide
pages under each use case.

Each card says what you can do after reading the page.

Describe your hardware
----------------------

What the compiler needs to know before it can check a program: the chip and the electronics that drive it.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Describe a Quantum System
      :link: quantum_systems
      :link-type: doc
      :link-alt: Describe a Quantum System

      State your qudits, couplings and calibrated pulses in Python or a system file, and address them from a program.

   .. grid-item-card:: Import a Device from Its Circuit Model
      :link: device_models
      :link-type: doc
      :link-alt: Import a Device from Its Circuit Model

      Build qudits and a whole chip from a circuit model or a layout analysis: what is read from it, how readouts pair, and what simulation folds in.

   .. grid-item-card:: The Transmon Target
      :link: ../targets/transmons/target
      :link-type: doc
      :link-alt: The Transmon Target

      Read how a transmon is driven, read and coupled, how it maps onto the library, and the shipped system the tutorials run on, transmon_surface17.

   .. grid-item-card:: The Cat-Qubit Target
      :link: ../targets/cat_qubits/target
      :link-type: doc
      :link-alt: The Cat-Qubit Target

      Read how a cat qubit is built, held, driven and read, how it maps onto the library, and which of its parts run today (in development).

   .. grid-item-card:: Describe Your Control System
      :link: control_systems
      :link-type: doc
      :link-alt: Describe Your Control System

      State each controller's clock, timestep, line delays, shared lines, waveform memory and limits, with every field in a table, so that a program your electronics cannot run fails when it compiles.

   .. grid-item-card:: Compose Control Hardware from Parts
      :link: hardware_composition
      :link-type: doc
      :link-alt: Compose Control Hardware from Parts

      Declare instruments as components of sequencers, converters and tone banks, wire them to qudits and to each other, and derive the control system with where each number comes from.

Write kernels
-------------

The language a pulse program is written in.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Write a Pulse Kernel
      :link: kernels
      :link-type: doc
      :link-alt: Write a Pulse Kernel

      Write kernels with arguments, loops, branches on measurements and calls to other kernels, and know which Python a kernel accepts.

   .. grid-item-card:: Operations and Waveforms
      :link: operations
      :link-type: doc
      :link-alt: Operations and Waveforms

      Look up every operation and waveform a kernel can use, and try each envelope in the waveform explorer.

   .. grid-item-card:: Units, Time and Sign Conventions
      :link: conventions
      :link-type: doc
      :link-alt: Units, Time and Sign Conventions

      Know what a bare number means, which way a phase turns a pulse and what sign an exported phase has, each with a snippet that shows it.

   .. grid-item-card:: Set Up Your Editor
      :link: editors
      :link-type: doc
      :link-alt: Set Up Your Editor

      Get completion and checked arguments for the operations inside a kernel.

Compile and schedule
--------------------

From a kernel to a timed program.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Compile and Inspect a Program
      :link: compilation
      :link-type: doc
      :link-alt: Compile and Inspect a Program

      Call, compile and lower kernels, read a program's schedule, MLIR and metrics, fill idle time, and load a scheduled program.

   .. grid-item-card:: Choose a Schedule
      :link: scheduling
      :link-type: doc
      :link-alt: Choose a Schedule

      Pick when each operation starts: the policies, one kernel under each, and what a control system adds.

   .. grid-item-card:: Write Your Own Passes
      :link: custom_passes
      :link-type: doc
      :link-alt: Write Your Own Passes

      Check a schedule in Python, or load your own MLIR passes as a plugin.

   .. grid-item-card:: Calibrations as Pulse MLIR
      :link: calibrations
      :link-type: doc
      :link-alt: Calibrations as Pulse MLIR

      Keep a device's gates in its system file as Pulse MLIR, read them, and load a shot that calls them by name.

Lower to your electronics
-------------------------

From a timed program to what a controller executes.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: The Program a Backend Reads
      :link: backend_program
      :link-type: doc
      :link-alt: The Program a Backend Reads

      Read every key of the program a backend receives: its events, its run-time expressions and the structured format.

   .. grid-item-card:: Write and Validate a Backend
      :link: writing_backends
      :link-type: doc
      :link-alt: Write and Validate a Backend

      Implement the backend interface, register the backend by its entry point and validate it against the export test corpus.

Measure and feed back
---------------------

Decisions during a shot.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Call Classical Code During a Shot
      :link: classical_calls
      :link-type: doc
      :link-alt: Call Classical Code During a Shot
      :columns: 12 12 8 8

      Declare a decoder or an estimator with its latency, call it from a kernel with a deadline, read the timing report, emulate it, and calibrate while the QPU runs.

   .. grid-item-card:: Where Timing Is Exact and Where It Can Move
      :link: timing
      :link-type: doc
      :link-alt: Where Timing Is Exact and Where It Can Move
      :columns: 12 12 8 8

      Which waits and answers leave a schedule exact, which let it move, which lines move together, and where such a point cannot be.

Simulation
----------

Running a compiled program without control electronics has a section of
its own.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Simulation
      :link: ../simulation/index
      :link-type: doc
      :link-alt: Simulation
      :columns: 12 12 8 8

      Run a compiled program on a CPU or an NVIDIA GPU, or in virtual time against its classical services.

.. toctree::
   :hidden:

   quantum_systems
   device_models
   kernels
   operations
   conventions
   editors
   compilation
   scheduling
   custom_passes
   calibrations
   classical_calls
   timing
