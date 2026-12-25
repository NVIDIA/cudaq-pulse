..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

MLIR Dialects
=============

.. meta::
   :description: The five MLIR dialects of CUDA-Q Pulse: pulse for scheduled programs, classical for real-time co-processing, simulation, and the qop and cudm lowering.

CUDA-Q Pulse defines five MLIR dialects. A kernel compiles to the ``pulse``
dialect, which is the scheduled program a control system is checked
against and a controller backend is handed. ``classical`` is a classical
real-time dialect for co-processing at QPU runtime, used beside ``pulse``.
``simulation`` holds the statements of a program that only a simulation
answers. The other two, ``qop`` and ``cudm``, are the simulation lowering:
simulation lowers a ``pulse`` program through ``qop`` to ``cudm`` and then to
LLVM calls into the cuDensityMat runtime.

Each dialect has an overview page, which says how its operations work
together and shows them in IR, and a reference page generated from its ODS
definitions in ``core/mlir/include/cudaq-pulse/Dialect/``, which lists every
operation, attribute and type with its syntax, operands, results and
attributes, and in its description what it does, what its verifier
refuses, and an example. The build
generates the reference pages from the same definitions the compiler is
built from, so they cannot fall behind it. Every MLIR example on these pages
and in the definitions is a whole program that the built ``cudaq-pulse-opt``
parses and verifies (``tests/test_docs_ir_examples.py``): paste one into a
file and run ``cudaq-pulse-opt`` on it.

.. toctree::
   :maxdepth: 2

   pulse_dialect
   classical_dialect
   simulation_dialects

.. _dialects-in-the-pipeline:

The dialects in the pipeline
----------------------------

.. step-figure:: figures/dialect_flow.svg
   :steps: 6
   :alt: Step 6 of 6, the whole path, the steps before it muted. A @pulse.kernel function becomes the pulse dialect, unscheduled, through pulse.compile, with the classical and simulation dialects beside it; the system file's calibrations join it through pulse.load and pulse::makeCallee; passes= and pulse-schedule-* make it scheduled, timed or placed. From there pulse-expand-calls and the controller export lead to a controller backend, and pulse-to-qop leads to qop. Now qop-to-cudm writes the cudm calls that build the operator and evolve the state, and cudm-to-llvm lowers them to the llvm dialect, calls into the cuDensityMat runtime that the JIT links.

   The dialects a program is held in, stage by stage, and the passes
   between them. A box is a form of the program, named by its dialect; an
   arrow is the step that leads to the next form, named by its pass or
   function.

A program takes these forms on its way to control electronics or to a
simulator:

.. list-table::
   :header-rows: 1
   :widths: 14 34 26 26

   * - dialect
     - what it holds
     - written by
     - read by
   * - ``pulse``, unscheduled
     - qudits, lines, tones, waveforms, readouts, waits, calls
     - ``pulse.compile`` from a kernel; ``pulse.load`` from text
     - the passes of ``passes=``, the schedule passes
   * - ``pulse``, scheduled
     - the same, each timed operation with its ``start_cycles`` and
       ``duration_cycles``, the function ``timed`` or ``placed``
     - ``pulse-schedule-asap``, ``-alap``, ``-rcp``
     - ``pulse-verify``, ``pulse-expand-calls``, the controller export,
       ``pulse-to-qop``
   * - ``classical``
     - the classical functions a program calls while it runs, and the
       requests and answers
     - ``pulse.compile`` from ``@pulse.classical`` functions
     - the schedule passes, ``pulse-classical-check``, the controller export
   * - ``simulation``
     - ``expectation(q, operator)`` statements
     - ``pulse.compile``
     - the schedule passes and ``pulse.simulate``; the exports skip them,
       the GPU lowering refuses them
   * - ``qop``
     - the Lindbladian of the program: Hamiltonian terms, collapse
       operators, ``qop.evolve``
     - ``pulse-to-qop``
     - ``qop-to-cudm``
   * - ``cudm``
     - the cuDensityMat calls that build and evolve the state
     - ``qop-to-cudm``
     - ``cudm-to-llvm``

A device's gates enter at the first form. The ``"calibrations"`` block of
a system file holds each gate as a module of one Pulse function of its
qudits, and ``pulse.load`` turns each one a program calls by name into a
function of lines and tones that a ``pulse.call`` runs (``pulse::makeCallee``).
:doc:`pulse_dialect` shows both forms in IR, and :doc:`calibration_database`
follows a definition through the schedule passes.

Pulse
-----

The pulse program as written: qudits, the lines and tones that drive and
read them out, waveforms, and timing. Lines and tones are linear values, so
the order of the pulses on a line is explicit in the IR; a tone holds its
tone state, its frequency and phase. The module attributes
``pulse.quantum_system`` and ``pulse.control_system`` describe the system the
program plays on, and scheduling writes each timed op's start and length.
:doc:`pulse_dialect` describes the dialect and :doc:`dialects/pulse` lists
it.

Classical
---------

A classical real-time dialect for co-processing at QPU runtime: the GPU,
host or FPGA services a pulse program calls while the QPU runs, for decoding,
calibration and data transfer. A call is two timed events, a submission on a
link and a wait for the answer. :doc:`classical_dialect` describes the
dialect and :doc:`dialects/classical` lists it.

Simulation
----------

The statements of a program that a simulation answers and hardware runs
nothing for: ``simulation.expectation``. :doc:`simulation_dialects`
describes it with the lowering, and :doc:`dialects/simulation` lists it.

QOp
---

Backend-agnostic quantum operator algebra. ``pulse-to-qop`` builds one
``qop.lindblad`` per program from the drives, couplings and the quantum
system's T1 and T2, and ends it with a ``qop.evolve``.
:doc:`simulation_dialects` describes the dialect and :doc:`dialects/qop`
lists it.

CuDensityMat
------------

The cuDensityMat API as IR. ``qop-to-cudm`` turns the Lindbladian into a
handle, states, elementary operators, operator terms and a composite
operator, then a ``cudm.evolve``, and ``cudm-to-llvm`` lowers each op to a
call into the CUDA-Q Pulse cuDensityMat runtime. :doc:`simulation_dialects`
describes the dialect and :doc:`dialects/cudm` lists it.

Reading a reference entry
-------------------------

The entry of an operation on a generated page, ``pulse.drive`` for one, has:

- its name, its C++ class (``::pulse::DriveOp``) and its summary;
- **Syntax**: the assembly format, in MLIR's declarative form. Each
  ``$name`` is an operand, attribute or property, each quoted word is
  written as it stands, and ``attr-dict`` is the dictionary of the op's
  other attributes. ``custom<Timing>(...)`` prints the properties
  scheduling writes, ``<{duration_cycles = 40 : i64, start_cycles = 0 :
  i64}>``, before that dictionary, and nothing before scheduling;
- the description: what the op does, what its verifier refuses, and an
  example, or the entry whose example uses it (the reserved ops of ``qop``
  and ``cudm``, which no pass writes yet, have none);
- **Attributes**, **Operands** and **Results**: a table each, naming each
  part and the constraint on its type, such as ``64-bit signless integer``
  or ``drive line, or coupling line played at its tone``;
- the traits and interfaces the op has, such as ``Pure`` for one with no
  side effects.

The attributes, types and enums of the dialect follow its operations, each
with its parameters. A literal on any page that names an operation, such as
``pulse.sync``, links to its entry, which has the operation's name as its
anchor (``dialects/pulse.html#pulse.sync``) and the label ``op-pulse.sync``
for the ``ref`` role.
