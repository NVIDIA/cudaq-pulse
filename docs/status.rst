..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

What Runs Today
===============

.. meta::
   :description: What CUDA-Q Pulse runs today: compiling, scheduling, controller checks, CPU and GPU simulation, what a backend receives, and what is not available yet.

This page says, in one place, what CUDA-Q Pulse does on your machine today,
what it hands to software you write, and what is not available yet. It is
for anyone deciding whether the project fits their setup. The project gives
no access to a QPU: you bring the control electronics, or you simulate.

The parts and where they run
----------------------------

- **Your machine** (Linux or macOS, Python 3.12 or newer) runs the
  compiler: it traces a kernel, schedules it and checks it against a
  control system. It also runs the simulators and the emulator.
- **A control system** is described as data: its controllers, their lines
  to the qudits, and the links to classical services. The compiler checks
  every program against it.
- **A controller backend** is software that turns a scheduled program into
  one controller's instructions and runs them. Backends live outside this
  repository, in distributions of their own.
- **A classical service** (a decoder or an estimator on a GPU, a host or
  the controller) answers calls a program makes during a shot, over a link
  with a stated latency.

Status
------

The last column says what to use today where something does not run or is
not in this repository.

.. list-table::
   :header-rows: 1
   :widths: 22 14 36 28

   * - What
     - Status
     - Notes
     - Today instead
   * - Compile, schedule and check a program against a control system
     - Runs
     - Every installation. A program a controller cannot run fails to
       compile with ``ControllerLimitError``.
     - \-
   * - The scheduled program for a backend
     - Runs
     - ``scheduled.schedule``, ``scheduled.segments()`` and
       ``scheduled.export_to_controller()``; see
       :doc:`tutorials/control_electronics`.
     - \-
   * - A device's gates as Pulse MLIR in its system file, called by name
       (the calibration database)
     - Runs
     - A system file's ``"calibrations"`` block, read by
       ``QuantumSystem.load``. ``pulse.load`` runs a call of a definition
       by name under every schedule policy, on several controllers and
       grids, under limits on drives and readouts at once, and under a
       controller's longest program and instruction memory
       (``max_program_duration``, ``max_instructions``), counting the
       operations of every call; ``pulse.compile`` reads no definition.
       ``pulse.load`` and the schedule passes, run on a module
       (``cudaq-pulse-opt`` or a C++ host), also place calls on lines with
       a delay, and under limits on controllers whose starts are not known
       exactly. A gate is written as a kernel or as text, a gate that gets
       coupling lines as text for now, and
       ``QuantumSystem.replace(mlir_definitions=...)`` gives a system its
       gates. ``rebind`` gives a loaded program new numbers without
       loading it again; a program loaded with ``schedule=`` takes a new
       number that sets a length too (a wait's, a waveform's or a loop's
       trips), from the module it was loaded from, and is scheduled again.
       Not available yet: a new definition in a loaded program without
       loading it again, and a gate that gets coupling lines written as a
       kernel.
       See :doc:`tutorials/by_use_case/calibration_database`.
     - Give the system the new definition
       (``QuantumSystem.replace(mlir_definitions=...)``), and load the shot
       again on it.
   * - A backend for a particular controller product
     - Not in this repository
     - The backend interface and its validation ship
       (``cudaq_pulse.backends``); the backends under ``examples/`` are
       teaching backends that print or list instructions.
       ``backends.available()`` lists what is installed beside
       cudaq-pulse.
     - Write a backend, starting from
       ``examples/controller_backend/sequencer_backend.py``, which
       :doc:`tutorials/control_electronics` shows a piece at a time. To
       run without hardware, use ``emulation.emulate`` or
       ``pulse.simulate``.
   * - CPU simulation
     - Runs
     - ``pulse.simulate``, with the NumPy reference, on every
       installation.
     - \-
   * - Simulation of cat qubits
     - In development
     - ``CatModel`` and the shipped system ``cat_chain:N`` run today: the
       pump and the buffer drive hold a cat; the gates beyond the hold are
       planned. The
       table under "What is modeled in simulation" says which part is
       which.
     - The transmon target, or the parts of the cat-qubit target that are
       built; see :doc:`targets/cat_qubits/target`.
   * - Simulation of neutral atoms
     - In development
     - Two-level atoms at sites, their van der Waals interaction and the
       global laser run today on the CPU with ``NeutralAtomModel``, and the
       shipped system ``atom_array:N``, sites, zones and moves (moves
       compile, schedule and simulate; no export yet); lines that reach a
       zone, an export of moves, local detuning and a three-level model are
       planned.
     - The parts of the neutral-atom target that are built; see
       :doc:`targets/neutral_atoms/target`.
   * - GPU simulation
     - Research preview
     - Linux, an NVIDIA GPU and one CUDA extra; see
       :doc:`user_guide/gpu_execution`.
     - \-
   * - Emulation of classical calls in virtual time
     - Runs
     - ``cudaq_pulse.classical.emulation.emulate``, in process or over UDP
       to a server from ``serve_udp``; see "Emulation" in
       :doc:`user_guide/classical_calls`.
     - \-
   * - Decoders of CUDA-Q QEC as classical functions
     - Runs in simulation and emulation, with CUDA-Q QEC installed
     - Linux; some decoders need an NVIDIA GPU. See "CUDA-Q QEC decoders"
       in :doc:`user_guide/classical_calls`.
     - \-
   * - A readout result sent to a decoder on a GPU over NVQLink, NVIDIA's
       architecture for connecting quantum processors and their control
       systems to GPU computing, with the
       answer conditioning the next drive pulse (the picture on
       :doc:`the landing page <index>`)
     - Runs in simulation and emulation; not available yet on hardware
     - A kernel calls the decoder as a classical function with a latency
       budget. The compiler schedules the pulse that depends on the answer
       after the answer is due and checks the call's deadlines. The call
       runs in ``pulse.simulate`` and in ``emulation.emulate``, in process
       or over UDP. Reaching hardware needs the channel of the next row.
     - ``pulse.simulate``, or ``emulation.emulate`` with the decoder in
       process or behind ``serve_udp``. :doc:`targets/transmons/tutorials/realtime_decoding`
       simulates a round whose decoder is a CUDA-Q QEC decoder on a GPU.
   * - A channel through the CUDA-Q Realtime host library
     - Not available yet
     - ``emulation.RealtimeChannel`` raises ``UnsupportedError``. The wire
       format, the manifest and the handler signature are those of CUDA-Q
       Realtime; see "Running on hardware" in
       :doc:`user_guide/classical_calls`.
     - ``emulation.InProcess``, whose ``wire.native`` handlers run
       compiled code, or ``emulation.UdpChannel``.
   * - Calls exported as CUDA-Q ``cc.device_call`` operations
     - Not available yet
     - ``emulation.device_call_text`` raises ``UnsupportedError``.
     - ``scheduled.export_to_emulator()``, whose manifest lists every
       function's dispatch key, link, payload sizes and latency.
   * - Lowering links to a controller dialect
     - Not available yet
     - The compiler has no controller dialect: its dialects are Pulse and
       Classical, and QOp and CuDensityMat for simulation.
     - A backend reads the program's ``links``, ``calls`` and
       ``manifest``; see :doc:`user_guide/backend_program`.

What is modeled in simulation
-----------------------------

The simulators evolve the quantum system's model, not a device. What each
target's model holds, and what it leaves out, is in its own table: the
same table its target page shows.

On the transmon target (:doc:`targets/transmons/target`), and so on the
built-in ``transmon_surface17`` system:

.. include:: targets/transmons/status.inc

Classical functions (decoders, estimators) are no part of a target: their
Python bodies answer in process, at the latency they declare. "Calibrated
gates" in :doc:`targets/transmons/transmon_surface17` and "Physical Model"
in :doc:`simulation/index` give the details.

On the cat-qubit target, in development (:doc:`targets/cat_qubits/target`):

.. include:: targets/cat_qubits/status.inc

On the neutral-atom target, in development (:doc:`targets/neutral_atoms/target`):

.. include:: targets/neutral_atoms/status.inc

Stability
---------

CUDA-Q Pulse is an early-stage research project under active development,
built in the open with the people who use it. It is a research preview, not
production software and not a supported CUDA-Q product feature: expect bugs,
incomplete features, and incompatible changes to the Python APIs, MLIR
dialects and file formats between releases. Runtime behavior, build options
and numerical behavior may change too, and any of these may be removed
without notice. No stability or production-readiness guarantee is given.
The `versioning policy
<https://github.com/NVIDIA/cudaq-pulse/blob/main/CONTRIBUTING.md#versioning-and-stability>`_
says what may change and when, and the `changelog
<https://github.com/NVIDIA/cudaq-pulse/blob/main/CHANGELOG.md>`_ lists what
changed in each release, the newest first.

These pages were built on |today| from cudaq-pulse |release|, the version
its source tree reports (0.0.0+unknown when the tree has no git history).
``python -m cudaq_pulse.doctor`` prints the version you have installed.

We invite you to try CUDA-Q Pulse with your own quantum systems and help
shape its direction.

Getting help
------------

Questions and bugs go to the `issue tracker
<https://github.com/NVIDIA/cudaq-pulse/issues>`_, with the output of
``python -m cudaq_pulse.doctor``; `SUPPORT.md
<https://github.com/NVIDIA/cudaq-pulse/blob/main/SUPPORT.md>`_ says what
to expect.
