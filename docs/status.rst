..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

What Runs Today
===============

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
     - What runs today is its first part: an oscillator of many levels
       (``OscillatorModel``), driven, losing photons, coupled to a transmon
       or a qubit and read out by photon number. A cat qubit itself is not
       simulated: there is no pump line, no buffer coupling and no shipped
       system. The table under "What is modeled in simulation" says which
       part is which.
     - Build the system in Python with ``model=OscillatorModel(...)``; see
       :ref:`oscillator-model`.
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
       process or behind ``serve_udp``. :doc:`tutorials/realtime_decoding`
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

The simulators evolve the quantum system's model, not a device. On the
built-in ``transmon_surface17`` system:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Part
     - In simulation
   * - Drives, detuning, decay and dephasing
     - Modeled, from the system's frequencies, anharmonicities, T1 and
       T2 star.
   * - Couplings between qudits
     - Modeled, always on, at the strengths the system states.
   * - Readout
     - Ideal by default; with ``pulse.simulate(..., readout="model")`` an
       outcome goes through the qudit's calibrated readout errors.
   * - Flux lines
     - Not modeled. A CZ holds its duration in a schedule and no pulse
       performs it, so a program does not entangle qudits through one.
   * - Classical functions (decoders, estimators)
     - Their Python bodies answer in process, at the latency they
       declare.

"Calibrated gates" in :doc:`user_guide/transmon_surface17` and "Physical
Model" in :doc:`simulation/index` give the details.

On a system whose model is ``OscillatorModel``, the first part of a
cat-qubit target, which is in development:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Part
     - In simulation
   * - A storage mode: a linear mode of many levels
     - Modeled: a pulse displaces it, ``t1_us`` loses one photon at a time,
       and it dephases at its T2 star. Its levels are a cut-off you
       choose, and nothing warns when the highest one holds population.
   * - Couplings to a transmon or a qubit
     - Modeled: the exchange at the strength the system states (the
       dispersive shift, the vacuum Rabi oscillation), and a residual ZZ
       (the photon-number parity, read through a two-level ancilla).
   * - Readout
     - A readout of the oscillator measures its photon number, one outcome
       per level; an ancilla reads out as a transmon does.
   * - A buffer mode and the pump
     - Not modeled. No coupling exchanges two photons of the storage for
       one of a buffer, and there is no pump line, so no cat is held.
   * - Expectation values
     - Not read by a program. A result gives the final density matrix and
       the level populations.
   * - A shipped cat-qubit system
     - None. A system is built in Python; a system file holds a transmon
       or generic model, not this one.

:ref:`oscillator-model` lists what the simulator reads of each qudit, and
"An Oscillator of Many Levels" in :doc:`simulation/index` says how to
choose the levels.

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
