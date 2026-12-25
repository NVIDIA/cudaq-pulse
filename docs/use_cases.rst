..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Everything by Use Case
======================

.. meta::
   :description: Every CUDA-Q Pulse tutorial, guide, reference page and example, grouped by use case: control electronics, calibration, feedback, QEC and simulation.

This is the complete list for each of the seven use cases on
:doc:`the landing page <index>`: tutorials, guide pages, reference pages
and examples, in reading order.

.. contents:: On this page
   :local:
   :depth: 1

Bring up control electronics
----------------------------

You own an FPGA or AWG stack and want pulse programs to run on it: describe
the electronics, compile a kernel for them, and produce what each sequencer
executes.

Read first: :doc:`tutorials/control_electronics`.

- Tutorials: :doc:`targets/transmons/tutorials/control_systems` (how latency, several
  controllers and limits change a schedule),
  :doc:`targets/transmons/tutorials/kernel_to_controller` (the backend interface and its
  validation), :doc:`tutorials/isa_lowering` and
  :doc:`tutorials/isa_limits` (a lowering to an instruction set, limit by
  limit).
- Guide: :doc:`user_guide/control_systems` (every field of a controller
  description), :doc:`user_guide/hardware_composition` (a control system
  derived from the parts of the instruments), :doc:`user_guide/backend_program` (every field of the
  program a backend receives), :doc:`user_guide/writing_backends` (a
  backend and its validation),
  :doc:`user_guide/quantum_systems` (system files).
- Reference: :doc:`api/controller`, :doc:`api/electronics`, :doc:`api/quantum_systems`.
- Examples: :example:`controller_backend/sequencer_backend.py`,
  :example:`controller_backend/text_backend.py`,
  :example:`isa_lowering/toy_isa.py`, :example:`23_define_a_qpu.py`,
  :example:`30_control_systems_compared.py`,
  :example:`35_compose_control_hardware.py`.

Calibrate a device
------------------

You tune up qubits: sweeps, coherence measurements, calibrations that
follow a drifting device. Today "a device" is the simulated model: the
tutorials calibrate the model of the built-in system, and on hardware the
same kernels run through a backend.

Read first: :doc:`targets/transmons/tutorials/coherence`.

- Tutorials: :doc:`targets/transmons/tutorials/adaptive_calibration` (track a drifting T1
  during the run); "Follow a recalibration" in
  :doc:`targets/transmons/tutorials/own_quantum_system`, the step that puts a measured value
  back into the system description. Also in this group, though not a
  calibration step: :doc:`targets/transmons/tutorials/idle_replacement` (protect a qubit
  during a neighbour's readout with echo pulses).
- Guide: "Calibrating while the QPU runs" in
  :doc:`user_guide/classical_calls`, "Gate calibrations" in
  :doc:`user_guide/quantum_systems`, :doc:`user_guide/conventions`.
- Examples: :example:`01_single_qubit_rabi.py`,
  :example:`03_t1_t2_dissipator.py`, :example:`13_dynamical_decoupling.py`,
  :example:`14_randomized_benchmarking.py`,
  :example:`20_adaptive_calibration.py`,
  :example:`21_calibration_protocol.py`,
  :example:`24_pipelined_calibration.py`, :example:`26_drift_following.py`.

Run feedback and error correction
---------------------------------

Your programs decide during a shot: a branch on a readout, a decoder that
must answer before a deadline, the timing of a round of error correction.
These pages work at the level of pulses and their timing; for
circuit-level error correction, see `CUDA-Q QEC
<https://github.com/NVIDIA/cudaqx>`_.

Read first: :doc:`tutorials/measure_and_react`.

- Tutorials: :doc:`targets/transmons/tutorials/classical_calls`,
  :doc:`targets/transmons/tutorials/realtime_decoding`, :doc:`targets/transmons/tutorials/t_state_injection`,
  :doc:`targets/transmons/tutorials/control_systems` (what feedback latency and a limit on
  drives at once do to a round), "A decoder with a deadline" in
  :doc:`tutorials/isa_limits`.
- Guide: :doc:`user_guide/classical_calls`, "Control Flow" in
  :doc:`user_guide/kernels`, :doc:`targets/transmons/transmon_surface17` (the
  built-in chip, what its model simulates and what it does not).
- Reference: :doc:`api/classical`.
- Examples: :example:`08_readout_and_branching.py`,
  :example:`19_classical_calls.py`, :example:`27_realtime_decoding.py`,
  :example:`28_t_state_injection.py`,
  :example:`18_per_kernel_schedules.py`,
  :example:`30_control_systems_compared.py`,
  :example:`transmon/transmon_surface17_surface_code_cycle.py`.

Describe a QPU
--------------

You have a device of your own: its qudits, couplings, calibrated pulses
and the lines that reach them.

Read first: :doc:`targets/transmons/tutorials/own_quantum_system`.

- Guide: :doc:`user_guide/quantum_systems`,
  :doc:`targets/transmons/transmon_surface17` (the built-in system, as a worked
  description), :doc:`targets/cat_qubits/target` (a second kind of device,
  in development).
- Reference: :doc:`api/quantum_systems`,
  :doc:`api/quantum_system_components`.
- The device's gates as Pulse MLIR in its system file, called by name, have
  a section of their own: :doc:`tutorials/by_use_case/calibration_database`.
- Examples: :example:`22_runtime_qudits.py`,
  :example:`23_define_a_qpu.py`.

Estimate resources
------------------

You size a program before it runs: its length and its pulses, what it
takes of each line and of your control electronics, what its idle time
costs your qubits, and how large its simulation is.

Read first: :doc:`tutorials/schedule_resources`.

- Tutorials: :doc:`targets/transmons/tutorials/controller_headroom` (how
  much of each controller limit a program uses),
  :doc:`tutorials/error_budget` (each qubit's error a round from coherence,
  readout and a bound for pulse time),
  :doc:`targets/transmons/tutorials/round_budget` (a feedback round split
  into its stages), :doc:`tutorials/simulation_size` (a simulation's size,
  steps, branches and time, before it runs).
- Guide: "Summarize a schedule" in :doc:`user_guide/scheduling` (every key
  of a summary), "Inspecting a compilation" in :doc:`user_guide/compilation`
  (``metrics`` and ``exposure``), :doc:`performance` (what compiling,
  checking and exporting cost).
- Reference: :doc:`api/compile`, :doc:`api/controller`.
- Examples: :example:`30_control_systems_compared.py`,
  :example:`transmon/transmon_surface17_surface_code_cycle.py`.

Simulate a device
-----------------

You want to run a compiled program without control electronics: on a CPU,
on an NVIDIA GPU, or in virtual time against its classical services.

Read first: :doc:`tutorials/first_pulse_program`, the CPU simulation
tutorial.

- Tutorials: :doc:`targets/transmons/tutorials/gpu_simulation`,
  :doc:`targets/cat_qubits/tutorials/storage_mode` (the cat-qubit target's storage mode and
  ancilla).
- Guide: :doc:`simulation/index` (the section's own page),
  :doc:`user_guide/gpu_execution`, :doc:`targets/cat_qubits/target` (the
  cat-qubit target, in development), :doc:`targets/neutral_atoms/target`
  (atoms and their Rydberg blockade, in development).
- Reference: :doc:`api/simulation`.
- Examples: :example:`transmon/transmon_surface17_rabi.py`,
  :example:`transmon/transmon_surface17_evolve_gpu.py`,
  :example:`cat/storage_mode_displacement.py`,
  :example:`cat/storage_mode_loss.py`, :example:`cat/dispersive_shift.py`,
  :example:`cat/photon_number_parity.py`.

Extend the compiler
-------------------

You want to read or change what the compiler does: the MLIR it writes, its
passes, passes of your own.

Read first: :doc:`architecture/pipeline`.

- Guide: :doc:`user_guide/compilation`, :doc:`user_guide/custom_passes`,
  :doc:`user_guide/calibrations`.
- Reference: :doc:`architecture/dialects`, :doc:`architecture/mlir_passes`,
  :doc:`api/compile`.
- Examples: :example:`09_compilation_pipeline.py`,
  :example:`custom_passes/python_pass.py`,
  :example:`12_error_detection.py`.

The kernel language
-------------------

This is not a seventh use case: whatever you are doing, the kernel language
is the same.
:doc:`tutorials/first_pulse_program` and :doc:`tutorials/several_qubits`
teach it, :doc:`user_guide/kernels` and :doc:`user_guide/operations` are
its guide, and :doc:`examples` lists every example.
