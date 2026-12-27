..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Examples
========

.. meta::
   :description: Runnable CUDA-Q Pulse examples: Rabi, T1 and T2, Hahn echo, DRAG, dynamical decoupling, randomized benchmarking, readout, QEC cycles and backends.

The examples in the ``examples/`` directory cover pulse-level programming
from single-qubit Rabi oscillations to multi-qubit error-correction cycles,
and from a kernel to the instructions a controller executes.
Every example except ``transmon/transmon_surface17_evolve_gpu.py`` runs on a CPU-only
machine, Linux or macOS, and the test suite runs each of them. Numbers 11
and 15 were removed and are not reused.

New here? Start with :doc:`getting_started`, then
:doc:`tutorials/first_pulse_program`. The :doc:`tutorials <tutorials/index>`
explain the same ideas step by step, and each one ends by naming the
examples that take it further.

.. lang-only:: rust

   The :example:`Rust examples <rust/README.md>` compile pulse programs
   and check schedules, exports, or simulation results. Run them from the repository root
   after following the Rust installation steps in :doc:`getting_started`.

   .. code-block:: bash

      cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-examples \
          --example 02_two_qubit_cross_resonance

.. lang-only:: python

   The examples import the frontend as ``import cudaq_pulse as pulse``.

.. _running-examples:

Run an example from a clone of the repository:

.. code-block:: bash

   # From a clone of the repository, with cudaq-pulse installed.
   python examples/01_single_qubit_rabi.py

The examples are in the groups of the :doc:`tutorials <tutorials/index>`:
"Start", for everyone, then the six use cases of
:doc:`the landing page <index>`; each example is listed once. Most examples run on the built-in chip that
:doc:`targets/transmons/transmon_surface17` describes.

.. _core-examples:

Start
-----

For everyone who writes kernels: the kernel language itself. This group
comes before the six use cases and is not one of them. Run first:
``05_waveform_gallery.py``.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ``05_waveform_gallery.py``

      All 8 waveform constructors and 5 algebraic combinators

      Source: :example:`05_waveform_gallery.py <05_waveform_gallery.py>`

   .. grid-item-card:: ``06_phase_frequency_control.py``

      Phase and frequency manipulation primitives on tone channels

      Source: :example:`06_phase_frequency_control.py <06_phase_frequency_control.py>`

   .. grid-item-card:: ``07_multi_qubit_sync.py``

      Multi-qubit programs with sync and registers of qudit handles

      Source: :example:`07_multi_qubit_sync.py <07_multi_qubit_sync.py>`

   .. grid-item-card:: ``16_visualization.py``

      Schedule timelines; matplotlib plots with the ``[viz]`` extra

      Source: :example:`16_visualization.py <16_visualization.py>`

   .. grid-item-card:: ``02_two_qubit_cross_resonance.py``

      Two-qubit CNOT via echoed cross-resonance driving

      Source: :example:`02_two_qubit_cross_resonance.py <02_two_qubit_cross_resonance.py>`

   .. grid-item-card:: ``17_ghz_state_prep.py``

      N-qubit GHZ state preparation using echoed cross-resonance CNOTs

      Source: :example:`17_ghz_state_prep.py <17_ghz_state_prep.py>`

See also :doc:`user_guide/kernels` and :doc:`user_guide/operations`.

.. _controller-backend:

.. _isa-lowering:

Bring up control electronics
----------------------------

For people who own the FPGA or AWG stack and write the backend that feeds
it. Run first: ``controller_backend/sequencer_backend.py``.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ``controller_backend/sequencer_backend.py``

      A generic FPGA-style sequencer backend: it turns a scheduled program into a per-channel instruction list with a waveform table, measurement feedback and run-time waits; the tutorial :doc:`tutorials/control_electronics` shows it a piece at a time

      Source: :example:`controller_backend/sequencer_backend.py <controller_backend/sequencer_backend.py>`

   .. grid-item-card:: ``controller_backend/text_backend.py``

      A small backend that plays a program as text, registered in the running process; :doc:`targets/transmons/tutorials/kernel_to_controller` shows it a piece at a time

      Source: :example:`controller_backend/text_backend.py <controller_backend/text_backend.py>`

   .. grid-item-card:: ``controller_backend/toy_controller/__init__.py``

      A toy controller backend: its limits, ``emit`` and ``run``

      Source: :example:`Python <controller_backend/toy_controller/__init__.py>`,
      :example:`Rust <rust/controller_backend/toy_controller/main.rs>`

   .. grid-item-card:: ``controller_backend/pyproject.toml``

      The toy controller's distribution, registering it in the ``cudaq_pulse.backends`` entry-point group

      Source: :example:`controller_backend/pyproject.toml <controller_backend/pyproject.toml>`

   .. grid-item-card:: ``isa_lowering/toy_isa.py``

      A lowering to a toy controller instruction set, its controllers described as data: the timestep, a waveform table, oscillators, a shared feedline, feedback branches within and across controllers, a decoder call, and emulated toy controllers

      Source: :example:`isa_lowering/toy_isa.py <isa_lowering/toy_isa.py>`

   .. grid-item-card:: ``23_define_a_qpu.py``

      Define a QPU: two controllers loaded from an installed description with the installation's wiring, a "feedback" link that takes a readout of one and answers the other, the compile-time checks against the control system, and the QPU saved and loaded as one system file

      Source: :example:`23_define_a_qpu.py <23_define_a_qpu.py>`

   .. grid-item-card:: ``35_compose_control_hardware.py``

      Control hardware composed from parts with ``pulse.electronics``: a four-core AWG declared once as a component, a readout unit, and a tile whose two outputs share one tone bank and one memory; drive lines, readout probe and return lines, wires and a measured latency; the control system they derive, where each number comes from, and an active reset across instruments compiled against it; the guide :doc:`user_guide/hardware_composition` explains each part

      Source: :example:`35_compose_control_hardware.py <35_compose_control_hardware.py>`

   .. grid-item-card:: ``35_compose_control_hardware.rs``

      Derive instrument clocks, line delays and feedback wires, then compile
      cross-instrument active reset.

      :example:`Rust source <rust/35_compose_control_hardware.rs>`

   .. grid-item-card:: ``30_control_systems_compared.py``

      One QPU under five control systems, each defined in the file: the length of an active reset and of one surface-code round, the reset's ground-state population and a data qubit's idle error, side by side; the tutorial :doc:`targets/transmons/tutorials/control_systems` builds it step by step

      Source: :example:`30_control_systems_compared.py <30_control_systems_compared.py>`

   .. grid-item-card:: ``32_qutrit_second_line.py``

      A qutrit with two named drive lines, the second on its 1-2 transition with its own Rabi rate: the two lines in the export and the 1-2 Rabi oscillation, simulated with three levels

      Source: :example:`32_qutrit_second_line.py <32_qutrit_second_line.py>`

   .. grid-item-card:: ``29_waveform_envelopes.py``

      The samples each built-in envelope plays, from ``cudaq_pulse.controller.sample_waveform`` of the controller export, printed and plotted; the operations guide's waveform explorer is the interactive version

      Source: :example:`29_waveform_envelopes.py <29_waveform_envelopes.py>`

   .. grid-item-card:: ``33_drag_and_custom_readout.py``

      A DRAG x90 built from ``derivative()`` with the operators on waveforms, simulated with three levels: a pi/2 turn that leaves less in level 2 than without DRAG; and a readout built from ``probe()`` and an ``acquire()`` window with I and Q weights and a threshold, as a backend reads them from ``ScheduledKernel.detail()``

      Source: :example:`33_drag_and_custom_readout.py <33_drag_and_custom_readout.py>`

   .. grid-item-card:: ``33_drag_and_custom_readout.rs``

      Build a DRAG x90 from a raised cosine and its derivative. Verify its I and Q samples and read the probe, acquisition window, and threshold from the scheduled program.

      :example:`Rust source <rust/33_drag_and_custom_readout.rs>`

   .. grid-item-card:: ``transmon/transmon_surface17_multiplexed_readout.py``

      One readout feedline shared by the four X-check ancillas: the tones it plays at once, and each readout's tone slot in the controller export

      Source: :example:`transmon/transmon_surface17_multiplexed_readout.py <transmon/transmon_surface17_multiplexed_readout.py>`

   .. grid-item-card:: ``neutral_atom/drive_line_slew.py``

      A drive line that limits how fast its output may change, as a laser's modulator does: a square pulse refused at compile time, naming the line, the step and the limit, and a Gaussian of the same area kept

      Source: :example:`neutral_atom/drive_line_slew.py <neutral_atom/drive_line_slew.py>`

      .. lang-only:: rust

         :example:`Rust source <rust/neutral_atom/drive_line_slew.rs>` measures the
         same slew from the exported envelope samples.

   .. grid-item-card:: ``neutral_atom/control_electronics.py``

      The control electronics of an atom array as lines of one controller: the global Rydberg laser as a broadcast line, a deflector's spots as lines of their atoms, moving tweezers as a move line, the camera as one readout line, the schedule they execute and what a backend reads

      Source: :example:`neutral_atom/control_electronics.py <neutral_atom/control_electronics.py>`

See also :doc:`user_guide/control_systems`,
:doc:`user_guide/writing_backends`, and
:doc:`tutorials/isa_lowering` and :doc:`tutorials/isa_limits`
(experimental).

Calibrate a device
------------------

For people who tune up and characterize qubits. Run first:
``01_single_qubit_rabi.py``.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ``01_single_qubit_rabi.py``

      Rabi oscillation: an amplitude sweep that compiles once

      Source: :example:`01_single_qubit_rabi.py <01_single_qubit_rabi.py>`

   .. grid-item-card:: ``03_t1_t2_dissipator.py``

      T1 decay against its prediction; Ramsey and Hahn-echo kernels

      Source: :example:`03_t1_t2_dissipator.py <03_t1_t2_dissipator.py>`

   .. grid-item-card:: ``04_hahn_echo.py``

      Canonical Hahn spin-echo sequence (pi/2 - tau - pi - tau - pi/2) and its CPMG extension

      Source: :example:`04_hahn_echo.py <04_hahn_echo.py>`

   .. grid-item-card:: ``13_dynamical_decoupling.py``

      XY4, Uhrig, and CPMG dynamical decoupling sequences

      Source: :example:`13_dynamical_decoupling.py <13_dynamical_decoupling.py>`

   .. grid-item-card:: ``14_randomized_benchmarking.py``

      Randomized benchmarking: random Cliffords and their inverse

      Source: :example:`14_randomized_benchmarking.py <14_randomized_benchmarking.py>`

   .. grid-item-card:: ``20_adaptive_calibration.py``

      Adaptive calibration with variable waits, tracking a drifting quantum system

      Source: :example:`Python <20_adaptive_calibration.py>`,
      :example:`Rust <rust/20_adaptive_calibration.rs>`

   .. grid-item-card:: ``21_calibration_protocol.py``

      A millisecond calibration chain run on the controller: readout errors, Ramsey frequency, pi and pi/2 amplitudes, and T1 by the analytical decay estimator and adaptive tracking, each step's answer setting the next step's pulses; the frequency binary search; and what each estimator costs the controller, after Marciniak et al., "Millisecond-Scale Calibration and Benchmarking of Superconducting Qubits", arXiv:2602.11912 (2026), and Berritta et al., "Real-time adaptive tracking of fluctuating relaxation rates in superconducting qubits", arXiv:2506.09576 (2025)

      Source: :example:`Python <21_calibration_protocol.py>`,
      :example:`Rust <rust/21_calibration_protocol.rs>`

      The Rust example runs the chain and frequency search on the CPU. It uses
      Python operation profiles for the processor cost comparison.

   .. grid-item-card:: ``24_pipelined_calibration.py``

      Closed-loop calibration with a compile pipeline: the kernel is compiled once, worker processes bind and export the pickled program, and the next batch is ready when the QPU finishes the last

      Source: :example:`24_pipelined_calibration.py <24_pipelined_calibration.py>`

   .. grid-item-card:: ``25_precompiled_branches.py``

      Every next program of an adaptive experiment compiled ahead in worker processes and looked up by the check's outcome, against compiling on demand

      Source: :example:`25_precompiled_branches.py <25_precompiled_branches.py>`

      .. lang-only:: rust

         :example:`Rust source <rust/25_precompiled_branches.rs>` uses scoped
         threads to prepare all 135 controller programs, then checks the four
         drive populations against Python before readout.

   .. grid-item-card:: ``transmon/transmon_surface17_flux_cz_call.py``

      A flux CZ written as a kernel, kept in the calibrations of ``transmon_surface17`` and called by a name of its own, ``cz = system.gate("cz")``, beside a pulse written in place: the same schedule as the library's CZ, a kernel argument and a number the call names rebound by name, and a length rebound

      Source: :example:`transmon/transmon_surface17_flux_cz_call.py <transmon/transmon_surface17_flux_cz_call.py>`

   .. grid-item-card:: ``26_drift_following.py``

      Following a drifting qudit: a background process recompiles when the quantum system fingerprint changes, and the host swaps programs in between batches

      Source: :example:`Python <26_drift_following.py>`,
      :example:`Rust <rust/26_drift_following.rs>`

      .. lang-only:: rust

         The Rust worker sends compiled bytecode to the host over a channel.
         The example applies each completed calibration at the next batch
         boundary and checks that history against a Python replay.

   .. grid-item-card:: ``transmon/transmon_surface17_flux_cz.py``

      A flux CZ of one ``transmon_surface17`` pair as one calibration definition: a net-zero pulse on the data qubit's coupling line and a park on the auxiliary's, called by name from a shot; its phase corrections, its simulated error as a CZ, and a sweep of its named values with ``rebind``

      Source: :example:`transmon/transmon_surface17_flux_cz.py <transmon/transmon_surface17_flux_cz.py>`

.. lang-only:: python

   Examples 24 to 26 send pickled programs between processes started with
   ``spawn``.

Run feedback and error correction
---------------------------------

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators. Run first: ``08_readout_and_branching.py``.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ``08_readout_and_branching.py``

      Readout channels and measurement-conditioned branching

      Source: :example:`08_readout_and_branching.py <08_readout_and_branching.py>`

   .. grid-item-card:: ``08_readout_and_branching.rs``

      Compile IQ readout and feedback, then simulate active reset on the CPU.

      :example:`Rust source <rust/08_readout_and_branching.rs>`

   .. grid-item-card:: ``19_classical_calls.py``

      Classical calls at QPU runtime: real-time decoding with feed-forward, call slack and hidden latency

      Source: :example:`19_classical_calls.py <19_classical_calls.py>`

   .. grid-item-card:: ``19_classical_calls.rs``

      Decode with a timeout, track T1 within a shot, and emulate the decoder link in virtual time.

      :example:`Rust source <rust/19_classical_calls.rs>`

   .. grid-item-card:: ``transmon/transmon_surface17_surface_code_cycle.py``

      Timeline of one error correction cycle from the 17-qubit lattice and CZ schedule

      Source: :example:`transmon/transmon_surface17_surface_code_cycle.py <transmon/transmon_surface17_surface_code_cycle.py>`

   .. grid-item-card:: ``transmon/transmon_surface17_memory_gadgets.py``

      A distance-3 surface-code memory experiment as three pulse gadgets; the number of rounds is a parameter

      Source: :example:`transmon/transmon_surface17_memory_gadgets.py <transmon/transmon_surface17_memory_gadgets.py>`

   .. grid-item-card:: ``27_realtime_decoding.py``

      Real-time QEC decoding with a deadline and a fallback table: the syndrome extracted with cross-resonance pulses on a five-transmon chain, and a decoder configured in CUDA-Q QEC, called with CUDA-Q QEC's own functions

      Source: :example:`27_realtime_decoding.py <27_realtime_decoding.py>`

   .. grid-item-card:: ``27_realtime_decoding.rs``

      Extract a repetition-code syndrome, compare the deadline and fallback,
      and query the decoder through its wire protocol.

      :example:`Rust source <rust/27_realtime_decoding.rs>`

   .. grid-item-card:: ``28_t_state_injection.py``

      T-state preparation with the virtual-Z ``pulse.gates.T``, tomography, a herald on the controller repeated until it succeeds, and injection into a three-qubit repetition code with cross-resonance CNOTs on a custom chain

      Source: :example:`28_t_state_injection.py <28_t_state_injection.py>`

Describe a QPU
--------------

For people with a device of their own. Run first:
``23_define_a_qpu.py``, which is listed under "Bring up control
electronics" because the QPU it defines is the built-in chip with a
control system of two controllers.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: ``22_runtime_qudits.py``
      :columns: 12 12 8 8

      One compile for every qudit of a quantum system: the qudit is bound at each call, and a frequency the kernel needs, read from the quantum system on the host, is an ordinary float parameter

      Source: :example:`22_runtime_qudits.py <22_runtime_qudits.py>`

   .. grid-item-card:: ``31_pair_level_shift.py``
      :columns: 12 12 8 8

      Two transmons whose pair state with both in level 2 alone is shifted, ``ResidualZZ(..., levels=(2, 2))``, beside the usual residual ZZ: the phase of each pair state after an idle, against its closed form

      Source: :example:`31_pair_level_shift.py <31_pair_level_shift.py>`

See also ``23_define_a_qpu.py`` and
``transmon/transmon_surface17_multiplexed_readout.py`` under "Bring up
control electronics": they attach controllers and lines to a quantum
system, and the first saves the QPU as one system file.

.. _transmon-quantum-system-examples:

Simulation
----------

For people who run programs without control electronics. Run first:
``transmon/transmon_surface17_rabi.py``.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ``transmon/transmon_surface17_rabi.py``

      Rabi oscillation on the 17-qubit ``transmon_surface17`` quantum system, lowered to the operator (QOp) dialect the simulator consumes

      Source: :example:`transmon/transmon_surface17_rabi.py <transmon/transmon_surface17_rabi.py>`

   .. grid-item-card:: ``transmon/transmon_surface17_evolve_gpu.py``

      ``pulse.simulate(..., backend="gpu")`` on the 17-qubit ``transmon_surface17`` quantum system

      Source: :example:`transmon/transmon_surface17_evolve_gpu.py <transmon/transmon_surface17_evolve_gpu.py>`

   .. grid-item-card:: ``transmon/transmon_surface17_full_pipeline.py``

      Each stage of the native lowering: Pulse MLIR, QOp, and LLVM IR

      Source: :example:`transmon/transmon_surface17_full_pipeline.py <transmon/transmon_surface17_full_pipeline.py>`

   .. grid-item-card:: ``34_driven_oscillator_with_loss.py``

      A linear mode of many levels (``OscillatorModel``) driven on resonance while it loses photons: its photon number and level populations against the closed form, and how many levels it needs

      Source: :example:`34_driven_oscillator_with_loss.py <34_driven_oscillator_with_loss.py>`

   .. grid-item-card:: ``cat/storage_mode_displacement.py``

      A storage mode of 30 levels driven into a coherent state, and its photon number read out

      Source: :example:`cat/storage_mode_displacement.py <cat/storage_mode_displacement.py>`

   .. grid-item-card:: ``cat/storage_mode_loss.py``

      Single-photon loss keeps a coherent state pure and coherent

      Source: :example:`cat/storage_mode_loss.py <cat/storage_mode_loss.py>`

   .. grid-item-card:: ``cat/dispersive_shift.py``

      The dispersive shift of a mode by a transmon, against an exact diagonalization

      Source: :example:`cat/dispersive_shift.py <cat/dispersive_shift.py>`

   .. grid-item-card:: ``cat/photon_number_parity.py``

      The photon-number parity of even and odd cats read through an ancilla, and ``X`` as a phase change of the storage tone

      Source: :example:`cat/photon_number_parity.py <cat/photon_number_parity.py>`

   .. grid-item-card:: ``cat/stabilized_cat.py``

      A cat held by the pump and the buffer drive on the shipped ``cat_chain:1``, its code states, the same hold with the buffer left out, and ``pump_fill`` holding a waiting cat of ``cat_chain:2``

      Source: :example:`Python <cat/stabilized_cat.py>`,
      :example:`Rust <rust/cat/stabilized_cat.rs>` for the CPU holds, code-state projection,
      and independent-storage evolution with a hold placed in the idle interval.

      The Rust example reads idle intervals from a fixed, flat schedule and
      builds the pump and buffer drive for the selected interval. Its CPU
      replay uses the two storage modes' independent dynamics. General idle
      replacement, including arbitrary fills and control flow, is tracked
      separately in the Rust parity ledger.

   .. grid-item-card:: ``neutral_atom/transition_carriers.py``

      An atom of three levels, each transition driven on a carrier of its own: ``line.tone`` for 0-1, ``line.tones[(1, 2)]`` for 1-2, each against the two-level closed form

      Source: :example:`neutral_atom/transition_carriers.py <neutral_atom/transition_carriers.py>`

   .. grid-item-card:: ``neutral_atom/decay_per_transition.py``

      The Rydberg level's decay into both ground levels and each coherence's dephasing, stated transition by transition with ``t1_us`` and ``t2_star_us`` mappings, against closed forms

      Source: :example:`neutral_atom/decay_per_transition.py <neutral_atom/decay_per_transition.py>`

   .. grid-item-card:: ``neutral_atom/rydberg_blockade.py``

      Two atoms driven at once on their 1-2 tones, with and without ``ResidualZZ(..., levels=(2, 2))``: the blockade, against the exact evolution of three pair states

      Source: :example:`neutral_atom/rydberg_blockade.py <neutral_atom/rydberg_blockade.py>`

   .. grid-item-card:: ``neutral_atom/van_der_waals_blockade.py``

      Two atoms at sites under one global laser, simulated by ``NeutralAtomModel``: the blockade and the collective Rabi rate, against numpy

      Source: :example:`neutral_atom/van_der_waals_blockade.py <neutral_atom/van_der_waals_blockade.py>`

The four ``cat/`` examples are the parts of the cat-qubit target that run
today, a storage mode and its ancilla under ``OscillatorModel``; each
checks its results against closed forms or numpy, and
:doc:`targets/cat_qubits/tutorials/storage_mode` walks through them.
The four ``neutral_atom/`` examples here,
``neutral_atom/drive_line_slew.py`` and
``neutral_atom/control_electronics.py`` are the parts of the neutral-atom target
that run today; :doc:`targets/neutral_atoms/target` walks through them.
Each target's page lists its examples too: :doc:`targets/transmons/index`,
:doc:`targets/cat_qubits/index` and :doc:`targets/neutral_atoms/index`.

Examples in the other groups simulate too, each to check what its program
does: ``30_control_systems_compared.py``, ``01_single_qubit_rabi.py``,
``03_t1_t2_dissipator.py``, ``14_randomized_benchmarking.py``,
``20_adaptive_calibration.py``, ``21_calibration_protocol.py``,
``24_pipelined_calibration.py``, ``25_precompiled_branches.py``,
``26_drift_following.py``, ``08_readout_and_branching.py``,
``19_classical_calls.py``, ``27_realtime_decoding.py`` and
``28_t_state_injection.py``.

See also :doc:`simulation/index`.

.. _custom-passes:

Extend the compiler
-------------------

For people who read or change what the compiler does with a kernel. Run
first: ``09_compilation_pipeline.py``.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: ``09_compilation_pipeline.py``

      ``pulse.compile()`` and ``lower()`` walkthrough of the compiler stages

      Source: :example:`09_compilation_pipeline.py <09_compilation_pipeline.py>`

   .. grid-item-card:: ``10_scheduling_comparison.py``

      Side-by-side ASAP, ALAP, and RCP scheduling on a 4-qubit kernel

      Source: :example:`10_scheduling_comparison.py <10_scheduling_comparison.py>`

   .. grid-item-card:: ``18_per_kernel_schedules.py``

      Per-kernel ASAP and ALAP policies in a stabilizer cycle with dynamical decoupling, compared with one flat schedule

      Source: :example:`18_per_kernel_schedules.py <18_per_kernel_schedules.py>`

   .. grid-item-card:: ``12_error_detection.py``

      Kernels with mistakes and the compiler's errors: a waveform of no cycle, a negative wait, an amplitude that is not finite, a period shorter than its round, a program longer than its controller runs

      Source: :example:`12_error_detection.py <12_error_detection.py>`

   .. grid-item-card:: ``custom_passes/python_pass.py``

      Check a schedule against a concurrent-drive limit

      Source: :example:`Python <custom_passes/python_pass.py>`,
      :example:`Rust <rust/custom_passes/python_pass.rs>`

   .. grid-item-card:: ``custom_passes/cpp/DriveCount.cpp``

      An MLIR pass plugin loaded with ``cudaq-pulse-opt --load-pass-plugin``

      Source: :example:`custom_passes/cpp/DriveCount.cpp <custom_passes/cpp/DriveCount.cpp>`

See also :doc:`user_guide/custom_passes`.

.. _examples-challenges:

Challenges
----------

For anyone who wants to practice on a problem with a score. The
`challenges/ folder <https://github.com/NVIDIA/cudaq-pulse/tree/main/challenges>`_
has starter problems you can solve and score locally:

- **Find the pi pulse:** Halve the length of a calibrated X pulse.
- **Mystery qubit:** Measure the T1 of a qubit from shots alone.
- **Benchmark it yourself:** Find a pulse's error by randomized benchmarking.
- **Schedule golf:** Make a five-qubit program finish sooner without changing what it does.
- **Fix the kernel:** Find the five mistakes in a kernel, by what it plays.
- **Reset one qubit:** Bring a qubit in an unknown state to its ground state, in time.

Every verified entry is listed on :doc:`challenge_results`.
