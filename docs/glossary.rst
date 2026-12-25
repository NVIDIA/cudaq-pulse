..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Glossary
========

.. meta::
   :description: Glossary of CUDA-Q Pulse terms: kernels, lines, tones, readouts, control systems, calibrations and the other words the docs use with a precise meaning.

Words that have a specific meaning in CUDA-Q Pulse, and the pages that explain
them in full.

.. glossary::

   ancilla
      A helper qudit that is measured to learn something about another
      qudit without measuring that one directly, such as a two-level qudit
      that reads an oscillator's photon-number parity.

   buffer
      A lossy mode coupled to a cat qubit's storage mode, which takes pairs
      of storage photons and loses them. No coupling of the library
      exchanges photons in pairs today; see :doc:`status`.

   calibration
      The pulses a quantum system is tuned for on each qudit and coupling
      (its gate calibrations, named by ``pulse.gates``), or a
      ``Calibration`` holding fitted circuit, coupling, pulse and readout
      values with their provenance alongside the quantum system. See
      :doc:`user_guide/quantum_systems`.

   calibration database
      A device's gates kept as Pulse MLIR definitions in the
      ``"calibrations"`` block of its system file
      (``QuantumSystem.mlir_definitions``), which a module loaded with
      ``pulse.load`` calls by name. See
      :doc:`architecture/calibration_database`.

   cat qubit
      A qubit held in a storage mode as two coherent states of opposite
      phase, kept there by two-photon exchange with a buffer: its bit flips
      fall exponentially with its photon number. :doc:`status` says which
      part of it is simulated today.

   clock cycle
      One period of the quantum system's program clock (``clock_ghz``, 2 GHz
      by default, or 0.5 ns per cycle). A bare ``int`` duration counts clock
      cycles, and a scheduled program gives every event's start, duration
      and end in whole cycles from 0 at the start of the program. See
      :doc:`user_guide/conventions` and :doc:`user_guide/kernels`.

   coherent state
      The state a resonant drive makes from an oscillator's vacuum: its
      photon number follows a Poisson distribution, and single-photon loss
      keeps it a coherent state of falling amplitude.

   control system
      The controllers that play a quantum system, their wiring and the
      classical links beside them (``ControlSystem``). Compiling for a
      control system checks the program against its controllers'
      capabilities and limits, and schedules across its links and drive or
      readout lanes. See :doc:`user_guide/control_systems` and
      :doc:`user_guide/compilation`.

   controller
      An instrument that plays pulses and reads out qudits on the lines
      wired to it. ``Controller`` states what one controller can play in its
      own clock cycles (its clock, timestep, sample rate, waveform memory,
      feedback latency and instruction limits), and a controller backend
      lowers a scheduled program to the controller's instructions. See
      :doc:`user_guide/control_systems` and :doc:`user_guide/writing_backends`.

   copy (of a function a call runs)
      The function a ``pulse.call`` runs, made again where its own
      schedule cannot run: scheduled again under a control system's limits
      on drives or readouts at once (``@cx.2fddadb8.limit1.1``), on
      controllers whose starts are not known exactly
      (``@mz2.limit2.1.spread0.2.0``) or for lines on a coarser grid
      (``@late.5c90b2c8.grid4``), or with its operations on lines with a
      delay moved that delay later (``@x.delay3.3``). Each line keeps its
      operations in the function's order, and the function itself stays
      as written. See :doc:`architecture/calibration_database`.

   definition
      One gate of a calibration database: a scheduled function of the
      qudits it plays on and of the numbers it reads, kept as Pulse MLIR
      text under its name. A call of it runs the function
      ``pulse::makeCallee`` makes of it, named after it and a digest
      (``@x.1d093cdc``). See :doc:`user_guide/calibrations`.

   dispersive shift
      The change of a mode's frequency with the level of another qudit
      coupled to it far from resonance. Through it an ancilla reads a
      mode's photon number. See :doc:`simulation/index`.

   kernel
      A Python function decorated with ``@pulse.kernel`` that expresses a
      pulse-level quantum program. Its bytecode is traced into an
      intermediate representation and compiled to MLIR when called or passed
      to ``pulse.compile(kernel)``. See :doc:`user_guide/kernels` and
      :doc:`user_guide/compilation`.

   line
      A channel that pulses and waits play on in sequence and that
      ``sync(line1, line2)`` aligns in time with other lines, of one of
      four kinds: a qudit's drive channel (``get_drive_line(qudit)``) or
      readout channel (``get_readout_line(qudit)``); a coupling line of a
      control of the quantum system (``get_coupling_line(*qudits)``), which
      drives a real, baseband waveform and has no tone; or a move line of
      the control system (``get_move_line(line=...)``), which carries
      qudits between sites with ``move``. See :doc:`user_guide/operations`
      and :doc:`user_guide/kernels` for drive, readout and coupling lines,
      and :doc:`api/ops` for ``get_move_line`` and ``move``.

   linear mode
      An oscillator whose levels are evenly spaced, such as a resonator or
      a storage mode: an ``OscillatorModel`` qudit that gives no
      ``anharmonicity_hz``. See :ref:`oscillator-model`.

   lower
      To compile and schedule a kernel for one call's arguments without
      running it (``kernel.lower(*args)`` or ``compiled.lower(*args)``),
      returning a ``ScheduledKernel`` with its scheduled events, MLIR and
      controller export. See :doc:`user_guide/compilation`.

   photon number
      The level of an oscillator, counting its quanta (n = a^dagger a). A
      readout of an oscillator measures it, one outcome per level.

   photon-number parity
      Whether an oscillator's photon number is even or odd. A two-level
      ancilla with a residual ZZ to the oscillator reads it; see
      :doc:`simulation/index`.

   quantum system
      The calibrated physics of a machine (qudit frequencies and
      anharmonicities, couplings, residual ZZ, T1/T2, the pulses its gates
      are calibrated for, and the pulse clock) together with a layout that
      maps the qudit numbering a program uses to its physical carriers. See
      :doc:`user_guide/quantum_systems`.

   qudit
      A quantum information carrier of two or more levels in a quantum
      system, described physically by ``PhysicalQudit`` (its frequency,
      anharmonicity, coherence times, drive and readout) and passed to
      kernels as a ``Qudit`` handle (``qs.qudits[i]``). See
      :doc:`user_guide/quantum_systems` and :doc:`user_guide/kernels`.

   register
      An ordered sequence of qudit handles from one quantum system
      (``Register``, such as ``qs.qudits[0:4]`` or a kernel's ``*qudits``
      parameter) that a kernel indexes, slices and iterates like a list.
      See :doc:`user_guide/kernels` and :doc:`user_guide/quantum_systems`.

   schedule
      The placement of a kernel's drives, readouts and waits in clock
      cycles across its lines (``ScheduledKernel.schedule``), or the policy
      (``"asap"``, ``"alap"``, ``"rcp"`` or ``"alap_rcp"``) that chooses
      when each operation starts. See :doc:`user_guide/compilation`.

   single-photon loss
      The loss of one photon at a time from an oscillator, at the rate 1 / T1
      that its qudit's ``t1_us`` gives. See :ref:`oscillator-model`.

   storage mode
      The long-lived linear mode of many levels that holds a cat qubit's
      state.

   timestep
      The shortest time, in program clock cycles, at whose multiples a
      line's controller can start and end operations: the fewest whole
      program cycles that are a whole number of the controller's steps
      (``cycles_per_timestep``) and of its samples.
      ``pulse.round_duration(line, duration)`` rounds a duration to whole
      timesteps of a line. See :doc:`user_guide/control_systems` and
      :doc:`user_guide/kernels`.

   tone
      A frequency and phase channel on a line that targets a qudit
      transition: ``line.tone`` for the default transition (0-1 unless the
      quantum system's model says otherwise), or
      ``line.tones[(lower, upper)]`` for another transition such as
      ``(1, 2)``. Phase and frequency operations (``shift_phase``,
      ``set_phase``, ``shift_frequency``, ``set_frequency``) act on a tone.
      See :doc:`user_guide/operations` and :doc:`user_guide/conventions`.

   tone state
      A tone's frequency and phase at a point in a program. Every shot starts
      each tone at its own frequency with phase 0, and a tone change
      (``shift_phase``, ``set_phase``, ``shift_frequency`` or
      ``set_frequency``) takes no time and plays no pulse:
      ``shift_phase(tone, phase)`` turns the axis of the later pulses on that
      tone, which is a virtual Z rotation. See :doc:`user_guide/conventions`,
      :doc:`user_guide/operations` and :doc:`user_guide/backend_program`.

   truncation
   cut-off
      The highest level of a qudit that a simulation keeps, set by its
      levels. An oscillator has no highest level, so its levels must hold
      every photon number a program reaches; see "An Oscillator of Many
      Levels" in :doc:`simulation/index`.

   two-photon exchange
      A coupling that turns two photons of one mode into one photon of
      another and back, as between a cat qubit's storage mode and its
      buffer.

   two-photon loss
      The loss of photons from a mode in pairs, which two-photon exchange
      with a lossy buffer gives the storage mode. It leaves the two
      coherent states of a cat qubit in place.
