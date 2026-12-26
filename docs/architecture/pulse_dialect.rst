..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Pulse Dialect
=================

.. meta::
   :description: The pulse MLIR dialect: qudits, lines, tones, waveforms, drives, readouts and timing of a scheduled program, and how its operations work together.

The ``pulse`` dialect is the program a kernel compiles to: the qudits it
plays on, the lines that reach them, the tones played on those lines, the
waveforms, readouts and the timing between them. A control system is
checked against it, a controller backend is handed it, and the simulation
lowers it through ``qop`` and ``cudm`` (:doc:`simulation_dialects`). This
page says how its operations work together; :doc:`dialects/pulse` lists
each one, generated from ``core/mlir/include/cudaq-pulse/Dialect/Pulse/``.

.. toctree::
   :maxdepth: 1

   dialects/pulse

A scheduled program
-------------------

One shot: a gate that a calibration definition made, called on qudit 0's
drive line, then a readout. This is what ``pulse-schedule-asap`` writes for
it, the callee first:

.. code-block:: mlir

   module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>} {
     func.func private @x.1d093cdc(%amp: f64, %d: !pulse.drive_line, %t: !pulse.tone)
         -> (!pulse.drive_line, !pulse.tone)
         attributes {pulse.length_cycles = 40 : i64,
                     pulse.schedule_state = #pulse.schedule_state<timed>} {
       %n = arith.constant 40 : i64
       %zero = arith.constant 0.0 : f64
       %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
       %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
           : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
       return %d1, %t1 : !pulse.drive_line, !pulse.tone
     }
     func.func @shot(%amp: f64) -> !pulse.measurement
         attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
       %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
       %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
       %d1, %t1 = pulse.call @x.1d093cdc(%amp, %d0, %t0)
           <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
           : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
       %d2, %r1 = pulse.sync %d1, %r0
           : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
       %n = arith.constant 64 : i64
       %a = arith.constant 0.1 : f64
       %z = arith.constant 0.0 : f64
       %ro = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
       %r2, %u1, %m = pulse.readout %r1, %ro, %u0, iq
           <{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
           : !pulse.readout_line, !pulse.waveform, !pulse.tone
           -> !pulse.readout_line, !pulse.tone, !pulse.measurement
       return %m : !pulse.measurement
     }
   }

Each line value is used once: ``%d0`` by the call, ``%d1`` by the sync, so
the readout can only follow the gate. The call and the readout state where
they start and how long they last, in cycles of the 2 GHz program clock of
``pulse.control_system``, and both functions are ``timed``.
``pulse-expand-calls`` then writes the call out as the callee's drive at
cycle 0, which is what a backend reads (:doc:`../user_guide/backend_program`).

Values
------

=====================================  =====================================================
type                                   what it is
=====================================  =====================================================
``!pulse.qudit``                       a qudit of the quantum system, by its index
``!pulse.drive_line``                  a qudit's drive channel; linear
``!pulse.readout_line``                a qudit's readout channel; linear
``!pulse.coupling_line``               the control of one qudit's tuning or of the coupling
                                       of several qudits, played at baseband; linear
``!pulse.move_line``                   a line that carries qudits between sites; linear
``!pulse.tone``                        a carrier and its tone state; linear
``!pulse.waveform``                    an envelope; an ordinary value
``!pulse.measurement``                 the level a readout observed
``!pulse.duration``                    a length of time in clock cycles
``!pulse.timepoint``                   the time a line has reached
``!pulse.iq_data``                     one demodulated IQ point
=====================================  =====================================================

A linear value is produced once and used once: each operation that plays
on a line or a tone returns its next value, which the next operation on it
takes. ``pulse-verify`` checks that, so the order of the operations on a
line and on a tone is the order of the IR, whatever order the operations of
different lines are written in. Loops and branches carry lines and tones as
their ``iter_args`` and ``scf.yield`` operands.

Coupling lines and move lines are types and operations that a context
registers only for a program that holds them, so a program without them is
read and compiled in contexts that do not know them. Their module says so,
with the unit attribute ``pulse.coupling_lines`` or ``pulse.moves``; the
verifiers of ``pulse.get_coupling_line``, ``pulse.drive_baseband`` and
``pulse.get_move_line`` refuse them in a module without it. They are written
by hand in C++, not generated, so the generated page lists their operations
but not their types; this table is their reference.

Module attributes
-----------------

A module describes the quantum system it plays on in
``pulse.quantum_system``, lists indexed by qudit, every field optional:

.. code-block:: mlir

   module attributes {pulse.quantum_system = #pulse.quantum_system<
       qudit_frequency_hz = [5.0e+09, 5.1e+09], level_counts = [3, 3],
       anharmonicity_hz = [-2.0e+08, -2.1e+08], t1_ns = [5.0e+04, 4.0e+04],
       t2_ns = [3.0e+04, 2.5e+04], drive_scale_rad_per_ns = [1.0, 1.0],
       static_terms = [#pulse.static_term<zz, qudits = [0, 1], rate_hz = 4.5e+04>]>} {
   }

A compiled module gives ``qudit_frequency_hz``, the frequencies it is
compiled for. ``pulse.simulate`` gives the whole simulated system, whose
frequencies are the qudits' own: on a system other than the one compiled
for, or one whose parameters drift, they differ from the tones the program
plays, and the simulation sees the detuning. ``pulse-to-qop`` puts a qudit
the attribute gives no frequency for at its drive line's tone. The
simulation choices stay attributes of their own: ``pulse.modes`` (the
qudits simulated), ``pulse.thermal_populations``, ``pulse.coupling_pairs``
and ``pulse.coupling_strength_hz``.

A module describes the control system it plays on in
``pulse.control_system``: the program clock, as its period in femtoseconds,
an exact fraction (``clock_period_fs = 1250000/3`` is 2.4 GHz, ``500000`` is
2 GHz); its lines (``#pulse.line``: ``drive`` or ``readout``, the qudits it
reaches, the most tones it plays at once, its delay in program cycles and
the index of its controller); and its controllers (``#pulse.controller``:
the program cycles between the instants it can start an operation,
``grid_cycles``; its own cycles per program cycle, ``clock_ratio``, and in
its own cycles its ``feedback_latency_cycles``, its ``peer_latency_cycles``
(one value for every other controller, or by controller index,
``{1 = 10}``) and its ``start_uncertainty_cycles``, from which the scheduler
derives how long an outcome takes to reach each controller and how far
apart two controllers' starts may be; whether its tones keep their tone
state between shots and whether it blocks on calls; and the longest the
program may be, ``max_duration_cycles``):

.. code-block:: mlir

   module attributes {pulse.control_system = #pulse.control_system<
       clock_period_fs = 500000,
       lines = [#pulse.line<drive, qudits = [0], delay_cycles = 3>,
                #pulse.line<readout, qudits = [0, 1, 2, 3], max_concurrent_tones = 4,
                            controller = 1>],
       controllers = [
         #pulse.controller<feedback_latency_cycles = 40, peer_latency_cycles = {1 = 12},
                           start_uncertainty_cycles = 2>,
         #pulse.controller<grid_cycles = 2, clock_ratio = 1/2, start_uncertainty_cycles = 2,
                           blocks_on_calls>]>} {
   }

Fields at their default are left out: a compiled module without a controller
has only its clock. A line the attribute does not list has no delay and, with
one controller, is that controller's; with several, such as the line of a
qudit a call binds at run time, it may be on any of them and moves on every
one's grid.

Timing and the schedule state
-----------------------------

Durations are in cycles of the program clock. Scheduling records each
timed op's ``start_cycles`` and ``duration_cycles`` (and ``period_cycles`` in
loops, one per enclosing ``scf.for``, outermost first) as integers in the
op's properties, printed in a ``<{...}>`` dictionary before its other
attributes. The timed ops are ``pulse.drive``, ``pulse.drive_baseband``,
``pulse.readout``, ``pulse.wait``, ``pulse.move``, the four changes of a
tone's state, ``pulse.schedule_block``, ``pulse.call``, ``pulse.leave_if``,
``classical.submit``, ``classical.wait`` and ``simulation.expectation``. A
``pulse.sync`` has no time of its own: it moves the lines it takes to the
latest of their times.

A function's ``pulse.schedule_state`` says how far it is scheduled:

- without one it is ``unscheduled``: its timed ops may carry a start or a
  length, or not;
- ``#pulse.schedule_state<timed>`` once every timed op that runs has its
  start and length (``pulse-verify`` checks);
- ``#pulse.schedule_state<placed>`` once each line's calibrated delay is
  applied to its ops' starts as well.

Scheduling writes ``placed`` when a line delay moves some op, ``timed``
otherwise. Passes that change lengths or the order of ops on a line, such as
``pulse-merge-waits``, take only an unscheduled function.

.. code-block:: mlir

   func.func @idle() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
     %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
     %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
     %c = arith.constant 20 : i64
     %idle = pulse.duration_from_int %c : (i64) -> !pulse.duration
     %d1 = pulse.wait %d0, %idle <{duration_cycles = 20 : i64, start_cycles = 0 : i64}>
         : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
     return
   }

.. _pulse-dialect-tone-state:

Tone state
----------

A tone holds its tone state: a carrier frequency and a phase, threaded from
op to op like a line.

- A change of the tone state (``pulse.shift_phase``, ``pulse.set_phase``,
  ``pulse.shift_frequency``, ``pulse.set_frequency``) takes no time and
  takes effect at the next pulse played on the tone. A change after the
  last pulse on a tone plays nothing; the controller export still lists it
  as an update of the tone.
- A wait does not advance a tone's phase, unlike OpenPulse, where a delay
  advances it. The carrier runs on through the wait: a tone off its
  qudit's frequency by a detuning is that detuning times the elapsed time
  further round, seen from the qudit, whether the time passed in a wait or
  in pulses. A change is made where the program reaches it on its tone's
  line, after the waits before it there: ``pulse.shift_frequency`` by
  ``+d`` before a wait of ``T`` and by ``-d`` after it leave the tone's
  phase ``2 pi d T`` further on, as a pulse of that length in place of the
  wait would.
- A change whose value is the answer of a classical call, or computed
  from an outcome, or that stands in an arm of a branch on an outcome or
  an answer, is made once that value is in, and holds there the line
  that next drives the tone (its own line, another line that drives it,
  or the line that drives a tone of its own; its own line where nothing
  drives it after the change): what follows it on that line starts no
  earlier. A wait written after it is a settling time from the
  change.
- In a loop kept as a loop, such a change is made in each round once its
  value is in and no later than the next pulse on its line, as in the
  loop written out. When the value comes in before the drives on its
  line end in some rounds and after them in others, no single start and period places
  the change, so the schedule passes reshape the loop. A loop in which the
  two cross at one round is split there into two loops, each of which
  places the change at one start and period. Where they cross at a
  different round in each round of an outer loop, the inner loop is
  written out if it has at most 1024 rounds, as is a loop whose drives'
  end in a round comes from the loop around it. At most 4096 rounds are
  written out this way in all. A
  loop that neither shapes within that, or whose round count is known
  only at run time, is refused at the line of the change.
- A tone's state carries through ``pulse.sync``: a change made before a
  sync applies to the next pulse on the tone after it, however long the
  sync holds the line.
- ``pulse.readout`` plays its pulse and gives a measurement (the level
  ``pulse.is_set`` and ``pulse.outcome`` read); ``pulse.iq_acquire`` gives
  the raw IQ point instead. Both return their line and tone, so a change of
  the tone before either applies to it. Only ``pulse.readout`` is
  scheduled: the scheduler gives ``pulse.iq_acquire`` no start or duration,
  and the controller export has no event for it; ``pulse.load`` refuses a
  function that holds one.

``test/Conversion/pulse-to-qop-frames.mlir`` and
``test/Dialect/Pulse/readout_iq_acquire.mlir`` show each rule, and
``tests/test_frame_semantics.py`` reads them back from the export.

.. code-block:: mlir

   %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
   %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
   %n = arith.constant 40 : i64
   %a = arith.constant 0.5 : f64
   %z = arith.constant 0.0 : f64
   %x = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
   // A virtual Z: the drive after it turns about an axis 90 degrees away.
   %half_pi = arith.constant 1.5707963267948966 : f64
   %t1 = pulse.shift_phase %t0, %half_pi : !pulse.tone, f64 -> !pulse.tone
   %d1, %t2 = pulse.drive %d0, %x, %t1
       : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone

Measurements and feedback
-------------------------

``pulse.readout`` gives a ``!pulse.measurement``, available at the end of
the readout and, on a controller with a feedback latency, that many cycles
later. ``pulse.is_set`` reads whether it observed a nonzero level and
``pulse.outcome`` which level; feedback is an ``scf.if`` on either, with the
lines and tones each arm advances passed through ``scf.yield``, and an op
conditioned on a measurement starts after it is available (``pulse-verify``
checks). The entry of ``pulse.is_set`` has a whole example. Readouts are
numbered in the kernel's order, ``pulse.readout_number``, and a readout that
scheduling copies out of a loop keeps its number and gets
``pulse.readout_iteration``. ``pulse.leave_if`` leaves an ``scf.for`` early on
a flag; the schedule passes, ``pulse-simplify-control-flow``,
``pulse-verify``, the lowering to the simulator and ``load()`` refuse it by
name until they take it.

Calls, schedule blocks and calibration definitions
--------------------------------------------------

Two operations keep a group of operations together in time.
``pulse.schedule_block`` holds its body, scheduled on its own with its own
policy and placed at one start; scheduling inlines it, so later passes see
flat IR. ``pulse.call`` runs a function of the module that has a schedule of
its own, ``pulse.length_cycles`` long, at one start; each timed op of the
callee keeps its start relative to the call's. Both take the drive, readout
and move lines, tones and measurements that cross into them as operands, and
return those that leave.

A device's gates are kept as calls' callees. The ``"calibrations"`` block of
a system file (:doc:`../user_guide/calibrations`) holds each gate as the text
of a module of one function of the qudits it plays on and the numbers it
reads, scheduled on its own:

.. code-block:: mlir

   module {
     func.func @x(%amp: f64, %q: !pulse.qudit)
         attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
       %n = arith.constant 40 : i64
       %zero = arith.constant 0.0 : f64
       %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
       %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
           : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
       return
     }
   }

A call passes lines and tones, not qudits. ``pulse::makeCallee`` makes the
function a call runs of a definition: the same operations, taking the
definition's numbers in their order and then, for each qudit, the lines
and tones the definition gets from it (a definition that reads a qudit out
takes its drive line too, and syncs it with the readout line before the
first readout); returning the last version of each line and tone, then the
measurements; recording its length; and named after the definition and a
digest of the function. The definition above becomes ``@x.1d093cdc``, the callee of the
scheduled program at the top of this page. ``pulse-make-callees`` does the
same for each private function of a module that takes a qudit.

``pulse.load`` is where a program meets the definitions. It takes a module
as text, whose calls name gates (``pulse.call @x(%amp, %d0, %t0)``) that the
module does not hold or only declares. Before it reads the module it makes
the function of each such call from the quantum system's definition of that
name, adds it to the module once, and renames the call to it. A module like
that does not verify on its own, since the verifier of ``pulse.call`` needs
the callee's body: ``cudaq-pulse-opt`` refuses it, and only ``pulse.load``,
which adds the functions first, reads it. With ``schedule=`` it then
schedules the entry, placing
each call by the callee's own schedule, line by line, and running a copy of
a callee where the control system's limits, grids or line delays need one;
it writes the calls out, as ``pulse-expand-calls`` does, and returns the
program ``kernel.lower(...)`` returns for a compiled kernel.
``pulse.compile`` reads no definition: a kernel's gates come from the
quantum system's calibrations in Python and are written in place.

:doc:`calibration_database` follows a definition through the schedule
passes, with the names of the copies. The tutorials build a device's gates
step by step: :doc:`../tutorials/calibration_database`,
:doc:`../tutorials/calibration_database_qudits`,
:doc:`../tutorials/calibration_database_readouts` and
:doc:`../tutorials/calibration_database_limits`.

Operations
----------

:doc:`dialects/pulse` has an entry and an example for each of these.

- Qudits and lines: ``pulse.qudit_alloc``, ``pulse.get_drive_line`` (one
  qudit's, or a broadcast line of several), ``pulse.get_readout_line``,
  ``pulse.get_coupling_line``, ``pulse.get_move_line``.
- Tones: ``pulse.tone``, and the changes of its state ``pulse.shift_phase``,
  ``pulse.set_phase``, ``pulse.shift_frequency``, ``pulse.set_frequency``.
- Waveforms: ``pulse.square``, ``pulse.gaussian``, ``pulse.gaussian_square``,
  ``pulse.drag``, ``pulse.cosine``, ``pulse.tanh_ramp``, ``pulse.custom``,
  ``pulse.custom_samples``, the element-wise ``pulse.add``,
  ``pulse.sub``, ``pulse.mul``, ``pulse.scale`` (by a real factor, or a
  complex one made with MLIR's ``complex.create`` or ``complex.constant``)
  and ``pulse.neg``, and ``pulse.derivative``, the exact time derivative
  of an analytic waveform: with a complex scale, the DRAG pulse
  ``w + i beta dw/dt`` of any shape.
- Playing: ``pulse.drive`` (on a drive line, or on a coupling line at its
  own tone, a ``pulse.tone`` marked ``pulse.coupling_tone``),
  ``pulse.drive_baseband`` (a waveform on a coupling line, with no tone),
  ``pulse.readout``, ``pulse.probe`` (a probe pulse on a readout line that
  acquisition windows anchor to), ``pulse.move``.
- Timing: ``pulse.wait``, ``pulse.sync``, ``pulse.get_current_time``,
  ``pulse.timepoint_to_int``, ``pulse.timepoint_subtract``,
  ``pulse.duration_from_int``, ``pulse.duration_to_int``.
- Measurements: ``pulse.readout`` makes one over its own pulse;
  ``pulse.acquire`` makes one over a window of a ``pulse.probe``'s signal,
  ``offset`` cycles from the probe's start (negative: before it) and as long
  as its weights, discriminated by one row ``(a, b, c)`` per level. A
  window sits on no line: windows may overlap one another, the probe, and
  what the line plays next. Either measurement completes at its window's
  end, and an op conditioned on it starts after that and the controller's
  feedback latency; a shot lasts past the last window by the controller's
  ``acquisition_stop_dead_cycles``. ``pulse.is_set`` and ``pulse.outcome``
  read a measurement, and feedback branches on them with ``scf.if``;
  ``pulse.leave_if`` leaves a loop. The controller export does not carry a
  program that acquires: a backend reads it with
  ``ScheduledKernel.detail()``.
- Structure: ``pulse.schedule_block`` and its ``pulse.yield``, and
  ``pulse.call``.
- IQ points: ``pulse.iq_acquire``, ``pulse.extract_iq``, ``pulse.create_iq``,
  ``pulse.iq_magnitude``, ``pulse.iq_phase``.

Passes
------

:doc:`mlir_passes` describes each pass. On the dialect:

- ``pulse.compile`` builds the module from the kernel's trace, then runs
  ``pulse-lower-selects`` where the program needs it and the passes of
  ``passes=``: ``pulse-verify``, ``pulse-fold-constants``,
  ``pulse-remove-unused``, ``pulse-merge-waits``,
  ``pulse-simplify-control-flow``, ``pulse-fold-phases``,
  ``pulse-fuse-pulses`` and ``pulse-hoist-loop-invariants``, each of which
  takes the dialect and leaves it;
- ``pulse-schedule-asap``, ``pulse-schedule-alap`` and ``pulse-schedule-rcp``
  write the start and length of each timed op and the function's schedule
  state, inline schedule blocks and place calls;
- ``pulse-make-callees`` and ``pulse-expand-calls`` make the functions calls
  run, and write placed calls out;
- ``pulse-to-qop`` reads a scheduled module and writes ``qop``.

Attributes the passes write and read
------------------------------------

Besides the module attributes above, a printed program can hold these
attributes, which the passes write and read by name:

- on a module: ``pulse.coupling_lines`` and ``pulse.moves``, which say it
  holds coupling or move lines;
- on a function: ``pulse.schedule_state``; ``pulse.length_cycles``, the
  length of a callee; on a copy the schedule passes made,
  ``pulse.scheduled_from`` and ``pulse.lane_limits``, ``pulse.line_grids``,
  ``pulse.line_spreads`` or ``pulse.line_delays``
  (:doc:`calibration_database`); ``pulse.selected_values``, which
  ``pulse-lower-selects`` writes;
- on an op: ``pulse.readout_number`` and ``pulse.readout_iteration`` on a
  readout; ``pulse.variable_wait``, ``pulse.min_cycles`` and
  ``pulse.max_cycles`` on a wait of run-time length; ``pulse.transition`` and
  ``pulse.coupling_tone`` on a tone; ``pulse.written`` on an op that idle
  replacement wrote into a window.
