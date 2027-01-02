..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

MLIR Passes
===========

.. meta::
   :description: The C++ MLIR passes of CUDA-Q Pulse: optimizations, checks and schedules on the Pulse-dialect module, each runnable on its own with cudaq-pulse-opt.

CUDA-Q Pulse implements its optimizations, checks and schedules as C++ MLIR
passes on the in-memory ``mlir::ModuleOp``. Each is registered under the
name below, so ``cudaq-pulse-opt`` runs it on its own:

.. code-block:: bash

   cudaq-pulse-opt --pulse-fold-constants --pulse-fold-phases kernel.mlir
   cudaq-pulse-opt '--pulse-schedule-rcp=max-drives=2 alap=true' kernel.mlir

``pulse.compile`` runs the passes of ``passes=``, members of
:class:`cudaq_pulse.Pass` or their names, in the order given, then the
schedule of its policy. Each member is one pass:

=============================  =================================
``Pass`` member                Pass
=============================  =================================
``VERIFY``                     ``pulse-verify``
``FOLD_CONSTANTS``             ``pulse-fold-constants``
``REMOVE_UNUSED``              ``pulse-remove-unused``
``MERGE_WAITS``                ``pulse-merge-waits``
``SIMPLIFY_CONTROL_FLOW``      ``pulse-simplify-control-flow``
``FOLD_PHASES``                ``pulse-fold-phases``
``FUSE_PULSES``                ``pulse-fuse-pulses``
``HOIST_LOOP_INVARIANTS``      ``pulse-hoist-loop-invariants``
=============================  =================================

The default, ``DEFAULT_PASSES``, is ``VERIFY``, ``FOLD_CONSTANTS``,
``REMOVE_UNUSED``, ``FOLD_PHASES`` and ``FUSE_PULSES``.

Idle replacement (:ref:`idle replacement <idle-replacement>`) is no pass
of ``cudaq-pulse-opt``: the idle windows exist only once the program is
scheduled, and what replaces them is a kernel, traced like any other.
``compiled.replace_idle(rule)`` compiles the program, reads its schedule,
traces the kernel again with the fills written at the statements around
each gap, and compiles that. To read the schedule per traced operation, its
trace writes the number of each drive, readout, wait, sync and frame change
into the packed buffer right after the operation (a site record, which a
trace without idle replacement never writes), and the module is built with
each number as the operation's location, which no pass reads and the
printed module does not show; the numbered program compiles as the program
without numbers. An operation written into a window also carries the
attribute ``pulse.written`` until the numbers are removed:
``pulse-merge-waits`` does not merge a written wait and
``pulse-fuse-pulses`` does not fuse a written drive with one of the
kernel's (two written drives fuse into a written one), so the kernel's
operations stay the ones the two schedules are compared by.

Optimization passes
-------------------

All but ``pulse-verify`` and ``pulse-hoist-loop-invariants`` are pattern
passes: each is one greedy rewrite of a function. Pattern passes in a row in
``passes=`` run as a single rewrite with all their patterns, to the point
where none applies, so splitting the work into passes costs no extra walk of
the module. A greedy rewrite removes the operations whose results nothing
uses as it goes, so each pattern pass also removes those its rewrites leave
unused.

pulse-fold-constants
   Applies the folders of the ops (a frame change by zero, a scale by one, a
   double negation, constant arithmetic) and merges equal constants.

pulse-remove-unused
   Removes operations whose results nothing uses, unreachable blocks and
   unused block arguments.

pulse-merge-waits
   Merges waits in a row on one line, each of a constant length and neither
   variable, into one. It takes only an unscheduled function (no
   ``pulse.schedule_state``): a merged wait would leave the schedule's times
   behind.

pulse-simplify-control-flow
   Removes a ``pulse.sync`` of one line and a sync of the lines another sync
   just produced; inlines a ``pulse.schedule_block`` with no drives, readouts
   or waits; branches on ``pulse.is_set``; and inlines or removes ``scf.for``
   loops that run once or never.

pulse-fold-phases
   Folds a ``pulse.shift_phase`` by a constant into the ``frame_phase_offset``
   of the drive that follows on its tone, after moving it past an
   ``scf.if`` whose arms both pass it through unchanged, into a schedule
   block that takes the tone next, or out of the end of a block. A frame
   rotation then costs no operation of its own.

pulse-fuse-pulses
   Merges two drives in a row on one line and tone, whose waveforms are
   square pulses of the same amplitude and of constant durations, with the
   same phase offset and no frame change folded into the second, into one
   drive of the summed duration. A wait for an answer or for a blocking
   classical call between them keeps them apart.

pulse-fuse-rounds
   ``pulse-fuse-pulses``, and also fuses the drives of an unscheduled
   ``scf.for`` with constant bounds as its rounds written out fuse, where
   two of them meet closer than a controller allows. Its option
   ``spacing`` holds, per controller, the one distance in cycles it takes
   below its least spacing (-1 for none) and that least spacing; without it
   no loop changes. Compile runs this pass, after ``pulse-fuse-pulses``,
   only for a program that keeps a loop and that the controller check
   refuses for two operations of a line too close together, placed by the
   limits or not; a program the controller takes keeps its loops as they
   are.

   Where the drive before the loop meets the first drive of the first
   round, that round is written out before the loop; where the drive after
   the loop meets the last drive of the last round, that round is written
   out after it. Where the last drive of a round on a line meets the first
   drive of the next round, the loop is turned: the first round up to that
   first drive stands before the loop, each round in the loop runs from
   after it to the same drive of the next round, where the two fuse, and
   the rest of the last round stands after the loop. A round that drives a
   line once and does nothing else on it or its tone gives, over all
   rounds, one drive before the loop, which no longer carries the line,
   where that drive lasts at most 2**20 cycles. The drive before the loop
   also meets the first drive of a loop that starts the round on its line,
   through that loop's first round. Each keeps the order of the
   operations written out, and each level of loops grows the program by at
   most two rounds. A loop whose counter sets an amplitude is not turned,
   though its first or last round is still written out. A loop is left as
   it is when it runs once, when it states its period, or when a round
   holds an operation that cannot be copied into another round: a readout,
   an acquisition, a request or a wait for an answer, a call, an ``if``,
   or a wait whose length a parameter sets. Rounds whose drives meet only
   through a loop nested in them are not turned, and a drive after the
   loop does not meet a nested loop's last drive.

pulse-hoist-loop-invariants
   Moves waveform construction and other operations that compute the same
   value in every iteration out of ``scf.for`` bodies (MLIR's loop-invariant
   code motion).

When a call binds a kernel's ``float`` parameters, the module with the
values substituted is folded with MLIR's canonicalization patterns, and
``pulse-fold-phases`` and ``pulse-fuse-pulses`` run again, if the module ran
them, on the frame changes and square pulses the values reach: a phase or an
amplitude that was a parameter folds or fuses once it is a number.

Measurement choices
-------------------

pulse-lower-selects
   Lowers the ``arith.select`` a measurement-conditioned ``if`` leaves on a
   name its arms set differently. ``pulse.compile`` runs it before
   ``passes=``, only on programs that have one. Its ``runtime`` option lists
   the parameters the quantum system takes at run time (``amplitude``, ``phase``,
   ``frequency``): a use that sets one of those (a waveform's amplitude, the
   factor of ``pulse.scale``, a frame's phase or frequency), through any
   arithmetic, reads the select, so every use shares the one value. Any
   other use (a duration, a waveform's shape, a waveform chosen whole) has
   the first op with effects it reaches copied into both arms of an
   ``scf.if`` on the select's condition, each reading that arm's value; an
   ``elif`` select is copied after the one it is nested in, into the arm
   that reads it. The function is marked ``pulse.selected_values``, so a
   schedule starts an op that reads a selected value, kept or in the arms,
   after the measurement. The compiler chooses ``runtime`` per quantum system, and
   today no quantum system takes a value at run time.

Checks
------

pulse-verify
   Checks that waveform durations are positive, that each drive and readout
   line is consumed once at each step, and, on a scheduled module, that the
   intervals on each physical line neither overlap nor move backwards. In a
   function marked ``timed`` or ``placed`` (``pulse.schedule_state``), every
   timed operation that runs needs its start and duration.

pulse-classical-check
   On a scheduled module that declares classical calls: checks slot sizes,
   deadlines, answer timing, link capacity and the order of calls on each
   link. Scheduling such a module runs it, also for each call's values;
   simulation does not.

Schedules
---------

Each schedule assigns ``start_cycles`` and ``duration_cycles`` to every timed
operation, respecting data dependencies, syncs, the order of pulses on each
tone and the policies of schedule blocks, then moves the ops of each delayed
line by its delay and marks the function ``pulse.schedule_state``:
``placed`` when a delay moved some op, ``timed`` otherwise. A wait for an answer or for a
blocking call holds back only the lines of its timeline, which it opens a new
segment for; see :doc:`../user_guide/classical_calls`.

The three schedule passes run on a module, whose functions they schedule,
or, nested under ``func.func`` in a ``--pass-pipeline``, on one function. A
``pulse.call`` that states no start is placed by the pass on the module,
which reads the function the call runs; the pass on one function refuses a
function that holds a call. A measurement the call returns is usable where
its readout's would be with the function's operations in place. Under
resource limits a function with more pulses at once than may run at once is
scheduled again under them as a private copy beside it
(``@x.limit<drives>.<readouts>``, with ``.lat<cycles>`` where a readout
holds its line for a feedback latency, stating ``pulse.scheduled_from`` and
``pulse.lane_limits``), and its calls run the copy. In C++,
``pulse::CallOp::getCalledFunction()`` gives the function a call runs and
``getDefinition()`` the function that one was made of.
On lines whose controllers start operations on grids, a call starts on
the least common multiple of its lines' grids, and a call whose function
does not fit them runs a copy of the function scheduled again for them, the
same way, named after it and the grid of each line argument
(``@two.grid4``, ``@cx.grid4.3``; under limits followed by the limits'
part), and stating ``pulse.line_grids`` too. Under limits on controllers
whose starts are not known exactly, a copy under the limits is scheduled
on the controllers of the call's lines, so each of its pulses takes a lane
another controller held last only as long after it as their starts may be
apart; it is named after those spreads (``.spread`` and the spread of each
line argument with itself and each later one) and states
``pulse.line_spreads``.
On lines with a delay a call keeps the start it is scheduled at, and once
its function is scheduled runs a copy of the function it runs, placed,
whose drives, readouts and waits on each line start that line's delay
later, as the pass moves those written in place, and whose tone changes are
placed by pulse-frame-changes' rule within the copy: each falls in the same
gap of its tone (after the same drives and readouts of the tone, before the
same next one) as the same change written in place, where a change takes
effect. A change made before the copy's first pulse of its tone is made at
the call's start on its line's timeline, which can be later in that gap
than in place, as for a call on a coarse grid or after a lane gap of
controllers whose starts are not known exactly. The
copy is named after the delay of the line of each line and tone argument,
after the function's own name and any grid and limits part (``@x.delay3.3``,
``@cx.grid4.3.delay3.3.0.0``; then ``.own`` and the line argument each tone
argument was fetched with where that is not the one just before it), and
states ``pulse.line_delays``; the call lasts until the copy's last operation
ends.

pulse-schedule-asap, pulse-schedule-alap
   Place each operation as early, or as late, as its dependencies allow; a
   readout's outcome is usable ``readout-latency`` cycles after it ends
   (default 0; on several controllers, the module's table). The line is
   not held for it.

pulse-schedule-rcp
   Resource-constrained: at most ``max-drives`` drives and ``max-readouts``
   readouts play at once, a readout's line and result are ready
   ``readout-latency`` cycles after it ends, and a unit stays busy
   ``switch-penalty`` cycles after each operation. ``alap=true`` gives the
   ``alap_rcp`` policy. ``pulse.compile`` takes these from the ``ControlSystem``.
   A ``pulse.call`` takes all its lanes at one start, its function's syncs
   included, so a readout call can start at another cycle than the same
   readout written in place, whose sync is placed before the readout waits
   for a lane (:doc:`../user_guide/compilation`, the calls of a loaded
   function). As in place, a call's readout holds its readout line
   ``readout-latency`` cycles after it ends.

pulse-inline-schedule-blocks
   Inlines every ``pulse.schedule_block``, ignoring its policy
   (``flatten_schedules=True``).

pulse-unroll-classical-loops
   Fully unrolls loops that hold classical calls; simulation runs it on its
   copy of the module before scheduling it.

pulse-run-out-loops
   Runs a loop that is left at run time (``pulse.leave_if``) for its whole
   budget: the op becomes a bit the loop carries, set where the flag is
   set, and everything the loop does is under it, so the rounds after it is
   left do nothing and what follows the loop starts at one time, whatever
   the program measures. ``pulse.compile`` runs it for a control system
   that cannot leave a counted loop early, the ``loop_exit="run_out"`` of
   :doc:`../user_guide/kernels`.

pulse-frame-changes
   Places the tone changes of a scheduled program on their tones'
   timelines, each where it takes effect, and marks those some path never
   plays with. The schedule passes' copies of a call's function take the
   same rule, as the calls on delayed lines above say. Runs after a
   schedule.

   In a function whose kept loop holds a frequency change or a phase set,
   the time a change is made moves the phase of later drives. Where such a
   change has no place of its own in each round (it is made at the start
   of a round, or once a measured value is in), or
   starts while a pulse still plays its tone, or after the pulse that
   plays its tone next, the pass also places the changes on a copy of the
   function with its loops
   written out (a loop of more than ten rounds at its first four and last
   three), and gives each change of the kept loops the start and period of
   its rounds written out, so the kept loop lists the phases of the loop
   written out. Where only the first round of the change's innermost loop
   is apart, the schedule passes are asked to take that round off the
   loop (not where the loop's first rounds are off already and two are
   left); where its rounds follow no one start and period, to write out the
   outermost loop around it, if that loop has at most 64 rounds. These asks
   are taken when the schedule passes look for loops to reshape, once per
   program. A change with more than 64 copies in the written-out copy, the
   changes of a function whose copy would hold more than 256 of them, and
   any change of a function with calls keep their places. The copy is
   made only in a function where the placement found such a change: one
   with no place of its own in each round, or one no pulse of its round
   plays with that its last round makes after the pulse past its loop. A
   function without one is placed once, as before.

Calls
-----

pulse-make-callees
   Makes the function a ``pulse.call`` runs of each private function of the
   module that takes a qudit, as ``pulse::makeCallee`` makes it of a
   calibration definition, with both lines for each qudit, and named after
   that function and a digest (:doc:`calibration_database`). The functions
   it is made of stay.

pulse-expand-calls
   Writes each placed ``pulse.call`` out at its start, from the function it
   runs. Then it removes each function a call ran, each copy the schedule
   passes made and the function it was made of, once nothing else in the
   module uses it.

Lowering
--------

pulse-broadcast-lines
   Gives each broadcast drive line its qudits and its tone's frequency: a
   broadcast line, one drive line whose one tone reaches several qudits
   (:ref:`control-systems-broadcast-lines`), is traced as acquired from its
   lowest qudit while the module lists the broadcast lines of its control
   system (``pulse.broadcast_lines``), and the pass gives each
   ``pulse.get_drive_line`` of a listed line's lowest qudit the line's
   other qudits and the frequency of its tone, and drops the list.
   ``pulse.compile`` runs it, before scheduling, only for a control system
   with a broadcast line.

``pulse-to-qop``, ``qop-to-cudm`` and ``cudm-to-llvm`` lower a scheduled
module for GPU simulation; see :doc:`../simulation/index`.
