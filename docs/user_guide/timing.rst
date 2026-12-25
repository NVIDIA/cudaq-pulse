..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Where Timing Is Exact and Where It Can Move
===========================================

.. meta::
   :description: Where a compiled pulse schedule is exact and where its timing can move at run time: feedback latency, classical calls, and which lines move together.

A compiled program is a schedule: every drive, readout and wait has a start
in clock cycles, and a controller places each one there. This page says
where that schedule is exact, where a program's timing can move while it
runs, which lines move together when it does, and how to read all of it
from a compiled program.

The four places a time is not a constant
----------------------------------------

A kernel can give a time that is not a number written in its source in four
ways. Two leave the schedule exact, and two do not.

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - What the kernel writes
     - Lines exact relative to each other
     - Exact against the clock
     - Can timing move?
   * - ``wait(line, tau * pulse.ns)`` with ``tau`` a ``float`` argument
     - yes
     - yes, once a call gives ``tau``
     - no
   * - ``f.submit(...).result()``, or ``result(timeout=...)``
     - yes
     - yes: the schedule reserves the longest the answer may take
     - no
   * - ``wait(line, answer * pulse.ns, bounds=...)`` with ``answer`` taken
       from a classical call
     - the lines the wait holds back, among themselves
     - no: what follows starts later, within the bounds
     - **yes**
   * - ``f.submit(...).result()`` of a function declared with
       ``latency_mode="blocking"``
     - the lines the answer holds back, among themselves
     - no: what follows starts when the answer arrives
     - **yes**

**A length a call binds.** A wait whose length is computed from ``float``
arguments is fixed for each call of the compiled kernel: the call rounds
the length to whole cycles, checks it against the wait's ``bounds`` if it
has any, and schedules with it. The program a controller gets has a wait of
one length.

**An answer taken by its budget.** The schedule places the answer of a
classical call after the function's ``max_latency_ns``, the time its request
holds its link and the link's feedback time, and with ``result(timeout=...)``
after the timeout. That is the time the electronics need, stated by the
function and the link, and it is part of the schedule: nothing moves when
the answer comes earlier. ``ScheduledKernel.classical_report()`` gives it
for every call (see :doc:`classical_calls`).

**A wait whose length is an answer.** The length is known only when the
program runs. The schedule places the wait at its lowest length, and what
follows on the lines it holds back starts later by the rest, up to the
highest length of its ``bounds``.

**An answer waited for as long as it takes.** A function declared with
``latency_mode="blocking"`` has no latest time: the lines that wait for its
answer stop until it arrives.

Lines move together when they are synced
----------------------------------------

A point where timing can move holds back the lines that wait for it: the
line of the wait, the lines whose pulses use the answer, and every line
tied to them by a ``sync``, a measurement or an answer used on both, a
branch, or a tone or value carried between them. Those lines sync before
the point and move together after it, so they stay exact relative to each
other.

A line that nothing ties to them keeps the time it is scheduled at. Its
pulses do not move with the wait, also where the kernel writes them after
it:

.. code-block:: python
   :class: fragment

   @pulse.kernel
   def follow(a, b):
       drive_a = get_drive_line(a)
       drive_b = get_drive_line(b)
       readout_b = get_readout_line(b)
       outcome = readout(readout_b, square(400 * pulse.ns, 0.05))
       gap = next_gap.submit([outcome]).result()
       wait(drive_b, gap * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
       drive(drive_b, square(40 * pulse.ns, 0.2))
       sync(drive_a, drive_b)       # drive_a waits with drive_b
       drive(drive_a, square(20 * pulse.ns, 0.2))

.. rust-code:: user_guide/timing.rs
   :region: follow

With the ``sync``, the last pulse on ``drive_a`` starts when the pulse on
``drive_b`` ends, however long the wait was. Without it, ``drive_a`` is not
tied to the wait, and its pulse plays when the schedule places it, whatever
the wait takes.
``sync`` is how a kernel says that lines are timed together, across such a
point as anywhere else.

Reading it from a compiled program
----------------------------------

``ScheduledKernel.timing`` says it in one place. A program whose timing
cannot move is *exact*; one with a point where it can is *elastic*, and
each such point is a *break*:

.. code-block:: python
   :class: fragment

   scheduled = pulse.compile(follow, control_system=control_system).lower(q0, q1)
   print(scheduled)
   print(scheduled.timing)

.. rust-code:: user_guide/timing.rs
   :region: timing

.. code-block:: text
   :class: output

   <ScheduledKernel 13 ops on transmon_surface17>
   elastic: timing can move at 1 point; exact up to cycle 1224
     follow.py:18  wait on q1.drive, its length an answer of next_gap (40 to 200 cycles)
         what follows starts 0 to 160 cycles later
         held back, moving together: q0.drive, q1.drive, q1.readout
   latest end: cycle 1544
   reserved for answers, part of the schedule:
     next_gap: 424 cycles from submit to answer

.. rust-output::

   exact: false
   wait from next_gap at cycle 1225: 40 to 200 cycles
   held back: q0.drive
   held back: q1.drive
   held back: q1.readout
   latest end: cycle 1545
   next_gap: 425 reserved cycles

There is one row per kernel line, however often the line runs: a wait in a
loop of a thousand rounds is one row that says so (``1000 times:``),
and reading the report does not walk the rounds. A line that has
operations after the break and is not held is listed as ``not held, keeping
their scheduled time``: if its pulses should follow the wait, ``sync`` it
with a held line. ``latest end`` is the latest any line can end: its end
as scheduled and what the breaks that hold it back add, each as often as it
runs. The last part is the time the schedule reserves for each classical
function's answers, from a submission's start to when its answer is due,
which is exact.

The same as data: ``timing.exact``, ``timing.breaks`` (a ``TimingBreak`` per
row, with ``source_file``, ``source_line``, ``cause``, ``function``, ``bounds_cycles``,
``shift_cycles``, ``held_lines``, ``free_lines``, ``trips`` and
``first_cycles``), ``timing.lines`` (the program's lines as (role, qudit),
which the line numbers above count; also for a program that calls no
classical function), ``timing.reserved`` and ``timing.latest_end_cycles``
(``None`` when a break has no limit); see :doc:`../api/compile`. The kernel
line of an answer waited for as long as it takes is not recorded: its row
names the function, and the answers of one function on one link that hold
the same lines are one row, which counts them all. A loop that runs no
round has no row.

``ScheduledKernel.segments()`` lists the segments of a program, once for
each time a break runs. A program
whose timing cannot move has one. Each wait whose length is an answer, and
each answer waited for as long as it takes, ends a segment of the lines it
holds back and starts the next:

.. code-block:: python
   :class: fragment

   scheduled = pulse.compile(follow, control_system=control_system).lower(q0, q1)
   for segment in scheduled.segments():
       print(segment.index, segment.opened_by, segment.start_cycles,
             segment.min_shift_cycles, segment.max_shift_cycles)

.. rust-code:: user_guide/timing.rs
   :region: segments

.. code-block:: text
   :class: output

   0 start 0 0 0
   1 wait 1264 0 160

.. rust-output::

   0 start 0 0 Some(0)
   1 wait 1265 0 Some(160)

``start_cycles`` is the segment's start as scheduled, and at run time it
starts between ``min_shift_cycles`` and ``max_shift_cycles`` later
(``None``: no limit). The export for a controller gives each event its
``segment``, the wait its ``min_cycles`` and ``max_cycles``, and an answer
its ``wait``: ``"bounded"``, ``"timeout"`` or ``"blocking"`` (see
:doc:`backend_program`).

.. _timing-one-shot:

How long one shot takes on the device
-------------------------------------

A program runs once per shot, and a device spends more on a shot than the
program: the qudits must be reset before the next one, a readout's resonator
must empty, and the controller takes time of its own between shots.
``ScheduledKernel.shot_duration`` adds it up, so that a planner can budget
device time:

.. code-block:: python
   :class: fragment

   from cudaq_pulse.controller import Shot

   controller = pulse.Controller(
       feedback_latency_cycles=200,
       shot=Shot(
           overhead=2 * pulse.us,  # to arm again, take the next trigger
           result_transfer=50 * pulse.ns,  # per readout of a shot
           period=1 * pulse.us,  # shots start on this clock
       ),
   )
   scheduled = pulse.compile(program, control_system=controller).lower(q)
   scheduled.shot_duration()                         # the program resets itself
   scheduled.shot_duration(reset=200 * pulse.us)     # a wait for relaxation
   scheduled.shot_duration(reset="relax", residual=1e-3)

.. rust-code:: waived
   :reason: Shot-duration estimates use the Python controller and relaxation models.

Each is a time; ``shots * float(scheduled.shot_duration(...))`` is the device
time of a run in ns. A shot is:

- the program to the latest it can end, ``timing.latest_end_cycles``: a
  wait whose length is an answer counts at its highest, so this is the
  longest shot. A program with a wait of no highest length has none, and
  ``shot_duration`` names the wait;
- then the reset: 0 by default (a program that resets its qudits, as with
  a measured ``if``, needs no more), a time, or ``"relax"``, the wait after
  which every qudit the program uses, left wholly excited, is within
  ``residual`` of its thermal population ``p``: the longest of ``T1 ln((1 -
  p) / residual)``, from the quantum system's T1 and thermal populations.
  A qudit with no T1 is refused by name. Where a readout's resonator is
  still emptying when the program ends (``DispersiveReadout.depletion_ns``,
  else ln(100) / kappa, from the readout's own latest end), the longer of
  that and the reset counts;
- then the overhead of the controller's ``shot``, and its
  ``result_transfer`` for each readout a shot makes (each round of a loop
  counts; both arms of a measured ``if`` count, the most a shot can make). Of several controllers,
  the one that takes longest counts;
- rounded up to a whole number of the shot's ``period``, where a
  controller states one. Several controllers with different periods meet
  at their least common multiple (0.5 and 0.75 ns at 1.5 ns), refused by
  name where that is not a whole number of program-clock cycles.

The feedback turnaround is part of the program already: a schedule waits
``feedback_latency_cycles`` after a readout before anything that depends on
it. ``print(scheduled.timing)`` shows each part of a shot without a reset,
where a controller states a ``shot``:

.. code-block:: text
   :class: output

   exact: no point where timing can move
   one shot, without a reset (shot_duration(reset=...) adds one): 4000 ns
     program, to its latest end: 1140 ns
     controller overhead: 2000 ns
     result transfer, 2 readouts: 100 ns
     on a shot period of 1000 ns: 4000 ns

The ``Shot`` is the controller's own: ``as_dict()`` and a system file hold
it, as ``"shot"``, only where a controller states one, and no export lists
it. A controller without one is made, written and exported as before.

Where such a point cannot be
----------------------------

Some places need a length that is fixed when the program compiles. There,
compiling fails with a ``CompilationError``:

- inside one arm of a branch on a measurement or an answer: wait after the
  branch, and let the answer be 0 where no wait is wanted;
- inside a kernel called with its own ``schedule=``, whose length is fixed:
  move the wait out of it, or return the future and take the answer after
  the kernel returns;
- without a highest length (``bounds=(lowest, None)``, or no ``bounds``), or
  as an answer waited for as long as it takes, inside a kernel with
  ``max_duration_cycles`` or on a controller with ``max_program_duration``.

In the first two places the error names the kernel line of the wait, or the
function whose answer is waited for. Under a longest duration it names the
line of a wait without a highest length; of an answer waited for as long as
it takes it says that the kernel waits for one, without its line or its
function. The check of a branch's arms is the ``verify`` pass's, so a
compile with ``passes=()`` does not make it.

A controller that cannot time a wait at all states so in its ``supports``
(see :doc:`control_systems`); the ``"wait"`` capability covers every
wait, of a fixed length or not.
