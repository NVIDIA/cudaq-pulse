..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Choose a Schedule
=================

.. meta::
   :description: Choose a scheduling policy for a pulse program: ASAP, ALAP and the others, what each does to the same kernel, and how to read the start cycles.

Scheduling gives every pulse, readout and wait of a kernel its start time.
This page shows the scheduling policies, what each does to the same
kernel, and how to read the result. It is for anyone who needs to know
when each operation starts: the start cycles are what the control
electronics receive.

.. contents:: On this page
   :local:
   :depth: 1

What scheduling decides
-----------------------

A kernel says which operations play on which lines and in what order. It
does not say when. The scheduler gives every timed operation (a drive, a
readout, a wait) a start and a length, both whole numbers of cycles of the
program clock, ``QuantumSystem.clock_ghz``. ``transmon_surface17`` runs a
2 GHz clock, so one of its cycles is 0.5 ns.

Every schedule keeps what the hardware and the kernel fix:

- operations on one line play one after the other, in the order the kernel
  gives them, and so do pulses that share a tone;
- the lines of a ``sync`` are lined up: what follows it on any of them
  starts after everything before it on all of them has ended;
- an operation that depends on a readout's outcome starts no sooner than
  the feedback latency of the controller that read it, counted from the
  end of the readout; a phase or frequency change of a tone in a branch on
  the outcome takes no time, and is made there too, so a tone runs at a
  frequency the outcome chose only once the controller has the outcome;
- under the resource-constrained policies, no more drives and readouts
  play at once than the control system has lanes for.

What is left open is where the idle time goes: a line that is ready before
the others can play at once and then wait, or wait and then play. The
policy decides that.

The start cycles are final. A controller backend places every event at the
start it is given, and the simulator plays the pulses at the same cycles.

The policies
------------

``schedule=`` takes one of four names, which are three kinds of policy:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - ``schedule=``
     - Kind
     - When an operation starts
   * - ``"asap"``
     - as early as possible
     - as soon as its line and what it depends on are ready
   * - ``"alap"`` (the default)
     - as late as possible
     - as late as what follows it allows
   * - ``"rcp"``
     - resource-constrained
     - as early as possible once a lane is free for it
   * - ``"alap_rcp"``
     - resource-constrained, as late as possible
     - as late as possible on a lane that is free for it

``pulse.compile(kernel, schedule=...)`` sets the policy of a program.
Without it, the program uses the ``schedule=`` its kernel was declared
with, else ``"alap"``. Any other name is an ``InvalidValueError`` (a
``ValueError``) that lists the four and names the closest.

Each policy below is shown on the same kernel in
:ref:`the figure of the next section <scheduling-one-kernel>`.

As early as possible: ``"asap"``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What it does
   Every operation starts as soon as its line is free and everything it
   depends on has ended. A line that has less to do than the others plays
   first and idles afterwards, until the next ``sync``.

When to choose it
   When idle time should come after the pulses: a layer of pulses that
   must all start together (see `Schedules inside schedules`_), or a
   comparison with the default.

In the figure
   The first timeline: all three lines start at 0 ns.

As late as possible: ``"alap"``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What it does
   Every operation starts as late as the operations after it allow. A
   line that has less to do than the others idles first and plays right
   before the next ``sync``. The program is as long as under ``"asap"``.

When to choose it
   By default. A qudit that is prepared right before it is used or
   measured has less time to decay, as
   :ref:`the second example <scheduling-idle>` shows.

In the figure
   The second timeline: D1's pulse and D2's two pulses end together with
   D3's long pulse, at the ``sync``.

Resource-constrained: ``"rcp"``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What it does
   Operations are placed in program order, each as early as its line,
   what it depends on and a free lane allow. At most
   ``max_concurrent_drives`` drives and ``max_concurrent_readouts``
   readouts of the ``ControlSystem`` play at once. A later operation is
   never moved ahead of an earlier one to fill a lane.

When to choose it
   When the control electronics play fewer pulses at once than the kernel
   asks for, and the compiler should spread them out.

In the figure
   The third timeline: two drive lanes, so D3's long pulse waits until
   D1's pulse has ended, and the program is 40 ns longer.

Resource-constrained, as late as possible: ``"alap_rcp"``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What it does
   The same limits as ``"rcp"``, with lanes handed out from the end of the
   program in reverse program order: each operation starts as late as its
   line, what follows it and a free lane allow.

When to choose it
   When the lanes are limited and qudits should be prepared late.

In the figure
   The fourth timeline: as long as ``"rcp"``, with D2's two pulses moved
   to the end and D1's pulse in the lane that is free before them.

.. _scheduling-one-kernel:

One kernel under each policy
----------------------------

The kernel plays one calibrated π pulse on D1, two on D2 and one long
Gaussian pulse on D3. A ``sync`` then lines the three up, D3 is read out,
and a π pulse flips it back if it read 1. The long pulse's values are
kernel arguments in Python. The Rust kernel records the long pulse's width
and sigma and binds the amplitude at lowering.

.. lang-only:: rust

   The :download:`complete Rust example <../rust/user_guide/scheduling.rs>`
   uses the :download:`transmon target <../rust/targets/transmon_surface17.json>`.
   Put the target in ``../targets/`` relative to the Rust source.

.. code-block:: python

   import cudaq_pulse as pulse

   system = pulse.quantum_system("transmon_surface17")
   d1, d2, d3 = system.qudit("D1"), system.qudit("D2"), system.qudit("D3")


   @pulse.kernel
   def prepare_and_reset(a, b, c, long_duration, long_amplitude, long_sigma):
       drive_a = get_drive_line(a)
       drive_b = get_drive_line(b)
       drive_c = get_drive_line(c)
       readout_c = get_readout_line(c)
       flip_b = drive_b.get_calibration(pulse.gates.X)

       drive(drive_a, drive_a.get_calibration(pulse.gates.X))
       drive(drive_b, flip_b)
       drive(drive_b, flip_b)
       drive(drive_c, gaussian(long_duration, long_amplitude, long_sigma))

       sync(drive_a, drive_b, drive_c, readout_c)
       outcome = readout(readout_c, readout_c.get_calibration(pulse.gates.READOUT))

       sync(drive_c, readout_c)
       if outcome:
           drive(drive_c, drive_c.get_calibration(pulse.gates.X))


   arguments = (d1, d2, d3, 120 * pulse.ns, 0.1, 30 * pulse.ns)

.. rust-code:: user_guide/scheduling.rs
   :region: prepare

Compile it under ``"asap"`` and ``"alap"`` for a control system that
states no lanes, and print each program's length and the start cycle of
every operation. ``event.line`` numbers the kernel's lines in the order it
takes them: 0, 1 and 2 are the drive lines of D1, D2 and D3, and 3 is D3's
readout line. D3's drive line has two starts, the long pulse and the
conditional pulse.

.. code-block:: python

   policies = ("asap", "alap", "rcp", "alap_rcp")


   def starts(program, line):
       """The start cycles of the operations on one line, as text."""
       return ", ".join(str(event.start) for event in program.schedule if event.line == line)


   def compare(control_system, asked=policies):
       print("asked     placed as  length  D1 drive  D2 drive  D3 drive   D3 readout")
       for policy in asked:
           compiled = pulse.compile(
               prepare_and_reset,
               quantum_system=system,
               control_system=control_system,
               schedule=policy,
           )
           program = compiled.lower(*arguments)
           print(
               f"{policy:9} {program.options.schedule:9} {str(program.duration):>7}"
               f"  {starts(program, 0):8}  {starts(program, 1):8}"
               f"  {starts(program, 2):9}  {starts(program, 3)}"
           )


   no_lanes = pulse.ControlSystem()
   compare(no_lanes, ("asap", "alap"))

.. rust-code:: user_guide/scheduling.rs
   :region: unlimited

.. code-block:: text
   :class: output

   asked     placed as  length  D1 drive  D2 drive  D3 drive   D3 readout
   asap      asap       460 ns  0         0, 80     0, 840     240
   alap      alap       460 ns  160       80, 160   0, 840     240

.. rust-output::

   policy    length  D1 drive  D2 drive  D3 drive   D3 readout
   asap      460 ns  0         0, 80     0, 840     240
   alap      460 ns  160       80, 160   0, 840     240

Both drive three lines at once. Compile it under each policy for a
control system with two drive lanes:

.. lang-only:: rust

   Use ``Schedule::Rcp`` or ``Schedule::AlapRcp`` for the
   :download:`two-lane target <../rust/targets/scheduling_transmons_two_lanes.json>`.

.. code-block:: python

   two_lanes = pulse.ControlSystem(max_concurrent_drives=2)
   compare(two_lanes)

.. rust-code:: user_guide/scheduling.rs
   :region: lanes

.. code-block:: text
   :class: output

   asked     placed as  length  D1 drive  D2 drive  D3 drive   D3 readout
   asap      rcp        500 ns  0         0, 80     80, 920    320
   alap      alap_rcp   500 ns  80        160, 240  80, 920    320
   rcp       rcp        500 ns  0         0, 80     80, 920    320
   alap_rcp  alap_rcp   500 ns  80        160, 240  80, 920    320

.. rust-output::

   policy    length  D1 drive  D2 drive  D3 drive   D3 readout
   rcp       500 ns  0         0, 80     80, 920    320
   alap_rcp  500 ns  80        160, 240  80, 920    320

.. themed-figure:: figures/scheduling_policies.svg
   :alt: Four timelines of prepare_and_reset on the drive lines of D1, D2 and D3 and on D3's readout line: one pi pulse on D1, two on D2 and a Gaussian pulse of 120 ns on D3, then a sync, a readout of D3 and a pi pulse on D3 that plays only if the readout read 1. asap: D1 at 0 ns, D2 at 0 and 40 ns, D3 at 0 ns, readout at 120 ns, conditional pulse at 420 ns, done at 460 ns; alap: D1 at 80 ns, D2 at 40 and 80 ns, D3 at 0 ns, readout at 120 ns, conditional pulse at 420 ns, done at 460 ns; rcp: D1 at 0 ns, D2 at 0 and 40 ns, D3 at 40 ns, readout at 160 ns, conditional pulse at 460 ns, done at 500 ns; alap_rcp: D1 at 40 ns, D2 at 80 and 120 ns, D3 at 40 ns, readout at 160 ns, conditional pulse at 460 ns, done at 500 ns. asap and alap drive 3 lines at once; rcp and alap_rcp never more than 2.
   :width: 100%

   ``prepare_and_reset`` under the four policies, on one time axis in
   nanoseconds (one nanosecond is two cycles): ``asap`` and ``alap`` for
   the control system with no lanes, ``rcp`` and ``alap_rcp`` for two
   drive lanes. The last pulse on D3's drive line, drawn with a dashed
   outline, plays only if the readout read 1. Dashed blue is a pulse's Q
   quadrature.

What to notice:

- ``"asap"`` and ``"alap"`` give programs of the same length. Only the
  pulses on D1 and D2, the lines with less to do, move: to the start, or
  up to the ``sync``.
- With two lanes, three drives at once is one too many, so the compiler
  places the program as ``"rcp"`` and ``"alap_rcp"`` place it.
  ``program.options.schedule``, the ``placed as`` column, names the policy
  that placed the program. The control system has no controllers: its
  lanes hold all the same.
- ``"rcp"`` and ``"alap_rcp"`` never play more than two drives at once.
  D3's pulse waits for a lane, and everything after the ``sync`` starts 80
  cycles later.
- The readout and the conditional pulse keep their place after the
  ``sync`` under every policy.

A control system with controllers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give the control system a controller, here one with 200 cycles (100 ns) of
feedback latency, and the conditional pulse moves:

.. lang-only:: rust

   Load the :download:`two-lane target with feedback latency <../rust/targets/scheduling_transmons_feedback.json>`
   and use the same two policies.

.. code-block:: python

   controller = pulse.Controller(feedback_latency_cycles=200)
   checked = pulse.ControlSystem(controllers=[controller], max_concurrent_drives=2)
   compare(checked)

.. rust-code:: user_guide/scheduling.rs
   :region: feedback

.. code-block:: text
   :class: output

   asked     placed as  length  D1 drive  D2 drive  D3 drive   D3 readout
   asap      rcp        600 ns  0         0, 80     80, 1120   320
   alap      alap_rcp   600 ns  80        160, 240  80, 1120   320
   rcp       rcp        600 ns  0         0, 80     80, 1120   320
   alap_rcp  alap_rcp   600 ns  80        160, 240  80, 1120   320

.. rust-output::

   policy    length  D1 drive  D2 drive  D3 drive   D3 readout
   rcp       600 ns  0         0, 80     80, 1120   320
   alap_rcp  600 ns  80        160, 240  80, 1120   320

What to notice:

- Under every policy the conditional pulse now starts 200 cycles after the
  readout ends: feedback latency is hardware, so every schedule waits it.
- The lanes hold as they did without the controller: ``"asap"`` and
  ``"alap"`` place this kernel past them, so the compiler places it as
  ``"rcp"`` and as ``"alap_rcp"`` would.
- A program that ``"asap"`` or ``"alap"`` places within the lanes keeps
  its schedule exactly. One that the resource-constrained placement cannot
  keep within the limits either fails to compile with a
  ``ControllerLimitError``. The ``pulse.ControlSystem`` field table of
  :doc:`control_systems` has ``max_concurrent_drives`` and
  ``max_concurrent_readouts``, and the paragraph on them in its
  :ref:`Clocks <control-systems-clocks>` section says how they are counted
  on several controllers and what the error names.

.. _scheduling-idle:

Where the difference matters
----------------------------

A qudit that waits in its excited state decays. This kernel excites one
qudit and reads it out after another qudit has finished a longer sequence,
two π pulses with a wait between them:

.. code-block:: python

   @pulse.kernel
   def excite_and_hold(busy, held, hold):
       drive_busy = get_drive_line(busy)
       drive_held = get_drive_line(held)
       readout_held = get_readout_line(held)
       flip_busy = drive_busy.get_calibration(pulse.gates.X)

       drive(drive_busy, flip_busy)
       wait(drive_busy, hold)
       drive(drive_busy, flip_busy)

       drive(drive_held, drive_held.get_calibration(pulse.gates.X))

       sync(drive_busy, drive_held, readout_held)
       readout(readout_held, readout_held.get_calibration(pulse.gates.READOUT))

.. rust-code:: user_guide/scheduling.rs
   :region: excite_and_hold

Compile it with a wait of 1 µs under ``"asap"`` and ``"alap"``. From each
schedule take the cycles between the end of D2's pulse and the start of
its readout, and simulate the program for the probability that the readout
gives 1:

.. code-block:: python

   for policy in ("asap", "alap"):
       compiled = pulse.compile(excite_and_hold, quantum_system=system, schedule=policy)
       program = compiled.lower(d1, d2, 1000 * pulse.ns)

       flip = next(e for e in program.schedule if e.kind == "drive" and e.line == 1)
       measurement = next(e for e in program.schedule if e.kind == "readout")
       result = pulse.simulate(program)
       reads_1 = sum(b.probability for b in result.branches if b.levels == (1,))
       idle = program.exposure[1].idle_cycles

       print(
           f"{policy}: D2 flipped at cycle {flip.start}, read out {measurement.start - flip.end}"
           f" cycles later, reads 1 with probability {reads_1:.3f}; idle {idle} cycles in all"
       )

.. rust-code:: user_guide/scheduling.rs
   :region: excited_idle

.. code-block:: text
   :class: output

   asap: D2 flipped at cycle 0, read out 2080 cycles later, reads 1 with probability 0.952; idle 2080 cycles in all
   alap: D2 flipped at cycle 2080, read out 0 cycles later, reads 1 with probability 0.983; idle 2080 cycles in all

.. rust-output::

   asap: D2 flipped at cycle 0, read out 2080 cycles later, reads 1 with probability 0.951
   alap: D2 flipped at cycle 2080, read out 0 cycles later, reads 1 with probability 0.981

.. themed-figure:: figures/scheduling_idle.svg
   :alt: Two timelines of excite_and_hold on the drive lines of D1 and D2 and on D2's readout line. In both, D1 plays two pi pulses with a wait of 1000 ns between them and D2 is read out from 1080 ns. As early as possible, D2's pi pulse plays from 0 ns and D2 waits 1040 ns excited, shaded, before its readout, which gives 1 with probability 0.952. As late as possible, the pulse plays from 1040 ns, right before the readout, which gives 1 with probability 0.983.
   :width: 100%

   ``excite_and_hold`` with a 1 µs wait, as early and as late as possible.
   The shaded stretch is the time D2 spends excited before its readout.

.. lang-only:: rust

   The figure reports probabilities from the Python simulation. The Rust
   example simulates two levels per transmon on the CPU and uses the same
   event times.

What to notice:

- Both programs are equally long, and D2 idles for 2080 cycles in both.
  ``program.exposure`` counts each qudit's driven, read out and idle
  cycles, so it gives the same row for the two.
- What differs is the state D2 idles in. As early as possible it waits
  all 2080 cycles (1040 ns) in its excited state, and the readout gives 1
  about 3% less often; as late as possible it waits in its ground state.

A lane limit costs time in another way: the program gets longer, so every
qudit idles more. Flip six qudits, as ``"alap"`` places them with no lanes
(``no_lanes``) and as ``"rcp"`` places them for the two drive lanes of
``two_lanes``:

.. code-block:: python

   @pulse.kernel
   def flip_all(qudits):
       for qudit in qudits:
           drive_line = get_drive_line(qudit)
           drive(drive_line, drive_line.get_calibration(pulse.gates.X))


   six = system.qudits[0:6]
   for policy, control_system in (("alap", no_lanes), ("rcp", two_lanes)):
       compiled = pulse.compile(
           flip_all, quantum_system=system, control_system=control_system, schedule=policy
       )
       program = compiled.lower(six)
       pulse_starts = [event.start for event in program.schedule]
       idle = [row.idle_cycles for row in program.exposure]
       print(f"{policy}: {program.duration}, starts {pulse_starts}, idle {idle}")

.. rust-code:: user_guide/scheduling.rs
   :region: six_drives

.. code-block:: text
   :class: output

   alap: 40 ns, starts [0, 0, 0, 0, 0, 0], idle [0, 0, 0, 0, 0, 0]
   rcp: 120 ns, starts [0, 0, 80, 80, 160, 160], idle [160, 160, 160, 160, 160, 160]

.. rust-output::

   alap: 40 ns, starts [0, 0, 0, 0, 0, 0]
   rcp: 120 ns, starts [0, 0, 80, 80, 160, 160]

Under ``"rcp"`` the six pulses play two at a time, the program is three
times as long, and each qudit idles for two thirds of it.
``print(program.exposure)`` gives the full table, with what the idle time
costs at each qudit's T1 and T2 star.

Compare the policies
--------------------

.. list-table::
   :header-rows: 1
   :widths: 12 22 24 24 18

   * - Policy
     - Where idle time goes
     - What it needs from the control system
     - Typical use
     - Cost
   * - ``"asap"``
     - after a line's operations, before the next ``sync``
     - nothing
     - operations that must start at once; a comparison with ``"alap"``
     - none
   * - ``"alap"``
     - before a line's operations, after the previous ``sync``
     - nothing
     - the default: qudits are prepared right before they are used
     - none
   * - ``"rcp"``
     - after a line's operations, and wherever an operation waits for a
       lane
     - ``max_concurrent_drives`` and ``max_concurrent_readouts``; 4 drives
       and 2 readouts when not given
     - control electronics that play a limited number of pulses at once
     - a longer program when the lanes bind
   * - ``"alap_rcp"``
     - before a line's operations, and wherever an operation waits for a
       lane
     - the same as ``"rcp"``
     - limited lanes, with qudits prepared late
     - a longer program when the lanes bind

Every policy keeps the order on each line and tone, every ``sync`` and the
feedback latency. ``"rcp"`` and ``"alap_rcp"`` also keep a lane busy for
``line_switch_penalty_cycles`` of the ``ControlSystem`` after each
operation.

Under ``"asap"`` and ``"alap"`` the lanes are checked when the control
system states them (``ControlSystem(max_concurrent_drives=...)`` or
``max_concurrent_readouts=...``), with controllers or without. A program
placed past them is then placed as ``"rcp"`` places it, for ``"asap"``, or
as ``"alap_rcp"`` does, for ``"alap"``, and its ``options.schedule`` names
that policy.

.. _scheduling-stated-period:

Hold a loop to a period
-----------------------

A loop kept as a loop repeats at the period its rounds need: the
scheduler places rounds until each starts a fixed number of cycles after
the one before, and lines that nothing ties together may repeat at
periods of their own. A program whose rounds must come at a fixed rate,
whatever its gates take (a decoder that expects a round every so many
cycles, a recalibrated gate that is shorter or longer than the one it
replaces), states the period instead. A kernel writes
``pulse.round_period(duration)`` in the loop's body, an int number of
cycles or a time:

.. code-block:: python

   @pulse.kernel(unroll_threshold=0)
   def held(a, b):
       drive_a, drive_b = get_drive_line(a), get_drive_line(b)
       for _ in range(3):
           pulse.round_period(72)
           drive(drive_a, square(40, 0.25))
           drive(drive_b, square(16, 0.1))
       drive(drive_a, square(40, 0.25))
       drive(drive_b, square(16, 0.1))


   for policy in ("asap", "alap"):
       program = pulse.compile(held, quantum_system=system, schedule=policy).lower(d1, d2)
       print(policy, [(event.line, event.start_cycles) for event in program.schedule])

.. rust-code:: user_guide/scheduling.rs
   :region: fixed_period

.. code-block:: text
   :class: output

   asap [(0, 0), (1, 0), (0, 72), (1, 72), (0, 144), (1, 144), (0, 184), (1, 160)]
   alap [(0, 0), (1, 48), (0, 72), (1, 120), (0, 144), (1, 192), (0, 184), (1, 208)]

Without the statement the 40-cycle pulse would repeat every 40 cycles and
the 16-cycle one every 16. With it both repeat every 72, and each line
leaves the loop once its last round is done with it: line 0 at 184, line 1
at 160 (as late as possible, line 1's rounds end with the program). The statement stands once, anywhere at the top
level of the loop's body; in a branch, twice, in a function the loop calls
or outside a loop it is refused. The loop must be kept as a loop: a short
loop is written out round by round (see ``unroll_threshold`` in
:doc:`kernels`), so this kernel keeps every loop with
``unroll_threshold=0``. In the program's Pulse MLIR the period is the
``pulse.period_cycles`` attribute of the ``scf.for``, in cycles of the
program clock:

.. code-block:: python

   loop = [
       line.strip()
       for line in program.mlir().splitlines()
       if "scf.for" in line or "{pulse.period_cycles" in line
   ]
   print(loop[0].split(" iter_args")[0])
   print(loop[1])

.. rust-code:: user_guide/scheduling.rs
   :region: period_mlir

.. code-block:: text
   :class: output

   %2:4 = scf.for %arg0 = %c0 to %c3 step %c1
   } {pulse.period_cycles = 72 : i64}

Round k then starts ``period`` cycles after round k - 1, and each
operation of the body repeats every period:

- a round may run on while the next starts on other lines, as the rounds
  of a loop that states no period do, but each line's operations of one
  round end before its operations of the next begin;
- the loop is scheduled as the same loop without a period, each operation
  of a round starting no earlier than a period after it did in the round
  before (as late as possible: ending no later than a period before it does
  in the round after);
- where the first rounds (as late as possible, the last) would come out
  closer than the rest, as when an operation before the loop holds a line,
  they are placed where the others put them, whole periods away: every
  operation repeats every period from the first round to the last, and the
  program holds one loop however many rounds it has;
- under ``"alap"`` and ``"alap_rcp"``, where placing each operation as late
  as possible cannot keep the period, the schedule that starts each as
  soon as possible stands;
- each line the body uses leaves the loop once its last round is done
  with it;
- a line the body does not use is not touched: other work runs on it while
  the loop runs;
- a period shorter than the rounds can keep is refused, naming the loop
  and the least period it takes:
  ``this loop states a period of 16 cycles, and one round of it needs 40
  (24 more); raise pulse.period_cycles or shorten the round``.

Under every policy the least period a loop accepts is the period it runs
at without one: its lines, lanes and switch penalty cost the stated loop
what they cost the loop without a period. Where that loop repeats from its
first round, stating its period gives its schedule; where it settles only
after a few rounds, the stated loop places those first rounds at the
period too. (Under ``"asap"`` and ``"alap"``, a program placed over the
control system's limits is placed by ``"rcp"`` and ``"alap_rcp"`` instead,
with or without periods: a loop that states its period may keep the limits
where the loop without it does not, and then keeps that schedule.) A
refused period names, for each loop, the least period the kernel compiles
with; loops one kernel line states share it.

``program.timing.loops`` has one ``LoopTiming`` per loop kept as a loop,
read once per loop: its trips, the most cycles one round holds one line
(``held_cycles``: no period below it is accepted; lanes, switch
penalties, syncs and carried values may ask more), and for a loop that
states its period, the period and the kernel line that states it.
``print(program.timing)`` lists the loops that state one.

.. code-block:: python

   loop = program.timing.loops[0]
   print(loop.trips, loop.period_cycles, loop.held_cycles)

.. rust-code:: user_guide/scheduling.rs
   :region: period_view

.. code-block:: text
   :class: output

   3 72 40

A line with a delay starts each of its operations that much later in
every round, so its rounds are still one period apart, and the delay takes
no time from a round. The work does not grow with the loop's trip count. A
value a round makes and hands the next (an amplitude it updates each
round) is accepted as in a loop that states no period.

Over lines of several controllers, each controller holds its own rounds
to the period on its own clock: their rounds start within the
controllers' start uncertainty of each other (``clock_skew_cycles``, and
one cycle without a shared ``reference_clock_ghz``). The round boundary
is no ``sync``. What ties lines in the body keeps its own check: a
``sync`` in the round is held to ``alignment_tolerance_cycles``, and an
operation that depends on another controller's readout waits for its
feedback latency and both start uncertainties.

A loop that states its period is refused, naming the loop, where:

- ``pulse.period_cycles`` is on another op than an ``scf.for``, or is not
  a positive i64;
- its trip count is not a constant;
- its body holds a wait whose length is known only while it runs;
- the period is not a whole number of steps of the grid of the lines its
  body uses (``that is not a whole number of steps of the grid of the
  lines its body uses (8 cycles); state a multiple of 8``);
- its rounds cannot start a period apart: what a round needs (its lines,
  lanes and switch penalty, a value one round hands the next) takes more,
  or its rounds do not start one period apart.

A program another compiler hands you (:doc:`compilation`, "Loading a
scheduled function") keeps a stated period too: ``pulse.load(schedule=...)``
holds a loop to its period, and a function loaded as already scheduled is
checked against it: each operation, read
before its line's delay, repeats every period, no round holds a line
longer, and each line and tone the body uses leaves the loop no earlier
than its last round is done with it.

.. _schedule-summary:

Summarize a schedule
--------------------

``summary(program)`` says what one schedule takes of each resource, as
plain data: a ``dict`` of numbers and, per resource, a tuple of small
dicts. Two schedules of a kernel then compare with ``==``, a comprehension
or a loop; nothing else is needed. The function is in its own module,
loaded when it is first imported:

.. lang-only:: rust

   ``Scheduled::flat_usage`` reports drive and readout usage for fixed,
   straight-line schedules. It includes each declared lane limit and the
   controller diagnostics for the placed program.

.. code-block:: python
   :class: fragment

   from cudaq_pulse.summary import summary

   @pulse.kernel
   def three(a, b, c):
       da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
       drive(da, da.get_calibration(pulse.gates.X))
       drive(db, db.get_calibration(pulse.gates.X))
       drive(dc, dc.get_calibration(pulse.gates.X))
       drive(dc, dc.get_calibration(pulse.gates.X))
       sync(da, db, dc)

   lanes, no_lanes = pulse.ControlSystem(max_concurrent_drives=2), pulse.ControlSystem()
   rows = {
       policy: summary(
           pulse.compile(
               three,
               quantum_system=qs,
               control_system=lanes if "rcp" in policy else no_lanes,
               schedule=policy,
           ).lower(a, b, c)
       )
       for policy in ("asap", "alap", "rcp", "alap_rcp")
   }
   pprint.pprint(rows["rcp"], sort_dicts=False, width=88)

.. rust-code:: user_guide/scheduling.rs
   :region: schedule_usage

.. code-block:: text
   :class: output

   {'duration_cycles': 240,
    'clock_ghz': 2.0,
    'exact': True,
    'pulses': 4,
    'min_feedback_cycles': None,
    'lanes': {'drive': {'peak': 2, 'most': 2}, 'readout': {'peak': 0, 'most': None}},
    'lines': ({'line': 0,
               'role': 'drive',
               'qudit': 0,
               'controller': None,
               'pulses': 1,
               'busy_cycles': 80,
               'idle_cycles': 160,
               'tones': 1,
               'waveform_samples': 80},
              {'line': 1,
               'role': 'drive',
               'qudit': 1,
               'controller': None,
               'pulses': 1,
               'busy_cycles': 80,
               'idle_cycles': 160,
               'tones': 1,
               'waveform_samples': 80},
              {'line': 2,
               'role': 'drive',
               'qudit': 2,
               'controller': None,
               'pulses': 2,
               'busy_cycles': 160,
               'idle_cycles': 80,
               'tones': 1,
               'waveform_samples': 80}),
    'detectors': (),
    'links': (),
    'loops': (),
    'exceeded': (),
    'violation_count': 0}

.. rust-output::

   240 cycles at 2 GHz, 4 pulses
   drive peak 2 of 2, readout peak 0
   line qudit pulses busy_cycles idle_cycles tones waveform_samples
   0 0 1 80 160 1 80
   1 1 1 80 160 1 80
   2 2 2 160 80 1 80

Times are clock cycles of the program (keys that end in ``_cycles``);
``clock_ghz`` is there once, so ``cycles / clock_ghz`` is nanoseconds.

``lanes``
   By kind, the most drives and the most readouts at once (``peak``)
   against what the control system plays at once (``most``, ``None`` where
   it states none).

``lines``
   One entry per control line, ordered by qudit and role, each with its
   ``line`` number as ``ScheduledEvent.line`` gives it: two spellings of a
   kernel that fetch their lines in another order list them alike. An
   entry has the controller that drives the line, its pulses, the cycles it is busy
   and idle, its distinct tones and the samples of its distinct waveforms.

``detectors``
   Per detector of a controller: its readouts, the cycles they take and
   the cycles it is held for, with its recovery time.

``links``
   Per link of a classical call, and per controller for a link with an
   instance on each: its calls, the cycles its requests take to send, the
   most slots held at once against its slots, and the least slack of an
   answer. They are the figures of ``controller_usage`` and
   ``classical_report()``, read from them.

``loops``
   One entry per rolled loop, however often it runs: its trips, the loop
   it is in (``parent``), where its first round starts, its period, and
   per line, in the order of ``lines``, the line's own period, the cycles
   it is busy in a round and whether its last pulse ends the round.

``min_feedback_cycles``
   The fewest clock cycles from the end of a readout to the start of a
   drive or readout conditioned on that readout's outcome, over the whole
   program; ``None`` when nothing is conditioned on a readout.

``exact`` is false where the schedule does not fix the figures: timing
that can move while the program runs (``program.timing`` says where; the
figures are those of the schedule as placed), a module that still waits
for its float values (``program.generic``, summarized at its lowest wait
lengths), or pulses that can slide against one another, whose ``peak`` is
then ``None``. A branch counts as its busier arm. A program whose schedule
depends on its arguments' values has no summary (``UnsupportedError``).

The rows of the four policies, side by side, and the lines of two of them:

.. code-block:: python
   :class: fragment

   for policy, row in rows.items():
       limits = [found["limit"] for found in row["exceeded"]]
       print(policy, row["duration_cycles"], row["lanes"]["drive"]["peak"], limits)

   x, y = rows["asap"], rows["rcp"]
   print([{k: (p[k], q[k]) for k in p if p[k] != q[k]} for p, q in zip(x["lines"], y["lines"])])

.. rust-code:: user_guide/scheduling.rs
   :region: schedule_usage_compare

.. code-block:: text
   :class: output

   asap 160 3 []
   alap 160 3 []
   rcp 240 2 []
   alap_rcp 240 2 []
   [{'idle_cycles': (80, 160)}, {'idle_cycles': (80, 160)}, {'idle_cycles': (0, 80)}]

.. rust-output::

   asap 160 3 (0 violations)
   alap 160 3 (0 violations)
   rcp 240 2 (0 violations)
   alap_rcp 240 2 (0 violations)
   line 0 idle cycles 80 -> 160
   line 1 idle cycles 80 -> 160
   line 2 idle cycles 0 -> 80

With no lanes to keep to, ``"asap"`` and ``"alap"`` end 80 cycles sooner
and drive three lines at once, one more than the two lanes ``"rcp"`` and
``"alap_rcp"`` keep to. For the two lanes they would be placed as those
two place it.

``exceeded`` has one dict per limit, place and line the schedule is past:
what exceeds it (``where``: the control system, a controller as
``controllers[i]``, a link, a processor or a classical function; in a
control system of several controllers, a controller with a model is
``controllers[i] (model)``, as its violations name it, those of its shared
lines too, and the one controller of a system is ``controllers[0]``, with or
without a model); the limit's name (a field of
``ControlSystem``, ``Controller``, ``Link`` or ``Processor`` where it is
one) and the control line its violations name by number (``None`` where
they name none: a limit not of one line, a detector, a line several qudits
share, a controller's clock); how many violations it has (``count``); the
``value`` furthest past its ``bound``, in ``unit`` (for a detector, the
cycle a readout starts at against the cycle the detector is free); and the
first ``cycle`` it is found at (``None`` where its violations name none).
A line that does not start or last whole steps of its controller's own
clock is named in its violations by qudit (``line d3 moves in timesteps of
4 cycles; ...``), not by controller or number: its entry has ``where`` and
``line`` ``None``, and there is one such entry per line. A violation whose
text no entry reads, such as one made by hand, still counts, in an entry
whose fields are ``None`` but ``count``. ``violation_count`` is the number
of violations, the sum of the counts.

A schedule that is refused
~~~~~~~~~~~~~~~~~~~~~~~~~~

A program past a limit of its controller does not lower:
``compiled.lower(*args)`` raises ``ControllerLimitError``, whose
``violations`` word each limit exceeded and whose ``exceeded`` has the
same entries as a summary, read from those texts the first time it is
asked for. ``summary(compiled, *args)`` takes the
arguments of the call and gives the summary of the schedule that was
refused, with every limit it is past; for a schedule within its limits it
is ``summary(compiled.lower(*args))``.

.. lang-only:: rust

   Lower with ``check_program_limits: false`` to inspect the placement.
   ``flat_usage`` runs the controller checks and gives the first cycle
   at which each lane limit is exceeded.

.. code-block:: python
   :class: fragment

   small = pulse.ControlSystem(controllers=[pulse.Controller(max_pulses=3)], max_concurrent_drives=2)
   compiled = pulse.compile(three, quantum_system=qs, control_system=small, schedule="asap")
   row = summary(compiled, a, b, c)
   print(row["duration_cycles"], row["violation_count"])
   pprint.pprint(row["exceeded"], sort_dicts=False, width=88)

.. rust-code:: user_guide/scheduling.rs
   :region: schedule_usage_refused

.. code-block:: text
   :class: output

   160 2
   ({'where': 'controllers[0]',
     'limit': 'max_pulses',
     'line': None,
     'count': 1,
     'value': 4,
     'bound': 3,
     'unit': 'pulses',
     'cycle': None},
    {'where': 'control system',
     'limit': 'max_concurrent_drives',
     'line': None,
     'count': 1,
     'value': 3,
     'bound': 2,
     'unit': 'drives',
     'cycle': 0})

.. rust-output::

   160 2
   controllers[0]: 4 drives and readouts, a rolled loop's body counted once; the controller holds at most 3
   control system: 3 drives at once, limit 2, first exceeded at cycle 0

A violation inside a rolled loop is one in every round, and
``ControllerLimitError.violations`` lists each; its entry counts them, so
``exceeded`` has as many entries however many rounds the loop plays:

.. code-block:: python
   :class: fragment

   @pulse.kernel(unroll_threshold=0)
   def rounds(a, n: int):
       d = get_drive_line(a)
       for _ in range(n):
           drive(d, square(16, 0.1))

   short = pulse.ControlSystem(controllers=[pulse.Controller(min_pulse_cycles=64)])
   compiled = pulse.compile(rounds, quantum_system=qs, control_system=short, schedule="asap")
   try:
       compiled.lower(a, 100_000)
   except pulse.controller.ControllerLimitError as error:
       print(len(error.violations), error.violations[1])
       pprint.pprint(error.exceeded, sort_dicts=False, width=88)

.. rust-code:: user_guide/scheduling.rs
   :region: short_pulse_rounds

.. code-block:: text
   :class: output

   100000 line 0 (drive of qudit 0): the drive at 16 lasts 16 cycles; the controller plays none shorter than 64 (Controller.min_pulse_cycles)
   ({'where': 'controllers[0]',
     'limit': 'min_pulse_cycles',
     'line': 0,
     'count': 100000,
     'value': 16,
     'bound': 64,
     'unit': 'cycles',
     'cycle': 0},)

.. rust-output::

   100000 line 0 (drive of qudit 0): the drive at 16 lasts 16 cycles; the controller plays none shorter than 64 (Controller.min_pulse_cycles)
   line 0: 100000 violations, shortest 16 cycles, minimum 64 cycles, first at 0

.. lang-only:: rust

   A large minimum-pulse failure retains a summary and a bounded set of
   individual diagnostics. The count includes all executions of the
   retained loops in the native schedule.

Python reads summary entries when ``exceeded`` or ``summary`` asks for them.
A ``lower()`` that refuses a program makes none.

Schedules inside schedules
--------------------------

A kernel declared with ``@pulse.kernel(schedule="asap")`` or
``schedule="alap"`` and called from another kernel is scheduled on its own
with that policy, and then placed whole by its caller's policy. Its
internal timing is the same wherever it is called.
``pulse.compile(..., flatten_schedules=True)`` ignores the policies of the
called kernels and schedules the whole program with one:

.. lang-only:: rust

   Use ``block`` inside the kernel to give a group of operations its own
   scheduling policy. The ASAP block keeps its internal timing. Operations
   written directly in this caller use its ALAP policy.

.. code-block:: python

   @pulse.kernel(schedule="asap")
   def start_together(a, b):
       drive_a = get_drive_line(a)
       drive_b = get_drive_line(b)
       flip_b = drive_b.get_calibration(pulse.gates.X)
       drive(drive_a, drive_a.get_calibration(pulse.gates.X))
       drive(drive_b, flip_b)
       drive(drive_b, flip_b)


   @pulse.kernel
   def caller(a, b):
       start_together(a, b)
       sync(get_drive_line(a), get_drive_line(b))


   for flatten in (False, True):
       compiled = pulse.compile(caller, quantum_system=system, flatten_schedules=flatten)
       program = compiled.lower(d1, d2)
       print(f"flatten_schedules={flatten}: D1's pulse starts at cycle {starts(program, 0)}")

.. rust-code:: user_guide/scheduling.rs
   :region: schedule_block

.. code-block:: text
   :class: output

   flatten_schedules=False: D1's pulse starts at cycle 0
   flatten_schedules=True: D1's pulse starts at cycle 80

.. rust-output::

   flatten=false: D1's pulse starts at cycle 0
   flatten=true: D1's pulse starts at cycle 80

``caller`` is scheduled as late as possible. Inside ``start_together`` the
two lines still start together; flattened, D1's pulse moves up to the
``sync``.

``"rcp"`` and ``"alap_rcp"`` apply to a whole program: only
``pulse.compile`` takes them, and a program that calls kernels with their
own ``schedule=`` is compiled under them with ``flatten_schedules=True``.
``@pulse.kernel(max_duration_cycles=n)`` makes compiling fail when the
kernel can take more than ``n`` cycles. See "Per-kernel schedules" and
"Duration budgets" in :doc:`compilation`.

What a control system adds
--------------------------

A ``ControlSystem`` states what the electronics need in time, and the
scheduler keeps to it:

Feedback latency
   ``Controller(feedback_latency_cycles=...)`` is the least time from the
   end of a readout to the start of an operation that depends on its
   outcome. Every policy waits it. See :doc:`../targets/transmons/tutorials/control_systems`.

Latency between controllers
   When one controller reads a qudit and another plays the pulse that
   depends on the outcome, the reader's ``peer_latency_cycles`` and both
   controllers' start uncertainty are added. See
   :doc:`../targets/transmons/tutorials/control_systems` and "Clocks" in
   :doc:`control_systems`.

Lanes
   ``ControlSystem(max_concurrent_drives=..., max_concurrent_readouts=...)``
   are the most drives and readouts the system plays at once. ``"rcp"``
   and ``"alap_rcp"`` place by them, and they are checked under every
   policy, with controllers or without. See :doc:`../targets/transmons/tutorials/kernel_to_controller`.

Timesteps
   A controller with ``cycles_per_timestep`` starts and ends operations
   only on its :ref:`timesteps <timestep>`, and every operation on its
   lines must start and last whole timesteps. ``pulse.round_duration``
   rounds a length to them. See "Clocks" in :doc:`control_systems`.

Read a schedule yourself
------------------------

``kernel.lower(*arguments)`` and ``compiled.lower(*arguments)`` return the
scheduled program of one call. Its ``schedule`` lists the drives, readouts
and waits as ``ScheduledEvent`` objects with a ``kind``, a ``line``, the
``qudit`` of that line, and ``start`` and ``end`` in cycles:

.. code-block:: python

   program = prepare_and_reset.lower(*arguments)

   print(f"{'kind':8} {'line':>4} {'qudit':>5} {'start':>5} {'end':>5}")
   for event in program.schedule:
       print(f"{event.kind:8} {event.line:>4} {event.qudit:>5} {event.start:>5} {event.end:>5}")

   print("policy:", program.options.schedule)
   print("duration:", program.duration)
   print("segments:", len(program.segments()))

.. rust-code:: user_guide/scheduling.rs
   :region: read_schedule

.. code-block:: text
   :class: output

   kind     line qudit start   end
   drive       0     0   160   240
   drive       1     1    80   160
   drive       1     1   160   240
   drive       2     2     0   240
   readout     3     2   240   840
   drive       2     2   840   920
   policy: alap
   duration: 460 ns
   segments: 1

.. rust-output::

   kind     line qudit start   end
   drive       0     0   160   240
   drive       1     1    80   160
   drive       1     1   160   240
   drive       2     2     0   240
   readout     3     2   240   840
   drive       2     2   840   920
   duration: 460 ns
   segments: 1

``program.duration`` is the latest end of the program's operations, as a
time. ``program.segments()`` lists the stretches of the program between
waits whose length is known only when it runs; a program without such
waits has one segment, and all of its start cycles are fixed.

.. _schedule-timeline:

.. lang-only:: python

   ``program.timeline()`` draws the schedule with matplotlib (the ``[viz]``
   extra), one row per line.

.. lang-only:: rust

   ``Timeline::from_schedule`` lays out one row per line. The event limit
   bounds how far it can expand repeated schedules before drawing the SVG.

.. code-block:: python
   :class: viz

   figure = program.timeline(title="prepare_and_reset, as late as possible")
   figure.savefig("prepare_and_reset.svg")

.. rust-code:: user_guide/scheduling.rs
   :region: timeline

What the control electronics receive
------------------------------------

A controller backend receives every event of the scheduled program with
its start and its length in cycles of the program clock. A backend places
every event at its start and does not schedule again; see "Exporting a
program" in :doc:`backend_program`. On a control system of several
controllers, each controller receives the events of its own lines, and a
controller that runs its own clock receives them in its own cycles.

:doc:`../tutorials/control_electronics` follows a program from the kernel
to the instruments, and :doc:`../targets/transmons/tutorials/kernel_to_controller` writes a
small backend that plays one.

Where to go next
----------------

- :doc:`compilation`: every option of ``pulse.compile``, per-kernel
  schedules, duration budgets and idle replacement.
- :doc:`../tutorials/several_qubits`: ``sync`` and the two basic policies,
  step by step.
- :doc:`../targets/transmons/tutorials/control_systems`: how feedback latency, several
  controllers and drive lanes change one program.
- :doc:`../architecture/mlir_passes`: the schedule passes behind the
  policies.
