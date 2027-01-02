..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Describe Your Control System
============================

.. meta::
   :description: Describe your control electronics to the compiler: each controller, its lines, clocks, waveform memory and limits, for FPGA and AWG control stacks.

This page covers how to describe control electronics to the compiler: each
controller, its lines, its clocks, its waveform memory and its limits. It
is for people who own the control electronics. To derive these fields from
the parts of your instruments instead (sequencers, converters, tone banks,
cables and wires), see :doc:`hardware_composition`.

.. contents:: On this page
   :local:
   :depth: 1

Fields
------

A control system is made of four kinds of object. The API reference has the
full text of each: :doc:`../api/quantum_systems` for ``Controller`` and
``ControlSystem``, :doc:`../api/classical` for ``Link``, and
:doc:`../api/controller` for the lines and ``UpdateBus``.

pulse.Controller
~~~~~~~~~~~~~~~~

One controller: what it can run, its wiring and its processors. Every
limit is in its own clock cycles.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Field
     - Default
     - What to put there
   * - ``clock_ghz``
     - ``None``
     - The controller's clock; ``None`` is the program clock. It must be a
       whole-cycle ratio of the program clock.
   * - ``cycles_per_timestep``
     - 1
     - The controller starts and times operations only every this many of
       its own cycles.
   * - ``instruction_cycles``
     - 1
     - The controller issues one instruction per this many cycles: two
       operations on one line start exactly this far apart, or at least
       ``instruction_cycles + min_idle_cycles`` apart; across a wait whose
       length a run gives, at every length within its bounds. Waits that
       take their length from one answer are checked as if each could take
       any length in its bounds on its own: no program they can break
       compiles, and one whose shared lengths never break the spacing may be
       refused.
   * - ``min_idle_cycles``
     - 0
     - The least the controller idles between two operations on one line.
   * - ``min_pulse_cycles``
     - 0
     - The shortest drive, readout or probe its lines play; 0 is no limit.
   * - ``max_pulse_cycles``
     - ``None``
     - The longest drive, readout or probe its lines play; ``None`` is no
       limit. It may not be below ``min_pulse_cycles``.
   * - ``sample_rate_ghz``
     - ``None``
     - The rate its lines play samples at; ``None`` is one per cycle of
       its clock. Its ratio to the clock may be a fraction.
   * - ``waveform_memory_samples``
     - ``None``
     - What one waveform memory holds, in samples at ``sample_rate_ghz``.
   * - ``max_frequencies_per_line``
     - ``None``
     - The distinct frequencies one line plays over a program.
   * - ``max_amplitude``
     - ``None``
     - The largest magnitude of a sample its lines play; ``None`` is no
       limit.
   * - ``detectors``
     - ``{}``
     - The detector reading each qudit.
   * - ``detector_recovery_cycles``
     - 0
     - A readout holds its detector for its duration plus this many
       cycles.
   * - ``feedback_latency_cycles``
     - 0
     - The least time from the end of a readout to the start of any
       operation that depends on its outcome.
   * - ``max_pulses``
     - ``None``
     - The most drives, readouts and probes one program holds; ``None`` is no
       limit. A controller that supports ``"loop"`` holds the body of a
       rolled loop once; for any other, every iteration counts.
   * - ``max_fine_delay_ns``
     - 0.0
     - The longest delay, below one grid step, each line can add to its
       output, a time or a number of ns; 0 is none.
   * - ``fine_delay_step_ns``
     - 0.0
     - The step that fine delay comes in, a time or a number of ns, at
       most ``max_fine_delay_ns``: each line's fine delay is the whole
       number of steps nearest the rest of its delay, up to the range in
       whole steps, and a rest more than half a step from every such step
       is refused; 0 is any delay up to ``max_fine_delay_ns``.
   * - ``alignment_tolerance_cycles``
     - 0
     - How far its pulses may land from where they are meant to be on
       other controllers, and, without fine delay, how far a line's delay
       may be from a whole number of grid steps.
   * - ``supports_timeouts``
     - ``True``
     - Whether the controller can stop waiting for an answer after a
       timeout.
   * - ``max_instructions``
     - ``None``
     - The instructions one program may hold: the events of the
       controller's export, a rolled loop's body once on a controller that
       runs loops; ``None`` is no limit.
   * - ``max_program_duration``
     - ``None``
     - The longest program the controller runs, a time or a number of ns;
       ``None`` is no limit. It counts the program to its last operation on
       a line: an acquisition window (``pulse.acquire``), which sits on no
       line, and the stop dead time after it are not counted
       (``shot_duration`` counts them).
   * - ``max_line_instructions``
     - ``{}``
     - The instructions one line holds of a program, by its role
       (``"drive"``, ``"readout"``, ``"coupling"``); a line's own
       ``max_instructions`` wins. See
       :ref:`control-systems-line-instructions`.
   * - ``max_condition_readouts``
     - ``None``
     - The readouts one operation's playing may depend on, through nested
       measured ``if`` statements; ``None`` is no limit.
   * - ``waveform_memory``
     - ``"per_line"``
     - ``"per_line"`` (each line has a memory of
       ``waveform_memory_samples``) or ``"shared"`` (one memory serves
       every line).
   * - ``persistent_frames``
     - ``False``
     - Whether the tone state of each tone, its frequency and phase,
       persists from one shot to the next.
   * - ``blocks_on_calls``
     - ``False``
     - Whether the controller plays nothing while one of its classical
       calls is out.
   * - ``drive_lines``
     - ``()``
     - The drive lines it plays, each a ``DriveLine`` or a bare carrier
       index for an undelayed line. The only controller of a system that
       lists none plays every line.
   * - ``readout_lines``
     - ``()``
     - The readout lines it plays, each a ``ReadoutLine`` or a bare
       carrier index for an undelayed line.
   * - ``update_buses``
     - ``()``
     - The groups of its lines whose updates share one bus
       (``UpdateBus``), which carries one update at a time.
   * - ``space_updates``
     - ``False``
     - Whether compiling spaces the updates on its update buses instead of
       refusing them.
   * - ``peer_latency_cycles``
     - ``None``
     - The time an outcome this controller reads takes to reach another
       controller, in this controller's own cycles: one number for every
       receiver, or a mapping from the receiving controller's index.
       ``None`` states none: an outcome counts 0, and a program in which
       another controller plays after a run-time wait on this one does
       not compile.
   * - ``clock_skew_cycles``
     - 0
     - How far its clock may be from the system's.
   * - ``supports``
     - ``None``
     - Its capabilities; ``None`` is everything. A program that needs one
       it lacks fails to compile.
   * - ``backend``
     - ``None``
     - The controller backend that lowers its programs: an installed
       backend's entry-point name, or the backend object itself, bound to
       what it emits for (see :ref:`Using a backend <writing-backends-using>`).
   * - ``model``
     - ``None``
     - With ``version``, identifies the description it was made from.
   * - ``version``
     - ``None``
     - With ``model``, identifies the description it was made from.
   * - ``processors``
     - ``()``
     - Its classical processors (``Processor``): the classical functions
       it computes itself, and their limits.
   * - ``max_slew_per_ns``
     - ``None``
     - The most a drive's envelope may change in one ns on each of its
       drive lines that states no limit of its own, in units of full scale
       (an amplitude of 1); ``None`` is no limit. See
       :ref:`control-systems-line-output`.
   * - ``max_frequency_offset_hz``
     - ``None``
     - The farthest, in Hz, a tone may be from the frequency of its drive
       line, on each of its drive lines that states no limit of its own;
       ``None`` is no limit.
   * - ``shot``
     - ``None``
     - What one shot costs the controller beside its program, a
       ``cudaq_pulse.controller.Shot``: its ``overhead`` between shots, the
       ``result_transfer`` of each readout's result and the ``period`` its
       shots start on, each a time or a number of ns. See
       :ref:`timing-one-shot`.

pulse.ControlSystem
~~~~~~~~~~~~~~~~~~~

The controllers of one QPU and what connects them.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Field
     - Default
     - What to put there
   * - ``controllers``
     - ``()``
     - The controllers of the QPU. A system without controllers states
       only its links, lanes, reference clock and line delays, and
       nothing checks what its controllers can run.
   * - ``links``
     - ``{}``
     - The links to classical services, by name. A classical function's
       ``link=`` names one or gives its id, its position; the first is
       link 0, the default.
   * - ``max_concurrent_drives``
     - ``None``
     - The most drives the system plays at once, counted on every
       controller. ``None``: the ``rcp`` schedules play at most 4 at
       once, and nothing else checks them.
   * - ``max_concurrent_readouts``
     - ``None``
     - The most readouts and probes the system plays at once, counted on
       every controller. ``None``: the ``rcp`` schedules play at most 2 at
       once, and nothing else checks them.
   * - ``line_switch_penalty_cycles``
     - 0
     - Under the ``rcp`` and ``alap_rcp`` schedules, a lane stays busy for
       this many cycles after each drive or readout on it, so the next
       one on that lane starts at least that much later. ``asap`` and
       ``alap`` do not use it.
   * - ``reference_clock_ghz``
     - ``None``
     - A clock every controller locks to, if they share one: each
       controller's clock must be a whole multiple of it.

pulse.Link
~~~~~~~~~~

What one link to a classical service costs, for scheduling.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Field
     - Default
     - What to put there
   * - ``fixed_ns``
     - 0.0
     - The fixed cost of sending a request, a time or a number of ns.
   * - ``bytes_per_ns``
     - 0.0
     - The link's bandwidth; 0 is unlimited. A request holds the link for
       ``fixed_ns + bytes / bytes_per_ns``, at least one clock cycle.
   * - ``feedback_ns``
     - 0.0
     - The time from an answer arriving to a pulse being able to use it,
       a time or a number of ns; added to every latency.
   * - ``slots``
     - 64
     - How many requests the link holds at once, each from its submission
       until its answer is due.
   * - ``slot_bytes``
     - 1024
     - The largest request or answer, its 24-byte header included.
   * - ``controllers``
     - ``None``
     - The controllers of the control system the link reaches; ``None``
       is all of them.
   * - ``per_controller``
     - ``False``
     - Whether each controller the link reaches has an instance of its
       own, with its own slots.

DriveLine and ReadoutLine
~~~~~~~~~~~~~~~~~~~~~~~~~

A line of a controller, from ``cudaq_pulse.controller``, in the
controller's ``drive_lines`` or ``readout_lines``. A bare carrier index
there is an undelayed line.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Field
     - Default
     - What to put there
   * - ``qudits``
     - required
     - The qudit the line drives or reads out, by carrier index, or a list
       of them for a line that reaches several.
   * - ``delay_ns``
     - 0.0
     - Its calibrated delay, a time or a number of ns.
   * - ``max_concurrent_tones``
     - 1
     - The most tones it plays at once; at most the qudits it reaches.
   * - ``broadcast``
     - ``False``
     - Whether its one tone reaches all its qudits at once: for a
       ``DriveLine`` given a list of qudits. A ``ReadoutLine`` given a
       list of qudits refuses ``broadcast=True`` with an
       ``UnsupportedError``.
   * - ``frequency_hz``
     - ``None``
     - The frequency a broadcast line states for its tone; it may be left
       out when the line's qudits share one frequency. Only with
       ``broadcast=True``.
   * - ``max_slew_per_ns``
     - ``None``
     - For a ``DriveLine``: the most a drive's envelope may change in one ns
       on this line, in place of its controller's; ``None`` takes the
       controller's, ``math.inf`` is no limit.
   * - ``max_frequency_offset_hz``
     - ``None``
     - For a ``DriveLine``: the farthest, in Hz, a tone it plays may be
       from the line's frequency, in place of its controller's; ``None``
       takes the controller's, ``math.inf`` is no limit.
   * - ``name``
     - ``None``
     - The name a kernel takes the line by, ``get_drive_line(q,
       line="ef")``; required where two lines of a role reach one qudit.
       See :ref:`control-systems-named-lines`.
   * - ``transition``
     - ``None``
     - The ``(lower, upper)`` levels a ``DriveLine`` drives, its tone at
       that transition's frequency, or that a ``ReadoutLine``'s probe
       distinguishes. ``None``: the default transition of the system's
       model.
   * - ``amplitude_scale_rad_per_ns``
     - ``None``
     - ``DriveLine`` only: the Rabi rate in rad/ns of its transition for a
       pulse of amplitude 1. ``None``: each qudit's ``Drive`` gives it.
   * - ``calibrations``
     - ``None``
     - ``DriveLine`` only: calibrated pulses by gate, as a qudit's, which
       ``line.get_calibration(gate)`` gives in a kernel (the line has no
       other view of them); a gate given alone is of the line's transition.

.. _control-systems-line-output:

How fast a line's output may change
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An output stage limits how fast its output can change (an acousto-optic
modulator's rise, a filter's bandwidth) and how far from its frequency a
tone can sit. A drive line states both, or its controller states them for
every drive line that states none:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.controller import DriveLine

   box = pulse.Controller(
       max_slew_per_ns=0.05,
       drive_lines=[DriveLine(0, max_slew_per_ns=0.2), 1],
       readout_lines=[0, 1],
   )

.. rust-code:: user_guide/control_systems.rs
   :region: slew_limits

.. lang-only:: rust

   Put this controller in the system file's ``control_system.controllers``
   list. Rust checks each drive's slew and frequency offset and adds
   simultaneous envelope steps on a shared output. Rust walks every
   iteration of a rolled loop for these checks.

The line of qudit 0 changes by at most 0.2 of full scale per ns, the line of
qudit 1 by at most 0.05. The slew of a drive is read from the samples its
line plays, at the controller's ``sample_rate_ghz`` (else one per cycle of
its clock): the largest change from one sample to the next, divided by the
time between them, for every kind of waveform alike, and with the steps at
its ends: from idle (0) into its first sample and from its last sample back
to idle. A square of amplitude 0.1 played at one sample per ns so steps by
0.1 per ns at each edge; a ramp or a Gaussian whose ends are near 0 steps
less. Where a drive starts as another on the same tone ends, at the same
phase, the step between them is the difference of their samples, so a
pulse built from a rising edge, a flat top and a falling edge played back
to back is read as one. Where the phase changes there, the step is the
change the line plays, which plays each sample times ``e^(-i phase)``: the
later drive's first sample turned back by that change of phase, less the
earlier one's last sample (a turn by 0.5 rad between two squares of 0.1
steps by ``abs(0.1 * cmath.exp(-0.5j) - 0.1)``, 0.0495; a phase turned by a
whole number of turns is no change). Where the tone's
frequency changes, or a phase is known only at run time, the step is
counted as the sum of the two samples' magnitudes, the most it can be. Each
arm of a branch, and each round of a loop, rolled or not, is read with what plays
before and after it; a kept loop is read from five of its rounds whatever
its count (the first, the second, which stands for every round but the
first and the last, and the last, with the rounds beside them), unless its
rounds change a tone's frequency or turn a phase other than right before a
drive, or a branch in it reads a measurement of the loop: those are read
round by round.

A line that several qudits share (``DriveLine([0, 1],
max_concurrent_tones=2, max_slew_per_ns=0.15)``) plays the sum of their
tones. Where drives of two or more of them step at one instant (they start
or stop together, or one starts where another ends), the step of the
output is taken as the sum of the sizes of their steps. That is the step
when their tones are in phase at that instant, and the most it can be when
they are not, so two squares of 0.1 that start together on such a line are
refused under 0.15 whatever their frequencies and phases. Where one of
those steps is past the limit on its own, the error names both: that step,
and the larger step of the output.

A line under its controller's limit that has none of its own states it
with ``math.inf``: ``DriveLine(0, max_slew_per_ns=math.inf)`` plays without a
slew limit beside lines that keep the controller's. JSON has no infinity,
so ``as_dict()`` and a system file write it as the string ``"inf"``, which
the system-file reader reads back for these two limits.

``max_frequency_offset_hz`` bounds the tone of every drive on the line: its
frequency, after any ``set_frequency`` or ``shift_frequency``, may be at
most that far from the line's frequency (its qudit's 0-1 drive frequency,
or a broadcast line's ``frequency_hz``).

A drive past a limit fails to compile with a ``ControllerLimitError`` that
names the line, the limit and the class that states it, the drive and its
time; ``exceeded`` lists it with ``limit`` ``"max_slew_per_ns"`` or
``"max_frequency_offset_hz"``. A drive whose amplitude or frequency is a
float argument of the kernel is checked when a call gives it its value; one
whose envelope or frequency is computed while the program runs (from a
measurement or a classical call's answer) cannot be read in advance, and on
a line with the limit it is refused. These limits belong to the control
system: ``as_dict()`` and a system file hold them where they are stated,
and no export lists them.

UpdateBus
~~~~~~~~~

A bus that carries the updates of a group of a controller's lines one at a
time, from ``cudaq_pulse.controller``, in the controller's
``update_buses``.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Field
     - Default
     - What to put there
   * - ``drive_lines``
     - ``()``
     - The drive lines on the bus, by carrier index.
   * - ``readout_lines``
     - ``()``
     - The readout lines on the bus, by carrier index.
   * - ``cycles_per_update``
     - 1
     - The cycles of the controller's clock one update holds the bus
       for.

What your electronics must provide
----------------------------------

For programs that call classical code during a shot (see
:doc:`classical_calls`):

A controller that runs these programs needs, beyond its pulse sequencer: a
way to send a request on a link at a scheduled time and to receive the
answer into registers; branching on an answer; frequency, phase and
amplitude updates from an answer; and, for variable waits, a wait whose
length comes from a register, after which the rest of the segment is released
together. The emulation artifact gives every event its segment and its time
from the segment's start for that purpose. A segment holds the lines of its
barrier's timeline, so segments of different timelines move independently: an
segment's shift adds to that of the segment it follows, which is the one before
it unless the segment names another in ``after``.

A worked program
----------------

This controller has a 1 GHz clock, starts an instruction every 4 cycles,
and needs 200 cycles to act on a measurement:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import PhysicalQudit

   box = pulse.Controller(
       clock_ghz=1.0,
       cycles_per_timestep=4,
       sample_rate_ghz=1.0,
       min_pulse_cycles=16,
       waveform_memory_samples=16384,
       max_frequencies_per_line=4,
       max_amplitude=1.0,
       feedback_latency_cycles=200,
   )

.. rust-code:: user_guide/control_systems.rs
   :region: controller

A control system holds the controllers. One controller that lists no lines
plays every line. The control system belongs to the quantum system, here
one qubit at 5 GHz:

.. code-block:: python

   control_system = pulse.ControlSystem(controllers=[box])

   qudit = PhysicalQudit(
       index=0,
       frequency_hz=5.0e9,
       t1_us=50.0,
       t2_star_us=30.0,
       anharmonicity_hz=-2.0e8,
   )
   system = pulse.quantum_system(
       name="one-qubit",
       qudits={0: qudit},
       clock_ghz=1.0,
       control_system=control_system,
   )
   print(len(control_system.controllers), "controller")
   print("clock:", system.clock_ghz, "GHz")

.. rust-code:: user_guide/control_systems.rs
   :region: system

.. code-block:: text
   :class: output

   1 controller
   clock: 1.0 GHz

The kernel is an active reset: a π pulse, a readout, and a second π pulse
only if the qubit read 1:

.. code-block:: python

   @pulse.kernel
   def active_reset(
       qudit,
       flip_duration,
       flip_sigma,
       flip_amplitude: float,
       readout_duration,
   ):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       flip = gaussian(flip_duration, flip_amplitude, flip_sigma)

       drive(drive_line, flip)
       sync(drive_line, readout_line)
       outcome = readout(readout_line, square(readout_duration, 0.05))

       sync(drive_line, readout_line)
       if outcome:
           drive(drive_line, flip)

.. rust-code:: user_guide/control_systems.rs
   :region: reset

``lower`` compiles the call for the quantum system of its qudit, control
system included, and schedules it. The conditional pulse starts 200 cycles
after the readout ends, the controller's feedback latency:

.. code-block:: python

   scheduled = active_reset.lower(
       system.qudits[0],
       flip_duration=40 * pulse.ns,
       flip_sigma=10 * pulse.ns,
       flip_amplitude=0.5,
       readout_duration=200 * pulse.ns,
   )
   print("length:", scheduled.duration)
   print(f"{'kind':8} {'line':>4} {'start':>6} {'end':>6}")
   for event in scheduled.schedule:
       print(f"{event.kind:8} {event.line:>4} {event.start:>6} {event.end:>6}")

.. rust-code:: user_guide/control_systems.rs
   :region: schedule

.. code-block:: text
   :class: output

   length: 480 ns
   kind     line  start    end
   drive       0      0     40
   readout     1     40    240
   drive       0    440    480

:doc:`../tutorials/control_electronics` has the rest: what the compiler
refuses, and the program a backend reads.

.. _control-systems-clocks:

Clocks
------

A kernel counts time in cycles of the quantum system's program clock,
``QuantumSystem.clock_ghz`` (``pulse.quantum_system(..., clock_ghz=)``, else the
quantum system's own); a duration written as a time converts to them when the kernel
compiles (see :ref:`durations`). A controller may run its own clock,
``Controller.clock_ghz``, at a whole-cycle ratio of it; may start
and time operations only every ``Controller.cycles_per_timestep`` of
its own cycles (default 1); and may play samples at
``Controller.sample_rate_ghz`` (default one per cycle of its clock),
at any ratio of whole numbers to its clock.

.. _timestep:

A line's **timestep** is the shortest time, in program cycles, at whose
multiples its controller can start and end operations: the fewest whole
program cycles that are a whole number of the controller's steps and of
its samples. On the program clock with one sample per cycle it is
``cycles_per_timestep``; at ``a / b`` of the program clock (in lowest
terms), with one cycle per step, it is ``b``; at 2.4 GHz samples on a
1 GHz clock it is 5 cycles, 12 samples. A length off the samples is an
error like any other off its timesteps; it is never rounded.

The scheduler places every operation on whole timesteps of its line and
meets a sync on a multiple of every synced line's timestep. A wait of a
constant length lasts the whole timesteps that cover it: ``wait(line, 5)``
on a line of 2-cycle timesteps lasts 6. A wait whose length comes from a
``float`` argument is not specialized on it: each call checks that its
length is a whole number of timesteps, and refuses one that is not with
the nearest lengths. A wait whose length comes from an answer at run time
waits until the next whole timestep of the program (``T`` cycles, the
lowest common multiple of the lines' timesteps): the frontend writes the
rounding into the length's expression, ``mul(floor_div(add(n, T - 1), T),
T)`` of the answer's ``n`` cycles, so emulation and the controller wait the
same. With lines that move in 2-cycle timesteps an answer of 17 waits 18. A
drive or readout length that is not a whole number
of timesteps fails to compile with ``ControllerLimitError``, which names
the line and the fix:
``line d3 moves in timesteps of 4 cycles; 22 cycles isn't a whole number of
timesteps``. ``pulse.round_duration(line, duration)`` in a kernel rounds a
length to whole timesteps (``direction="up"`` by default, ``"down"`` or
``"nearest"``, or a ``pulse.RoundDirection``), so a kernel can be written
for any controller::

    drive(line, gaussian(pulse.round_duration(line, 41), 0.1, 10.0))

The export counts the controller's own cycles: ``clock_ghz`` is the
controller's clock, and when that is not the program clock the export also
gives ``program_clock_ghz``, converts every time to the controller's cycles
(exactly for operations on its lines; rounded up for classical calls and
segments) and scales each waveform's time parameters (``duration``,
``sigma``, ``beta``, ``risefall``) with them. A program for a controller at
the program clock is unchanged. ``ControlSystem(reference_clock_ghz=...)``
states a clock the controllers share; every controller's clock must be a
whole multiple of it, and the export gives it as ``reference_clock_ghz``.
Without one, each controller's start is known only to within one of its own
cycles, which budgets between controllers count.

Each ``pulse.Controller`` of a control system may run its own clock.
Without a declared ``"clock_ghz"`` the quantum system's program clock is the
fastest controller clock when it is a whole multiple of every other; clocks
that are not are a ``QuantumSystemDefinitionError`` listing the program clocks
that would work, never one picked for you. Every line is then scheduled on
the timesteps of the controller that plays it, and checked against that
controller's limits in its own cycles. A sync, and a wait whose length
comes from a classical answer, meet where every line's timesteps do. A
kernel with runtime qudits is scheduled for the qudits each call binds: the
call's lines are on the timesteps of their own controllers, with their
delays and their controllers' latencies, and the call's schedule is the one
the same kernel written for those qudits has. What its trace takes of a
runtime qudit's line is taken for the qudit a call binds too: a duration
from ``round_duration``, the timestep a ``float`` wait length is checked
on, the rate ``custom()`` is sampled at. Where the controllers differ in
their timesteps or sample rates, such a kernel has one program for each
distinct combination of them its runtime qudits' lines have: the first
call with a new combination traces the kernel, running its Python once as
compiling the kernel written for those qudits would, and the calls with
the same combination share that program; a kernel that takes none of
these is traced once for every call. A line's delay is split by
its own controller's fine delay, and every schedule keeps an operation that depends
on a readout for the reading controller's ``feedback_latency_cycles``
converted to program cycles, counted from where the readout ends on its
delayed line (its fine delay rounded up to a cycle).
``custom(duration, f)`` samples ``f`` at the rate of the line that plays
it, the waveforms made from it too; samples given to
``custom_samples`` play only on lines of the rate they were made for. On a
runtime qudit's line both are sampled and checked at the rate of the line
of the qudit a call binds.

Each controller gets its own program: ``scheduled.export_to_controller(controller=k)``
is controller ``k``'s part, in its own cycles, with ``"controller": k``,
its ``lines`` and ``limits``, and the events it takes part in: those on its
lines, a sync with only its lines, the submit of a call whose measurements
it reads and the answer it takes, whether to branch on or to compute with.
Event and line ids stay the program's, so a value computed from an answer
names the answer by the same ``index`` in every controller's program. A
program that plays the lines of more than one controller needs
``controller=``; one on a single controller exports it without, and one
that plays no lines is exported by the controller that makes its calls.
A controller the program does not use exports a valid empty program: no
lines, events or calls. ``export_to_emulator(controller=k)`` gives the same
part for an emulator. Exporting every controller in turn walks the program
and checks it against the whole control system once, not once per
controller: the program keeps what its parts share until each one has been
exported, and every export is a fresh copy, whatever the order.

A link is shared by default: every controller it reaches sends its
requests to one instance, which holds ``slots`` requests for all
of them. A link that each controller has its own instance of, a decoder
beside each controller for example, is declared per controller:

.. code-block:: python

   import cudaq_pulse as pulse

   links = {"decoder": pulse.Link(fixed_ns=10, slots=1, per_controller=True)}

.. rust-code:: user_guide/control_systems.rs
   :region: per_controller_link

.. lang-only:: rust

   The :download:`two-controller target <../rust/targets/per_controller_decoder.json>`
   declares this decoder link. The example schedules a call on each
   controller, then checks that both calls submit at cycle 40 and each
   controller's export contains its own call.

or ``per_controller = true`` in the link's table of a system file
(``[control_system.links.decoder]``). Each controller's calls over it then
use that controller's slots, so calls on two controllers are scheduled
without waiting for each other's slots, and each controller exports only
its own calls, with the call's ``"controller"`` in its submit, answer and
``calls`` entries. A call never crosses between controllers, so its
answer is due without the start uncertainty of a second controller. The
call's measurements and the pulses that use its answer must be on one
controller, or the program fails to compile with a ``CompilationError``
naming the function and both controllers. A pulse uses an answer when the
answer decides it: a pulse in a branch on the answer, one whose amplitude,
waveform or length the answer sets, and the pulses of a tone whose phase
or frequency it shifts. What a branch on the answer hands on carries the
answer further: a tone an arm shifts, an outcome an arm reads out, a
number an arm sets. A line that only waited for the answer does not use
it: a ``sync`` of that line with another controller's lines hands that
controller nothing of the call. A ``sync`` inside an arm of a branch on
the answer is no use either: every line leaves a branch at the later of
its arms' ends, so the other controller's line goes on at one cycle
whichever arm is taken, and its export lists that sync with no condition
(a wait whose end only a run tells cannot be inside an arm).

When a wait ends at a time only a run tells (an answer taken when it
comes, ``latency_mode="blocking"``, or a wait whose length is an answer),
what follows it on its timeline moves with it in a run. A pulse or a
readout of another controller that follows it there has to wait until
that controller can know the wait ended: it is placed no earlier than the
wait's end plus the waiting controller's ``peer_latency_cycles`` to it
and both controllers' start uncertainty, under every schedule, in loops
kept and written out, and over either kind of link. The lines of a
``sync`` after the wait leave it together, at the latest of those times.

The waiting controller must state that latency
(``Controller(peer_latency_cycles=...)``, ``0`` where the other
controller learns of it at once). A controller that states none, or a
mapping that does not list the controller that plays, makes such a
program fail to compile with a ``CompilationError`` that names both
controllers, the wait, and why the two share a timeline, with what keeps
them apart:

- a ``sync``, a value computed on the waiting lines, or a branch on the
  answer joins the lines. In a loop kept as a loop a value the loop
  carries from before it joins them too (a name bound before the loop on
  the waiting line and bound again in it); the loop written out, or
  another name, does not;
- the calls of the two lines share a slot of a link, so they are sent in
  turn: a slot for each line that calls over the link keeps them apart;
- under ``rcp`` and ``alap_rcp`` a kernel with more lines than lanes
  holds every line behind the wait; ``asap`` and ``alap`` do not;
- an answer taken when it comes that nothing uses, or a controller that
  blocks on calls, holds every line.

Only what another controller plays after the wait counts: a ``sync``
with its line, or a wait on it, that no pulse or readout of that
controller follows needs no latency. The waiting controller is the one
whose readout the request carries, or, over a link with an instance per
controller, the one that runs the call. A request over a shared link
that carries no readout outcome is on no controller until one plays
after its answer: that one took the answer, and the others wait for it.
An answer taken with a timeout is placed at the end of its timeout, a
cycle known when compiling, and needs none of this.

Under ``alap`` and ``alap_rcp`` the schedule that starts everything as
late as it can is kept only if it holds these distances; a program in
which it would start another controller's pulse earlier keeps the
schedule that starts everything as early as it can.

When the scheduler cannot tell a call's controller (it reads no
measurement and its answer is unused, or leaves the kernel), the link's
calls share one set of slots, as on a shared link. Each controller may
place the link on one of its own processors; ``controller_usage`` counts
each instance's calls on its controller's processor, and its ``links``
have a row per instance.

Times between controllers are budgeted with how well each one's start is
known: its ``clock_skew_cycles``, plus one of its own cycles without a
``reference_clock_ghz``. A pulse that branches on, or computes with,
another controller's readout starts once the outcome can reach it: the
reader's ``feedback_latency_cycles`` and its ``peer_latency_cycles`` to the
user, in the reader's cycles, and both controllers' start uncertainty.
Every schedule waits that long for each pair of reader and user, and a
pulse on the reader's own controller waits its feedback latency alone; a
program scheduled for other controllers that starts the pulse sooner fails
their check with the cycle it may start at. An answer taken on another controller than the one
that sent the request is budgeted with the two controllers' start
uncertainty, and ``due_cycles`` includes it; one controller sending and
taking it adds none. When the scheduler cannot tell which controllers they
are (the request carries no measurement, or the answer leaves the kernel),
the budget adds the start uncertainty of the two controllers the link
reaches that are known least well.

A sync of lines on several controllers lines up the first pulse after it
on each of its lines. Each of those lands within its controller's start
uncertainty of where it is meant to, plus how far its line delay is
rounded to its grid when the controller has no fine delay, all in the
controller's cycles, and that must fit the controller's
``alignment_tolerance_cycles``; otherwise the program fails to compile,
suggesting a shared ``reference_clock_ghz`` or the tolerance it needs.
Under ``rcp`` and ``alap_rcp``, ``max_concurrent_drives`` and
``max_concurrent_readouts`` count pulses on every controller: a pulse that
follows another controller's on the same lane starts their start
uncertainty after it, so the two never overlap. Given to a control system
with controllers, they are checked under every schedule, counted the same
way. A program that ``asap`` places past them is placed as ``rcp`` places
it, and one that ``alap`` places past them as ``alap_rcp`` does; its
``options.schedule`` names the policy that placed it. A program that ``asap``
or ``alap`` places within them keeps its schedule exactly. A call whose float values set a
length (a wait's or a waveform's) is placed the same way, call by call: a
call that ``asap`` or ``alap`` places past the limits is placed as ``rcp``
or ``alap_rcp`` places it, and is the program a compile with those lengths
gives, ``options.schedule`` included. It fails to compile with a
``ControllerLimitError`` naming the count and the first cycle when that
placement does not keep to every limit either; so does a call whose
values place its pulses past one that way.

A wait whose length is computed at run time (``wait(line, value,
bounds=(low, high))``) is scheduled at its lowest length, and what follows
it on its lines starts later in a run, by up to ``high - low`` cycles;
lines the wait does not hold back keep their times. A blocking wait for an
answer is such a wait without an upper end. These limits, and a
shared line's ``max_concurrent_tones``, count pulses as they can slide: two
pulses the schedule places apart are refused when some run plays them at
once, with the first cycle they can and the waits that let them
(``2 drives can play at once from cycle 600: what follows the wait on d0
that ends at cycle 117 (up to 3984 cycles later) starts later in a run
than it is placed``). Each wait's length is counted as independent of the
others', also where two are computed from one answer, and every trip of a
loop with such a wait as able to slide as far as its last. A wait without
an upper bound lets what follows it play at any later time. To keep such
pulses apart, ``sync`` their lines after the wait, so that they wait
together, or give the wait bounds that keep them apart; ``rcp`` and
``alap_rcp`` hold a line back at the wait when the drive or readout limit
could bind. Pulses in the two arms of one branch are kept apart where
they follow the same wait, and counted together where they follow
different ones. A program without such a wait, and pulses on lines that
all wait together, are counted as scheduled. A long loop with such a wait
whose pulses can slide against another line's is counted from the trips
the check walks and the rest of its trips together, whatever their
number. Where that cannot be done (for example a pulse in the loop on a
line its waits do not hold back, a loop in a loop, a long loop of counted
pulses without such a wait in the same program, or line delays that put a
pulse before one of an earlier wait) the program is counted trip by trip,
up to the 1,048,576 copies of loops a check plays; past that the check
stops with an ``UnsupportedError``.

What the program computes at run time is converted by the same rule. A
variable wait's ``length`` is clamped to its bounds, as the run clamps it
(an integer ``max`` and ``min``), and then wrapped in ``{"op":
"controller_cycles", "type": "int", "of": [x], "num": a, "den": b,
"timestep": g}``: the length ``x`` program cycles is ``x * a / b``
of the controller's, and the controller must fail the run when ``x`` is not
a whole number of the line's timesteps of ``g`` program cycles. A
controller with the program's clock but longer timesteps gets the wrapper
too, with ``num`` and ``den`` 1, as that check. ``min_cycles`` rounds down
and ``max_cycles`` up. A run-time ``duration`` is wrapped the same way, and
a run-time ``sigma``, ``beta`` or ``risefall`` is multiplied by ``a / b``
(a float ``mul``). A run-time length whose values are all known while the
kernel compiles (it selects between constants) and include one off the
timesteps is a ``ControllerLimitError`` then. A run-time operand of a
waveform whose parameters the export does not name can't be converted, so
on a controller with its own clock it is a ``ControllerLimitError`` too,
never exported in program cycles.

.. _line-delays:

Line delays
-----------

Cables and electronics delay each line differently. The calibrated delay
of a line belongs to the line, as its controller declares it:
``DriveLine(5, delay_ns=4.0)`` and ``ReadoutLine(5, delay_ns=12.0)`` (from
``cudaq_pulse.controller``) in the controller's ``drive_lines`` and
``readout_lines``, as times (``2.3 * pulse.ns``) or numbers of ns; a bare
carrier index is an undelayed line. Every operation on a delayed line starts
that much later than scheduled.
A tone played on lines of other delays, such as a qudit's tone driven on
another qudit's line, starts each pulse once its last one has ended as played.
Whole :ref:`timesteps <timestep>` of the line move its operations, which
are then checked against the controller's limits like any others; the rest,
less than one timestep, is the line's ``fine_delay_ns`` in the export, for
a controller that can delay a line's output by less than that
(``Controller.max_fine_delay_ns``). A controller without fine delay
rounds the delay to the nearest timestep if that is within its
``alignment_tolerance_cycles``, and otherwise the program fails to compile
with an error naming the line, the rest and the fixes. A kernel with
runtime qudits has the delays of the lines each call places it on, as the
kernel written for those qudits has::

    from cudaq_pulse.controller import DriveLine, ReadoutLine

    box = pulse.Controller(
        clock_ghz=1.0,
        max_fine_delay_ns=1.0,
        drive_lines=[DriveLine(0, delay_ns=2.3), 1],
        readout_lines=[ReadoutLine(0, delay_ns=41.0), 1],
    )
    control_system = pulse.ControlSystem(controllers=[box])
    # The drive line of qudit 0 moves 2 ns (4 cycles of a 2 GHz program
    # clock) and plays with fine_delay_ns = 0.3.

A line's ``delay_ns`` is a delay its controller adds, as above: a
calibration that lines up lines of different cables, each delayed by the
longest line's travel time minus its own, so that operations scheduled
together reach their qudits together. A readout line's ``return_delay_ns``
is the time from its probe leaving the output to what the qudit sends back
reaching the input that acquires it, the probe's travel and the return's,
a time or a number of ns: one for every qudit of the line, or by qudit on a
feedline, ``ReadoutLine([0, 1], max_concurrent_tones=2,
return_delay_ns={0: 30.0, 1: 50.0})``. A window of ``pulse.acquire`` on the
line opens the line's fine delay and its qudit's return delay after its
offset, rounded up to whole cycles: ``ScheduledKernel.detail()`` gives each
``Acquisition`` its ``window_start_cycles`` so, in the cycles of the
controller it exports, a shot lasts until the last window so placed ends,
and the window holds its qudit's detector (``Controller.detectors``) from
there: on a shared feedline each qudit's windows open at its own time. A
plain ``readout()`` has no window to place. The controller's
``feedback_latency_cycles``, from the end of a readout to the first
operation that may depend on it, counts the round trip and what follows it
at the input (an ADC's pipeline, a discriminator), which do not move the
window. The export does not carry the return delays: a backend reads them
from ``detail()`` or from the line. A system file holds them as
``"return_delay_ns"`` on the line, and ``fine_delay_step_ns`` on the
controller, where they are set.

In a system file a delayed line is ``{"qudit": 0, "delay_ns": 2.3}`` and an
undelayed one its carrier index.

.. lang-only:: python

   Compiling a kernel again with only other delays, such as a control system
   calibrated again, reuses its trace and optimized module and schedules it
   again, with the same result, byte for byte, as compiling it anew. The
   ``rescheduled_for_line_delays`` of what ``lower()`` returns says which it
   did, so a calibration loop can check that each round took that path:
   ``True`` when the earlier trace was scheduled again, ``False`` when the
   kernel was traced, such as the first time, with the line delays it was last
   compiled with, the first time it is compiled with line delays at all (only
   a compile with line delays keeps its trace), for a kernel with list or
   qudit parameters, and after a change to what the kernel read while it was
   traced. A call's ``rescheduled`` says whether its float values set a length
   and stay values (see :ref:`wait-lengths` and :ref:`waveform-lengths`).

.. lang-only:: rust

   Keep the recorded ``Kernel`` and call
   ``reschedule_for_line_delays(&updated_target, &options)`` to reuse its trace
   with new drive or readout delays. Lower the returned compiled kernel with
   the usual argument values. The resulting ``Scheduled`` reports the trace
   reuse through ``rescheduled_for_line_delays()``. Its ``rescheduled()`` flag
   records whether the supplied floating-point values set an operation's length.

.. _control-systems-shared-lines:

Shared lines
------------

A line may reach several qudits: a readout feedline multiplexing the
readout of the qudits along it, or a drive line combining several drive
tones. ``ReadoutLine([0, 1, 2, 3], max_concurrent_tones=4, delay_ns=12.0)``
reads out qudits 0 to 3 and plays up to four tones at once; a line reaching
one qudit, ``ReadoutLine(5)`` or ``ReadoutLine([5])``, is dedicated, as
before. ``max_concurrent_tones`` is 1 by default, and at most the qudits
the line reaches. Every line has ``qudits``, a tuple, and
``max_concurrent_tones``; only a dedicated line has ``qudit``, which is an
error on a shared one. A qudit is reached by at most one line of each kind
in the control system: a second one is an error (choosing between lines is
not supported yet).

A kernel is written as for dedicated lines: ``get_readout_line(q)`` of a
qudit on the feedline gives one of its tones, for ``q``, with ``q``'s
frequency, and each call gives a line of its own::

    from cudaq_pulse.controller import ReadoutLine

    box = pulse.Controller(
        drive_lines=[0, 1, 2, 3],
        readout_lines=[ReadoutLine([0, 1, 2, 3], max_concurrent_tones=4)],
    )

    @pulse.kernel
    def measure(a, b, c, d):
        lines = [get_readout_line(a), get_readout_line(b), get_readout_line(c), get_readout_line(d)]
        sync(lines[0], lines[1], lines[2], lines[3])
        for line in lines:
            readout(line, square(400, 0.05))

The compiler checks every line that reaches more than one qudit, whatever
its ``max_concurrent_tones``, for the tones it plays at once: more than
``max_concurrent_tones`` drives or readouts on it overlapping in time is a
``ControllerLimitError`` naming the line, the cycle and the qudits (with
one tone at once, its qudits' pulses must not overlap at all). Pulses in
the two arms of one branch never play together. The scheduler does not
move pulses to keep within it: play some after the others end, with a
sync between them. A dedicated line is never checked for it, and a
program on dedicated lines costs nothing more to compile or export.

The other limits of a ``Controller`` apply as follows on a shared line.
Per tone, as each tone is its own sequencer: the spacing of its operations
(``instruction_cycles``, ``min_idle_cycles``) and ``max_amplitude`` (the
sum of concurrent tones is not checked yet). Per physical line: its
waveform memory (``waveform_memory_samples`` with ``"per_line"``, the
distinct shapes of all its tones) and ``max_frequencies_per_line`` (the distinct
tone frequencies of all its tones). ``max_pulses`` counts every drive and
readout, as on dedicated lines. A kernel with runtime qudits compiles on
shared lines, and each call is checked for the tones at once when it binds
its qudits.

Format ``/2`` of the export lists a shared line once, with its
``max_concurrent_tones``, and gives each event on it a ``tone_slot`` and
the ``qudits`` it is for (see :ref:`The structured format <backend-program-structured-format>`). Format ``/1``
keeps a line for each qudit, as the kernel has: each line on a shared line
also has, after its ``qudit``, the shared line's ``qudits`` and
``max_concurrent_tones`` (lines with the same ``role`` and ``qudits`` are
tones of one line), and each drive, readout, wait and ``frame_update``
event on it its ``tone_slot``, after its ``qudit``, the slot ``/2`` gives it; so do the
``runtime_tones`` and ``frame_state`` entries of a line that keeps one slot.
``/1`` lists every execution, so it gives slots to handles taking turns in
a loop too. Format ``/1`` is the one for a shared line on a control system
of several controllers (each controller's part has its own lines' keys), on
a controller with its own clock, or with line delays, which ``/2`` does not
take. On dedicated lines none of these keys are present. The
simulator plays each tone on its own qudit. In a system file a shared line
is ``{"qudits": [0, 1, 2, 3], "max_concurrent_tones": 4, "delay_ns": 12.0}``,
without the keys at their defaults. ``examples/transmon/transmon_surface17_multiplexed_readout.py``
reads out the four X-check ancillas of ``transmon_surface17`` on one
feedline.

.. _control-systems-broadcast-lines:

Broadcast lines
---------------

A drive line may reach several qudits with one tone: a beam or an antenna
that drives every qudit under it at once. ``DriveLine([0, 1, 2],
broadcast=True)`` declares one. Where a shared line has a tone per qudit
and a drive on it reaches one qudit, a broadcast line has one tone, and a
drive on it reaches all its qudits; ``max_concurrent_tones`` does not apply
to it, and a line is one or the other. ``broadcast`` and ``frequency_hz``
are for a line given a list of qudits: ``DriveLine([0], broadcast=True)`` is
an error, and on one qudit given as an int, ``DriveLine(0,
broadcast=True)``, they are ignored.

A kernel gets the line from any one of its qudits, or from all of them,
which says in the kernel what the drive reaches; either way it is the one
line::

    from cudaq_pulse.controller import DriveLine

    box = pulse.Controller(drive_lines=[DriveLine([0, 1, 2], broadcast=True)])

    @pulse.kernel
    def together(a, b, c):
        beam = get_drive_line(a, b, c)      # get_drive_line(b) is the same line
        drive(beam, gaussian(400 * pulse.ns, 0.5, 100 * pulse.ns))    # reaches a, b and c
        shift_phase(beam.tone, 0.3)         # the line's one tone

Several qudits must be all the qudits of one broadcast line, each once, in
any order; other qudits are a ``CompilationError``, as are several qudits
where the control system has no broadcast line and the first qudit's line
is not yet taken. A kernel that holds only
one of the line's qudits still drives all of them, and the compiled
program's ``qudits`` lists them all. Pulses on the line follow each other,
as on a dedicated line, and the line has one tone state: a phase or frequency
change of ``beam.tone`` applies to every later drive on it, for every
qudit, so there is no virtual Z of one of its qudits alone. The line has no
``tones`` of other transitions, and no calibrations but those it holds
itself (:ref:`control-systems-named-lines`).

The tone starts each shot at the frequency the line states,
``DriveLine([0, 1, 2], broadcast=True, frequency_hz=5.1e9)``. It may be
left out when the line's qudits share one frequency, which is then the
tone's; when they differ, a program that takes the line is a
``CompilationError`` asking for it. On a quantum system whose qudits give
an ``Offset`` from one reference, the tone is the ``Offset`` its qudits
share, and a line that states ``frequency_hz``, or whose qudits differ, is
a ``CompilationError``: the line cannot state an offset yet. On a system
whose qudits give no frequency, each tone is an offset from its own
qudit's carrier, and the line's one tone is at the carrier of every qudit
it reaches: a drive on it is resonant with each of them, and a change of
the tone's frequency (``shift_frequency(beam.tone, 1e6)``) is that offset
from each reached qudit's own carrier. The line cannot state
``frequency_hz`` there (a ``CompilationError`` for a program that takes
it), its ``native_frequency_hz`` in the exports is 0.0 as for every line of
such a system, and each event's ``frequency_hz`` is the offset every qudit
in its ``qudits`` sees. A drive on the line at another qudit's tone, or on
another line at the line's tone, is refused as between any two qudits of
such a system. Each qudit is driven off resonance by
the difference between the tone and its own frequency: the simulator
drives every qudit of the line with the same envelope, the tone's
frequency and phase, and that qudit's own amplitude scale.

The scheduler, the tone-state bookkeeping and the limits of a ``Controller``
treat the line as a dedicated one: one pulse counts once toward
``max_pulses``, and ``max_amplitude``, the grid, the pulse lengths and
``max_frequencies_per_line`` apply to its one tone. A kernel with runtime
qudits compiles for a control system with a broadcast line, and each call
is checked when it binds its qudits: a runtime qudit that takes a drive
line cannot be bound to a qudit of a broadcast line, since its line was
compiled as that qudit's alone (pass such a qudit when the kernel is
lowered). ``ReadoutLine`` has no ``broadcast``.

Both formats of the export write the line once, with ``"broadcast":
true``, all its ``qudits`` and the one ``native_frequency_hz`` of its
tone, and one event for each drive, with the line's ``qudits`` and no
``tone_slot``. In format ``/1`` the line's ``qudit``, and that of its
events, is the lowest of them:

.. code-block:: json

    {"line": 0, "role": "drive", "qudit": 0, "qudits": [0, 1, 2], "broadcast": true,
     "native_frequency_hz": 5100000000.0}

In format ``/2`` the line has ``native_frequency_hz`` in place of
``native_frequencies_hz``, and each play and ``frame_update`` event on it
has ``qudits`` after its ``line``:

.. code-block:: json

    {"kind": "play", "line": 0, "qudits": [0, 1, 2], "start_cycles": 0,
     "duration_cycles": 400, "waveform": 0,
     "tones": [{"frequency_hz": 5100000000.0, "phase_rad": 0.0}]}

``frame_state`` and ``runtime_tones`` entries on the line have its
``qudits`` too, and so does each of its drives in ``export_to_emulator()``,
after its ``qudit``. A backend must drive every qudit in ``qudits``: one that
reads only the line's first qudit would drive one. ``unroll`` does not take
a program with a broadcast line yet; export it in format ``/1``. ``load``
does not take a control system with one yet. The part of one controller of
several lists the line's lowest qudit alone in its top-level ``qudits``. A program
that takes no broadcast line exports as it does without one, and a control
system without one loads nothing for them. In a system file the line is
``{"qudits": [0, 1, 2], "broadcast": true, "frequency_hz": 5100000000.0}``.

.. _coupling-lines:

Coupling lines
--------------

A controller's coupling lines are its outputs that play a baseband
waveform, with no tone, on a control of the quantum system: a flux pulse
on a tunable qudit or on a tunable coupler, a gate voltage between two
qudits. ``controller.with_coupling_lines([...])`` gives a controller its
lines, each a ``CouplingLine`` (from ``cudaq_pulse.controller``) named by
the set of qudits it acts on, and ``controller.coupling_lines`` lists
them::

    from cudaq_pulse.controller import CouplingLine

    box = pulse.Controller(drive_lines=[0, 1, 2]).with_coupling_lines(
        [
            CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0),   # qudit 0's own tuning
            CouplingLine((1, 2), amplitude_per_volt=0.31),             # the control of the coupling of 1 and 2
        ]
    )

The result is a ``Controller`` with every field of the one it was made
from, and the lines in place of any it had; with no lines it is the plain
controller. The lines may be given as the controller is made, too:
``pulse.Controller(drive_lines=[0, 1, 2], coupling_lines=[...])`` is the
controller above, and a subclass of ``Controller`` takes the keyword too. A
subclass that mixes in a built-in value (an ``int``, a ``str``, a ``tuple``)
pickles and copies from its fields only, without that value. One carrier index is the line of that qudit's own tuning
(``PhysicalQudit.tuning``); two are the line of the control of their
coupling (``Coupling.control``). The qudits are a set: a tuple, a list
and any order mean the same, a kernel fetches the line with
``get_coupling_line`` of the same qudits, and a pulse on it acts on all of
them at once. What the control does to the device is the quantum
system's (see "Tuning and coupling controls" in the quantum systems
guide). The line holds what the
installation adds: ``amplitude_per_volt``, the amplitude at the device (in
the unit of the tuning or control it reaches, flux quanta for a ``FluxTuning``)
per volt at the output; ``max_volts``, the most the output plays;
``max_volts_per_ns``, the most its output changes in one ns; and its
``delay_ns``. A line that states ``max_volts`` or ``max_volts_per_ns``
states ``amplitude_per_volt`` too, else building it is an
``InvalidValueError``: the limits are in volts and a program's samples in
the unit of the component.

A program that holds a coupling line compiles for the control system. The
controller that declares the line schedules it, with its delay, and the
line is held to that controller's timing and counting limits as a drive
line is: its timestep and sample rate, ``instruction_cycles`` and
``min_idle_cycles``, ``min_pulse_cycles`` and ``max_pulse_cycles``, its
waveform memory, and with the controller's other lines ``max_pulses``,
``max_instructions``, ``max_program_duration`` and
``feedback_latency_cycles``. Where the output differs from the controller's
drive outputs, the line states its own ``sample_rate_ghz``,
``cycles_per_timestep``, ``min_idle_cycles`` (``0``: pulses back to back,
as a net-zero flux pulse plays), ``min_pulse_cycles``, ``max_pulse_cycles``
or ``waveform_memory_samples`` (a memory of its own), in the controller's
cycles, in place of the controller's for that line; a line with a
timestep of its own is scheduled on it. ``Controller.max_amplitude`` and
``Controller.max_slew_per_ns``, in a drive's full scale, never bind a
coupling line, nor do the limits of a tone, and a pulse on one takes none
of the drives a control system plays at once
(``max_concurrent_drives``). Its own limits in volts are checked through
``amplitude_per_volt``: the peak of each pulse against ``max_volts``, and
the change between two samples it plays, from idle and into idle at its
ends included, against ``max_volts_per_ns``. A program past one is a
``ControllerLimitError`` naming the line::

    line 0 (coupling of qudit 0): the drive at 0 reaches 0.596154 V; the line plays at most 0.5 V (CouplingLine(0).max_volts; 0.31 at 0.52 per volt)
    line 0 (coupling of qudit 0): the drive at 0 changes by 0.62 V per ns from idle at its start; the line plays at most 0.5 V per ns (CouplingLine(0).max_volts_per_ns)

An amplitude that a float argument sets is checked with each call's
values. ``lowered.lines`` shows a coupling line's ``controller``,
``output_qudits``, ``delay_ns``, ``amplitude_per_volt`` and ``max_volts``.
Such a program is not exported: ``export_to_controller`` (formats 1 and
2) and ``export_to_emulator`` raise ``UnsupportedError``, as their formats
do not change; a backend is to read it through the typed walk of the
scheduled program. Meanwhile a backend that plays coupling lines reads
their pulses and the export of the rest of the program
(:ref:`writing-backends-coupling-lines`). Not yet: a qudit that a call binds (a parameter
annotated ``Qudit``) beside a coupling line, a controller with
``update_buses`` that plays the program, any controller of the system with
``space_updates=True`` (spacing the updates walks the whole program before
the check runs), and, where the check walks every execution (below), a
program of more than 2,000,000 pulses, readouts, waits, syncs and tone
changes (each loop round and both arms of a measured ``if`` counted); each
is an ``UnsupportedError`` that says so. The controller's
``supports`` is asked of a pulse or wait on a coupling line as of one on a
drive line (``"play"``, ``"wait"``, ``"branch"``, ``"forward_outcome"``).

A long kept loop whose rounds repeat is checked as on any other program,
from a few of its rounds: its first, its second, which stands for every
round between the first and the last, and its last, every round counted
toward ``max_pulses`` and waveform memory. A loop of 1e8 rounds compiles in
milliseconds. The check walks every execution instead where the check of
the other limits does (as the slew check of a drive line does for a loop
that changes a tone), and where its coupling lines' rounds cannot be read
from a few of them: a loop's rounds overlap in time on a coupling line,
another pulse on the line plays while the loop's later rounds run (from its
third round on, as in the other arm of a measured ``if`` that lasts that
long), a loop moves a coupling line by other than whole timesteps of the
line or whole cycles of its controller, a later round is checked otherwise
than the second (the check compares the third and the last but one with
it), a pulse on a coupling line in a loop has no start yet, or a
measurement read on another controller must be compared with more than
10,000 violations of the rest of the check. The refusal past 2,000,000
records says which of the two walks it.

A quantum system checks its control system's coupling lines when it is
built: a line that reaches a qudit with no tuning, a pair that is not
coupled or whose coupling has no control of its own (a pair coupled
through charge, ``charge_coupling_hz``, is reached through its qudits'
tunings, and the error names the lines that reach them), three or more
qudits, or what another line already reaches, is a
``QuantumSystemDefinitionError`` naming the line and the fix. Building a
controller checks its coupling lines themselves: each a ``CouplingLine``,
no two acting on the same qudits. They are a set: a controller keeps them
in the order of their qudits, and controllers given the same lines in any
order are equal. In a system file a
coupling line is ``{"qudits": [1, 2], "amplitude_per_volt": 0.31}`` in its
controller's ``coupling_lines``, with each limit it states by its keyword,
which ``as_dict()`` of a controller that has lines lists. The ``limits`` of ``export_to_controller()`` hold no
coupling line: an export for a controller that has some is, byte for byte,
the export for the controller without them.

.. _control-systems-named-lines:

Named lines
-----------

A line may have a name, and a kernel then takes it by that name. Two lines
of one role may reach the same qudit when each has one: a qutrit's 0-1 line
and a second line on its 1-2 transition, or the two beams of an array of
atoms, each a broadcast line over the same qudits. A drive line may also
state the transition it drives, the Rabi rate of that transition and the
calibrated pulses it plays::

    from cudaq_pulse.controller import DriveLine

    box = pulse.Controller(
        drive_lines=[
            DriveLine(0, name="ge"),
            DriveLine(0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.08),
        ],
        readout_lines=[0],
    )

    @pulse.kernel
    def to_level_2(q, duration: int):
        ge = get_drive_line(q, line="ge")
        ef = get_drive_line(q, line="ef")      # its own line: its tone is the 1-2 tone
        drive(ge, ge.get_calibration(pulse.gates.X))
        sync(ge, ef)
        drive(ef, square(duration, 0.25))      # 1 <-> 2 at 0.08 x 0.25 rad/ns

``get_drive_line(q, line="ef")`` is the line's handle for qudit ``q``;
``get_drive_line(line="raman")``, without a qudit, is the whole line, for a
line that reaches one qudit or a broadcast line; of a shared line, with a
tone per qudit, it is a tuple of its qudits' lines, each the one
``get_drive_line(q, line=...)`` gives. A kernel with no qudit
parameters can so take a line, and a kernel that calls it drives the line
as one that took it by its qudits would: the line is the same line, its
pulses follow each other and its tone state carries over.
``get_readout_line(q, line="feed")`` takes a named readout line. Where two
lines of a role reach a qudit, at most one of them has no name: it is the
qudit's own, which ``get_drive_line(q)`` takes, so kernels written for one
line per qudit keep working when a named line is added
(``drive_lines=[0, DriveLine(0, name="ef", transition=(1, 2))]``). Where
every line of the qudit is named, ``get_drive_line(q)`` without ``line=`` is
a ``CompilationError`` that names them. A name is given once per role in a
control system.

``transition=(1, 2)`` puts the line's tone at the 1-2 frequency of its
qudit, so ``drive(ef, waveform)`` is resonant with that transition; the
line's ``tones`` are its qudit's, as on any drive line. A transition the
qudit's model does not list is a ``CompilationError`` for a program that
takes the line, and a simulation that keeps fewer levels than the
transition's upper one is refused. A readout line's ``transition`` says
which levels its probe distinguishes; it is checked the same way, and its
tone stays the qudit's readout tone. ``amplitude_scale_rad_per_ns`` is the
Rabi rate of the line's transition: the simulator drives the qudit with its
own drive operator, ``a + a^dagger``, scaled so that the transition turns at
that rate, which for a transition of levels that are not adjacent it cannot
do (refused). A target's simulation model may instead drive such a line's
transition alone (``|i><j| + h.c.``), as a laser addresses one transition of
an atom: a model says so with the class attribute
``_drives_one_transition = True``, and the line's scale is then that
operator's rate. A line without one drives at its qudit's ``Drive``, as any
line does: on the 1-2 transition of a transmon, ``sqrt(2)`` times the
qudit's 0-1 rate. ``calibrations={pulse.gates.X90: DragPulse(...)}`` are the
line's own: ``line.get_calibration(pulse.gates.Y90)`` derives from them as
``pulse.gates`` describes, on the line's transition by default. Where the
line holds none for the gate, a line taken for one qudit gives that
qudit's, and a broadcast line its qudits' when they all publish the same
one; otherwise it is a ``CompilationError`` that names the line and asks
for the line's calibration.

Two lines of one qudit are on one controller, with one delay, and of lines
that reach other qudits too, only broadcast lines over the same qudits may
share a qudit yet: a named broadcast line beside a shared line over the
same qudits is refused. An update bus names a line by its qudit, so a bus
may not list a qudit that two lines of its role reach. A runtime qudit
(``Qudit``) does not take a line of a control system with named lines yet.
Pass such a qudit when the kernel is lowered.

Nothing of this is in the exports: each line a program takes is an entry
of ``lines`` with its qudit or qudits and the ``native_frequency_hz`` of its
tone, so the 1-2 line is a second entry for qudit 0 at the 1-2 frequency. A
program that takes no named line, on a control system without one, is
compiled and exported as before. In a system file a line writes what it
states: ``{"qudit": 0, "name": "ef", "transition": [1, 2],
"amplitude_scale_rad_per_ns": 0.08}``, with its calibrations as a qudit's.

Idle replacement gives no fill to a qudit that two of the program's drive
lines reach, such as a qutrit driven on its ``ge`` and ``ef`` lines, or a
qudit of a broadcast line the program also drives on the qudit's own line:
its time on one line is not idle while the other drives it.

.. _control-systems-waveform-memory:

Waveform memory
---------------

Two plain values of ``Controller`` describe the memory a controller
plays waveforms from, the same in Python and in a controller description
in TOML (``waveform_memory_samples = 65536``, ``waveform_memory = "shared"``):

.. code-block:: python

   import cudaq_pulse as pulse

   limits = pulse.Controller(
       sample_rate_ghz=2.0,
       waveform_memory_samples=65536,     # what one memory holds, in samples
       waveform_memory="shared",   # one memory for every line; "per_line" by default
   )

.. rust-code:: user_guide/control_systems.rs
   :region: memory

The controller check verifies that every waveform of a program fits at once:
in the memory of its line, or once over all lines when ``"shared"``. Python
performs this check during compilation. In Rust, call ``Scheduled::check_limits``
with the sample ratio and memory limits. The controller plays one stored
shape at any amplitude and phase, so waveforms
that differ only in those share memory, even when a ``float`` parameter sets
the amplitude. A limit that only some ``float`` values exceed is checked once
when a call binds them, never per shot. A shared memory reaches the export's
``controller`` as ``waveform_memory``, with the waveform ids and parameter
roles of ``/2``; a memory per line leaves the key out.

.. _control-systems-controller-limits:

Controller limits
-----------------

``Controller`` states what a controller can play, in its own clock
cycles: its clock, how
closely two operations on one line can follow each other, its waveform
memory and distinct frequencies per line, which detector reads each qudit and how long a
readout holds it, the least feedback latency from a readout to an operation
that branches on it, whether it can stop waiting for an answer after a
timeout, and the most drives and readouts in one program. Given to
``pulse.compile(control_system=...)``, alone or in its ``ControlSystem``,
it makes every compilation check the scheduled program, so that a program the controller
cannot play fails at compile time with ``ControllerLimitError``, which lists
each violated limit. A limit that only some values of a ``float``
parameter exceed, such as the tones a frequency shift adds or the memory
a waveform width takes, is checked when a call supplies the values, once
per distinct values, so a call that compiles also exports.
``cudaq_pulse.controller.check(compiled, limits)`` returns the violations
without raising. A control system without controllers checks only its
lanes (``max_concurrent_drives`` and ``max_concurrent_readouts``). A
``ControllerLimitError`` also has each violated limit as data,
``error.exceeded``: per limit, place and line, how many violations it has,
the value furthest past the limit, and the first cycle. ``summary(compiled,
*args)`` (``cudaq_pulse.summary``) gives the summary of the schedule a
controller refuses: see :ref:`schedule-summary`.

Some instruments require a minimum pulse length.
``Controller(min_pulse_cycles=16)`` makes every drive and readout shorter
than 16 of the controller's cycles a violation naming its line, its start
and its length; on a control system of several controllers, each checks
its own lines. It is 0, no limit, by default, and the export lists it
among the limits only when it is set. Likewise, an instrument that caps a
pulse's length declares ``Controller(max_pulse_cycles=4095)``: every drive
and readout longer than 4095 of the controller's cycles is a violation
naming its line, its start and its length. It is ``None``, no limit, by
default, may not be below ``min_pulse_cycles``, and is listed among the
limits only when it is set.

A controller that plays nothing while one of its classical calls is out
declares ``Controller(blocks_on_calls=True)``. Each call then holds every
line from its submission until its answer is due: the scheduler sends it
once the lines before it are done and starts nothing after it before then,
in every schedule, and a program played on such a controller is checked
for it, naming each pulse that plays while a call is out. A call in a
kernel with its own ``schedule=``, which is placed whole, does not compile
for it. The export lists ``blocks_on_calls`` among the limits only when it
is set. In a control system of several controllers, a call holds each
controller that blocks on calls and issues it (whose instance of a
per-controller link runs it, else those that send its measurements, else,
over a shared link, every controller that plays), reads a measurement the
call sends or plays a pulse that uses its answer (branches on it, or
computes with it); the lines of the others play on while it is out.

.. _control-systems-line-instructions:

Instructions per line, feedback routes, and programs that run back to back
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Many instruments keep a program's instructions per output, so each line
holds at most so many of one program. A controller states it by line role,
and a line may state its own in place of its role's::

    pulse.Controller(
        drive_lines=[DriveLine(9, max_instructions=16380), 8, 13],
        readout_lines=[ReadoutLine([8, 13, 14], max_concurrent_tones=3, name="PL-3")],
        max_line_instructions={"drive": 32760, "readout": 8184, "coupling": 32760},
    )

A line's instructions are counted by the controller's backend where it
names one (``backend=``) that is installed and counts them
(``count_instructions``, see :doc:`writing_backends`): only the code that
writes a controller's instructions knows how many it writes. Else they are
counted as ``max_instructions`` counts a whole program's, line by line: each
drive, readout, wait and tone change listed apart from a drive on the line,
and each sync once on every line it names, every execution, or a rolled
loop's body once on a controller that runs loops; a shared line's tones
count together. A line past its limit is a ``ControllerLimitError`` naming
it. On a controller that does not run loops it also says what one round of
the loop adds and how many rounds fit::

    drive line of qudit 1: 30000 instructions; the line holds at most 9000. It does not
    support 'loop', so the loop of 3000 rounds is unrolled for it: 10 per round on this
    line; at most 900 rounds fit

Some controllers route each readout's outcome only to some drive lines.
``DriveLine(8, feedback_from=["PL-3"])`` lets the measured branches of
qudit 8's drive line read only readouts made on the readout line named
``"PL-3"`` (a name, or a qudit that line reads out); a drive in a branch on
any other readout is a ``ControllerLimitError`` naming the drive, the
readout and its line. A controller that decides on one outcome bit states
``max_condition_readouts=1``, and a drive inside two nested measured
``if`` statements is refused, naming both readouts.

A controller that runs a shot as several programs, one after another,
states how on its ``Shot`` (:ref:`timing-one-shot`): the most
programs a shot runs, the time between them, and whether a line's
oscillator runs on through that time::

    shot=Shot(programs_per_shot=8, program_gap=2 * pulse.us, tones_across_programs="continue")

A controller whose line oscillators restart at phase 0 where each program
starts says so instead; an instrument that runs its playlist's segments
one after another in a shot, with a 2 us delay after each, and restarts
its carriers with each segment::

    shot=Shot(programs_per_shot=8, program_gap=2000.0, tones_across_programs="restart")

A program then too long for a line is split, as it compiles, into programs
that each fit, and ``ScheduledKernel.programs`` gives them in order
(``program_starts`` where each starts in the whole schedule; ``summary``
lists them as ``programs``). Each is a program of its own, exported,
printed, simulated and loaded as any, that starts at cycle 0. Simulated
alone, a program runs its tones from its own cycle 0: it reaches the whole
program's state for tones at their qudit's frequency, while a tone at
another frequency (another transition's, ``line.tones[(1, 2)]``) gains a
phase against its qudit that the whole program's timing sets, so simulate
the whole program to follow one. Program k plays the readouts of the whole
program that start from ``program_starts[k]`` to the next program's start,
in the same order, so results put together program by program, each in
its readouts' order, are the whole program's. A program is
cut at the latest cycle at which every line is idle, no readout lies before
the cut with a branch on it after it, and the program from the cut before
still fits, so it splits into few programs (the fewest wherever a later
cut never makes a program hold more); a loop the cut falls in
is split by its rounds. Inside a loop a program is cut only where a round
starts, so every value the loop carries from round to round is complete
through the gap (``Shot(cut_at="round")``, the default);
``Shot(cut_at="idle")`` cuts at the latest cycle where every line is idle,
inside a round too. Where not even one round fits a line, the program is
refused. Where the program from a cut fits up to no later place, the cuts
before it move to earlier places, for at most 64 more windows of search.
A loop whose lines repeat at different periods (a drive every 20 cycles on
one line, every 60 on another) is cut by writing out the rounds that lie
across the cut, at most 256 of them; such rounds drift further apart the
later the cut, so a long loop of that kind may have no place to cut it
far enough in, and is then refused. A schedule may start an operation on
a tone before one that comes before it in the program (a ``set_phase``
before the ``shift_phase`` it follows, a drive before the changes of its
tone in a loop's later rounds); no cut lies between two such operations.
A pulse in a measured ``if`` moves its tone's time when the branch runs:
where a later change of that tone's frequency, or a ``set_phase`` of a tone
that may be detuned, starts before such a pulse ends, the tone's phase
depends on the outcomes, and no cut lies after both. A conditional reset
on the qubit's own tone keeps every cut.
Each tone played on both sides of a cut starts the
next program in the state the whole program leaves it in, by a
``set_frequency`` and a ``set_phase`` at its start (counted as instructions
of its line), and a tone detuned from its line's frequency gains the phase
of each gap since its last ``set_phase``, at its detuning in that gap.
With ``"restart"``, every drive a program plays is :math:`2\pi f H_k`
further on, :math:`f` the frequency of the line whose tone it plays and
:math:`H_k` the time from the start of the shot to the start of program k
(its start in the whole program plus the gaps before it); that needs the
quantum system's absolute frequencies. A readout is not moved, also one
played at a drive line's tone: its probe and the acquisition that
integrates it restart together, so each readout measures as in the whole
program. Without
a fact a split needs, or with ``tones_across_programs`` not stated where a
tone plays on both sides of every cut, the program is refused, the refusal
naming the fact.

.. lang-only:: rust

   In Rust, ``Scheduled::programs()`` returns the programs in shot order,
   and ``Scheduled::program_starts()`` gives their start cycles in the whole
   schedule. Export each program to get its local timeline. The whole
   schedule's ``shot_duration`` includes the configured gaps between programs.

.. _control-systems-update-buses:

Update buses
~~~~~~~~~~~~

Some instruments retune a group of lines over one shared bus that carries
one update at a time. ``Controller(update_buses=[...])`` lists such
groups, each a ``cudaq_pulse.controller.UpdateBus``: its lines by carrier
index, as the controller's own are given, and the cycles of the
controller's clock one update holds the bus for::

    from cudaq_pulse.controller import UpdateBus

    box = pulse.Controller(
        drive_lines=[0, 1, 2, 3],
        readout_lines=[0, 1, 2, 3],
        update_buses=[UpdateBus(drive_lines=[0, 1, 2, 3], cycles_per_update=8)],
    )

An update is what changes the tone a line plays, read from the program
alone:

- each tone change that no later drive or readout takes (the export's
  ``frame_update`` event, see
  :ref:`Exporting a program <backend-program-exporting>`);
- each drive or readout whose ``frequency_hz`` differs from that of the
  drive or readout before it on its line, or whose ``phase_rad`` differs
  other than as the tone runs on: a tone at its line's own frequency keeps
  its phase, and one retuned from the line's own frequency gains phase at
  its detuning, so neither is an update by itself. A frequency or phase
  known only at run time is an update.

The first drive or readout on a line is not an update, its tone being set
before the shot, and neither is a pulse that changes only its envelope or
amplitude. An update holds the bus for the ``cycles_per_update`` before it
takes effect, so updates on one bus must start at least that far apart;
two in the two arms of one branch never meet. A program that has them
closer is a ``ControllerLimitError`` naming the bus, its lines, both
updates and their times. A line is on at most one bus, and a bus reaches
only lines its controller plays. In a system file each bus is
``{"drive_lines": [0, 1], "readout_lines": [], "cycles_per_update": 8}``;
like the lines, the buses are wiring, given when a description is loaded
(``pulse.controller(name, ..., update_buses=[...])``), and the export lists
them among the limits only when there are any.

.. lang-only:: rust

   The inline system reader validates update-bus declarations and writes
   them into the controller limits of the compile target.

By default the scheduler does not place updates for the bus, and timing
never changes: space them with waits or syncs. A controller that asks for
it, ``Controller(update_buses=[...], space_updates=True)``, has compiling
space them instead. After scheduling, it takes the updates of each bus in
time order and holds the first that clashes back on its line by the
fewest cycles that put it ``cycles_per_update`` after the one before it,
and schedules the program again: what follows it on its line moves, and
syncs carry the move to their other lines, as the scheduler places them,
on the controller's grid. A delay can change which later pulses are
updates (a tone retuned across a wait gains phase over it), so it checks
the whole program again, and repeats until no update clashes, at most 256
times, else ``CompilationError``. An op is held back in every execution:
in a rolled loop, in every iteration. The late schedules (``alap``,
``alap_rcp``) place a program from its end, where a pulse that is held
back stays where it is and only the program gets longer. A program that
does not settle that way under one of them is spaced from its end instead:
the last clash first (of clashes at one cycle, the first in time order on
its bus), and when a pulse plays its later update, the earlier one moves,
ahead with what precedes it on its line when a pulse plays it too, and to
``cycles_per_update`` after the later one when no pulse does. A wait on its
line after a pulse moves it ahead while the program is scheduled and is
removed once it is: the module and the export hold only the kernel's own
waits. A call's values or runtime qudits, and the simulation of classical
calls, schedule a program again from its operations, which would not keep
such a move, so a kernel that takes values or runtime qudits, or calls a
classical function, is not spaced from its end and raises as before. A
kernel whose ``float`` values set a wait length is the exception: each of
its calls is checked, so it is spaced from its end and compiles, and a call
whose schedule clashes on a bus raises ``ControllerLimitError``. A call is
scheduled again without the moves, so where every length clashes (three
lines that each wait ``length`` before a pulse after a tone change, say)
every call raises; with the length written in as a number, or under
``asap`` or ``rcp``, such a kernel is spaced.
A program that settles held back keeps that schedule. Compiling a kernel
again with only other line delays schedules its module from before spacing
again and spaces it again, as compiling it anew does: for a kernel without
``float`` values, to the same bytes. A kernel with ``float`` values gets
the same pulses under ``asap`` and ``alap``, but not always the same
bytes: a call of a module scheduled again for other line delays does not
merge back-to-back drives of one square pulse into one, or fold a phase
change into the drive after it, as a call of a fresh compile does, so its
module text differs and its export can list two drives where a fresh
compile lists one, or a phase change as an event of its own; under
``rcp`` and ``alap_rcp``, which place a program by its drives and readouts,
drives and other operations can then start at other cycles, and a call of
a fresh compile can be refused where the compile again is accepted and
checks clean. Updates in the two
arms of a branch stay independent. The export, the simulator and the controller checks all
read the spaced program, so feedback latency, syncs and every other limit
hold on it; a program with nothing to space keeps its schedule. Spacing
works on the program as compiled, so a kernel whose waits a call's
``float`` values set keeps the holds its compile found, and each call is
checked; one with runtime qudits is checked when a call binds them.

The check of a rolled loop does not play every iteration. Whether a pulse
is an update depends only on the pulse before it on its line, and a clash
only on the update before it on its bus; from a loop's iteration 1 on,
both are those of the iteration before, a period later and a phase step
on. On one clock the check plays each loop it keeps rolled at iterations
0 (the entry), 1 and 2 (every later iteration clashes as these do) and
its last two (which what follows the loop follows), and lists violations,
when there are any, from a walk of every execution. A program on
controllers with their own clocks, or on several controllers, is checked
on every execution.

Where to go next
----------------

- :doc:`../tutorials/control_electronics` goes from a kernel to a program
  for one controller, step by step.
- :doc:`../targets/transmons/tutorials/control_systems` compiles one kernel for several
  control systems.
- :doc:`backend_program` describes the program a backend reads.
- :doc:`writing_backends` shows a backend and how to validate it.
