..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

From a Kernel to Your Control Electronics
=========================================

.. meta::
   :description: Take a pulse kernel to your control electronics: FPGA sequencer instructions per channel, a waveform table, a measurement register and a branch on it.

You have a rack of control electronics: FPGA sequencers, converters, a
clock, cables to a chip. This tutorial takes one pulse kernel all the way
to what those sequencers execute: an instruction list per channel, a
waveform table, a measurement register and a branch on it.

This tutorial is for people who own a control stack and want pulse
programs to run on it. Everything on the page runs on a laptop CPU; where
your hardware plugs in is marked.

What you'll learn:

- how to describe your electronics as data: clock, timestep, sample rate,
  limits and latencies;
- what the compiler checks against that description, and what its errors
  say;
- how to read the scheduled program and lower it to per-channel
  instructions;
- how measurement feedback and a wait of run-time length reach a sequencer;
- where a run on hardware, or a test without it, plugs in.

The backend is shown one piece at a time. The Python implementation is
:example:`controller_backend/sequencer_backend.py` and the Rust implementation is
:download:`sequencer.rs <../../examples/rust/src/backend_examples/sequencer.rs>`. It is no vendor's instruction set; it has the
parts most sequencers share.

The complete tutorial is available as a
:download:`Python script <scripts/control_electronics.py>` and a
:download:`Rust example <../rust/tutorials/control_electronics.rs>`.

Describe your control system
----------------------------

A ``pulse.Controller`` states what one box can do, in cycles of its own
clock. Fill it in from the data sheet and from what you have measured:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Field
     - What to put there
   * - ``clock_ghz``
     - the clock the sequencer counts
   * - ``cycles_per_timestep``
     - how many cycles apart two instructions can start; every pulse
       starts and lasts whole timesteps
   * - ``sample_rate_ghz``
     - the rate of the converters
   * - ``min_pulse_cycles``
     - the shortest pulse it plays
   * - ``waveform_memory_samples``
     - what the waveform memory of one line holds
   * - ``max_frequencies_per_line``
     - how many frequencies one line plays over a program
   * - ``max_amplitude``
     - the largest sample magnitude it plays
   * - ``feedback_latency_cycles``
     - the time from the end of a readout to the first pulse that can
       depend on its outcome

This box has a 1 GHz clock, starts an instruction every 4 ns, and needs
200 ns to act on a measurement:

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

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_control_system
   :example-source: src/backend_examples/sequencer.rs

A ``pulse.ControlSystem`` holds the controllers and the links between them
and to classical services. One controller that lists no lines plays every
line. The control system belongs to the quantum system, here one qubit at
5 GHz:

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

.. rust-code:: tutorials/control_electronics.rs
   :region: system

.. code-block:: text
   :class: output

   1 controller
   clock: 1.0 GHz

With a 1 GHz clock, one cycle is one nanosecond. The other fields of a
controller (lines with their delays, shared lines, detectors, processors,
several controllers and their clocks) are in
:doc:`../user_guide/control_systems`, and
:doc:`../targets/transmons/tutorials/control_systems` compares five control systems under one chip.

.. themed-figure:: figures/controller_box.svg
   :alt: Diagram of the controller box and the one-qubit system it belongs to. The box has a 1 GHz clock, so a cycle is 1 ns. Its sequencer starts an instruction every 4 cycles and sends no pulse shorter than 16 cycles; its waveform memory holds 16384 samples per line; its converters take samples at 1 GHz, at amplitudes up to 1, with up to 4 tone frequencies per line. Line 0, a drive line, runs from the converters to qudit 0 at 5 GHz, and line 1, its readout line, comes back. An outcome reaches the sequencer 200 cycles after its readout ends.
   :width: 100%

   ``box`` and the qubit it drives, drawn from the fields of the
   controller and of ``system``. The rose arrow is the feedback latency:
   how long an outcome takes to reach the sequencer.

Compile a kernel for it
-----------------------

The kernel is an active reset: a pulse that flips the qubit, a readout, and
the same pulse again only if the qubit read 1. The pulse values are
arguments of the kernel; on a device its amplitude comes from a
calibration, and the 0.5 used below stands in for one:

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

.. rust-code:: tutorials/control_electronics.rs
   :region: reset

``lower`` compiles the call for the quantum system of its qudit, control
system included, and schedules it. Nothing runs:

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

.. rust-code:: tutorials/control_electronics.rs
   :region: schedule

.. code-block:: text
   :class: output

   length: 480 ns
   kind     line  start    end
   drive       0      0     40
   readout     1     40    240
   drive       0    440    480

.. themed-figure:: figures/active_reset_schedule.svg
   :alt: Timeline of the scheduled active_reset on qudit 0's drive and readout lines, with a lane for the outcome, in ns of the 1 GHz clock. The flip runs from 0 to 40 ns and the readout from 40 to 240 ns. The outcome is ready 200 ns after the readout ends, the box's feedback latency, and the flip that is sent only if the qubit read 1 runs from 440 to 480 ns. A dotted outline at 240 ns marks where that flip starts when the system has no control system. Every time is a whole number of 4-cycle timesteps.
   :width: 100%

   The same schedule, drawn from ``scheduled.export_to_controller()``.
   The bar on the outcome lane is the box's feedback latency; the dotted
   outline is where the conditional flip would start with no control
   system.

What to notice:

- every time is a whole number of clock cycles, and here of 4-cycle
  timesteps;
- the readout ends at cycle 240 and the conditional pulse starts at 440:
  the scheduler waited the controller's 200 cycles of feedback latency.
  Without a control system the pulse would start at 240, sooner than the
  electronics can decide.

What the compiler refuses
-------------------------

A 42 ns pulse is off the 4 ns timestep. Python reports both offending
pulses during compilation. The Rust sequencer reports the first offending
step during instruction emission:

.. code-block:: python

   try:
       active_reset.lower(
           system.qudits[0],
           flip_duration=42 * pulse.ns,
           flip_sigma=10 * pulse.ns,
           flip_amplitude=0.5,
           readout_duration=200 * pulse.ns,
       )
   except pulse.CompilationError as error:
       print(type(error).__name__)
       print(error)

.. rust-code:: tutorials/control_electronics.rs
   :region: off_grid

.. code-block:: text
   :class: output

   ControllerLimitError
   the program exceeds the controller's limits:
     line d0 moves in timesteps of 4 cycles; 42 cycles isn't a whole number of timesteps (the drive at cycle 0; pulse.round_duration(line, 42) gives 44, or 40 rounding down)
     line d0 moves in timesteps of 4 cycles; 42 cycles isn't a whole number of timesteps (the drive at cycle 444; pulse.round_duration(line, 42) gives 44, or 40 rounding down)

.. rust-output::

   step 0 is off the timestep

Python’s ``cudaq_pulse.controller.check`` checks a scheduled program against
another controller without raising. In Rust, ``Scheduled::check_limits``
checks the feedback latency, and the example checks minimum pulse length
on the flat schedule.

.. code-block:: python

   from cudaq_pulse import controller

   slower = pulse.Controller(
       clock_ghz=1.0,
       cycles_per_timestep=4,
       min_pulse_cycles=64,
       feedback_latency_cycles=400,
   )
   for violation in controller.check(scheduled, slower):
       print("-", violation)

.. rust-code:: tutorials/control_electronics.rs
   :region: slower

.. code-block:: text
   :class: output

   - line 0 (drive of qudit 0): the drive at 0 lasts 40 cycles; the controller plays none shorter than 64 (Controller.min_pulse_cycles)
   - line 0 (drive of qudit 0): the drive at 440 lasts 40 cycles; the controller plays none shorter than 64 (Controller.min_pulse_cycles)
   - line 0: the drive at 440 depends on the readout ending at 240; the controller needs 400 cycles of feedback latency (start at 640 or later; schedule with rcp and readout_latency_cycles >= feedback_latency_cycles)

.. rust-output::

   - line 0: the drive at 0 lasts 40 cycles; minimum 64
   - line 0: the drive at 440 lasts 40 cycles; minimum 64
   - line 0: the drive at 440 depends on the readout ending at 240; the controller needs 400 cycles of feedback latency (start at 640 or later; schedule with rcp and readout_latency_cycles >= feedback_latency_cycles)

.. themed-figure:: figures/controller_refusals.svg
   :alt: Two panels of the programs the compiler and the check refuse. Pulse lengths on the box's grid of 4-cycle timesteps: the page's flip lasts 40 cycles and fits; a flip_duration of 42 cycles ends between grid lines and is refused, as 40 or 44 would fit; on slower, the 40-cycle flip is shorter than the 64 cycles it needs. The outcome and the flip that tests it: the readout ends at cycle 240 and the conditional flip starts at 440, 200 cycles later, as the box needs; slower needs 400, so the flip would have to start at 640 or later.
   :width: 100%

   Both refusals in cycles. On the left, pulse lengths against the box's
   timestep and ``slower``'s shortest pulse; on the right, the gap each
   controller needs between the readout and the flip that tests it.

What to notice: two limits fail, the pulse length twice and the feedback
latency once, and each message names the line, the cycle, the limit and
what would fit.

Read the scheduled program
--------------------------

``scheduled.schedule`` gave each operation's line and time. A sequencer
also needs each pulse's waveform, frequency and phase, and the measurement
a branch tests. The backend reads all of that once, into records of its
own, and works on the records from there on.

It needs these names:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start imports]
   :end-before: # [end imports]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_imports
   :example-source: src/backend_examples/sequencer.rs

The records are one ``Step`` per timed operation and a ``Program`` of
them:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start records]
   :end-before: # [end records]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_records
   :example-source: src/backend_examples/sequencer.rs

``read_program`` fills them from ``scheduled.export_to_controller()``, the
program as plain data. It is the single place that touches that data, so it
is the one function to replace when the program is read another way; the
rest of the backend depends only on the records:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start reader]
   :end-before: # [end reader]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_reader
   :example-source: src/backend_examples/sequencer.rs

Read the reset:

.. code-block:: python

   program = read_program(scheduled.export_to_controller())
   print(dict(program.channels))
   for step in program.steps:
       shape = step.waveform["shape"]
       print(
           step.kind,
           step.channel,
           step.start,
           step.length,
           shape,
           step.condition,
       )

.. rust-code:: tutorials/control_electronics.rs
   :region: read_reset

.. code-block:: text
   :class: output

   {0: 'drive0', 1: 'readout0'}
   drive 0 0 40 gaussian None
   readout 1 40 200 square None
   drive 0 440 40 gaussian (2, True)

.. rust-output::

   {0: "drive0", 1: "readout0"}
   drive 0 0 40 gaussian None
   readout 1 40 200 square None
   drive 0 440 40 gaussian Some((2, true))

What to notice:

- the syncs are gone: the scheduler has already placed what they tie
  together, and a backend places every step at its start without
  scheduling again;
- the last drive carries ``(2, True)``: it plays when readout 2 is set.
  The 2 is the readout's place among the program's operations, syncs
  included (drive 0, sync 1, readout 2), and the register names below use
  the same numbers, so that a register always names the operation that
  wrote it;
- a program the backend has no instruction for is refused with
  ``IncompatibleBackendError`` rather than run as something else.

.. _control-electronics-lower:

Lower it to instructions
------------------------

What the sequencers execute is a waveform table and one instruction list
per channel:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start listing]
   :end-before: # [end listing]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_listing
   :example-source: src/backend_examples/sequencer.rs

``lower`` walks the steps in time order. On each channel it fills gaps
with ``wait``, sets the oscillator when the frequency changes, and stores
each waveform shape once:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start lower]
   :end-before: # [end lower]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_lower
   :example-source: src/backend_examples/sequencer.rs

Lower the reset on the box's 4-cycle timestep:

.. code-block:: python

   listing = lower(program, timestep=box.cycles_per_timestep)
   print(listing.text())

.. rust-code:: tutorials/control_electronics.rs
   :region: lower_reset

.. code-block:: text
   :class: output

   timestep: 4 cycles
   w0: 40 samples
   w1: 200 samples
   drive0 (times in timesteps):
       set_freq 5000000000
       drive w0 gain=0.5 phase=0 for 10
       idle 100
       if m2: drive w0 gain=0.5 phase=0 for 10
   readout0 (times in timesteps):
       idle 10
       set_freq 5000000000
       acquire w1 gain=0.05 phase=0 for 50 into m2

Step through the listing to see where each instruction acts:

.. step-figure:: figures/reset_listing.svg
   :steps: 7
   :alt: The reset's listing placed on its channels drive0 and readout0, in timesteps of 4 cycles, through instruction 7 of 7. drive0 reaches 'if m2: drive w0 gain=0.5 phase=0 for 10' at timestep 110: it starts waveform w0, 40 samples, and lasts 10 timesteps, to timestep 120, but only when m2 is set: m2 was written at timestep 60, 200 cycles earlier, the box's feedback latency. With every instruction placed: drive0 drive w0 gain=0.5 phase=0 from timestep 0 to 10; readout0 acquire w1 gain=0.05 phase=0 from timestep 10 to 60; drive0 if m2: drive w0 gain=0.5 phase=0 from timestep 110 to 120. In cycles these are the schedule's 0 to 40, 40 to 240, 440 to 480.

   ``listing`` on its channels, each instruction where its channel
   reaches it, as ``read_back`` reads them. Each pulse has the envelope
   of its table entry at its gain; a diamond is a ``set_freq``, and the
   dashed pulse runs only when ``m2`` is set.

What to notice:

- the two pulses share one table entry, ``w0``: 40 samples at the
  converters' rate, from ``cudaq_pulse.controller.sample_waveform``;
- on a line's channel times are in timesteps: the 40-cycle pulse lasts 10,
  the readout 50;
- ``gain`` is the pulse's amplitude, the peak of its samples, on the scale
  on which the box's ``max_amplitude`` of 1.0 is the largest sample it
  plays;
- ``idle 100`` fills the time until the next step: the readout plus the
  feedback latency;
- ``if m2: drive ... for 10`` plays only when register ``m2``, which the
  acquisition wrote, is set. It lasts its 10 timesteps either way: when
  ``m2`` is not set the channel idles for them, so what follows starts at
  the same time on both paths;
- the readout's tone is at the qubit's 5 GHz because this small system
  states no readout frequency of its own; a system that does plays its
  readout there.

.. _control-electronics-sweep:

Sweep a value
-------------

The first thing a lab runs on new hardware is a sweep, here a Rabi
experiment: drive, read out, and repeat at each amplitude. A ``float``
parameter of a kernel can stay open in the compiled program, so the kernel
is compiled once. The scheduled program's ``.generic`` is the one to keep:

.. code-block:: python

   @pulse.kernel
   def rabi(qudit, amplitude: float):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       drive(drive_line, gaussian(40 * pulse.ns, amplitude, 10 * pulse.ns))
       sync(drive_line, readout_line)
       readout(readout_line, square(200 * pulse.ns, 0.05))


   generic = rabi.lower(system.qudits[0], 0.1).generic
   print(generic.parameters)

.. rust-code:: tutorials/control_electronics.rs
   :region: parameters

.. code-block:: text
   :class: output

   ('amplitude',)

.. rust-output::

   amplitude

A controller program needs a concrete amplitude. Rust takes that value at
``CompiledKernel::lower``. Python takes it at ``generic.bind``:

.. code-block:: python

   try:
       generic.export_to_controller()
       raise AssertionError("exported with an open value")
   except pulse.InvalidValueError as error:
       print(error)

.. rust-code:: tutorials/control_electronics.rs
   :region: unbound

.. code-block:: text
   :class: output

   the module has float parameters (amplitude); give their values first, as in program.bind([0.5]), or lower the kernel with them

.. rust-output::

   kernel needs 1 arguments, received 0

Bind each amplitude and export the resulting program. Each point matches a
fresh compile at the same value:

.. code-block:: python

   import re

   amplitudes = [0.1, 0.2, 0.3, 0.4, 0.5]
   points = [generic.bind([a]).export_to_controller() for a in amplitudes]
   for amplitude, point in zip(amplitudes, points):
       fresh = rabi.lower(system.qudits[0], amplitude)
       assert point == fresh.export_to_controller()

   sweep = [
       lower(read_program(point), timestep=box.cycles_per_timestep).text()
       for point in points
   ]
   for first, second in zip(sweep[0].splitlines(), sweep[1].splitlines()):
       if first != second:
           print(first.strip())
           print(second.strip())
   assert len({re.sub(r"gain=\S+", "gain=_", text) for text in sweep}) == 1

.. rust-code:: tutorials/control_electronics.rs
   :region: sweep

.. code-block:: text
   :class: output

   drive w0 gain=0.1 phase=0 for 10
   drive w0 gain=0.2 phase=0 for 10

Between two points only the gain of the drive changes. The timing, the
channels and the waveform shape stay, so a backend can load the waveform
table and the instructions once and rewrite one value for each point.

A sweep of a wait is different: a wait changes the timing of what follows.
For a length that is only known during the shot, see
:ref:`control-electronics-runtime-wait`.

Measurement feedback
--------------------

That ``if m2`` is all a branch on a readout needs from a sequencer: a
register per acquisition and an instruction that tests it. The compiler
has done the rest:

- the pulse starts no sooner than the feedback latency after the readout
  ends, in every schedule;
- pulses in the two arms of one ``if`` may overlap in time, and only one
  arm plays. ``lower`` writes the two arms of one branch on a channel as
  one instruction, ``if m2: ... else: ...`` (an arm that starts later
  idles first), and refuses any other two steps at once on a channel,
  since a channel runs one instruction at a time;
- on several controllers, an outcome read by one and used by another also
  waits the reader's ``peer_latency_cycles``; :doc:`../targets/transmons/tutorials/control_systems` and
  :doc:`isa_limits` show it.

.. _control-electronics-runtime-wait:

A wait of run-time length
-------------------------

Some lengths are known only during the shot. Here a classical function on
the controller picks how long to wait from the readout's outcome:

.. code-block:: python

   @pulse.classical(link="controller", max_latency_ns=100)
   def pick_wait(outcome: pulse.Bits) -> float:
       return 400.0 if outcome[0] else 80.0


   @pulse.kernel
   def measure_then_wait(qudit, flip_duration, flip_sigma, readout_duration):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)

       outcome = readout(readout_line, square(readout_duration, 0.05))
       request = pick_wait.submit([outcome])
       wait_ns = request.result()

       sync(drive_line, readout_line)
       wait(
           drive_line,
           wait_ns * pulse.ns,
           bounds=(80 * pulse.ns, 400 * pulse.ns),
       )
       drive(drive_line, gaussian(flip_duration, 0.5, flip_sigma))

.. rust-code:: tutorials/control_electronics.rs
   :region: wait_kernel

The link the function is reached over belongs to the control system. This
one takes 4 ns to send a request, and a pulse can use an answer 8 ns after
it arrives:

.. code-block:: python

   links = {"controller": pulse.Link(fixed_ns=4, feedback_ns=8)}
   with_link = pulse.quantum_system(
       name="one-qubit",
       qudits={0: qudit},
       clock_ghz=1.0,
       control_system=pulse.ControlSystem(controllers=[box], links=links),
   )
   waiting = measure_then_wait.lower(
       with_link.qudits[0],
       flip_duration=40 * pulse.ns,
       flip_sigma=10 * pulse.ns,
       readout_duration=200 * pulse.ns,
   )
   for segment in waiting.segments():
       print(
           segment.index,
           segment.opened_by,
           "starts at",
           segment.start_cycles,
           "and up to",
           segment.max_shift_cycles,
           "later",
       )

.. rust-code:: tutorials/control_electronics.rs
   :region: wait_segments

.. code-block:: text
   :class: output

   0 start starts at 0 and up to 0 later
   1 wait starts at 592 and up to 320 later

The schedule places the wait at its lowest length, 80 cycles. What follows
it is a new *segment*, which starts at cycle 592 in that schedule and up to
320 cycles later in a run. Lower it:

.. code-block:: python

   wait_listing = lower(
       read_program(waiting.export_to_controller()),
       timestep=box.cycles_per_timestep,
   )
   print(wait_listing.text())

.. rust-code:: tutorials/control_electronics.rs
   :region: wait_listing

.. code-block:: text
   :class: output

   timestep: 4 cycles
   w0: 200 samples
   w1: 40 samples
   drive0 (times in timesteps):
       idle 128
       wait_reg r2/4 min=20 max=100
       set_freq 5000000000
       drive w1 gain=0.5 phase=0 for 10
   readout0 (times in timesteps):
       set_freq 5000000000
       acquire w0 gain=0.05 phase=0 for 50 into m0
   link:controller (times in clock cycles):
       idle 400
       send pick_wait__1(m0) for 4
       idle 108
       recv r2

Pick an outcome to see where the wait ends:

.. choose-figure:: figures/runtime_wait.svg
   :label: Outcome
   :choices: m0 = 0; m0 = 1
   :alt: Timeline of wait_listing in clock cycles when the readout's outcome m0 is 0. readout0 acquires w0 from 0 to 200 into m0. The link idles until cycle 400, 200 cycles after the readout, sends pick_wait__1(m0) for 4 cycles and takes the answer into r2 at cycle 512: r2 = 80. drive0 idles to cycle 512, then waits r2/4, 20 timesteps or 80 cycles, within its bounds of 80 to 400; the drive after it starts at cycle 592, where segment 1 starts: 592 in the schedule and 0 cycles later in this run.

   ``wait_listing`` in clock cycles, with ``r2`` set to what
   ``pick_wait`` returns for the outcome. The shaded stretch is where the
   wait may end, within its bounds, and the drive after it starts with
   segment 1.

What to notice:

- the link is a channel of its own, and its times are in clock cycles, as
  its heading says: the request goes out at cycle 400, once the outcome
  has passed the feedback latency, and the answer is taken into register
  ``r2`` at cycle 512, when it is due;
- ``r2`` holds what ``pick_wait`` returned: 80.0 or 400.0. The kernel used
  it as a time in nanoseconds, which on this 1 GHz clock is a number of
  clock cycles;
- ``wait_reg r2/4 min=20 max=100`` is the wait: the channel waits ``r2``
  divided by 4 timesteps, so 20 or 100 of them, 80 or 400 ns, and no
  fewer than 20 or more than 100, the bounds the kernel gave. ``lower``
  checks, with the reference evaluation of the program's own length
  expression, that the length is the answer in clock cycles before it
  writes this, and refuses the program otherwise;
- the drive after it has no start time of its own. It follows the wait,
  which is what a segment means for a sequencer;
- here the readout is the program's first operation, so its register is
  ``m0``; the answer is its third, ``r2``.

Check the lowering against the schedule
---------------------------------------

A lowering can be wrong. ``read_back`` reads a listing's instructions and
nothing else, and gives each timed operation with its channel, start and
length:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start readback]
   :end-before: # [end readback]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_readback
   :example-source: src/backend_examples/sequencer.rs

The reset's listing, read back, has the times of the schedule:

.. code-block:: python

   for event in read_back(listing):
       print(
           event["kind"],
           event["line"],
           event["start_cycles"],
           event["duration_cycles"],
       )

.. rust-code:: tutorials/control_electronics.rs
   :region: readback

.. code-block:: text
   :class: output

   drive 0 0 40
   readout 1 40 200
   drive 0 440 40

``backends.validate``, below, makes this comparison for a corpus of
programs.

Run it: where your hardware plugs in
------------------------------------

A backend is an object with a ``name`` and three methods: what its
controller can do (``control_system``), the program in the controller's own
form (``emit``), and a run (``run``). ``run`` is where your electronics
come in: connect, upload the waveform table and the instruction lists, arm,
trigger, and fetch the acquisitions. This stand-in takes a listing and
answers its acquisitions from a list of outcomes you give it:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start hardware]
   :end-before: # [end hardware]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_dry_run
   :example-source: src/backend_examples/sequencer.rs

The backend ties the pieces together. Its ``control_system`` returns the
box described at the top of this page:

.. literalinclude:: ../../examples/controller_backend/sequencer_backend.py
   :language: python
   :start-after: # [start backend]
   :end-before: # [end backend]

.. rust-code:: tutorials/control_electronics.rs
   :region: sequencer_backend
   :example-source: src/backend_examples/sequencer.rs

Python registers the backend in the running process. Rust uses an explicit
backend instance. Set the dry run to answer 1 and then 0, emit the reset,
and run two shots:

.. code-block:: python

   backends.register("sequencer", SequencerBackend)
   backend = SequencerBackend(hardware=DryRun(outcomes=[1, 0]))

   artifact = backend.emit(scheduled.export_to_controller())
   print(backend.run(artifact, shots_count=2))

.. rust-code:: tutorials/control_electronics.rs
   :region: run

.. code-block:: text
   :class: output

   [{'m2': 1}, {'m2': 0}]

.. rust-output::

   [{"m2": 1}, {"m2": 0}]

What changes on a real rack, and what does not:

- the controller description becomes your controller's numbers;
- ``lower`` writes your sequencer's instructions instead of these;
- ``hardware`` becomes an object with the same two methods that talks to
  your electronics: ``SequencerBackend(hardware=my_rack)``;
- the kernel, the compile, the check and ``read_program`` stay as they
  are.

Before any hardware, the Python validator and the Rust example validate a
corpus of test programs through the backend, one for each kind of event. Each must be emitted or
refused cleanly. Because this backend gives back the events of what it
emitted (``events``, which calls ``read_back``), validation also compares
their timing and order on each line with the schedule:

.. code-block:: python

   report = backends.validate("sequencer")
   print(report)

.. rust-code:: tutorials/control_electronics.rs
   :region: validate

.. code-block:: text
   :class: output abridged

   PASS play
   PASS readout
   PASS wait
   PASS sync
   PASS loop
   PASS call
   REFUSED answer: event 3 tests more than one measurement register
   REFUSED frame_update: no instruction for a frame_update
   PASS branch
   REFUSED answer_timeout: event 3 tests more than one measurement register
   REFUSED timeout_function: event 3 tests more than one measurement register
   REFUSED runtime: event 3 changes a tone at run time
   SKIP runtime_frequency: exceeds the controller's limits: line 0 (drive of qudit -1): the drive at 172 peaks at amplitude 2; the controller plays at most 1 (Controller.max_amplitude)
   PASS shared_line
   PASS shared_drive_line_two_tones
   PASS shared_drive_line_one_tone
   PASS several_controllers[0]
   PASS several_controllers[1]
   PASS unsupported_event
   PASS newer_format
   backend 'sequencer': 14 passed, 5 refused, 1 skipped

What to notice:

- nothing fails. The backend emits drives, readouts, waits, loops, a
  branch, shared lines (each tone of a shared line is a channel of its
  own, as each tone is its own sequencer) and the two parts of a program
  on two controllers;
- it refuses what it has no instruction for, and says why. ``answer``
  branches on an answer together with a readout, which needs more than
  one register in a test; this page's program used its answer as a wait's
  length, which the backend does emit. ``runtime`` changes a tone's phase
  from a value known only during the shot, and ``frame_update`` is a
  phase or frequency change of a tone that no later pulse takes (the
  export's ``frame_update``). Each refusal is a list of what
  to build next;
- ``SKIP`` marks a corpus program that this controller's limits do not
  allow: its pulse peaks above the box's ``max_amplitude``. A backend
  whose controller states no such limit has no skipped program.

A lowering with a mistake does fail. This backend shortens every ``idle``
by one timestep, so each step after an idle starts 4 cycles early. The
line printed below is the corpus's ``branch`` program: its conditional
pulse was emitted at cycle 308 where the schedule has it at 312:

.. code-block:: python

   class EarlyBackend(SequencerBackend):
       name = "early"

       def emit(self, program):
           listing = super().emit(program)
           for instructions in listing.channels.values():
               for place, instruction in enumerate(instructions):
                   if instruction.startswith("idle"):
                       ticks = int(instruction.split()[1]) - 1
                       instructions[place] = f"idle {ticks}"
           return listing


   broken = backends.validate(EarlyBackend())
   print("ok:", broken.ok)
   for line in str(broken).splitlines():
       if line.startswith("FAIL branch"):
           print(line)
   backends.unregister("sequencer")

.. rust-code:: tutorials/control_electronics.rs
   :region: broken

.. code-block:: text
   :class: output abridged

   ok: False
   FAIL branch: line 0: event 1 is a play at 308 cycles; the controller program has a play at 312

.. rust-output::

   ok: false
   FAIL branch: line 0: event 1 is a play at 308 cycles; the controller program has a play at 312

What your electronics must provide
----------------------------------

The two listings used these, and no more:

- a clock, and instructions that start on its timesteps;
- a waveform memory, played at a gain and a phase;
- an oscillator per channel, set to a frequency;
- an acquisition that writes a register, and an instruction that tests
  one;
- for a wait of run-time length: a link that sends a request and takes its
  answer into a register, and a wait whose length is a register.

A controller that lacks one says so in its description
(``Controller(supports=[...])``, ``supports_timeouts``), and a program that
needs it then fails to compile.

What is not on this page
------------------------

- CUDA-Q Pulse ships no backend for a particular product: backends live in
  their own distributions and are found by an entry point
  (:doc:`../user_guide/writing_backends`). The backend here is a
  starting point for one.
- The run above returns the outcomes it was given. A run without hardware
  that follows a program's classical calls in virtual time is
  ``cudaq_pulse.classical.emulation.emulate``, and a simulation of the
  qubits is ``pulse.simulate``; see :doc:`../simulation/index`.
- :doc:`../status` says what runs today and what is not available yet.

Where to go next
----------------

- :doc:`../targets/transmons/tutorials/control_systems` puts five control systems under one chip and
  shows what feedback latency, a hop between boxes and a limit on drives
  at once cost.
- :doc:`../targets/transmons/tutorials/kernel_to_controller` covers the backend interface: registering
  by entry point, validation, and one program on two controllers.
- :doc:`isa_lowering` and :doc:`isa_limits` lower to a fuller instruction
  set: loops kept rolled, oscillators, a decoder call with a deadline,
  waveform memory.
- :doc:`../user_guide/control_systems` is the reference for every field
  of a controller description, and :doc:`../user_guide/backend_program`
  for the program a backend receives.
