..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Program a Backend Reads
===========================

.. meta::
   :description: The program a controller backend reads: every key, event and run-time expression of the exported scheduled pulse program, for backend authors.

This page covers the program that ``ScheduledKernel.export_to_controller()``
gives a controller backend: every key, event and run-time expression of its
two formats. It is for people who write the software that turns that
program into a controller's own instructions.
This page describes the program as plain data, which is how a backend reads
it today; it will change when the scheduled program can be read through a
typed walk.

On this page a tone's state is its frequency and phase, and a *tone change*
is a phase or frequency change of a tone: ``shift_phase``, ``set_phase``,
``shift_frequency`` or ``set_frequency``.

.. contents:: On this page
   :local:
   :depth: 1

.. _backend-program-detail:

A program that acquires: ``detail()``
-------------------------------------

A program that measures with ``pulse.probe`` and ``pulse.acquire`` (a probe
pulse, and acquisition windows anchored to it, each with its weights and
discriminator) is not carried by the export: ``export_to_controller()``
raises ``UnsupportedError``. A backend reads it, and may read any program,
with ``ScheduledKernel.detail()``, which returns typed records from the walk
the export runs: ``events``, each drive, readout and probe as a ``Pulse``
(its line, qudit, start and length in cycles, waveform tree, and its tone's
``frequency_hz`` and ``phase_rad`` as it starts), each wait as a ``Wait`` and
each tone change no pulse takes as a ``ToneChange``; and ``acquisitions``, an
``Acquisition`` per window: its ``probe``, ``offset_cycles``,
``window_start_cycles`` and ``window_cycles``, ``weights`` (a waveform tree,
as ``sample_waveform`` takes) and ``levels``, one row ``(a, b, c)`` per
level, the level being the row with the largest ``a I + b Q + c`` for the
integral ``I + i Q`` of the signal against the weights' conjugate,
demodulated at the probe's tone. A threshold ``t`` on ``I`` is the rows
``(0, 0, t)`` and ``(1, 0, 0)``. Each record's ``index`` is its event's place
in the walk, which a condition's ``readouts`` name; an acquisition's
``index`` is the kernel's number of its measurement, as
``SimulationResult.measurements`` names it (its ``readout``), and with its
probe's ``iteration`` it names one outcome. A probe's acquisitions are listed
by ``index``. A branch on a window names its probe's event in its
condition's ``readouts``, and the window in ``measurements``: in a program
that holds a probe, each condition lists the kernel's numbers of the
measurements it reads, which are the ``index`` of each window. Records are
per occurrence, as format ``/1`` lists events.

An acquisition's ``detector`` is the detector of the controller that records
it (``Controller.detectors`` of the probe's qudit, the one a call binds in a
program whose qudits are bound per call), or ``None`` when the controller
states none for that qudit. The windows of one probe are one acquisition on that detector: it is
held from the first window's start to the last window's end, gaps between
windows included, and ``detector_recovery_cycles`` follows the last window.
A window starts where ``window_start_cycles`` says: its readout line's
``return_delay_ns`` for its qudit after its offset.
The controller check refuses a readout or acquisition that starts while
another holds the same detector.

.. code-block:: python

   from cudaq_pulse.controller import sample_waveform


   def windows(program):
       """Each window's line, start, detector and outcome number, and its
       weights sampled at sample midpoints."""
       for window in program.detail().acquisitions:
           weights = sample_waveform(window.weights, window.window_cycles, at=0.5)
           # The start is the probe's start plus the offset, plus the
           # return delay of the probe's qudit on its readout line.
           yield (
               window.probe.line,
               window.window_start_cycles,
               window.detector,
               window.index,
               weights,
           )

.. _backend-program-leave:

A program that leaves a loop early: ``Leave``
---------------------------------------------

A ``break`` on a readout, on a controller that supports ``"loop_exit"``,
keeps a loop that is left while the program runs (see
:ref:`scheduling-leaving-a-loop`). The export does not carry it:
``export_to_controller()`` and ``export_to_emulator()`` raise
``UnsupportedError`` and name the loop exit. ``detail()`` lists each leave point as a ``Leave`` record, once for
each round, as it lists the round's pulses. A record has the place in the walk
(``index``), the cycle (``start_cycles``) and the round (``iteration``) of
the leave point. It also has the lines the loop holds (``lines``), which meet
there as at a sync, and the ``index`` of each readout record its condition
is computed from (``readouts``). A backend lowers it to a test of those
outcomes that jumps past the loop. Events after the loop are listed as a
shot that leaves the loop in its first round plays them: their starts, and
the frequency and phase of each tone. On another way out each pulse after the loop
starts later by its own ``later_by_way_out``, never earlier: what follows the
loop starts no earlier than its first leave point and the controller's exit
cycles.

Each entry of ``Pulse.later_by_way_out`` is one thing the pulse waits for. Its
key is a pair of tuples of loops, ``(ran_out, counted)``, each loop named by
the ``index`` of its first ``Leave``; its value is a number of cycles. Take
the way out where the loops ``ran_out``, of those before the pulse, run their
whole budgets, and every other loop ``j`` is left in its round ``k[j]``,
counted from 0. Each entry with that ``ran_out`` is there
``cycles + sum(k[j] * round_cycles[j] for j in counted)`` later than the
pulse is listed, and the pulse starts later by the most of them (by 0 where
none says more):

.. code-block:: python
   :class: fragment

   def later(pulse, ran_out, k, round_cycles):
       return max(
           [0]
           + [
               cycles + sum(k[j] * round_cycles[j] for j in counted)
               for (ran, counted), cycles in pulse.later_by_way_out.items()
               if ran == ran_out
           ]
       )

A pulse that waits for one loop and nothing else has two entries:
``((), (j,)): 0``, so it is ``round_cycles`` later for each round, and
``((j,), ()): cycles`` for a shot that runs the loop out. A pulse starts once
every line and tone it plays on is there. One that also waits for something
the loop does not move, such as a line of another controller that is busy
for longer or an answer that is not in yet, has an entry of cycles below 0:
the rounds take that time up before they move the pulse. Where the lines of
two controllers with different exit cycles meet after the loop, what follows
the meeting starts where the later of them is there. A line no loop holds
that meets the loops' lines after them holds them back once, so two loops
move a pulse by no more than their cycles added up, and often by less. The
``Leave`` record's own ``ran_out_cycles`` is the most any event after the
loop moves where the loop runs out. A ``Wait`` or ``ToneChange`` record after
a loop is listed for the shot that leaves it in its first round only.

Such a loop holds every line of the controllers that play its lines,
those it does not use too, fetched before it or after: they meet at each leave point (``lines`` lists
them), and every event after the loop on those lines, with or without a
``sync`` in the kernel, starts no earlier than the leave point. So none
starts before the controller knows which way out the shot takes. A controller none of whose
lines the loop holds is not told the outcome: ``detail(controller=c)`` lists
only the leave points of loops that hold lines of controller ``c``, and what
that controller plays apart from the other loops keeps its times. Where a
pulse, a wait or a tone change of it waits for such a loop, through a ``sync``, a condition
or a tone, its start would depend on an exit the controller does not know,
and ``detail(controller=c)`` raises a ``PulseError`` that names it and
the loop. Use a line of that controller in the loop to have the loop hold
its lines too. Where a line the
loop holds and does not use is used before it, the loop starts once every
line it holds is free, as after a sync of them all: a line busy past the
first round's leave point holds the loop back, and an event before the loop
on such a line ends by its start, under ``schedule="alap"`` too.

A condition after the loop can test what a round read before its ``break``,
the outcome the loop is left on among them. In a run it is the value of the
round the loop is left in, or of the last round where the loop runs out. The
condition's ``readouts`` name the first round's readout, as what follows the
loop is listed for a shot that leaves it there. Two programs compile and
simulate, but no one readout record is what their condition tests, and
``detail()`` raises an ``UnsupportedError`` that names the loop: one compiled
with ``loop_exit="run_out"`` whose condition after the loop tests an outcome
its rounds read, and one whose round reads the outcome again after its
``break``, under the same name, and tests that name after the loop.

Under ``schedule="alap"`` a pulse that nothing follows ends with the program.
A controller that plays none of the loop's lines plays the same whichever way
another's loop is left, so there the program ends where the loop's last round
does: such a pulse can start later than in the program written out for a way
out that ends sooner. ``schedule="asap"``, or a ``sync`` after the pulse with
what it should end with, places it by its own controller's operations.

The tone a pulse after the loop plays at can differ between those ways
out too: a round may turn or retune it, and what comes after the loop acts
on what the loop left. A pulse whose tone is the same on every way out
carries nothing more. Any other names the loops it depends on in
``tone_leaves``, each by the ``index`` of its first ``Leave``, in program
order. A way out is then a tuple ``(k1, k2, ...)``: the round each of those
loops is left in, the loop's number of rounds for a shot that runs it out.
Where only the phase differs, by the same step for each round of each loop,
``tone_steps_rad`` holds the steps, and the pulse plays at ``frequency_hz``
and ``phase_rad + k1 * step1 + k2 * step2 + ...``. Otherwise ``tone_paths``
maps every way out to the pulse's ``(frequency_hz, phase_rad)`` on it. Each
pair is the pulse's own, at its own start on that path: a ``set_phase`` or
``shift_frequency`` after the loop is already in it, and so is a line's
second tone. Two loops in a row give keys of two rounds, one per loop; a
loop that changes nothing the pulse plays at is not among them. A pulse
lists at most 4,096 ways out; ``detail()`` refuses a program that needs more.
Only pulses after a loop left this way carry these fields.
``program.timing.breaks`` gives the range of starts as a break of cause
``"loop_exit"``. A kept loop needs no ``runtime_phase`` for the phases its
rounds change: the controller's own phase register carries each round's
change.

A program compiled with ``loop_exit="run_out"``, for a controller that
cannot leave a loop early, lists the same ``Leave`` record with
``runs_out=True``. The loop then runs its whole budget: the events of the
rest of the round follow the ``Leave`` as the round runs them, and once a
shot has left the loop, they and the rounds after it do nothing and take
their time. A backend keeps whether the loop has been left (a branch
register, say) and skips those events. What follows the loop keeps its
place. The export refuses this program too.

.. code-block:: python
   :class: fragment

   from cudaq_pulse.compiler import Leave

   for event in program.detail().events[:3]:
       print(type(event).__name__, event.start_cycles, event.iteration)

.. code-block:: text

   Pulse 0 (0,)
   Leave 600 (0,)
   Pulse 600 (0,)

.. _backend-program-exporting:

Exporting a program
-------------------

``ScheduledKernel.export_to_controller()`` returns a compiled kernel as JSON-serializable
data. Its ``format`` is ``"cudaq-pulse.controller/1"``
(``cudaq_pulse.controller.FORMAT``): the schema's name and, after the slash,
its major version. Within one version keys and event kinds may be added, but
none is removed or changes meaning, so a backend ignores keys it does not
know and refuses event kinds it does not know; a change that would break a
backend gets a new version.

At the top level, ``quantum_system`` and ``clock_ghz`` name the quantum system and its
clock, ``schedule`` the schedule policy, ``qudits`` the quantum system qudits the
program uses, ``lines`` each line's index, ``role`` (``"drive"`` or
``"readout"``) and qudit (and, with line delays, its ``fine_delay_ns``;
see below; on a shared line, the line's ``qudits`` and
``max_concurrent_tones``; see :ref:`Shared lines <control-systems-shared-lines>`), and ``limits`` the controller limits it was
checked against (``null`` without). Its ``supports`` lists a tone's
frequency and phase set while the QPU runs (``runtime_frequency`` and
``runtime_phase`` of a ``Controller``) as the one word
``"runtime_frame_update"``, as the format has since it was frozen; a
controller that supports only one of the two cannot be exported. Each line also has
``native_frequency_hz``, the frequency of its own tone (``line.tone``):
on a drive line the frequency the qudit's 0-1 drive tone plays at, and on
a readout line its readout's ``frequency_hz``, or that same drive
frequency when the readout states none. Every shot
starts that tone at this frequency, and its ``phase_rad`` advances
from it when the tone is retuned, so a backend that plays a line's other
frequencies (another transition's tone, a shifted frequency) as offsets
from one oscillator needs nothing from the quantum system.

The frequency a drive tone plays at is the qudit's
``dressed_frequency_hz``: its 0-1 frequency with the system's couplings
included. On a system without couplings that is the qudit's
``frequency_hz``. On a system with couplings it is not: the couplings
shift each qudit's 0-1 transition, the tones play at the shifted
frequency, and ``frequency_hz`` stays the bare value the Hamiltonian
uses. Two qudits at 5.0 GHz and 5.15 GHz coupled with 3 MHz::

    # qudit 0: frequency_hz 5000000000.0, dressed_frequency_hz 4999940023.980819
    # qudit 1: frequency_hz 5150000000.0, dressed_frequency_hz 5150059976.019181
    "lines": [
      {"line": 0, "role": "drive",   "qudit": 0, "native_frequency_hz": 4999940023.980819},
      {"line": 1, "role": "readout", "qudit": 0, "native_frequency_hz": 4999940023.980819},
      {"line": 2, "role": "drive",   "qudit": 1, "native_frequency_hz": 5150059976.019181}
    ]

A drive on line 0 has ``frequency_hz`` 4999940023.980819, and the readout
line, whose readout states no frequency, starts there too. A system made
with ``frames="bare"`` plays its drive tones at ``frequency_hz`` instead:
the same export then gives 5000000000.0 and 5150000000.0, and
``dressed_frequency_hz`` gives those values as well, since it is the
frequency the tone plays at. A backend should take a line's frequency
from ``native_frequency_hz`` and never from the qudit's ``frequency_hz``.

On a system
that does not state its frequencies they are offsets:
``quantum_system.frequency_frame`` is ``"shared_reference"`` when every
``frequency_hz`` and ``native_frequency_hz`` is an offset from one reference
the qudits share, and ``"own_carrier"`` when each line's native frequency
is 0 and its events' frequencies are offsets from its own qudit's carrier
(see :doc:`quantum_systems`); the export's keys are the same. A kernel with
qudit parameters gives it as the slot's symbols instead (``s0.f01``,
``s0.f_ro``; see below) and its lines leave it out. ``events`` lists every drive, readout,
wait, sync, classical call and ``frame_update`` event (a tone change that
no later pulse takes) in program order, once per loop
iteration and both arms of a branch; a loop whose lines fall into groups
that repeat at different periods, with nothing ordering one group against
another, lists each group's rounds in turn (see ``loop`` events below).
``segments``, ``calls``, ``links`` and
``manifest`` are those of ``ScheduledKernel.export_to_emulator()`` (see
:doc:`classical_calls`).

A kernel with list or qudit parameters compiles once for every call, and
its export says what each call binds: ``program_id`` is the same for every
call of that compile, and ``symbols`` lists the call's values, each with
its ``symbol``, ``kind`` and ``value``: a float parameter (``"float"``) or
list element (``"vector"``), a runtime qudit's slot (``"slot"``, ``s0``, the carrier
bound), and the native frequencies of the slot's lines (``"frequency"``):
``s0.f01``, the frequency its 0-1 drive tone plays at (its
``dressed_frequency_hz``, as above), for a drive line, and ``s0.f_ro``, the
``frequency_hz`` of its readout (else that drive frequency), for a readout
line. Each event names in its ``symbols`` the slot of its line
(``qudit``) and, by field (``frequency_hz``, ``phase_rad``,
``waveform``), the symbols its value depends on; a tone on a slot's line
depends on that line's native frequency, and a detuned tone's phase on
every float that sets the length of a wait, which can move the
``start_cycles`` of any event. Each event has:

``index``, ``kind``
    Its position in ``events`` and one of ``"drive"``, ``"readout"``,
    ``"wait"``, ``"sync"``, ``"submit"``, ``"answer"`` and
    ``"frame_update"``.
``line``, ``qudit``
    The line it plays on and that line's qudit; ``null`` for a sync. For a
    classical call, ``line`` is its link and ``qudit`` is -1.
``tone_slot``
    Only on a drive, readout, wait or ``frame_update`` event on a shared line (see
    :ref:`Shared lines <control-systems-shared-lines>`): the line's tone it plays, as in ``/2``.
``start_cycles``, ``duration_cycles``, ``end_cycles``
    The final schedule as integers, in clock cycles. A backend places every
    event at its start and does not schedule again.
``iteration``
    The iteration of each loop around it, outermost first.
``segment``
    The segment it starts in. A wait whose length is an answer, and a blocking
    wait for an answer, end one segment of the lines that wait for it and
    start the next; an event shifts by the run-time lengths of its segment's
    barrier and of the barriers of the segments it follows. Each segment follows
    the one before it, or the segment its ``after`` names.
``conditions``
    The measurement-conditioned branches the event lies in, outermost
    first: the ``branch``, the ``arm`` (``true`` for the ``if`` arm), and
    the ``readouts`` and ``answers`` (event indices) the condition is
    computed from. ``test`` is ``"is_set"`` when the condition is whether
    one readout is set, ``"answer"`` when it is one answer value, else
    ``"expression"``, and then ``expression`` is the condition, a bool
    expression (see `Run-time expressions`_) over those readouts and
    answers. A condition with ``test`` ``"answer"`` also has ``result``,
    which result of that answer it is, numbered as in an expression's
    ``{"answer": i, "result": k}``: for a call with a timeout, result 0 is
    the flag that the answer came in time and result ``k + 1`` the
    function's value ``k``. The event plays when every condition is its
    ``arm``. Events in the two arms of one branch may overlap in time; only
    one arm plays.

Drives and readouts also have:

``waveform``, ``amplitude``
    The waveform's expression, ``{"shape": "gaussian", "params":
    {"duration": ..., "amplitude": ..., "sigma": ...}}``, with ``scale``,
    ``neg``, ``add``, ``sub``, ``mul`` and ``derivative`` nodes over
    ``of`` (a scale by a complex factor is written as the ``mul`` of the
    waveform and a ``square`` of that factor), and
    ``samples`` for ``custom_samples`` (which ``custom()`` envelopes become
    when the kernel is traced), at the line's own rate (its controller's
    ``sample_rate_ghz``); and its overall complex amplitude,
    ``{"re": ..., "im": ...}``. Times in parameters are in cycles.
``samples``
    With ``export_to_controller(sample_rate_ghz=...)``, a whole multiple of the
    clock, the envelope sampled at that rate, ``{"re": [...], "im":
    [...]}``. ``cudaq_pulse.controller.sample_waveform`` computes the same
    samples for one waveform. Sample ``k`` of a shape (``gaussian``,
    ``drag``, ...) is its envelope at the start of that sample, ``k``
    samples from the pulse's start, as the simulator plays it; a
    ``custom()`` envelope was sampled at the middle of each sample when the
    kernel was traced, and ``custom_samples`` are played as given. A
    backend whose instrument takes each sample at the middle of its period
    samples a waveform there with ``sample_waveform(node, n, at=0.5)``:
    held for its period, a sample taken at the middle matches the envelope
    best, and the shape is not delayed by half a sample.
``frequency_hz``, ``phase_rad``
    The tone's frequency and its phase as the event starts, with every
    tone change and virtual Z before it applied and the phase a detuned
    tone gains over time, or ``null`` where the two arms of a branch leave
    them different or a tone change is known only at run time. The phase is
    in (-pi, pi]: whole turns are left out. It is counted in whole numbers
    (each phase value given to the tone as a count of 2\ :sup:`-128` turn,
    frequency times time as an exact fraction of a turn) and rounded once,
    when it is listed, so it does not depend on how many rounds a loop has
    run or on whether the loop was kept or written out.
``tone``, ``frame_updates``, ``phase_offset_rad``
    Only on a tone whose state depends on run time: one with a tone change
    computed from a readout or an answer, or made in a branch. The tone's
    id (such tones are numbered in the order they are first played), and
    the tone changes on that tone since its previous drive or readout, in
    program order: each with ``id``, ``op`` (``"shift_phase"``,
    ``"set_phase"``, ``"shift_frequency"`` or ``"set_frequency"``),
    ``value`` (a number, or an expression), ``start_cycles``, where it is
    made on the tone's timeline (see below), from which the tone gains
    phase at its new frequency even where the value is known only later,
    and ``conditions``, the branch arms it is on the path of. One change
    pending before a branch whose arm
    plays on the tone is listed again, with the other arm's condition, at
    the next drive after the branch; the same ``id`` names it both times.
    A controller tracks such a tone's state itself, applying these instead
    of reading ``frequency_hz`` and ``phase_rad``, each ``id`` once. A drive
    whose own phase offset does not change the tone state has ``phase_offset_rad``.

A program with such tones has ``runtime_tones`` (after ``events`` and
``frame_state``): by each
tone's id, as a string, its ``line`` (a line's own tone's line, else the line
it first plays on) and the tone state every shot starts it in,
``reset_frequency_hz`` and ``reset_phase`` (in radians), to which a
controller tracking the tone applies its ``frame_updates``. On the line of a
runtime qudit, the entry's ``symbols`` name the symbol its reset frequency
is, ``s0.f01`` on a drive line and ``s0.f_ro`` on a readout line. A
program without such tones has no ``runtime_tones``.

Every shot starts from the reset tone state: each tone at its own frequency, with
phase 0. A tone change (``shift_phase``, ``set_phase``, ``shift_frequency``,
``set_frequency``) is a point on the timeline: in the scheduled IR it has
``start_cycles`` and a ``duration_cycles`` of 0. It is where the program
makes it on its tone's line: after the waits, pulses and syncs before it
there and after the readouts it depends on (in the arm of a branch on a
measurement, or with a value computed from one); or, on a tone that next
plays on another line earlier, where its previous drive or readout ends. A frequency shifted before a wait and back
after it so runs shifted through the wait, and the drives after it have
the phase gained. The next drive or readout on
its tone takes it in its ``frequency_hz`` and ``phase_rad``; in a loop, the
next iteration's do. A change in a kept loop has the place it has in the
loop written out: where its tone and line are free or its readouts
complete, at one time in every iteration where the loop plays nothing on
its tone or line (``period_cycles`` 0 for that loop). So a tone whose
frequency such a loop shifts gains the same phase by its next drive or
readout, the loop kept or written out. In a program that changes no
frequency and sets no phase, a phase shift in a loop whose iterations do
not play its tone is at the start of each iteration instead, or, where it
depends on readouts, once they complete: it does the same whenever it is
made. So is a change whose line the loop moves without a pulse on its tone
(a sync, or a branch that waits on it), one in a loop whose iterations
each open a segment, and one held back to space an update bus. A
change written after a wait whose length
is an answer, or after an answer waited for as long as it takes, is no
earlier than the segment that point opens starts, however early its tone
and its line are free: the controller reaches it only then. So the time
from the change to the drive or readout that takes it does not depend on
how long the wait or the answer takes, nor does the phase the tone gains
in it; and the change has the same place whether the loop around it is
kept or written out. A change takes no time: every
drive, readout, wait and loop, and the program, starts and lasts as it does
without it.

The compiler keeps every change the program makes, and where no later
drive or readout takes a change on some path, the export gives that
execution as a ``"frame_update"`` event of its own, decided from the
program alone:

- A change nothing takes is a ``frame_update`` event where it is made, in
  every iteration of a loop around it; a loop kept rolled stays rolled, the
  ``frame_update`` event in its body.
- A change a loop carries out of its last iteration, which nothing after
  the loop takes, is a ``frame_update`` event after the loop, at its place
  in the last iteration.
- A change made before a branch that only one arm takes, in the segment
  the branch is in, is a ``frame_update`` event at the start of the other
  arm (or of the missing ``else``), with that arm's ``conditions``; the arm
  that takes it plays with it as before.
- When a segment starts between such a change and the branch (an answer
  waited for as long as it takes, or a wait whose length is an answer, lies
  between them), the change is a ``frame_update`` event where it is made,
  in its own segment and with no ``conditions``: it happens whichever arm
  runs, and the arm's condition is known only in the later segment. A
  change of a tone's phase before the answer and a drive in one arm after
  it are listed as::

      {"index": 0, "kind": "frame_update", "start_cycles": 0, "segment": 0,
       "conditions": [], "phase_rad": 0.5, ...}
      {"index": 5, "kind": "drive", "start_cycles": 824, "segment": 1,
       "conditions": [{"branch": 0, "arm": true, "answers": [3], ...}],
       "phase_rad": 0.5, ...}

  A change a loop's last iteration leaves to such an arm is one
  ``frame_update`` event after the loop, at its place and in its segment in
  the last iteration, the loop kept rolled or written out.
- A change a loop carries through a branch, or out of a loop whose
  iterations do not play its tone, is a ``frame_update`` event at every
  execution; a drive or readout that takes it on another path has it in
  its tone state as well.

A ``frame_update`` event has ``op`` and ``value``, as in ``frame_updates``, its
``start_cycles`` (its place) and a ``duration_cycles`` of 0, and the tone's
``frequency_hz`` and ``phase_rad`` with the change applied; on a tone whose
state depends on run time, ``tone`` and the ``frame_updates`` it applies,
as a drive has. A controller tracking that tone state applies the event's
``frame_updates``, each ``id`` once, as it does a drive's; the last of them
is the event's own change, which its ``op`` and ``value`` restate, so it is
not applied again. Its ``line`` is its tone's, else the line the tone last
played on, else ``null``. A controller whose tone states persist from one shot to the next
declares ``Controller(persistent_frames=True)``; such changes then
have no event, and the program's ``frame_state`` (after ``events``) gives
the state each tone ends the shot in, by line: its ``line``, and its
``frequency_hz`` and ``phase_rad`` at the end of the shot, or, for a tone
whose state depends on run time, its ``tone`` and the ``frame_updates`` not
yet taken.

A waveform parameter computed from a readout or an answer is ``null`` in
``params`` and has an expression (see `Run-time expressions`_) in the
node's ``runtime``, by parameter name. A variable
wait's ``duration_cycles`` is its least length, and it also has ``length``,
the expression of its length in cycles, and ``min_cycles`` and
``max_cycles``, its bounds. A program that computes nothing from its
readouts and answers exports none of these keys.

A sync has ``lines``, the lines it joins, and lasts 0 cycles: no event on
those lines before it ends after its start, and none after it starts
before. Its start is never before the start of its segment: a sync after an
answer its lines waited for is listed where that answer's segment starts.

A classical call is a ``submit``, while the request holds its link, and an
``answer``, when the answer is taken. Both have ``link`` and ``function``;
a submit has ``measurements``, the readout events whose outcomes it sends,
and ``operands``, its arguments in the order of the function's argument
descriptors (one per scalar or element, and one ``{"readout": i}`` per
measurement), each an expression; an answer has ``wait``,
``"bounded"`` (by the latency budget), ``"blocking"`` or ``"timeout"``,
with ``timeout_ns``. A call taken with ``result(timeout=...)`` waits
with that timeout, and one of a function declared with
``latency_mode="timeout"`` (and taken without one) with the function's
``timeout_ns``.

The events of one operation, and of operations with the same waveform,
share their ``waveform`` and ``amplitude`` objects; copy one before
changing it.

.. _backend-program-run-time-expressions:

Run-time expressions
--------------------

What a program computes from its readouts and answers (a run-time waveform
parameter, a wait's ``length``, a ``frame_update`` event's ``value``, a submit's
``operands``, a branch's ``expression``) is an expression in a closed
vocabulary of terms, whatever operations the compiler computes it with:
``y = x if x > 0.1`` (else ``0.1``) and ``y = x if 0.1 < x`` are both
``max``. An expression is one of:

``{"const": x}``
    A number, or ``true`` or ``false``.
``{"readout": i}``
    The level the readout event ``i`` observed, an integer; 0 is the
    ground state, and the outcome is set for any other level.
``{"answer": i, "result": k}``
    Result ``k`` of the answer event ``i``: a float for a ``float``
    result, an integer for an ``int`` one, a bool for a bit. A call taken
    with ``result(timeout=...)``, or of a function declared with
    ``latency_mode="timeout"``, has the bool that its answer came in time
    as result 0, before the function's values.
``{"op": term, "type": t, "of": [...]}``
    A term over the expressions in ``of``, computed in the type ``t`` of
    its operands, ``"int"``, ``"float"`` or ``"bool"``. A ``const`` in a
    float term is that float, so ``{"const": 3}`` there is 3.0.
``{"term": n}``
    Term ``n`` of the expression's ``terms``, where that term is used.

An expression that is a term may have ``"terms": [...]`` beside its
``op``, ``type`` and ``of``: terms written once there and used by their
place in the list, the first being term 0. A term is in ``terms`` when
the expression uses it more than once, or when the expression would
otherwise nest more than 65 terms deep; every other term is written where
it is used. A term of ``terms`` uses only terms before it, so computing
the list in order computes each term once. For ``t = x * 0.001`` (``x``
result 0 of answer event 1), ``t = t + t`` and a phase shift of ``t + t``:

.. code-block:: json

   {"terms": [
      {"op": "mul", "type": "float", "of": [{"answer": 1, "result": 0}, {"const": 0.001}]},
      {"op": "add", "type": "float", "of": [{"term": 0}, {"term": 0}]}],
    "op": "add", "type": "float", "of": [{"term": 1}, {"term": 1}]}

``terms`` is only at the root of an expression and belongs to all of it;
code that makes an expression an operand of a new term moves the list to
the new root. The compiler writes no expression that nests more than 65
terms deep, however many terms the program computes it with, which is the
deepest it wrote one before there were ``terms``; the length of a wait on
a controller with a clock of its own is up to three terms more (its
bounds, and the conversion to the controller's cycles), as before. An
expression has no ``terms`` unless it uses a term more than once or is
deeper than that: an export that held no such expression is written as
before.

``cudaq_pulse.controller.ExpressionTerm`` names every term. A value
computed any other way is an ``UnsupportedError`` when the program is
exported, never a term a backend has to guess at;
``cudaq_pulse.controller.evaluate_expression(expression, readouts,
answers)`` computes an expression as the controller must, which is the
reference for a backend's own evaluation. Integers are 64-bit two's
complement and floats IEEE 754 binary64, rounded to nearest, ties to even.

``add``, ``sub``, ``mul``
    ``a + b``, ``a - b`` and ``a * b``. Integers wrap modulo 2\ :sup:`64`;
    floats overflow to ±inf.
``div``
    ``a / b``. An integer quotient is truncated toward zero; a float
    divided by zero is ±inf, and 0 / 0 is NaN.
``floor_div``, ``rem``
    Integers only: the quotient rounded toward −inf, and the remainder
    ``a - b * div(a, b)``, which has the sign of ``a``. An integer ``div``,
    ``floor_div`` or ``rem`` by 0, or of −2\ :sup:`63` by −1, has no value,
    and the controller fails the run.
``neg``
    ``-a``. The integer −2\ :sup:`63` wraps to itself; a float changes
    sign, 0 and NaN too.
``max``, ``min``
    ``max(a, b)`` is ``a`` when ``a > b``, else ``b``, and ``min(a, b)`` is
    ``a`` when ``a < b``, else ``b``. For integers that is the usual
    maximum and minimum, which the export writes with the operands of the
    comparison it comes from. For floats the order is part of the value,
    as the kernel's comparison was: ``max(NaN, 1)`` is 1 and ``max(1,
    NaN)`` NaN, ``max(-0.0, 0.0)`` is 0.0 and ``max(0.0, -0.0)`` −0.0.
``eq``, ``ne``, ``lt``, ``le``, ``gt``, ``ge``
    A bool: ``a == b``, ``a != b``, ``a < b``, ``a <= b``, ``a > b``, ``a
    >= b``. Integers compare signed. Floats compare ordered, so every
    comparison with a NaN is false but ``ne``, which is true. Bools have
    only ``eq`` and ``ne``.
``select``
    ``of`` is ``[c, a, b]``: ``a`` when the bool ``c`` is true, else ``b``;
    ``type`` is the type of ``a`` and ``b``.
``to_float``
    The integer ``a`` as the nearest float (``type`` ``"int"``).
``to_int``
    The float ``a`` truncated toward zero (``type`` ``"float"``); NaN, ±inf
    and floats outside the 64-bit integers have no value, and the
    controller fails the run.
``controller_cycles``
    A length of ``a`` program cycles in the controller's cycles, ``a *
    num / den``, with ``num``, ``den`` and ``timestep`` beside ``of`` (see
    :ref:`Clocks <control-systems-clocks>`); the controller fails the run
    when ``a`` is not a whole number of timesteps. A length from an answer
    always is: the frontend writes its rounding up to a whole timestep of
    the program, ``T`` cycles (a multiple of every line's timestep), into
    ``a`` as ``mul(floor_div(add(n, T - 1), T), T)``.

A frontend computes an integer answer used as a time in floats, so
``wait(d, n + 4)`` is ``to_int(add(add(to_float(n), 4), 0.5))``. Whether
a readout is set is ``ne(readout, 0)``, and a bool used as an integer a
``select`` of 1 (or −1) and 0. A comparison has its constant second:
``3 < n`` is ``gt(n, 3)``. Bools combine without terms of their own:
``a and b`` is ``select(a, b, false)``, ``a or b`` is ``select(a, true,
b)``, ``a != b`` (exclusive or) is ``ne(a, b)``, and ``not a`` is
``ne(a, true)``, except that ``not`` of an integer comparison is the
opposite comparison (``not (n <= 3)`` is ``gt(n, 3)``) and of ``eq`` or
``ne`` the other; a float ``not (x <= 0.1)`` stays as it is, since it holds
of NaN and ``x > 0.1`` does not. There is no JSON schema; this section and
``evaluate_expression`` define the expressions.

.. _backend-program-structured-format:

The structured format
---------------------

``export_to_controller(version=2)`` gives format
``"cudaq-pulse.controller/2"``, which grows with a program's operations
rather than with its executions, as a sequencer runs it. It is written for a
controller on the program clock, in :ref:`timesteps <timestep>` of any
length; for one on its own clock, or with line delays, export
``/1``. It has the keys of ``/1``, except that:

``events``
    Each event's ``kind`` is one of ``cudaq_pulse.Event``, named for what a
    controller does whatever the modality: ``"play"`` (a ``/1`` drive),
    ``"readout"`` (a ``/1`` readout), ``"wait"``, ``"sync"``, ``"loop"``,
    ``"call"`` (a ``/1`` submit), ``"answer"`` and ``"frame_update"``. An
    event in a branch keeps its kind and lists its ``conditions``, and phase
    and frequency changes are in the ``tones`` of the events that play
    them; a change no event plays is a ``"frame_update"``, with its tone
    state in ``tones``. A backend refuses a kind it does not know.

    A tree. A loop whose iterations repeat (each event moves by one period,
    and every tone keeps its frequency) is one ``loop`` event: ``trips``
    iterations from ``first_iteration`` (omitted when 0), one
    ``period_cycles`` apart, its ``start_cycles`` and ``duration_cycles``
    spanning them, and its ``body``, the events of its first iteration. An
    event in the body of loops starts ``start_cycles`` plus, for each loop
    around it, the iterations since its first times its period. The first
    iterations that differ from the rest are exported before its loop; a
    loop whose iterations differ from some iteration on is exported in
    parts: a loop up to that iteration, then the rest as another loop from
    its ``first_iteration`` (a few: once per iteration); a loop that does
    not repeat is exported once per iteration, as in ``/1``.
    A loop whose lines fall into groups that nothing in its body orders
    against each other (no sync, shared tone, or value one group reads from
    another) and that share no hardware (one physical line, one detector,
    the links of one processor), and that repeat at different periods, is
    one ``loop`` event per group, one after the other, each with its own
    ``period_cycles``: they overlap in time, as two loops of the kernel on
    other lines can. ``/1`` lists each group's rounds in turn, as it lists
    two such loops; tones and branches keep the numbers the whole loop
    gives them. The lines of an ``UpdateBus`` do not tie groups: the bus
    spaces their updates in whatever order the program gives them.
    In a program that computes nothing at run time, the export raises
    ``ValueError`` rather than write out more than 4,194,304 events of a
    loop of more than 64 iterations (of all its groups, for a loop split
    so), or of the more than 64 iterations a loop exported in parts writes
    out, as the controller check bounds the
    iterations it plays. A loop whose lines move by periods of their own
    but share hardware, or that a program of several controllers holds, is
    one such loop: syncing its lines every iteration keeps it one ``loop``.
``waveforms``
    Each distinct waveform expression once; a play or readout gives the
    index of its own in ``waveform``. With ``sample_rate_ghz``, ``samples``
    holds each one's samples, in the same order. Each also has ``id``, 16
    hex digits that depend on its expression alone, so they stay the same
    from one compile, call, line or controller to the next, and
    ``shape_id``, equal for waveforms that differ only in overall amplitude
    and phase (``shape_key``), the ones a controller that scales what it
    plays stores once.
``parameters``
    For a module with ``float`` parameters, each one's ``value`` in this
    call and what it ``reaches``: ``"amplitude"`` (an overall factor of a
    waveform), ``"phase"``, ``"frequency"``, ``"shape"`` (another waveform
    parameter), ``"timing"`` (a length) or ``"other"``. A parameter that
    reaches only amplitudes and phases leaves every ``shape_id`` the same
    for every value. Omitted without parameters.
``controller``
    In place of ``limits``: the controller, its fields under the names
    ``limits`` gives them. What it computes is in ``processors``, always
    listed (empty for a controller without processors), each one as
    ``Processor.as_dict()`` gives it: ``links``, ``clock_ghz``,
    ``cycles_per_op`` (the cost of each class of operation it computes),
    ``unsupported`` (the classes it cannot compute, by name),
    ``max_concurrent_calls``, ``max_ops_per_function``,
    ``max_ops_total``, ``max_state_bytes_per_function``,
    ``max_state_bytes_total``, ``max_calls_per_shot``,
    ``max_bytes_per_shot``, ``fixed_cost_only`` and ``dispatch_keys``.
``quantum_system``
    In place of ``quantum_system``: the name of the quantum system the program is
    for.
``sample_rate_ghz``
    Beside ``clock_ghz``, always a number: the rate at which the
    controller's converters play waveform samples, so that the program
    states its own timing. A waveform of ``n`` samples lasts
    ``n * clock_ghz / sample_rate_ghz`` cycles. The ratio may be
    fractional (2.4 GHz on a 1 GHz clock), but every waveform lasts a whole
    number of samples, and the export raises ``ValueError`` for one that
    does not rather than round. The rate is the controller's, else the
    export's ``sample_rate_ghz``, which must then be the same, else
    ``clock_ghz`` (one sample per cycle). Unlike in ``/1``, it need not
    be a whole multiple of the clock, and ``samples`` are present only when
    the export is given ``sample_rate_ghz``.
``links``
    Each link with ``send_ns``, ``bandwidth_bytes_per_ns``,
    ``answer_delay_ns`` and ``slots`` for ``Link.fixed_ns``,
    ``bytes_per_ns``, ``feedback_ns`` and ``slots``.
``lines``
    Each line's ``qudits``, a list, in the order the program first uses the
    lines. A shared line (see :ref:`Shared lines <control-systems-shared-lines>`) is listed once, with every
    qudit it reaches and its ``max_concurrent_tones``, which a dedicated line
    does not have. In place of ``native_frequency_hz``,
    ``native_frequencies_hz``: the native frequency of each of its
    ``qudits``, in the same order.
Events on a shared line
    A play, readout, wait or ``frame_update`` event on a shared line has, after its
    ``line``, its ``tone_slot`` (0 to the line's ``max_concurrent_tones``
    minus 1: the tone it plays, which a controller maps to one of the line's
    oscillators) and ``qudits``, the one qudit it is for. Tones that play at
    the same time have different slots. Slots are given from the program
    alone, so every export of it gives the same: a line playing one tone at
    once gives every event slot 0; else each qudit keeps one slot for the
    whole program when the line has enough for the qudits whose events
    overlap (lowest free slot first, in the order of their first events);
    else each tone takes the lowest free slot in start order, which a
    rolled loop cannot hold (``UnsupportedError``: unroll it, or give the
    line more tones). A sync lists each of its lines once; ``runtime_tones``
    and ``frame_state`` entries name the line and, on a shared line, the
    ``qudits`` (and ``tone_slot``) of their tone. On dedicated lines none of
    these keys are present, and a program that plays no shared line exports
    as it does on a system without them.
Broadcast lines
    A broadcast drive line (see :ref:`Broadcast lines <control-systems-broadcast-lines>`) is listed once, with
    ``"broadcast": true``, every qudit it reaches, and one
    ``native_frequency_hz``, its tone's, in place of
    ``native_frequencies_hz``. A play or ``frame_update`` event on it has, after its
    ``line``, the line's ``qudits``, all of which it reaches, and no
    ``tone_slot``; so do its ``runtime_tones`` and ``frame_state`` entries.
Played events and ``frame_update`` events
    ``tones``, a list of the tones the event plays (a ``frame_update``
    event's tone state), each with its ``frequency_hz``, its ``phase_rad`` in the loops'
    first iterations, and ``phase_step_rad``, the phase added per iteration
    of each loop around it, outermost first. Each of these numbers is in
    (-pi, pi] and is the exact value rounded once. The phase in iteration
    ``k`` of a loop is ``phase_rad + k * phase_step_rad`` taken into
    (-pi, pi]. A reader that computes it in double precision is off by the
    rounding of the step, of the product, of 2 pi and of the sum: modulo a
    turn, its value is at most about
    ``3e-16 * k * abs(phase_step_rad) + 9e-16`` rad from the one the flat
    export of the same kernel lists, which is ``6e-8`` rad at the
    10\ :sup:`8`\ th iteration of a step of 2 rad. At the ends of the range
    the two can list one phase as pi and as the double nearest -pi.
    ``unroll`` is such a reader; the flat export lists every phase exactly.
Segments in a rolled loop
    An event's ``segment`` is that of the loops' first iterations; in a loop
    whose body ends segments (a blocking wait for an answer, or a wait whose
    length is an answer), ``segment_step`` is the segments added per iteration
    of each loop around it, outermost first, omitted where every step is 0.
Values known at run time
    As in ``/1``, and only where a value is computed from a readout or an
    answer: ``tone``, ``frame_updates`` and ``phase_offset_rad`` on a play
    or readout, ``length``, ``min_cycles`` and ``max_cycles`` on a wait, and
    ``operands`` on a call; an expression's ``readout`` and ``answer`` are
    places, like other references, and resolve to the latest execution of
    that place before the event, so a rolled body refers to its own
    events, and a tone change's ``start_cycles`` is given as an event's
    is. A waveform parameter known only at run time is its expression
    in the entry of the program's ``waveforms`` the event plays, where
    ``/1`` has ``null`` and the node's ``runtime``. The program's
    ``runtime_tones`` and ``frame_state`` are as in ``/1``. A loop whose body changes or plays a tone whose state
    is tracked at run time is exported once per iteration, so that each
    tone change keeps its own ``id``; a loop whose run-time values repeat
    with its iterations stays one loop.
Symbols
    A kernel with list or qudit parameters has ``program_id`` and
    ``symbols`` as in ``/1``, and each event the ``symbols`` its fields
    depend on; an event in a loop's body names those of any of its
    iterations.
Left out
    What follows from the rest or is the default: an event's ``index`` (its
    place in a pre-order walk of the tree, loops included, which is what
    references give), its ``qudit`` (its line's), its ``end_cycles``, an
    empty ``iteration`` (``null`` for a loop kept rolled), a ``segment`` of
    0, empty ``conditions``, ``readouts`` and ``answers``, the ``line`` of
    a sync or a classical call, a ``timeout_ns`` of ``null``, and the
    ``amplitude``, which follows from the waveform. A reference is to the
    latest execution of the event it names.
``programs``, ``bindings``
    Reserved for programs that several controllers share and the tables
    that bind them to each; empty for now.

``cudaq_pulse.controller.unroll(program)`` turns a ``/2`` program into the
``/1`` program of the same kernel, for a backend that needs every
execution; phases agree up to rounding and branches are numbered in the
order they first appear. A ``/2`` program lists a shared line once, so on
one, ``unroll`` numbers the lines in the order of the ``/2`` lines, each
shared line's qudits in its order (those the program plays at), where the
``/1`` export may number them in the order the kernel takes them, and a
sync names every ``/1`` line of a shared line it joins.

Where to go next
----------------

- :doc:`writing_backends` shows a backend that reads this program, and how
  to validate it.
- :doc:`control_systems` describes the controller the program is checked
  against.
- :doc:`../targets/transmons/tutorials/kernel_to_controller` exports a kernel and reads the
  result, step by step.
- :doc:`../tutorials/isa_lowering` lowers an exported program to the
  instructions of a sequencer.
