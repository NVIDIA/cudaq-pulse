..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Write and Validate a Backend
============================

.. meta::
   :description: Write and validate a quantum controller backend: a complete minimal backend that lowers a scheduled pulse program to instructions, packaged by entry point.

A controller backend runs compiled kernels on a quantum controller: it
lowers a scheduled program to the controller's own instructions and
waveform memory, and runs it there. Backends live outside cudaq-pulse, in
their own distributions, and cudaq-pulse finds the installed ones by a
standard Python entry point. This page shows a complete minimal
backend, how to use and validate it, and its errors and cost;
``examples/controller_backend/`` is the same backend as an installable
distribution.

It is for people who write a backend for their own control electronics.
The program a backend receives is in :doc:`backend_program`, and how a
backend states what its controller can run is in :doc:`control_systems`.

.. lang-only:: rust

   The Rust examples use the ``Backend`` trait with explicit backend instances.
   Each supplies the control-system object for compilation and emits an
   artifact from the resulting flat export. See the
   :example:`text backend <rust/controller_backend/text_backend.rs>` and
   :example:`sequencer backend <rust/controller_backend/sequencer_backend.rs>`.

   Enable the Cargo feature ``linked-backends`` to register factory
   declarations from crates linked into the application. A backend crate
   exports a ``LinkedBackend`` constant, and the application passes those
   declarations to ``BackendRegistry::from_linked``. The registry lists the
   names immediately and constructs each backend on its first lookup.
   Calling ``register`` for the same name takes precedence until
   ``unregister`` removes that runtime registration.

.. contents:: On this page
   :local:
   :depth: 1

.. _writing-backends-minimal-backend:

A minimal backend
-----------------

A backend is an object with a ``name`` and three methods, the
``cudaq_pulse.backends.Backend`` protocol: ``control_system()`` returns the
control system to compile for (a ``ControlSystem``, or its one
``Controller``), ``emit(program)`` takes an
exported program and returns the controller's, and ``run(artifact,
shots_count=...)`` runs it. ``formats``, if present, lists the export formats it
reads. A program it cannot emit it refuses with
``IncompatibleBackendError``.

Two more methods are optional, and only ``backends.validate`` uses them
(see `Validating a backend`_). ``events(artifact)`` gives an emitted
artifact back as one list of events per controller program, each a mapping
with its ``kind`` (``cudaq_pulse.Event``, or the ``/1`` name), ``line``
(the link of a call or answer), ``start_cycles`` and optionally
``duration_cycles``, every execution in program order.
``emulate(artifact, shots_count=...)`` runs it on the backend's emulator and
gives each shot's measurement outcomes, in the order the measurements end.

A controller holds its backend in ``backend=``: an installed backend's
name, for a backend with no state of its own, or the backend object itself,
for one bound to what it emits for, such as a station and its calibration.
Compiling asks the backend the controller holds (``backends.of(controller)``),
so an object always answers for its own station. An object compares by its
``name`` and its optional ``backend_id`` (by identity without one), so two
backends of one station make equal controllers, and it pickles with its
controller. One without a ``backend_id`` is neither pickled nor written to a
system file, since neither could give the same object back. A system file writes one with a ``backend_id`` as
``{"name": ..., "id": ...}`` (format ``cudaq-pulse.system/3``), and loading
gives the object back::

    system = qs.replace(control_system=pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[0], backend=MyBackend(station))]
    ))
    system.as_dict()["control_system"]["controllers"][0]["backend"]
    # {"name": "mine", "id": "set-1"}
    pulse.QuantumSystem.load(path, backends=[MyBackend(station)])   # matched by name and backend_id
    pulse.QuantumSystem.load(path)
    # QuantumSystemDefinitionError: control_system.controllers[0].backend: backend 'mine'
    #   of set-1 is not given

The program an export lists names the backend by its ``name``
(``limits["backend"]``).

Two more are optional, and compiling uses them. ``count_instructions(program)``
takes what ``emit`` takes (``export_to_controller()``, of one controller's
part on a control system of several) and returns the instructions each
line holds, by the line's index in ``program["lines"]``; the entries of a
shared line add up, so a backend gives its count under one of them. When a
controller states how many instructions a line holds
(``Controller.max_line_instructions``, a line's ``max_instructions``) and
holds the backend (``backend=``), compiling, loading and ``check()`` count
with it, as only the code that writes the instructions knows how many it
writes (a backend may merge readouts that start together into one trigger,
write a wait into each gap, add a few of its own); a line past its limit is
a ``ControllerLimitError`` that says the backend counted it. A station that
counts a drive channel as its own instructions plus 7, and a readout
channel as a trigger and its acquisition per readout and per gap plus 4::

    def count_instructions(self, program):
        counts = {}
        for line in program["lines"]:
            spans = sorted(
                (e["start_cycles"], e["end_cycles"])
                for e in program["events"]
                if e.get("line") == line["line"] and e["kind"] != "sync"
            )
            if line["role"] == "readout":
                gaps = sum(1 for (_, end), (start, _) in zip(spans, spans[1:]) if start > end)
                counts[line["line"]] = 2 * (len(spans) + gaps) + 4
            else:
                counts[line["line"]] = len(spans) + 7
        return counts

The other, ``result_ready_cycles(program)``, says when each readout's result is ready,
for an instrument that returns some results later than its controller's
``feedback_latency_cycles`` (for example, readouts that share an
acquisition trigger with a longer one). Once a program is scheduled for a
controller that holds the backend (``backend=``), the compiler gives it what
``emit`` takes: ``export_to_controller(version=2)`` when the backend lists
``/2`` in ``formats`` and the program is on one controller (a kept loop's
readout is then one event), else ``/1`` of the controller's part; where
``/2`` cannot be written for the machine (a controller off the program
clock, line delays) it is given ``/1`` if it reads it, and is not asked
otherwise. A program that measures with ``pulse.probe`` and
``pulse.acquire`` has no export, so its backend is not asked and its
branches keep the controller's feedback latency. It returns
``{(readout event index, line index): cycle}``: the cycle, on the program's
clock, from which that line may start a branch on that readout. An event's
index is its ``index`` in ``/1``, and its place in order in ``/2``, a loop
before its body; a ``/2`` loop's readout is ready that many cycles after its
first trip's end in every trip. A branch that starts earlier is moved to
that cycle, on that line alone, and the program is scheduled again until
every branch starts at its result. The controller's feedback latency stays
the least wait, so a readout left out, or a cycle the latency already meets,
moves nothing. On a line with a delay (``DriveLine(delay_ns=...)``) the
branch starts that much later again, as it does on that line without a
backend, so it waits the delay longer than it needs to. A hook that raises
fails the compile with an error that names the backend. Compiling looks up
what a backend name loads once per name; a backend installed while the
process runs is seen once ``backends.get(name)`` loads it (or after
``backends.register`` or ``unregister``). A backend whose
results are ready 100 cycles after a readout
ends for a branch on qudit 9's drive line and 300 for qudit 10's::

    def result_ready_cycles(self, program):
        events = {e["index"]: e for e in program["events"]}
        lines = {line["line"]: line for line in program["lines"]}
        ready = {}
        for event in program["events"]:
            for condition in event.get("conditions") or ():
                for read in condition["readouts"]:
                    readout = events[read]
                    end = readout["start_cycles"] + readout["duration_cycles"]
                    after = {9: 100, 10: 300}.get(lines[event["line"]]["qudit"], 0)
                    ready[(read, event["line"])] = end + after
        return ready

A readout of qudit 9 and, on its result, a drive of qudits 9 and 10 then
has the drive on 9 start 100 cycles after the readout ends and the one on 10
300 cycles after, where a controller with a feedback latency of 40 cycles
and no such backend starts both 40 cycles after.

A late schedule (``alap``) ends readouts together, so a short readout read
with a longer one starts inside the longer one's acquisition; an instrument
that joins such readouts into one acquisition returns
both results at its end, and the backend says so. In a kept loop whose
rounds follow each other closely, each round's readouts can start inside the
acquisition of the round before, and every round's result then comes at the
end of the last: the branches wait for it, valid but much later. Schedule
such a loop ``asap``, or start each round's readouts together.

A program its controller runs as several (``ScheduledKernel.programs``,
see :ref:`control-systems-line-instructions`) is several programs to
emit: each one's ``export_to_controller()``, run one after another in one
shot, ``Shot.program_gap`` apart. Program k plays the readouts of the whole
program that start from ``program_starts[k]`` to the next program's start,
in the same order; its export numbers them as its own (its ``iteration``
counts the rounds it holds), so a backend puts results together program by
program, each in its readouts' order.

This one emits one line of text per drive and readout:

.. code-block:: python

   from collections.abc import Mapping
   from typing import Any

   from cudaq_pulse import Controller
   from cudaq_pulse.backends import IncompatibleBackendError
   from cudaq_pulse.controller import FORMAT


   class TextBackend:
       name = "text"
       formats = (FORMAT,)

       def control_system(self) -> Controller:
           return Controller(clock_ghz=1.0, instruction_cycles=2, min_idle_cycles=2)

       def emit(self, program: Mapping[str, Any]) -> list[str]:
           if program["format"] != FORMAT:
               raise IncompatibleBackendError(f"cannot read {program['format']}")
           played = []
           for event in program["events"]:
               if event["kind"] in ("wait", "sync"):
                   continue
               if event["kind"] not in ("drive", "readout") or event["conditions"]:
                   raise IncompatibleBackendError(f"cannot play event {event['index']}")
               played.append(
                   f"{event['start_cycles']} {event['kind']} line {event['line']} "
                   f"{event['waveform']['shape']} at {event['frequency_hz']:.6g} Hz"
               )
           return played

       def run(self, artifact: Any, *, shots_count: int = 1) -> list[list[str]]:
           return [list(artifact) for _ in range(shots_count)]

.. rust-code:: user_guide/writing_backends.rs
   :region: text_backend
   :example-source: src/backend_examples/text.rs

A backend that sets a carrier or a local oscillator for a line takes the
line's frequency from the export's ``native_frequency_hz`` (the same number
as ``dressed_frequency_hz`` of the line's qudit), not from the qudit's
bare ``frequency_hz``. On a system with couplings the two differ. Two
qudits at 5.0 GHz and 5.15 GHz coupled with 3 MHz have
``native_frequency_hz`` 4999940023.980819 and 5150059976.019181: the first
qudit's tone is 59976.02 Hz below its ``frequency_hz``. A carrier set to
5.0 GHz leaves every pulse on that line with this offset, about 0.377 rad
of phase per microsecond, and rounds that should repeat stop being equal
in phase. See :doc:`backend_program` for the field.

Its distribution registers it under its name in the
``cudaq_pulse.backends`` entry-point group, naming the backend class or any
callable without arguments that returns one:

.. code-block:: toml

   [project.entry-points."cudaq_pulse.backends"]
   text = "text_controller:TextBackend"

.. _writing-backends-using:

Using a backend
---------------

``backends.available()`` lists the installed backends without importing
any, and ``backends.get(name)`` loads one on first use and keeps it.
``backends.register(name, factory)`` adds a backend in the running process
without a distribution, and takes precedence over an installed one of the
same name:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse import backends
   from cudaq_pulse.quantum_systems import PhysicalQudit

   backends.register("text", TextBackend)
   backend = backends.get("text")
   qs = pulse.quantum_system(
       name="one-qubit", qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8)}, clock_ghz=1.0
   )


   @pulse.kernel
   def drive_and_measure(q, x_duration, x_sigma, readout_duration):
       drive_line = get_drive_line(q)
       readout_line = get_readout_line(q)
       drive(drive_line, gaussian(x_duration, 0.5, x_sigma))
       sync(drive_line, readout_line)
       readout(readout_line, square(readout_duration, 0.05))


   compiled = pulse.compile(drive_and_measure, quantum_system=qs, control_system=backend.control_system())
   scheduled = compiled.lower(
       qs.qudits[0],
       x_duration=40 * pulse.ns,
       x_sigma=10 * pulse.ns,
       readout_duration=200 * pulse.ns,
   )
   program = scheduled.export_to_controller()
   print(backend.run(backend.emit(program), shots_count=1))
   # [['0 drive line 0 gaussian at 5e+09 Hz', '40 readout line 1 square at 5e+09 Hz']]

.. rust-code:: user_guide/writing_backends.rs
   :region: using_backend

.. rust-output::

   [["0 drive line 0 gaussian at 5e+09 Hz", "40 readout line 1 square at 5e+09 Hz"]]

.. lang-only:: rust

   A system file can bind a controller to a backend by its name and
   ``backend_id()``. Pass the matching instances to
   ``QuantumSystem::load_with_backends`` or
   ``QuantumSystem::from_dict_with_backends``, then use
   ``controller_backend`` to select the instance for a controller.

.. _writing-backends-validating:

Validating a backend
--------------------

``backends.validate(backend, controller=...)`` runs the export test corpus,
which ships with cudaq-pulse, through a backend: a program for each kind of
event (``cudaq_pulse.Event``), one with a branch, ``answer_timeout``, which
branches on whether a call's answer came in time and on the answer itself
(its conditions differ only in ``result``), ``timeout_function``, the
same for a function declared with ``latency_mode="timeout"``, and one
with values known only at run time, compiled for the controller (by
default the backend's control system's) and exported in each format the
backend reads. Four more are wired from that controller: ``shared_line``
reads out both qudits at once on one readout line reaching both
(``ReadoutLine([0, 1],
max_concurrent_tones=2)`` in place of its readout lines),
``shared_drive_line_two_tones`` drives both qudits at once with the same
envelope on one drive line reaching both (``DriveLine([0, 1],
max_concurrent_tones=2)`` in place of its drive lines, its readout lines as
they are) and reads both out; its two tones are at the qudits' two
frequencies. ``shared_drive_line_one_tone`` is the same program on a system
of the corpus's own whose two qudits share a frequency, so that a backend
whose line plays one tone for all its qudits can emit it. And
``several_controllers`` runs on two controllers made from it, one driving
qudit 0 and reading out both qudits on such a line, the other driving qudit
1, with a shared reference clock; each controller's part is emitted on its
own in format ``/1`` (``several_controllers[0]``, ``several_controllers[1]``),
and is not compared with ``emulate``. Each must be emitted or refused with
``IncompatibleBackendError``, and a program with an event kind no format
has, or in a newer format, must be refused. A program that exceeds the
controller's limits is skipped. The corpus's pulses and waits last 16 to 200
cycles, all multiples of 4; on a controller with a longer
``min_pulse_cycles``, or a timestep or sample rate those lengths are off,
every one of them lasts the fewest whole times as long that the controller
plays (16 cycles become 64 for a ``min_pulse_cycles`` of 64), so its
programs are checked rather than skipped. On every other controller the
corpus is as written.

.. code-block:: python

   from cudaq_pulse import Controller, backends

   report = backends.validate("text", controller=Controller(clock_ghz=1.0))
   print(report)
   # PASS play
   # ...
   # REFUSED call: cannot play event 1
   # ...
   # PASS unsupported_event
   # PASS newer_format
   # backend 'text': 12 passed, 8 refused
   print(report.ok)  # True

.. rust-code:: user_guide/writing_backends.rs
   :region: validate_backend

.. rust-output::

   backend 'text': 12 passed, 8 refused

.. lang-only:: rust

   Rust's ``backends::validate`` generates the corpus for the selected
   controller. A backend can return timing through ``validation_events``
   and measurement outcomes through ``emulate``. Use
   ``validate_with_options`` to set the emulator shot count and
   probability tolerance.

A backend that accepted the unknown event would instead report ``FAIL
unsupported_event: emit() accepted 'forward_outcome'; it should raise
IncompatibleBackendError``.

``branch`` plays its pulse on the readout's outcome once the controller's
``feedback_latency_cycles`` have passed after the readout ends: every
schedule waits for it, so a controller with long feedback latency runs
``branch`` too.

.. code-block:: python

   slow = Controller(clock_ghz=1.0, feedback_latency_cycles=2000)  # 2 us
   backends.validate(backend, controller=slow)
   # PASS branch

.. rust-code:: user_guide/writing_backends.rs
   :region: slow_backend

.. rust-output::

   conditional drive waits 2000 cycles after readout

.. lang-only:: rust

   The Rust example compiles one active reset for a sequencer with the
   longer feedback latency, then measures the wait from its instruction listing.

Two optional methods make the checks stronger. With ``events(artifact)``,
which gives the emitted programs back, one list of events per controller
(each with its ``kind``, ``line``, ``start_cycles`` and optionally
``duration_cycles``, every execution in program order), the number of
programs and the timing and order of plays, acquisitions, calls and answers
on each line must match the controller program, and the pulses must respect
the controller's limits. With ``emulate(artifact, shots_count=...)``, which gives
each shot's measurement outcomes in the order they end, the fraction of 1s
of each must match ``cudaq_pulse.simulate`` within ``tolerance`` (0.05 by
default) plus three standard errors of the ``shots_count``. Validating imports
nothing until it is called.

.. _writing-backends-coupling-lines:

Coupling lines
--------------

A program that holds a coupling line (a flux or coupler line, see
:ref:`coupling-lines`) is not exported: ``export_to_controller`` refuses
it, as its formats have no event for a pulse on one. A backend that plays
coupling lines on outputs of their own says so with ``coupling_lines =
True``, and reads such a program in two parts, through two private
functions of ``cudaq_pulse.backends`` that it may rely on:

- ``backends._coupling_pulses(backend, program)`` gives ``(lines,
  pulses)``: ``lines`` is ``program.lines``, and ``pulses`` lists each pulse
  on a coupling line in program order, sampled, as ``(line, start, samples,
  trips, arms, call, tone)``, its loops kept rolled (``trips``, their
  rounds) and the arms of the measured ``if`` statements around it
  (``arms``). ``tone`` is None for a pulse with no tone; a pulse at the
  line's own tone, such as a pump, gives its complex envelope as
  ``samples`` and ``(frequency_hz, phase_rad, shifts)`` as ``tone``: the
  tone's frequency and phase at its start, and how much one round of each
  loop around it changes them, None where they are known only when the
  program runs. The tone is the one the compiled program gives the pump:
  after a measured ``if`` whose arms leave it different, its frequency or
  phase is None (a program that shifts a drive tone the pump's tone
  follows is refused with ``UnsupportedError`` for now);
- ``backends._without_coupling_lines(program)`` gives the same scheduled
  program with every operation on a coupling line erased, which
  ``export_to_controller()`` exports in either format as a program without
  coupling lines.

For a flux CZ that drives the coupler of qudits 0 and 1 and qudit 0's own
tuning line, after a pulse on qudit 0 and before one on qudit 1, on a
flux-tunable pair ``qs`` whose control system has the coupling lines it
drives, the coupler's delayed 1.5 ns (3 cycles):

.. code-block:: python

   @pulse.kernel
   def flux_cz(a, b):
       da, db = get_drive_line(a), get_drive_line(b)
       cab, ca = get_coupling_line(a, b), get_coupling_line(a)
       drive(da, square(16, 0.1))
       sync(da, db, cab, ca)
       drive(cab, square(24, 0.3))
       drive(ca, square(24, -0.2))
       shift_phase(da.tone, -0.1)
       shift_phase(db.tone, -0.2)
       wait(da, 24)
       wait(db, 24)
       drive(db, square(16, 0.1))


   program = pulse.compile(flux_cz, quantum_system=qs, schedule="asap").lower(*qs.qudits)
   lines, pulses = backends._coupling_pulses(backend, program)
   print([(line, start, len(samples), float(samples[0])) for line, start, samples, *_ in pulses])
   # [(2, 19, 24, 0.3), (3, 16, 24, -0.2)]
   rest = backends._without_coupling_lines(program).export_to_controller(version=2)
   print([(e["kind"], e.get("line", e.get("lines")), e["start_cycles"]) for e in rest["events"]])
   # [('play', 0, 0), ('sync', [0, 1], 16), ('frame_update', 0, 16), ('wait', 0, 16),
   #  ('wait', 1, 16), ('play', 1, 40)]

.. rust-code:: user_guide/writing_backends.rs
   :region: flux_cz

.. rust-output::

   [(2, 19, 24, 0.3), (3, 16, 24, -0.2)]
   [["play",0,0],["sync",[0,1],16],["frame_update",0,16],["wait",0,16],["wait",1,16],["play",1,40]]

.. lang-only:: rust

   The Rust example samples this schedule's untuned coupling pulses and
   removes their operations from its timed IR before exporting the
   remaining program in format ``/2``.

The program without its coupling lines is a copy of the program's module
with its values in; nothing in it is scheduled again. Every other
operation keeps its start, phase, frequency and amplitude: the CZ's phase
corrections are there, and a coupling line's delay moves only its own
pulses. Its lines are the program's other lines, in the same order,
numbered from 0: line ``k`` of the export is the ``k``-th line of
``program.lines`` that is not a coupling line (here lines 0 and 1 of both),
and its ``qudits`` are those they reach; its export numbers its tones and
their updates (``tone``, ``frame_updates[].id``) among its own too. It is a
program of its own: a pickle gives it back as it is, its ``generic`` is
itself, and it has no float values to ``rebind`` (take it again from the
rebound program). Its loops stay rolled, with the
trip counts and round periods of the program's, so that the export's
loops are the loops ``_coupling_pulses`` gives each pulse's ``trips``
from; a measured ``if`` keeps both arms; a kept call loses the coupling
lines it takes and gives back. A sync keeps its other lines and is listed
where they meet (here at 16, as in the program); a sync left with one line
or none is erased.

The controller's limits, the coupling lines' own included, are checked on
the program where it compiles or its values are bound; the export checks
the other lines again, which keep to them there. The program without its
coupling lines is a view to export: checking or simulating it alone leaves
the coupling lines out. A program that holds no coupling line is returned
as it is, at no cost. Where a coupling line or its tone reaches an
operation that is not cut, ``_without_coupling_lines`` raises
``UnsupportedError`` naming the operation.

.. _writing-backends-errors:

Errors
------

``backends.get`` raises ``BackendNotFoundError`` (a ``LookupError``) for a
name no backend has, listing the installed ones, and
``IncompatibleBackendError`` (a ``TypeError``) for a backend that fails to
import, is not a ``Backend``, or reads none of the formats this version
writes;
both are ``BackendError``. Compiling a program that exceeds the backend's
limits raises ``ControllerLimitError``, a ``CompilationError``.

.. _writing-backends-cost:

Cost
----

Importing cudaq-pulse neither imports the backend modules nor looks for
installed backends; that happens on the first call to ``backends``. A
control system without controllers adds nothing to compilation but the
check of the lanes it states. The
export and the limit checks are native. Exporting in ``/1`` takes time and
memory linear in a program's executions; in ``/2``, and for the checks, a
loop whose iterations repeat costs as much as its first two iterations and
its last, whatever its trip count. A violation inside it is still listed
once per iteration, each message built when it is read.

Where to go next
----------------

- :doc:`backend_program` describes every key of the program ``emit``
  receives.
- :doc:`control_systems` describes the controller ``control_system()``
  returns.
- :doc:`../targets/transmons/tutorials/kernel_to_controller` exports a kernel and reads the
  result, step by step.
- :doc:`../tutorials/isa_lowering` lowers an exported program to the
  instructions of a sequencer.
