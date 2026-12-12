..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Write and Validate a Backend
============================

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

One more is optional, and compiling uses it. ``count_instructions(program)``
takes what ``emit`` takes (``export_to_controller()``, of one controller's
part on a control system of several) and returns the instructions each
line holds, by the line's index in ``program["lines"]``; the entries of a
shared line add up, so a backend gives its count under one of them. When a
controller states how many instructions a line holds
(``Controller.max_line_instructions``, a line's ``max_instructions``) and
names the backend (``backend=``), compiling, loading and ``check()`` count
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
  trips, arms, call)``, its loops kept rolled (``trips``, their rounds) and
  the arms of the measured ``if`` statements around it (``arms``);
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
