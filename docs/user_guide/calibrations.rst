..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Calibrations as Pulse MLIR
==========================

A device's gates can live in its system file as Pulse MLIR: one definition
per gate, which any front end that writes Pulse MLIR calls by name. A
program then states which gates it applies, in which order, and with which
numbers; the definitions say what each gate plays, and the schedule passes
place the calls.

Write a gate as a kernel
------------------------

A gate is written as any program is, as a ``@pulse.kernel``, and
``QuantumSystem.replace(mlir_definitions=...)`` gives a quantum system its
gates by name. Each ``float`` parameter is a value of the gate and each
``Qudit`` parameter a qudit it acts on, in order; what the kernel returns,
here ``mz``'s measurement, the gate returns.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse import Qudit
   from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square


   @pulse.kernel
   def x(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))


   @pulse.kernel
   def mz(amplitude: float, q: Qudit):
       return readout(get_readout_line(q), square(64, amplitude))


   device = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": x, "mz": mz}
   )
   print(list(device.mlir_definitions))
   signature = device.mlir_definitions["mz"].splitlines()[1]
   print(signature.split(" attributes")[0].strip())

.. code-block:: text
   :class: output

   ['mz', 'x']
   func.func @mz(%arg0: f64, %arg1: !pulse.qudit) -> !pulse.measurement

The quantum system keeps each kernel as the Pulse MLIR text of its
definition, below, scheduled as the kernel compiles on it: a function named
after the gate. A kernel whose parameters are not ``float`` values and
``Qudit`` qudits, that needs a float while it traces (a length, or a Python
``if``), returns anything but measurements, or keeps a loop, is not a
definition, and ``replace`` refuses it by its name, as it refuses a text.

The block in a system file
--------------------------

The ``"calibrations"`` block of a system file holds the definitions, each
under its name, as the text of a module of one ``func.func``:

.. code-block:: text
   :class: fragment

   "calibrations": {
     "format": "cudaq-pulse.calibrations/1",
     "definitions": {
       "x": ["module {", "  func.func @x(%amp: f64, %q: !pulse.qudit) attributes {...} {", "...", "}"],
       "mz": ["module {", "..."]
     }
   }

A definition's text is a string or a list of its lines. The function is a
function of the qudits it plays on, and of the ``f64`` and ``i64`` values it
reads, in any order. It gets its lines from its qudits
(``pulse.get_drive_line``, ``pulse.get_readout_line``, and
``pulse.get_coupling_line`` of one or more of them in a module that says
``pulse.coupling_lines``), and it is scheduled
on its own: it is marked ``pulse.schedule_state =
#pulse.schedule_state<timed>``, and each drive, readout, wait and change of a
tone's phase or frequency states its start and its length in cycles of the
quantum system's program clock. It holds drives, readouts, waits, syncs,
changes of a tone's phase or frequency, pulses on coupling lines at baseband
(``pulse.drive_baseband``), and the values they read; no loop, branch, call
or classical operation, and no pulse on a coupling line at a tone yet. A
readout definition may return the measurements its readouts make. A gate
made by a flux pulse, such as a CZ that drives a coupler and one qudit's own
tuning and turns both drive tones, is one definition: a program calls it
with the coupling lines of its qudits, which the call is checked to hand it
(:doc:`../architecture/calibration_database`).

``QuantumSystem.load`` and ``QuantumSystem.from_dict`` check every
definition and refuse, by its path in the file, one that does not parse, is
not one function, is not scheduled, takes something else than qudits and
numbers, states another clock, or holds something a definition does not.
A file with the block is format ``cudaq-pulse.system/2``: ``as_dict()``
writes it so, and a system without the block as ``cudaq-pulse.system/1``,
as before. A file that states ``cudaq-pulse.system/1``, or no format, and
holds the block is refused at ``calibrations``.

Write a definition as text
--------------------------

A definition from another tool, or one no kernel writes, is given as its
text, in the same mapping as kernels. ``QuantumSystem.mlir_definitions``
gives the definitions, by name, read-only: list them, or read one's text.
``QuantumSystem.from_dict`` reads the same block from a system file.

.. code-block:: python

   TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
   X = f"""module {{
     func.func @x(%amp: f64, %q: !pulse.qudit) {TIMED} {{
       %n = arith.constant 40 : i64
       %zero = arith.constant 0.0 : f64
       %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
       %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
           : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
       return
     }}
   }}"""
   MZ = f"""module {{
     func.func @mz(%amp: f64, %q: !pulse.qudit) -> !pulse.measurement {TIMED} {{
       %n = arith.constant 64 : i64
       %zero = arith.constant 0.0 : f64
       %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
       %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
       %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq <{{duration_cycles = 64 : i64, start_cycles = 0 : i64}}>
           : !pulse.readout_line, !pulse.waveform, !pulse.tone
           -> !pulse.readout_line, !pulse.tone, !pulse.measurement
       return %m : !pulse.measurement
     }}
   }}"""

   system = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": X, "mz": MZ}
   )
   print(list(system.mlir_definitions))
   print(system.as_dict()["format"])

.. code-block:: text
   :class: output

   ['mz', 'x']
   cudaq-pulse.system/2

``as_dict()`` writes the block back, ``replace`` keeps it, and a pickled
system carries it. A ``replace`` that changes the program clock checks the
definitions again, and refuses one that states another clock. Two systems
with different definitions are not equal; their ``fingerprint`` is the
same. A kernel that calls a definition (below) is compiled again for a
system with other definitions: its caches are keyed by the definitions
too.

Load a shot of the device's gates
---------------------------------

``pulse.load`` runs a definition where a module calls it by name and holds
no function of that name. The call passes the definition's values, in the
definition's order, then for each of its qudits the drive line and tone and
the readout line and tone it uses, and takes what the definition returns
after the lines and tones: here ``mz``'s record. A readout definition takes
its qudit's drive line too, even when it plays nothing on it, so that the
readout follows the qudit's gates: here ``mz`` reads out where ``x`` ends,
not at cycle 0 beside it. The shot's numbers are its values, which the
module names and ``values=`` gives, so the same shot loads with any
system's numbers. It loads the same on ``device``, whose gates are the
kernels, and on ``system``, whose gates are the texts.

.. code-block:: python

   DRIVE = "!pulse.drive_line, !pulse.tone"
   BOTH = f"{DRIVE}, !pulse.readout_line, !pulse.tone"
   NAMES = '["q0.x_amplitude", "q0.readout_amplitude"]'
   SHOT = f"""module attributes {{pulse.param_names = {NAMES}}} {{
     func.func @shot(%amp: f64, %ro: f64, %q: !pulse.qudit) {{
       %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
       %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
       %d1, %t1 = pulse.call @x(%amp, %d, %t) : (f64, {DRIVE}) -> ({DRIVE})
       %d2, %t2, %r1, %rt1, %m = pulse.call @mz(%ro, %d1, %t1, %r, %rt)
           : (f64, {BOTH}) -> ({BOTH}, !pulse.measurement)
       return
     }}
   }}"""

   program = pulse.load(
       SHOT,
       entry="shot",
       qudits=[device.qudits[0]],
       schedule="asap",
       values={"q0.x_amplitude": 0.25, "q0.readout_amplitude": 0.1},
   )
   for event in program.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)
   assert program.schedule[1].start_cycles == 40

.. code-block:: text
   :class: output

   drive 0 40
   readout 40 64

The calls are placed by the schedule passes as any call is
(:doc:`compilation`, "Loading a scheduled function"). On a controller with
a longest program (``max_program_duration``) the shot is held to it with
each call's operations where the call places them, as the shot with the
gates written in place is, and refused past it with the error ``compile``
gives. A call that passes
other types than the definition takes, or of a name that is neither a
function of the module nor a definition of the system, is refused. A
module that holds its own function of a definition's name runs it only
where it is the function the definition makes; another one is refused,
naming the function. The lines a call passes for each qudit are those its
controller has. On a qudit with no drive line, a readout definition takes
its readout line alone: a drive line it gets only to sync with other
lines is left out, since a readout written in place there has no drive
line to wait for. The order those syncs gave is kept: lines synced with
the drive line before are synced with the lines it was synced with after,
as written in place, and a definition whose order cannot be kept so is
refused by name. A definition that drives such a qudit is refused,
naming the line it lacks.

Call a gate from a kernel
-------------------------

A kernel runs a definition with ``call``: the definition's name, its
qudits, and its values by keyword. The call fetches the lines the
definition plays on, as the shot above passes them, and the schedule places
it as the shot's call is placed: here the kernel gives the program the
shot gives.

.. code-block:: python

   from cudaq_pulse.ops import call


   @pulse.kernel
   def flip_and_read(q):
       call("x", q, amplitude=0.25)
       return call("mz", q, amplitude=0.1)


   flipped = pulse.compile(flip_and_read, schedule="asap").lower(device.qudits[0])
   for event in flipped.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)
   assert list(flipped.schedule) == list(program.schedule)
   print(flipped.generic.parameters)
   stronger = flipped.rebind({"D1.x.amplitude": 0.3})
   print(stronger.arguments)

.. code-block:: text
   :class: output

   drive 0 40
   readout 40 64
   ('D1.x.amplitude', 'D1.mz.amplitude')
   (0.3, 0.1)

A number the kernel gives is a value of the program, named after the
call's qudits (their labels joined by ``__``, as in ``D1__D2.cx.amp``), the
definition and the value (a qudit without a label by its index, ``q3``),
so ``rebind`` changes it by that name without compiling or scheduling
again. A ``float`` argument of the kernel passed to a call keeps its own
name; an ``int`` argument is a number the kernel is compiled for, named
after the call as a literal is. Two calls that give one name the same number share it; two
different numbers are refused, naming both calls, and so is one name for
two values (of other definitions, values or qudits). A number that sets a
length (an ``i64`` value, or an ``f64`` one the definition waits or plays
for) is a whole number of cycles up to 2**53, from 0 for a wait and from 1
for a waveform's width, as ``pulse.load`` takes it, put in when the kernel
compiles: a ``rebind`` of it, or of a ``float`` argument given as one,
compiles the kernel again with the new number, as a fresh compile with it
gives. A length may be given as a time (``width=28 * pulse.ns``), which is
that many cycles of the program clock; a value that sets no length is a
plain number, and a time for it is refused. An ``i64`` takes a whole
``float`` (``56.0``) as its ``int``. A call's values are known when the
kernel compiles: a value the program computes while it runs (an answer of
a classical function, or a value chosen by a measurement) is refused, for
a length and for any other value; branch on it and give the call in each
arm its own number. Every keyword of a call is a value of its definition, ``tone`` and
``name`` too. A kernel whose qudits are bound at each call (``Qudit``
parameters) keeps the numbers its calls give as they are: pass a value as
an argument to rebind it. A program that calls definitions pickles, and
its rebinds work after it is read back; ``rebind_definitions`` does not
take it, as its calls are written out when it compiles: compile the kernel
for the system with the new definitions instead.

The call returns the definition's measurements, which the kernel may return
or branch on. Calls run in loops, which stay rolled, and in arms of a
branch on a measurement; under resource limits and on delayed lines they
are placed as ``pulse.load`` places them. On a control system without a
drive line for a qudit, a call takes that qudit's readout line alone, and a
definition that drives the qudit is refused, naming the line it lacks. A
name the system does not define, a wrong number of qudits, a value the
definition does not take or one it needs and is not given, a line where a
qudit goes, and a number that is not finite, or not whole for an ``i64``,
are refused by name. A compiled kernel that calls a definition is compiled
again for a system with other definitions.

Swap a gate's definition
------------------------

A recalibration gives a gate a new definition. ``rebind_definitions`` gives
the program with it, by the name the module calls, as a new program, with
its values as they are and its policy: what a fresh ``pulse.load`` with the
new definition in the block gives. Here ``x`` takes 64 cycles, and the
readout follows it:

.. code-block:: python

   X64 = X.replace("40 : i64", "64 : i64")
   swapped = program.rebind_definitions({"x": X64})
   for event in swapped.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)
   assert program.schedule[1].start_cycles == 40

.. code-block:: text
   :class: output

   drive 0 64
   readout 64 64

The module is not read again. The first swap of a program reads it once,
as ``load`` reads it, and the program and the programs its swaps and
rebinds give keep that read: a swap makes the functions of the changed
definitions alone. A new definition with the timing of the one it replaces
(the same operations on the same lines, at the same starts and lengths,
whatever they play and at whatever phase or frequency) leaves every call
where it is, and nothing is scheduled again once a swap of the program has
kept its schedule; one that changes a length schedules the program again,
as ``rebind`` does for a value that sets a length.

The program it is called on keeps its definitions. A swap is taken by a
program loaded with ``schedule=``, for a name its calls run as a
definition: a function the module holds itself is not swapped, as ``load``
runs a module function of a definition's name only where it is the
function the definition makes. The result is exactly a fresh ``load``:
a loop that states its period (:ref:`scheduling-stated-period`) keeps it,
a shorter round padded to it and a longer one refused, naming the loop.
Every other loop's rounds, and what follows them on every line, take the
time the new definitions need, as a fresh ``load`` places them, and a swap
back to the old definitions gives the program again. A name the
module does not call, and a definition that is not one or that takes other
values than its calls pass, are refused too.

A swap replaces every call of the name. To recalibrate one qudit's gate,
give that qudit's gate its own definition, under its own name, which the
program calls on that qudit, and swap that name: here ``x_q1`` is the
``x`` of qudit 1, and a longer ``x_q1`` leaves qudit 0's ``x`` as it was.

.. code-block:: python

   X_Q1 = X.replace("@x(", "@x_q1(")
   per_qudit = system.as_dict()
   per_qudit["calibrations"] = {
       "format": "cudaq-pulse.calibrations/1",
       "definitions": {"x": X, "x_q1": X_Q1},
   }
   pair = pulse.QuantumSystem.from_dict(per_qudit)
   TWO = f"""module {{
     func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit) {{
       %amp = arith.constant 0.25 : f64
       %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DRIVE})
       %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DRIVE})
       %a0, %b0 = pulse.call @x(%amp, %d0, %t0) : (f64, {DRIVE}) -> ({DRIVE})
       %a1, %b1 = pulse.call @x_q1(%amp, %d1, %t1) : (f64, {DRIVE}) -> ({DRIVE})
       return
     }}
   }}"""
   both = pulse.load(TWO, entry="shot", qudits=pair.qudits[:2], schedule="asap")
   one = both.rebind_definitions({"x_q1": X_Q1.replace("40 : i64", "48 : i64")})
   for event in sorted(one.schedule, key=lambda event: event.qudit):
       print(event.qudit, event.start_cycles, event.duration_cycles)

.. code-block:: text
   :class: output

   0 0 40
   1 0 48

The function a call runs
------------------------

A call runs a function of lines and tones, not of qudits. One native step
makes it from a definition, for ``pulse.load`` and for any C++ host alike,
so that each gets the same function: ``pulse::makeCallee`` in the public
header ``cudaq-pulse/Transforms/Definitions.h``, which a host links as the
object library ``CudaqPulseDefinitions``.

.. code-block:: mlir
   :class: fragment

   func.func private @x.1d093cdc(%arg0: f64, %arg1: !pulse.drive_line, %arg2: !pulse.tone)
       -> (!pulse.drive_line, !pulse.tone)
       attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>}

The function takes the definition's values, then each line the definition
gets with its tone, qudit by qudit, and returns the lines and tones,
followed by what the definition returns; its name is the definition's and a
digest of the function itself. :doc:`../architecture/calibration_database`
gives the rules of the step, and the copies of the function the schedule
passes run where it cannot run as written: ``cx`` drives two lines at once,
so under one drive at once its calls run ``@cx.2fddadb8.limit1.1``.
