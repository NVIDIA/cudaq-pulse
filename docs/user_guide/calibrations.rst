..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Calibrations as Pulse MLIR
==========================

.. meta::
   :description: Keep a device's calibrated gates as Pulse MLIR definitions in its system file, written as kernels, and call them by name from any pulse program.

A device's gates can live in its system file as Pulse MLIR: one definition
per gate, written as a kernel and kept by the system as the Pulse MLIR the
kernel compiles to. A program then names the gates it applies,
``x = device.gate("x")``, and a kernel calls them, in which order and with
which numbers; the definitions say what each gate drives, and the schedule
passes place the calls.

Write a gate as a kernel
------------------------

A gate is written as any program is, as a ``@pulse.kernel``, and
``QuantumSystem.replace(mlir_definitions=...)`` gives a quantum system its
gates by name. Each ``float`` parameter is a value of the gate, each
``int`` parameter a length of it in cycles (below), and each ``Qudit``
parameter a qudit it acts on, in order; what the kernel returns, here the
readout's measurement, the gate returns. A kernel is named for what it
plays, and the system keeps it under the gate's name.

.. lang-only:: rust

   The :download:`complete Rust example <../rust/user_guide/calibrations.rs>`
   attaches the Pulse MLIR files
   :download:`calibration_x.mlir <../rust/targets/calibration_x.mlir>` and
   :download:`calibration_mz.mlir <../rust/targets/calibration_mz.mlir>` to an
   inline two-transmon system. Put them in ``../targets/`` relative to the
   Rust source. ``replace_mlir_definitions`` accepts the MLIR text and
   validates the entries before publishing them on the system.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse import Qudit
   from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square


   @pulse.kernel
   def square_x(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))


   @pulse.kernel
   def square_mz(amplitude: float, q: Qudit):
       return readout(get_readout_line(q), square(64, amplitude))


   device = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": square_x, "mz": square_mz}
   )
   print(list(device.mlir_definitions))
   signature = device.mlir_definitions["mz"].splitlines()[1]
   print(signature.split(" attributes")[0].strip())

.. rust-code:: user_guide/calibrations.rs
   :region: definitions

.. code-block:: text
   :class: output

   ['mz', 'x']
   func.func @mz(%arg0: f64, %arg1: !pulse.qudit) -> !pulse.measurement

.. rust-output::

   ["mz", "x"]
   func.func @mz(%arg0: f64, %arg1: !pulse.qudit) -> !pulse.measurement

The quantum system keeps each kernel as the Pulse MLIR text of its
definition, below, scheduled as the kernel compiles on it: a function named
after the gate. A kernel whose parameters are not ``float`` values,
``int`` lengths and ``Qudit`` qudits, that needs a value while it traces (a
Python ``if`` on it), sets a length with a ``float``, returns anything but
measurements, or keeps a loop, is not a definition, and ``replace``
refuses it by its name, as it refuses a text.

An ``int`` parameter is a length: the number of cycles of a waveform or a
wait, or a number the kernel adds up into one with ``+``, ``-`` and ``*``.
Its default is the length the definition is written at, which times it,
and which a call that leaves the length out gives, as in Python; a call
that gives another length runs the definition timed for it. The
definition takes it as an ``i64``, and keeps the default:

.. lang-only:: rust

   The :download:`width-dependent definition <../rust/targets/calibration_x_wide.mlir>`
   retains its ``i64`` argument and was timed with a default of 40 cycles.

.. code-block:: python

   @pulse.kernel
   def square_wide(amplitude: float, q: Qudit, width: int = 40):
       drive(get_drive_line(q), square(width, amplitude))


   wide = device.replace(
       mlir_definitions={**device.mlir_definitions, "x_wide": square_wide}
   )
   signature = wide.mlir_definitions["x_wide"].splitlines()[1]
   print(signature.split(" attributes")[0].strip())

.. rust-code:: user_guide/calibrations.rs
   :region: width_definition

.. code-block:: text
   :class: output

   func.func @x_wide(%arg0: f64, %arg1: i64, %arg2: !pulse.qudit)

A call that leaves ``width`` out plays the 40 cycles the gate is written
at, and one that gives it 24 plays 24:

.. lang-only:: rust

   ``Definition`` declares the argument types in order. Pass both the
   amplitude and the width to ``call`` inside ``#[kernel]``.

.. code-block:: python

   x_wide = wide.gate("x_wide")


   @pulse.kernel
   def as_written(q):
       x_wide(q, amplitude=0.2)


   @pulse.kernel
   def shorter(q):
       x_wide(q, amplitude=0.2, width=24)


   for shot in (as_written, shorter):
       program = pulse.compile(shot).lower(wide.qudits[0])
       print([(e.kind, e.duration_cycles) for e in program.schedule])

.. rust-code:: user_guide/calibrations.rs
   :region: width_call

.. code-block:: text
   :class: output

   [('drive', 40)]
   [('drive', 24)]

.. rust-output::

   drive 0 40
   drive 0 24

A ``Qudit`` parameter's coupling line, ``get_coupling_line(q)``, is the
line of the qudit each call binds: the definition is compiled with the
system's control system, and each call fetches the line and is checked
for it, as a call of a definition written as text is.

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

Definitions another tool wrote
------------------------------

``QuantumSystem.mlir_definitions`` gives the definitions, by name,
read-only: list them, or read one's text. A definition another tool wrote
comes in the ``"calibrations"`` block of the system file it wrote, which
``QuantumSystem.load`` and ``QuantumSystem.from_dict`` read; its text is
never typed by hand. A text read so is given back to ``replace`` as it is,
in the same mapping as kernels: here ``x`` is the text ``device`` keeps,
and ``mz`` the kernel ``square_mz``.

.. code-block:: python

   written = device.as_dict()
   system = pulse.QuantumSystem.from_dict(written)
   print(written["format"], sorted(written["calibrations"]["definitions"]))
   print(system == device)

   mixed = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": system.mlir_definitions["x"], "mz": square_mz}
   )
   print(mixed == device)

.. rust-code:: user_guide/calibrations.rs
   :region: round_trip

.. code-block:: text
   :class: output

   cudaq-pulse.system/2 ['mz', 'x']
   True
   True

.. rust-output::

   cudaq-pulse.system/2 ["mz", "x"]
   true
   true

``as_dict()`` writes the block back, ``replace`` keeps it, and a pickled
system carries it. A ``replace`` that changes the program clock checks the
definitions again, and refuses one that states another clock. Two systems
with different definitions are not equal; their ``fingerprint`` is the
same. A kernel that calls a definition (below) is compiled again for a
system with other definitions: its caches are keyed by the definitions
too.

.. _calibrations-call:

Call a gate from a kernel
-------------------------

``device.gate(name)`` gives the gate ``name`` of ``device``, which the
program binds to a Python name of its own; a kernel calls it with its
qudits and its values by keyword. A name ``device`` does not define is
refused there, with the names it does. The call fetches the lines the
definition uses and hands them to it: for each of its qudits the drive
line and tone and the readout line and tone it uses, and the coupling
lines of the qudits it reaches. It takes what the definition returns, here
``mz``'s measurement. A readout definition takes its qudit's drive line
too, even when it drives nothing on it, so that the readout follows the
qudit's gates: here ``mz`` reads out where ``x`` ends, not at cycle 0
beside it.

.. lang-only:: rust

   Define the two ordered amplitude parameters in the builder. Lower the
   resulting compiled kernel again to change an amplitude and check that
   the schedule stays the same.

.. code-block:: python

   x = device.gate("x")
   mz = device.gate("mz")


   @pulse.kernel
   def flip_and_read(q):
       x(q, amplitude=0.25)
       return mz(q, amplitude=0.1)


   flipped = pulse.compile(flip_and_read, schedule="asap").lower(device.qudits[0])
   for event in flipped.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)
   assert flipped.schedule[1].start_cycles == 40
   print(flipped.generic.parameters)
   stronger = flipped.rebind({"D1.x.amplitude": 0.3})
   print(stronger.arguments)

.. rust-code:: user_guide/calibrations.rs
   :region: flip_and_read

.. code-block:: text
   :class: output

   drive 0 40
   readout 40 64
   ('D1.x.amplitude', 'D1.mz.amplitude')
   (0.3, 0.1)

.. rust-output::

   drive 0 40
   readout 40 64
   ["D1.x.amplitude", "D1.mz.amplitude"]
   [0.3, 0.1]

A gate is its name: the definition it runs is
read when the kernel compiles, from the quantum system of its qudits, so a
recalibrated system runs its own (below), and a system without the name is
refused then, naming its definitions. A gate is read from a global, a
closure or an argument alike, and pickles. Any name the system file
holds may be bound so, one that is not a Python identifier too:
``x_q1 = device.gate("x.q1")``. ``call("x", q, amplitude=0.25)``
(``cudaq_pulse.ops.call``) runs the definition the same way, its name
written in the kernel.

The schedule places each call as a whole: the definition's operations keep
their places relative to each other wherever the call starts. On a
controller with a longest program (``max_program_duration``) the program
is held to it with each call's operations where the call places them, as
the same gates written in place are, and refused past it with the error
``compile`` gives otherwise. The lines a call passes for each qudit are
those its controller has. On a qudit with no drive line, a readout
definition takes its readout line alone: a drive line it gets only to sync
with other lines is left out, since a readout written in place there has
no drive line to wait for. The order those syncs gave is kept: lines
synced with the drive line before are synced with the lines it was synced
with after, as written in place, and a definition whose order cannot be
kept so is refused by name. A definition that drives such a qudit is
refused, naming the line it lacks.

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
for a waveform's width, put in when the kernel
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
its rebinds work after it is read back.

The call returns the definition's measurements, which the kernel may return
or branch on. Calls run in loops, which stay rolled, and in arms of a
branch on a measurement; under resource limits and on delayed lines they
are placed as the gates written in place would be, each call whole. A
name the system does not define, a wrong number of qudits, a value the
definition does not take or one it needs and is not given, a line where a
qudit goes, and a number that is not finite, or not whole for an ``i64``,
are refused by name.

Give a gate a new definition
----------------------------

A recalibration gives a gate a new definition: a new kernel under the same
name. The kernel that calls the gate is compiled again for the system with
it, with its values as they are. Here ``x`` takes 64 cycles, and the
readout follows it:

.. lang-only:: rust

   Attach the :download:`64-cycle definition <../rust/targets/calibration_x64.mlir>`
   under the same name, then rebuild the target and compile against it.

.. code-block:: python

   @pulse.kernel
   def x64(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(64, amplitude))


   recalibrated = device.replace(mlir_definitions={**device.mlir_definitions, "x": x64})
   longer = pulse.compile(flip_and_read, schedule="asap").lower(recalibrated.qudits[0])
   for event in longer.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)

.. rust-code:: user_guide/calibrations.rs
   :region: replace_definition

.. code-block:: text
   :class: output

   drive 0 64
   readout 64 64

A new definition replaces every call of its name. To recalibrate one
qudit's gate, give that qudit's gate its own definition, under its own
name, which the kernel calls on that qudit: here ``x_q1`` is the ``x`` of
qudit 1, and a longer ``x_q1`` leaves qudit 0's ``x`` as it was.

.. lang-only:: rust

   Add the :download:`qudit 1 definition <../rust/targets/calibration_x_q1.mlir>`
   and choose its name when calling the gate on that qudit.

.. code-block:: python

   @pulse.kernel
   def x48(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(48, amplitude))


   pair = device.replace(mlir_definitions={**device.mlir_definitions, "x_q1": x48})
   x_q1 = pair.gate("x_q1")


   @pulse.kernel
   def flip_both(q0, q1):
       x(q0, amplitude=0.25)
       x_q1(q1, amplitude=0.25)

   both = pulse.compile(flip_both, schedule="asap").lower(*pair.qudits[:2])
   for event in sorted(both.schedule, key=lambda event: event.qudit):
       print(event.qudit, event.start_cycles, event.duration_cycles)

.. rust-code:: user_guide/calibrations.rs
   :region: separate_definitions

.. code-block:: text
   :class: output

   0 0 40
   1 0 48

A program another compiler hands you (:doc:`compilation`, "Loading a
scheduled function") may call the definitions by name too; for such a
program, ``rebind_definitions`` swaps a definition without reading the
module again.

The function a call runs
------------------------

A call runs a function of lines and tones, not of qudits. One native step
makes it from a definition, for ``compile``, for ``pulse.load`` and for any C++
host alike,
so that each gets the same function: ``pulse::makeCallee`` in the public
header ``cudaq-pulse/Transforms/Definitions.h``, which a host links as the
object library ``CudaqPulseDefinitions``.

.. code-block:: mlir
   :class: fragment

   func.func private @x.d0c6c1f0(%arg0: f64, %arg1: !pulse.drive_line, %arg2: !pulse.tone)
       -> (!pulse.drive_line, !pulse.tone)
       attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>}

The function takes the definition's values, then each line the definition
gets with its tone, qudit by qudit, and returns the lines and tones,
followed by what the definition returns; its name is the definition's and a
digest of the function itself. :doc:`../architecture/calibration_database`
gives the rules of the step, and the copies of the function the schedule
passes run where it cannot run as written: ``cx`` drives two lines at once,
so under one drive at once its calls run ``@cx.2fddadb8.limit1.1``.
