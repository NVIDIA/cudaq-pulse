..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Keeping a Device's Gates in Its System File
===========================================

A device's gates can be kept once, with the device: each gate a short
program in the system file, called by name. A program then names the
gates it applies and the numbers they take, and the same program runs
with any device's gates. This tutorial writes two gates as Python kernels,
keeps them in a system file, loads a shot that calls them, gives one gate
a new number and then a new shape, and writes the same gates as text.

What you'll learn:

- how a gate is written as a kernel, and what the system file keeps of it
- how ``pulse.load`` runs a call of a gate the module does not hold
- how ``rebind`` gives a loaded program new numbers without scheduling it
  again
- what changes in a program when a gate's definition changes

All the code on this page is also one Python script,
:download:`calibration_database.py <scripts/calibration_database.py>`.

Write two gates
---------------

A gate is written as any program is, as a ``@pulse.kernel``. Its ``float``
parameters are the numbers the gate reads, and its ``Qudit`` parameters
the qudits it acts on. This X gate drives a square pulse of 40 cycles
whose amplitude is a number:

.. code-block:: python

   import json

   import cudaq_pulse as pulse
   from cudaq_pulse import Qudit
   from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square


   @pulse.kernel
   def x(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))

A readout is a gate too. ``mz`` reads its qudit out and returns the
measurement:

.. code-block:: python

   @pulse.kernel
   def mz(amplitude: float, q: Qudit):
       return readout(get_readout_line(q), square(64, amplitude))

Keep them with the device
-------------------------

``replace(mlir_definitions=...)`` gives a quantum system its gates, each
under its name. Start from the built-in ``transmon_surface17`` system and
give it the two gates:

.. code-block:: python

   system = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": x, "mz": mz}
   )
   print(list(system.mlir_definitions))
   print(system.mlir_definitions["x"])

.. code-block:: text
   :class: output

   ['mz', 'x']
   module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.param_names = ["amplitude"]} {
     func.func @x(%arg0: f64, %arg1: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
       %cst = arith.constant 0.000000e+00 : f64
       %c40_i64 = arith.constant 40 : i64
       %line, %tone = pulse.get_drive_line %arg1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %0 = pulse.square %c40_i64, %arg0, %cst : i64, f64, f64 -> !pulse.waveform
       %updated_line, %updated_tone = pulse.drive %line, %0, %tone <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
       return
     }
   }

What the system keeps of a gate is its *definition*: the kernel compiled
on the quantum system, as Pulse MLIR. It is a function of the numbers and
the qudits the kernel takes, in order, here an ``f64`` and a qudit. It
gets its lines from its qudit and is scheduled on its own: its drive
states its start and its length in cycles of the program clock, which the
module states. ``mlir_definitions`` gives each definition's text, by name,
and a kernel that is not a definition, such as one that takes an ``int``,
is refused by its name. Save the system and load it again; the gates come
back with it:

.. code-block:: python

   with open("my_device.json", "w") as file:
       json.dump(system.as_dict(), file, indent=1)

   device = pulse.QuantumSystem.load("my_device.json")
   print(device.as_dict()["format"])
   print(device == system)

.. code-block:: text
   :class: output

   cudaq-pulse.system/2
   True

The file keeps the definitions in its ``"calibrations"`` block, each under
its name; a file with the block is format ``cudaq-pulse.system/2``, and a
system without one is still written as ``cudaq-pulse.system/1``. Reading
the file checks every definition again.

.. _calibration-database-shot:

Load a shot that calls the gates
--------------------------------

A shot names the gates it applies, in order, and the numbers they take.
It holds no pulse of its own: ``pulse.call @x`` and ``pulse.call @mz``
name functions the module does not hold, so ``pulse.load`` runs the
device's definitions there. The module names its two values in
``pulse.param_names``, and ``values=`` gives them by those names.

.. code-block:: python

   DRIVE = "!pulse.drive_line, !pulse.tone"
   READ = "!pulse.readout_line, !pulse.tone"
   NAMES = '["q0.x_amplitude", "q0.readout_amplitude"]'
   SHOT = f"""module attributes {{pulse.param_names = {NAMES}}} {{
     func.func @shot(%amp: f64, %ro: f64, %q: !pulse.qudit) {{
       %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
       %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({READ})
       %d1, %t1 = pulse.call @x(%amp, %d, %t)
           : (f64, {DRIVE}) -> ({DRIVE})
       %d2, %t2, %r1, %rt1, %m = pulse.call @mz(%ro, %d1, %t1, %r, %rt)
           : (f64, {DRIVE}, {READ}) -> ({DRIVE}, {READ}, !pulse.measurement)
       return
     }}
   }}"""

   VALUES = {"q0.x_amplitude": 0.25, "q0.readout_amplitude": 0.1}
   program = pulse.load(
       SHOT,
       entry="shot",
       qudits=[device.qudits[0]],
       schedule="asap",
       values=VALUES,
   )
   for event in program.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)

.. code-block:: text
   :class: output

   drive 0 40
   readout 40 64

The call of ``mz`` passes the qudit's drive line as well as its readout
line, so the readout follows the X gate on the qudit: it starts at cycle
40, where the drive ends. ``schedule="asap"`` placed the two calls; each
runs its definition's own schedule from where it starts.

Step through how the X gate goes from its kernel to the loaded program:

.. step-figure:: figures/calibration_path.svg
   :steps: 4
   :alt: pulse.load runs each definition where the shot calls it: the drive of x at cycle 0 for 40 cycles, then the readout of mz at cycle 40 for 64 cycles, after the drive on D1.

   The kernel ``x``, the definition the system file keeps of it, the
   shot's call of ``@x``, and where ``pulse.load`` places that call and
   the call of ``@mz`` after it.

Give a gate a new number
------------------------

The two amplitudes set no length, so they stay values of the program, as
a compiled kernel's float parameters do. ``rebind`` gives the program
with a new number for one of them. Nothing is loaded or scheduled again:

.. code-block:: python

   print(program.generic.parameters)
   print(program.arguments)

   retuned = program.rebind({"q0.x_amplitude": 0.3})
   print(retuned.arguments)
   print([event.start_cycles for event in retuned.schedule])

.. code-block:: text
   :class: output

   ('q0.x_amplitude', 'q0.readout_amplitude')
   (0.25, 0.1)
   (0.3, 0.1)
   [0, 40]

``program`` itself is unchanged. A value that sets a length, such as the
number of cycles of a wait, is put into the program when it is loaded.
This shot was loaded with ``schedule="asap"``, so ``rebind`` takes a new
number for such a value too: it loads the program again with that number
and schedules it, and gives the program ``pulse.load`` gives with it. A
program loaded without ``schedule=`` refuses a new number for a length,
naming the value, as its writer placed every operation;
:ref:`loaded-values` says how each case runs.

Give a gate a new shape
-----------------------

A new pulse for a gate is a new definition. Here the X gate becomes 80
cycles long: a new kernel, given under the same name. The device with the
new gate is another quantum system: it is not equal to the first. Its
``fingerprint`` is the same, and a kernel that calls the gate is compiled
again for it (:doc:`../user_guide/calibrations`). The
same shot, loaded on the new device, runs the new gate, and its readout
moves with it:

.. code-block:: python

   @pulse.kernel
   def x_longer(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(80, amplitude))


   longer = device.replace(
       mlir_definitions={**device.mlir_definitions, "x": x_longer}
   )
   print(longer == device, longer.fingerprint == device.fingerprint)

   program = pulse.load(
       SHOT,
       entry="shot",
       qudits=[longer.qudits[0]],
       schedule="asap",
       values=VALUES,
   )
   for event in program.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)

.. code-block:: text
   :class: output

   False True
   drive 0 80
   readout 80 64

.. themed-figure:: figures/calibration_reshape.svg
   :alt: The page's shot loaded on the device with x, a drive of 40 cycles, and with x_longer, a drive of 80 cycles, in its place. The readout of mz starts where the drive ends, at cycle 40 and then at cycle 80, for 64 cycles both times. The shot is the same; the device's gate changed.
   :width: 100%

The shot did not change; the device's gate did.

The same gates as text
----------------------

A definition is Pulse MLIR, and ``replace`` takes its text as well as a
kernel: a gate written by another tool, or one no kernel writes, such as a
drive placed at a cycle with no wait before it
(:doc:`calibration_database_limits`). Here are the two gates as text, each
a module of one function with its schedule stated:

.. code-block:: python

   STATE = "#pulse.schedule_state<timed>"
   TIMED = f"attributes {{pulse.schedule_state = {STATE}}}"

   X = f"""module {{
     func.func @x(%amp: f64, %q: !pulse.qudit) {TIMED} {{
       %n = arith.constant 40 : i64
       %zero = arith.constant 0.0 : f64
       %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
       %w = pulse.square %n, %amp, %zero
           : i64, f64, f64 -> !pulse.waveform
       %d1, %t1 = pulse.drive %d, %w, %t
           <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
           : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DRIVE}
       return
     }}
   }}"""

   MZ = f"""module {{
     func.func @mz(%amp: f64, %q: !pulse.qudit) -> !pulse.measurement
         {TIMED} {{
       %n = arith.constant 64 : i64
       %zero = arith.constant 0.0 : f64
       %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({READ})
       %w = pulse.square %n, %amp, %zero
           : i64, f64, f64 -> !pulse.waveform
       %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq
           <{{duration_cycles = 64 : i64, start_cycles = 0 : i64}}>
           : !pulse.readout_line, !pulse.waveform, !pulse.tone
           -> {READ}, !pulse.measurement
       return %m : !pulse.measurement
     }}
   }}"""

   as_text = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": X, "mz": MZ}
   )
   program = pulse.load(
       SHOT,
       entry="shot",
       qudits=[as_text.qudits[0]],
       schedule="asap",
       values=VALUES,
   )
   for event in program.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)

.. code-block:: text
   :class: output

   drive 0 40
   readout 40 64

The shot runs the text gates as it ran the kernels. Kernels and texts mix
in one mapping, and a system file written by another tool holds the same
texts in its block, which ``QuantumSystem.load`` reads.

Where to go next
----------------

- :doc:`calibration_database_qudits` gives each qudit its numbers through
  one definition, and a qudit a gate of its own name.
- :doc:`../user_guide/calibrations` documents the block, what a
  definition may hold and the function a call of it runs.
- :doc:`../architecture/calibration_database` follows a definition from
  the file to the operations a controller runs: how calls are placed,
  and the copies made for a controller's limits and grids.
- :doc:`../api/calibration_database` lists the Python and C++ entry
  points.
- :doc:`../targets/transmons/tutorials/own_quantum_system` describes a
  device's qudits, couplings and calibrated pulses in Python, and saves
  them to a file.
