..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Keeping a Device's Gates in Its System File
===========================================

A device's gates can be kept once, with the device: each gate a short
Pulse MLIR function in the system file, called by name. A program then
names the gates it applies and the numbers they take, and the same
program runs with any device's gates. This tutorial writes two gates into
a system file, loads a shot that calls them, gives one gate a new number
and then a new shape.

What you'll learn:

- how a gate is written as a definition, and where a system file keeps it
- how ``pulse.load`` runs a call of a gate the module does not hold
- how ``rebind`` gives a loaded program new numbers without scheduling it
  again
- what changes in a program when a gate's definition changes

All the code on this page is also one Python script,
:download:`calibration_database.py <scripts/calibration_database.py>`.

Write two gates
---------------

A definition is a function of the qudits it plays on and of the numbers
it reads. It gets its lines from its qudits and is scheduled on its own:
each drive and readout states its start and its length in cycles of the
quantum system's clock. This X gate drives a square pulse whose amplitude
is a value; its length is a parameter of the Python function that writes
it, so the page can change it later.

.. code-block:: python

   import json

   import cudaq_pulse as pulse

   STATE = "#pulse.schedule_state<timed>"
   TIMED = f"attributes {{pulse.schedule_state = {STATE}}}"
   DRIVE = "!pulse.drive_line, !pulse.tone"
   READ = "!pulse.readout_line, !pulse.tone"


   def x_definition(cycles):
       return f"""module {{
     func.func @x(%amp: f64, %q: !pulse.qudit) {TIMED} {{
       %n = arith.constant {cycles} : i64
       %zero = arith.constant 0.0 : f64
       %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
       %w = pulse.square %n, %amp, %zero
           : i64, f64, f64 -> !pulse.waveform
       %d1, %t1 = pulse.drive %d, %w, %t
           <{{duration_cycles = {cycles} : i64, start_cycles = 0 : i64}}>
           : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DRIVE}
       return
     }}
   }}"""

A readout is a gate too. ``mz`` reads its qudit out and returns the
measurement:

.. code-block:: python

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

Keep them with the device
-------------------------

A system file keeps the definitions in its ``"calibrations"`` block, each
under its name. Start from the built-in ``transmon_surface17`` system's
file, add the block, and read it back as a quantum system:

.. code-block:: python

   data = pulse.quantum_system("transmon_surface17").as_dict()
   data["format"] = "cudaq-pulse.system/2"
   data["calibrations"] = {
       "format": "cudaq-pulse.calibrations/1",
       "definitions": {"x": x_definition(40), "mz": MZ},
   }
   system = pulse.QuantumSystem.from_dict(data)
   print(list(system.mlir_definitions))

.. code-block:: text
   :class: output

   ['mz', 'x']

Reading the file checks every definition: one that does not parse, is not
scheduled or states another clock is refused, by its path in the file.
``mlir_definitions`` gives each definition's text, by name. Save the
system and load it again; the gates come back with it:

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

A file with the block is format ``cudaq-pulse.system/2``; a system
without one is still written as ``cudaq-pulse.system/1``.

Load a shot that calls the gates
--------------------------------

A shot names the gates it applies, in order, and the numbers they take.
It holds no pulse of its own: ``pulse.call @x`` and ``pulse.call @mz``
name functions the module does not hold, so ``pulse.load`` runs the
device's definitions there. The module names its two values in
``pulse.param_names``, and ``values=`` gives them by those names.

.. code-block:: python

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
number of cycles of a wait, is put into the program when it is loaded,
and ``rebind`` refuses a new number for it.

Give a gate a new shape
-----------------------

A new pulse for a gate is a new definition. Here the X gate becomes 80
cycles long. The device with the new gate is another quantum system: it
is not equal to the first. Its ``fingerprint`` is the same, as no
compiled kernel reads a definition. The same shot, loaded on the new
device, runs the new gate, and its readout moves with it:

.. code-block:: python

   data["calibrations"]["definitions"]["x"] = x_definition(80)
   longer = pulse.QuantumSystem.from_dict(data)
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

The shot did not change; the device's gate did.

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
