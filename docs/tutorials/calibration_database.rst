..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Keeping a Device's Gates in Its System File
===========================================

.. meta::
   :description: Keep a device's calibrated gates in a calibration database: write gates as pulse kernels, store them in the system file, call them by name and recalibrate.

A device's gates can be kept once, with the device: each gate a short
program in the system file, called by name. A program then names the
gates it applies and the numbers they take, and the same program runs
with any device's gates. This tutorial writes two gates as Python kernels,
keeps them in a system file, runs a shot that calls them, and gives one
gate a new number and then a new shape.

What you'll learn:

- how a gate is written as a kernel, and what the system file keeps of it
- how a program names a gate of the device, ``x = device.gate("x")``, and
  calls it in a kernel as ``x(q, ...)``
- how ``rebind`` gives the program new numbers without scheduling it
  again
- what changes in a program when a gate's definition changes

All the code on this page is also one Python script,
:download:`calibration_database.py <scripts/calibration_database.py>`.

Write two gates
---------------

A gate is written as any program is, as a ``@pulse.kernel``. Its ``float``
parameters are the numbers the gate reads, and its ``Qudit`` parameters
the qudits it acts on. This X gate drives a square pulse of 40 cycles
whose amplitude is a number; the kernel is named for its pulse, and the
device keeps it under the gate's name, ``x``:

.. lang-only:: rust

   Rust loads the Pulse MLIR definitions for the two gates and attaches
   them to an inline transmon system. The system file keeps both
   definitions under the same gate names.

.. code-block:: python

   import json

   import cudaq_pulse as pulse
   from cudaq_pulse import Qudit
   from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square


   @pulse.kernel
   def square_x(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))

.. rust-code:: tutorials/calibration_database.rs
   :region: write_x

A readout is a gate too. ``square_mz`` reads its qudit out and returns
the measurement:

.. code-block:: python

   @pulse.kernel
   def square_mz(amplitude: float, q: Qudit):
       return readout(get_readout_line(q), square(64, amplitude))

.. rust-code:: tutorials/calibration_database.rs
   :region: write_mz

Keep them with the device
-------------------------

``replace(mlir_definitions=...)`` gives a quantum system its gates, each
under its name. Start from the built-in ``transmon_surface17`` system and
give it the two gates, as ``x`` and ``mz``:

.. code-block:: python

   system = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": square_x, "mz": square_mz}
   )
   print(list(system.mlir_definitions))
   print(system.mlir_definitions["x"])

.. rust-code:: tutorials/calibration_database.rs
   :region: definitions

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

.. rust-output::

   ["mz", "x"]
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
and a kernel that is not a definition, such as one that takes no qudit, is
refused by its name. Save the system and load it again; the gates come
back with it:

.. code-block:: python

   with open("my_device.json", "w") as file:
       json.dump(system.as_dict(), file, indent=1)

   device = pulse.QuantumSystem.load("my_device.json")
   print(device.as_dict()["format"])
   print(device == system)

.. rust-code:: tutorials/calibration_database.rs
   :region: save

.. code-block:: text
   :class: output

   cudaq-pulse.system/2
   True

.. rust-output::

   cudaq-pulse.system/2
   true

The file keeps the definitions in its ``"calibrations"`` block, each under
its name; a file with the block is format ``cudaq-pulse.system/2``, and a
system without one is still written as ``cudaq-pulse.system/1``. Reading
the file checks every definition again.

.. _calibration-database-shot:

Run a shot that calls the gates
-------------------------------

A shot names the gates it applies, in order, and the numbers they take.
``device.gate("x")`` gives the device's gate ``x``, which the program binds
to a Python name of its own. The shot is a kernel too, and holds no pulse
of its own: ``x(q, ...)`` and ``mz(q, ...)`` run the device's definitions
of ``x`` and ``mz`` on the qudit, their values given by keyword. The shot
takes the two amplitudes as ``float`` arguments, so that one shot runs
with any device's numbers.

.. code-block:: python

   x = device.gate("x")
   mz = device.gate("mz")


   @pulse.kernel
   def shot(q, x_amplitude: float, readout_amplitude: float):
       x(q, amplitude=x_amplitude)
       return mz(q, amplitude=readout_amplitude)

.. rust-code:: tutorials/calibration_database.rs
   :region: shot

.. code-block:: python

   compiled = pulse.compile(shot, schedule="asap")
   program = compiled.lower(device.qudits[0], 0.25, 0.1)
   for event in program.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)

.. rust-code:: tutorials/calibration_database.rs
   :region: schedule

.. code-block:: text
   :class: output

   drive 0 40
   readout 40 64

The call of ``mz`` passes the qudit's drive line as well as its readout
line, so the readout follows the X gate on the qudit: it starts at cycle
40, where the drive ends. ``schedule="asap"`` placed the two calls; each
runs its definition's own schedule from where it starts. A gate is its
name: the definition it runs is read when the shot compiles, from the
quantum system of the qudit, here ``device``. A system with no gate of the
name is refused then, naming the gates it has, and ``device.gate("nope")``
is refused at once in the same way.

Step through how the X gate goes from its kernel to the compiled shot:

.. step-figure:: figures/calibration_path.svg
   :steps: 4
   :alt: pulse.compile runs each definition where the shot calls it: the drive of x at cycle 0 for 40 cycles, then the readout of mz at cycle 40 for 64 cycles, after the drive on D1.

   The kernel ``square_x``, the definition the system file keeps of it as
   ``x``, the shot's call of ``x``, and where ``pulse.compile`` places that
   call and the call of ``mz`` after it.

Give a gate a new number
------------------------

The two amplitudes set no length, so they stay values of the program, as
any float argument of a kernel does. ``rebind`` gives the program with a
new number for one of them. Nothing is compiled or scheduled again:

.. code-block:: python

   print(program.generic.parameters)
   print(program.arguments)

   retuned = program.rebind({"x_amplitude": 0.3})
   print(retuned.arguments)
   print([event.start_cycles for event in retuned.schedule])

.. rust-code:: tutorials/calibration_database.rs
   :region: retune

.. code-block:: text
   :class: output

   ('x_amplitude', 'readout_amplitude')
   (0.25, 0.1)
   (0.3, 0.1)
   [0, 40]

.. rust-output::

   ["x_amplitude", "readout_amplitude"]
   [0.25, 0.1]
   [0.3, 0.1]
   [0, 40]

``program`` itself is unchanged. A value that sets a length, such as the
number of cycles of a wait, is put into the program when it is compiled:
``rebind`` of such a value compiles the shot again with the new number and
schedules it, and gives the program a fresh compile with it gives
(:doc:`../user_guide/calibrations`).

Give a gate a new shape
-----------------------

A new pulse for a gate is a new definition. Here the X gate becomes 80
cycles long: a new kernel, given under the same name. The device with the
new gate is another quantum system: it is not equal to the first. Its
``fingerprint`` is the same, and the shot, which calls the gate ``x`` by
its name, is compiled again for it. The same shot, on the new device's qudit, runs the
new gate, and its readout moves with it:

.. code-block:: python

   @pulse.kernel
   def x_longer(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(80, amplitude))


   longer = device.replace(
       mlir_definitions={**device.mlir_definitions, "x": x_longer}
   )
   print(longer == device, longer.fingerprint == device.fingerprint)

   program = compiled.lower(longer.qudits[0], 0.25, 0.1)
   for event in program.schedule:
       print(event.kind, event.start_cycles, event.duration_cycles)

.. rust-code:: tutorials/calibration_database.rs
   :region: new_shape

.. code-block:: text
   :class: output

   False True
   drive 0 80
   readout 80 64

.. rust-output::

   false true
   drive 0 80
   readout 80 64

.. themed-figure:: figures/calibration_reshape.svg
   :alt: The page's shot compiled on the device with x, a drive of 40 cycles, and with x_longer, a drive of 80 cycles, in its place. The readout of mz starts where the drive ends, at cycle 40 and then at cycle 80, for 64 cycles both times. The shot is the same; the device's gate changed.
   :width: 100%

The shot did not change; the device's gate did. A system file another
tool wrote holds its definitions as Pulse MLIR text in the same block,
which ``QuantumSystem.load`` reads, and a shot calls them as it calls
these.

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
