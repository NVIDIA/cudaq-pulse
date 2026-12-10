..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

One Gate for Each Qudit
=======================

A definition is found by its name alone, and it is a function of the
qudits it plays on: one ``x`` serves every qudit, and what differs from
qudit to qudit comes in as its numbers. This tutorial gives two qudits
their own amplitudes through one ``x``, then gives one qudit an X gate of
another shape, under a name of its own.

What you'll learn:

- how one definition serves several qudits, with a number for each
- how a qudit whose gate differs in shape gets a definition of its own
  name
- what a shot that calls a name the device does not define is told

All the code on this page is also one Python script,
:download:`calibration_database_qudits.py <scripts/calibration_database_qudits.py>`.

Two X gates
-----------

The device keeps two gates, each written as a kernel: ``x``, a square
drive of 40 cycles, and ``x_q1``, the X gate qudit 1 is tuned for, a
longer drive of 56 cycles. Both take their amplitude as a value.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse import CompilationError, Qudit
   from cudaq_pulse.ops import drive, get_drive_line, square


   @pulse.kernel
   def x(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))


   @pulse.kernel
   def x_q1(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(56, amplitude))


   device = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": x, "x_q1": x_q1}
   )
   print(list(device.mlir_definitions))

.. code-block:: text
   :class: output

   ['x', 'x_q1']

Nothing in ``x_q1`` ties it to qudit 1: it is a gate of one qudit, and the
name is the device's way of saying which qudit it is for. The shot below
says which qudit each call acts on.

One gate, a number for each qudit
---------------------------------

This shot applies ``x`` to both qudits. The two calls run the same
definition; each passes its own value, which the module names after its
qudit in ``pulse.param_names``:

.. code-block:: python

   DRIVE = "!pulse.drive_line, !pulse.tone"
   NAMES = '["q0.x_amplitude", "q1.x_amplitude"]'
   SHOT = f"""module attributes {{pulse.param_names = {NAMES}}} {{
     func.func @shot(%a0: f64, %a1: f64, %q0: !pulse.qudit,
                     %q1: !pulse.qudit) {{
       %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DRIVE})
       %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DRIVE})
       %e0, %f0 = pulse.call @x(%a0, %d0, %t0)
           : (f64, {DRIVE}) -> ({DRIVE})
       %e1, %f1 = pulse.call @x(%a1, %d1, %t1)
           : (f64, {DRIVE}) -> ({DRIVE})
       return
     }}
   }}"""


   def load(text):
       return pulse.load(
           text,
           entry="shot",
           qudits=device.qudits[:2],
           schedule="asap",
           values={"q0.x_amplitude": 0.25, "q1.x_amplitude": 0.2},
       )


   def show(program):
       for event in sorted(
           program.schedule, key=lambda e: (e.start_cycles, e.qudit)
       ):
           print(event.kind, event.qudit, event.start_cycles,
                 event.duration_cycles)


   program = load(SHOT)
   show(program)
   print(program.generic.parameters)
   print(program.arguments)

.. code-block:: text
   :class: output

   drive 0 0 40
   drive 1 0 40
   ('q0.x_amplitude', 'q1.x_amplitude')
   (0.25, 0.2)

The two qudits' numbers are values of the program, so a new number for
one of them is a ``rebind``, and the other keeps its own:

.. code-block:: python

   print(program.rebind({"q1.x_amplitude": 0.15}).arguments)

.. code-block:: text
   :class: output

   (0.25, 0.15)

A gate of its own name
----------------------

Where a qudit's gate differs in shape, not only in its numbers, it is
another definition, and the shot names it. Here qudit 1's call runs
``x_q1``:

.. code-block:: python

   OWN = SHOT.replace("pulse.call @x(%a1", "pulse.call @x_q1(%a1")
   show(load(OWN))

.. code-block:: text
   :class: output

   drive 0 0 40
   drive 1 0 56

The shot says which gate each qudit gets, and the device says what each
gate is. A shot that names a gate the device does not define is refused,
and the message lists the device's definitions:

.. code-block:: python

   try:
       load(SHOT.replace("pulse.call @x(%a1", "pulse.call @x_q2(%a1"))
   except CompilationError as error:
       print("its definitions: x, x_q1" in str(error))

.. code-block:: text
   :class: output

   True

Where to go next
----------------

- :doc:`calibration_database` writes a device's first definitions and
  saves them in its system file.
- :doc:`calibration_database_readouts` reads a qudit out with a gate call
  and branches on its record.
- :doc:`../architecture/calibration_database` says how a call of a
  definition becomes a call of a function, and how that function is
  named.
