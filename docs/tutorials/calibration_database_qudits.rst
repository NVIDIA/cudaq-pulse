..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

One Gate for Each Qudit
=======================

.. meta::
   :description: One calibrated gate definition for every qudit, with per-qudit amplitudes, and a gate of another pulse shape for one qudit under a name of its own.

A definition is found by its name alone, and it is a function of the
qudits it plays on: one ``x`` serves every qudit, and what differs from
qudit to qudit comes in as its numbers. This tutorial gives two qudits
their own amplitudes through one ``x``, then gives one qudit an X gate of
another shape, under a name of its own.

What you'll learn:

- how one definition serves several qudits, with a number for each
- how a qudit whose gate differs in shape gets a definition of its own
  name
- what a program that names a gate the device does not define is told

All the code on this page is also one Python script,
:download:`calibration_database_qudits.py <scripts/calibration_database_qudits.py>`.

Two X gates
-----------

The device keeps two gates, each written as a kernel named for its pulse:
``x``, a square drive of 40 cycles, and ``x_q1``, the X gate qudit 1 is
tuned for, a longer drive of 56 cycles. Both take their amplitude as a
value. ``device.gate(name)`` gives each gate to the program, under a Python
name of its own.

.. lang-only:: rust

   Rust loads a compile target exported from the Python device and describes
   each gate signature with ``Definition``. Use ``call`` inside ``#[kernel]``
   to record the gate, then supply numeric arguments with ``CompiledKernel::lower``.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse import NotFoundError, Qudit
   from cudaq_pulse.ops import drive, get_drive_line, square


   @pulse.kernel
   def square_40(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))


   @pulse.kernel
   def square_56(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(56, amplitude))


   device = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": square_40, "x_q1": square_56}
   )
   print(list(device.mlir_definitions))
   x = device.gate("x")
   x_q1 = device.gate("x_q1")

.. rust-code:: tutorials/calibration_database_qudits.rs
   :region: definitions

.. code-block:: text
   :class: output

   ['x', 'x_q1']

.. rust-output::

   ["x", "x_q1"]

Nothing in ``x_q1`` ties it to qudit 1: it is a gate of one qudit, and the
name is the device's way of saying which qudit it is for. The shot below
says which qudit each call acts on.

One gate, a number for each qudit
---------------------------------

This shot applies ``x`` to both qudits. The two calls run the same
definition; each passes its own value, an argument of the shot named for
its qudit:

.. code-block:: python

   @pulse.kernel
   def shot(q0, q1, amplitude_0: float, amplitude_1: float):
       x(q0, amplitude=amplitude_0)
       x(q1, amplitude=amplitude_1)


   def run(kernel):
       compiled = pulse.compile(kernel, schedule="asap")
       return compiled.lower(device.qudits[0], device.qudits[1], 0.25, 0.2)


   def show(program):
       for event in sorted(
           program.schedule, key=lambda e: (e.start_cycles, e.qudit)
       ):
           print(event.kind, event.qudit, event.start_cycles,
                 event.duration_cycles)


   program = run(shot)
   show(program)
   print(program.generic.parameters)
   print(program.arguments)

.. rust-code:: tutorials/calibration_database_qudits.rs
   :region: two_calls

.. code-block:: text
   :class: output

   drive 0 0 40
   drive 1 0 40
   ('amplitude_0', 'amplitude_1')
   (0.25, 0.2)

.. rust-output::

   drive 0 0 40
   drive 1 0 40
   ["amplitude_0", "amplitude_1"]
   [0.25, 0.2]

The two qudits' numbers are values of the program, so a new number for
one of them is a ``rebind``, and the other keeps its own:

.. code-block:: python

   print(program.rebind({"amplitude_1": 0.15}).arguments)

.. rust-code:: tutorials/calibration_database_qudits.rs
   :region: new_amplitude

.. code-block:: text
   :class: output

   (0.25, 0.15)

.. rust-output::

   [0.25, 0.15]

A gate of its own name
----------------------

Where a qudit's gate differs in shape, not only in its numbers, it is
another definition, and the shot names it. Here qudit 1's call runs
``x_q1``:

.. code-block:: python

   @pulse.kernel
   def own(q0, q1, amplitude_0: float, amplitude_1: float):
       x(q0, amplitude=amplitude_0)
       x_q1(q1, amplitude=amplitude_1)


   show(run(own))

.. rust-code:: tutorials/calibration_database_qudits.rs
   :region: own_gate

.. code-block:: text
   :class: output

   drive 0 0 40
   drive 1 0 56

The shot says which gate each qudit gets, and the device says what each
gate is. A gate the device does not define is refused where the program
names it, and the message lists the device's definitions:

.. code-block:: python

   try:
       x_q2 = device.gate("x_q2")
   except NotFoundError as error:
       print(error)

.. rust-code:: tutorials/calibration_database_qudits.rs
   :region: missing_gate

.. code-block:: text
   :class: output

   quantum system 'transmon_surface17' has no definition 'x_q2' in its mlir_definitions (its definitions: x, x_q1)

.. rust-output::

   the calibration definition is absent from the target

A gate is its name, and a shot runs the definition of that name of the
system it compiles for: compiled for a system that defines no ``x_q1``,
``own`` is refused when it compiles, with the same list.

Where to go next
----------------

- :doc:`calibration_database` writes a device's first definitions and
  saves them in its system file.
- :doc:`calibration_database_readouts` reads a qudit out with a gate call
  and branches on its record.
- :doc:`../architecture/calibration_database` says how a call of a
  definition becomes a call of a function, and how that function is
  named.
