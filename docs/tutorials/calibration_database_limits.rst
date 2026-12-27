..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Gates on a Controller's Limits and Grids
========================================

.. meta::
   :description: How calibrated gates from a calibration database run on controllers with fewer parallel drives or a coarser timing grid, without changing the definition.

A definition is written once, for every control system. A controller may
run fewer drives at once than a gate has, or start operations only on
every other cycle of the program clock. Where a gate's own schedule
cannot run, its call runs a copy of the gate scheduled again for the
controller, and the definition stays as it is. This tutorial compiles two
shots for four control systems and reads where the copies put each pulse.

What you'll learn:

- what a gate that drives two qudits at once becomes under one drive at a
  time
- what a gate whose pulse starts off a controller's grid becomes on that
  controller
- that the definition and the shot stay the same for every control system

All the code on this page is also one Python script,
:download:`calibration_database_limits.py <scripts/calibration_database_limits.py>`.

The device's gates
------------------

The device keeps three gates, each a square drive at the amplitude it
takes: ``x``, 40 cycles on one qudit; ``both``, 40 cycles on two qudits at
once; and ``late``, 16 cycles after a wait of one cycle. Each is a kernel,
named for its pulse, and ``device.gate(name)`` gives the program each gate
under a Python name of its own.

.. lang-only:: rust

   Rust loads a compile target exported from the Python device and describes
   each gate signature with ``Definition``. Use ``call`` inside ``#[kernel]``
   to record the gate, then supply numeric arguments with ``CompiledKernel::lower``.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse import Qudit
   from cudaq_pulse.ops import drive, get_drive_line, square, wait


   @pulse.kernel
   def square_40(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))


   @pulse.kernel
   def square_40_pair(amplitude: float, a: Qudit, b: Qudit):
       drive(get_drive_line(a), square(40, amplitude))
       drive(get_drive_line(b), square(40, amplitude))


   @pulse.kernel
   def square_16_late(amplitude: float, q: Qudit):
       line = get_drive_line(q)
       wait(line, 1)
       drive(line, square(16, amplitude))


   device = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={
           "x": square_40, "both": square_40_pair, "late": square_16_late
       }
   )
   x = device.gate("x")
   both = device.gate("both")
   late = device.gate("late")
   print(device.clock_ghz)

.. rust-code:: tutorials/calibration_database_limits.rs
   :region: definitions

.. code-block:: text
   :class: output

   2.0

The program clock runs at 2 GHz: a cycle is half a nanosecond.

Fewer drives at once
--------------------

The shot applies ``both`` to qudits 0 and 1, then ``x`` to qudit 1. It
compiles for the control system it is given, and ``show`` lists its
drives:

.. code-block:: python

   @pulse.kernel
   def shot(q0, q1, amplitude: float):
       both(q0, q1, amplitude=amplitude)
       x(q1, amplitude=amplitude)


   def run(kernel, control_system=None, schedule="asap"):
       compiled = pulse.compile(
           kernel, control_system=control_system, schedule=schedule
       )
       return compiled.lower(device.qudits[0], device.qudits[1], 0.25)


   def show(program):
       for event in sorted(
           program.schedule, key=lambda e: (e.start_cycles, e.qudit)
       ):
           if event.kind == "drive":
               print(event.kind, event.qudit, event.start_cycles,
                     event.duration_cycles)


   show(run(shot))

.. rust-code:: tutorials/calibration_database_limits.rs
   :region: parallel

.. code-block:: text
   :class: output

   drive 0 0 40
   drive 1 0 40
   drive 1 40 40

On the device's own control system, ``both`` drives its two qudits
together, as written, and ``x`` follows on qudit 1 at cycle 40. Now take a
control system that runs one drive at a time, and schedule the shot with
``"rcp"``, the policy that keeps a control system's limits on drives and
readouts at once:

.. code-block:: python

   one_drive = pulse.ControlSystem(
       max_concurrent_drives=1, max_concurrent_readouts=1
   )
   show(run(shot, one_drive, schedule="rcp"))

.. rust-code:: tutorials/calibration_database_limits.rs
   :region: one_drive

.. code-block:: text
   :class: output

   drive 0 0 40
   drive 1 40 40
   drive 1 80 40

``both`` cannot run as it is
written, so its call runs a copy of it scheduled again under one drive at
a time: each line keeps its drives in the gate's order, and only their
starts move. Qudit 1's drive now starts at the copy's cycle 40, the call
lasts the copy's 80 cycles, and ``x`` waits for it. ``x`` itself drives
one line, keeps the limit as written, and runs as it is.

A coarser grid
--------------

A controller with a 1 GHz clock starts an operation only on every other
cycle of the 2 GHz program clock: its lines are on a grid of 2 cycles. The
shot applies ``late`` to qudit 0, then ``x``:

.. code-block:: python

   @pulse.kernel
   def late_shot(q0, q1, amplitude: float):
       late(q0, amplitude=amplitude)
       x(q0, amplitude=amplitude)


   def one_controller(clock_ghz):
       return pulse.ControlSystem(
           controllers=[pulse.Controller(clock_ghz=clock_ghz)]
       )


   show(run(late_shot, one_controller(2.0)))

.. rust-code:: tutorials/calibration_database_limits.rs
   :region: clock_2

.. code-block:: text
   :class: output

   drive 0 1 16
   drive 0 17 40

On a controller with the program's own clock, ``late`` runs as written,
its wait of one cycle and then its drive at cycle 1, and ``x`` follows
where it ends. On the 1 GHz controller cycle 1 is off the grid:

.. code-block:: python

   show(run(late_shot, one_controller(1.0)))

.. rust-code:: tutorials/calibration_database_limits.rs
   :region: clock_1

.. code-block:: text
   :class: output

   drive 0 2 16
   drive 0 18 40

The call of ``late`` runs a copy scheduled again for the grid. The 1 GHz
controller cannot wait one cycle of the 2 GHz clock, so the wait lasts the
whole timestep that covers it, 2 cycles: the drive starts at the next step
of the grid, cycle 2, the copy lasts 18 cycles, and ``x`` starts at cycle
18, on the grid. Each line keeps the order of its operations. The gate
says that its drive starts no earlier than cycle 1, and every controller
that runs it keeps that, on its own grid.

Where the copies are
--------------------

The compiled program holds each copy's operations where its call was
placed. Each copy is made once, beside the function it was made of, and
is named after it and what it was made for; every call that needs it runs
it. :doc:`../architecture/calibration_database` lists the names, such as
``@both.<digest>.limit1.1`` for the copy above, and the attributes a
copy states.

Where to go next
----------------

- :doc:`calibration_database_readouts` reads a qudit out with a gate call
  and branches on its record.
- :doc:`../user_guide/control_systems` documents each limit a controller
  states, and its clock and timestep.
- :doc:`../targets/transmons/tutorials/controller_headroom` reads how much
  of each controller limit a program uses.
