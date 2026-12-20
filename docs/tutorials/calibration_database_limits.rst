..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Gates on a Controller's Limits and Grids
========================================

A definition is written once, for every control system. A controller may
run fewer drives at once than a gate has, or start operations only on
every other cycle of the program clock. Where a gate's own schedule
cannot run, its call runs a copy of the gate scheduled again for the
controller, and the definition stays as it is. This tutorial loads two shots
on four control systems and reads where the copies put each pulse.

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
once; and ``late``, 16 cycles that start at the gate's cycle 1. ``x`` and
``both`` are kernels. ``late`` is text: its drive starts at cycle 1 with
nothing before it, which a kernel does not write (a kernel states the gap
as a wait, below).

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse import Qudit
   from cudaq_pulse.ops import drive, get_drive_line, square, wait


   @pulse.kernel
   def x(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))


   @pulse.kernel
   def both(amplitude: float, a: Qudit, b: Qudit):
       drive(get_drive_line(a), square(40, amplitude))
       drive(get_drive_line(b), square(40, amplitude))


   STATE = "#pulse.schedule_state<timed>"
   DRIVE = "!pulse.drive_line, !pulse.tone"
   LATE_GATE = f"""module {{
     func.func @late(%amp: f64, %q: !pulse.qudit)
         attributes {{pulse.schedule_state = {STATE}}} {{
       %n = arith.constant 16 : i64
       %zero = arith.constant 0.0 : f64
       %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
       %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
       %e, %f = pulse.drive %d, %w, %t
           <{{duration_cycles = 16 : i64, start_cycles = 1 : i64}}>
           : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DRIVE}
       return
     }}
   }}"""

   device = pulse.quantum_system("transmon_surface17").replace(
       mlir_definitions={"x": x, "both": both, "late": LATE_GATE}
   )
   print(device.clock_ghz)

.. code-block:: text
   :class: output

   2.0

The program clock runs at 2 GHz: a cycle is half a nanosecond.

Fewer drives at once
--------------------

The shot applies ``both`` to qudits 0 and 1, then ``x`` to qudit 1:

.. code-block:: python

   SHOT = f"""module attributes {{pulse.param_names = ["amp"]}} {{
     func.func @shot(%amp: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
       %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DRIVE})
       %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DRIVE})
       %a:4 = pulse.call @both(%amp, %d0, %t0, %d1, %t1)
           : (f64, {DRIVE}, {DRIVE}) -> ({DRIVE}, {DRIVE})
       %b:2 = pulse.call @x(%amp, %a#2, %a#3)
           : (f64, {DRIVE}) -> ({DRIVE})
       return
     }}
   }}"""


   def load(text, control_system=None, schedule="asap"):
       return pulse.load(
           text,
           entry="shot",
           qudits=device.qudits[:2],
           control_system=control_system,
           schedule=schedule,
           values={"amp": 0.25},
       )


   def show(program):
       for event in sorted(
           program.schedule, key=lambda e: (e.start_cycles, e.qudit)
       ):
           print(event.kind, event.qudit, event.start_cycles,
                 event.duration_cycles)


   show(load(SHOT))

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
   show(load(SHOT, one_drive, schedule="rcp"))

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

   LATE = SHOT.replace(
       "%a:4 = pulse.call @both(%amp, %d0, %t0, %d1, %t1)\n"
       f"        : (f64, {DRIVE}, {DRIVE}) -> ({DRIVE}, {DRIVE})",
       "%a:2 = pulse.call @late(%amp, %d0, %t0)\n"
       f"        : (f64, {DRIVE}) -> ({DRIVE})",
   ).replace("@x(%amp, %a#2, %a#3)", "@x(%amp, %a#0, %a#1)")


   def one_controller(clock_ghz):
       return pulse.ControlSystem(
           controllers=[pulse.Controller(clock_ghz=clock_ghz)]
       )


   show(load(LATE, one_controller(2.0)))

.. code-block:: text
   :class: output

   drive 0 1 16
   drive 0 17 40

On a controller with the program's own clock, ``late`` runs as written,
its drive at cycle 1, and ``x`` follows where it ends. On the 1 GHz
controller cycle 1 is off the grid:

.. code-block:: python

   show(load(LATE, one_controller(1.0)))

.. code-block:: text
   :class: output

   drive 0 2 16
   drive 0 18 40

The call of ``late`` runs a copy scheduled again for the grid. A copy
starts each line no earlier than its first operation is written: the
drive written at cycle 1 starts at the next step of the grid, cycle 2, so
the copy lasts 18 cycles, and ``x`` starts at cycle 18, on the grid. Each
line keeps the order of its operations. A gap between two operations of a
line with no wait in it may close, as it does written out in place.

Written as a kernel, the same gate states its gap as a wait of one cycle.
The 1 GHz controller cannot wait one cycle of the 2 GHz clock, so the
wait lasts the whole timestep that covers it, 2 cycles, in place as in a
copy, and the drives are the ones above:

.. code-block:: python

   @pulse.kernel
   def late(amplitude: float, q: Qudit):
       line = get_drive_line(q)
       wait(line, 1)
       drive(line, square(16, amplitude))


   waited = device.replace(
       mlir_definitions={**device.mlir_definitions, "late": late}
   )
   kept = pulse.load(
       LATE,
       entry="shot",
       qudits=waited.qudits[:2],
       control_system=one_controller(1.0),
       schedule="asap",
       values={"amp": 0.25},
   )


   def drives(program):
       return [
           (e.qudit, e.start_cycles, e.duration_cycles)
           for e in program.schedule
           if e.kind == "drive"
       ]


   print(drives(kept))
   print(drives(kept) == drives(load(LATE, one_controller(1.0))))

.. code-block:: text
   :class: output

   [(0, 2, 16), (0, 18, 40)]
   True

The text and the kernel say the same thing, that the drive starts no
earlier than cycle 1, and every controller that runs the gate keeps it,
on its own grid.

Where the copies are
--------------------

The loaded program holds each copy's operations where its call was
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
