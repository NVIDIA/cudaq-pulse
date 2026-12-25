..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Reading Out and Branching on Gate Calls
=======================================

.. meta::
   :description: Readout as a calibrated gate: measure with a call of mz, apply an X gate only when the qudit reads 1, and see the wait for the feedback latency.

A readout is a gate of the calibration database, as a drive is: its
definition returns the measurement its readout makes, and the call hands
it to the shot. This tutorial reads a qudit out with a call of ``mz``,
applies ``x`` only when the qudit read 1, and sees the correction wait for
the readout's end and the controller's feedback latency.

What you'll learn:

- how a call of a readout definition returns its measurement
- how a shot branches on that measurement and applies a gate in one arm
- when the gate in the branch starts, and what the feedback latency adds

All the code on this page is also one Python script,
:download:`calibration_database_readouts.py <scripts/calibration_database_readouts.py>`.

The device's gates
------------------

The device keeps an X gate, ``x``, a square drive of 40 cycles, and a
readout gate, ``mz``, a readout of 64 cycles. Each is a kernel, named for
its pulse, that takes its amplitude as a value, and the readout returns
the measurement it makes, so the gate does too:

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
   print(device.mlir_definitions["mz"].splitlines()[-3].strip())

.. rust-code:: tutorials/calibration_database_readouts.rs
   :region: readout_definition

.. code-block:: text
   :class: output

   return %result : !pulse.measurement

The last operation of ``mz``'s definition returns the measurement: what a
call of ``mz`` hands to the shot.

A shot that reacts to its readout
---------------------------------

The shot applies ``x``, reads the qudit out with ``mz`` and takes the
measurement the call returns. A Python ``if`` on it applies ``x`` again
only when the qudit read 1, so a qudit that read 1 is flipped back. The
amplitudes are arguments of the shot:

.. code-block:: python

   x = device.gate("x")
   mz = device.gate("mz")


   @pulse.kernel
   def shot(q, x_amplitude: float, readout_amplitude: float):
       x(q, amplitude=x_amplitude)
       if mz(q, amplitude=readout_amplitude):
           x(q, amplitude=x_amplitude)

.. rust-code:: tutorials/calibration_database_readouts.rs
   :region: react

When the correction starts
--------------------------

A measurement is known only some time after its readout ends: the
controller that made it needs its feedback latency. This control system
has one controller on the device's program clock, with a feedback latency
of 37 cycles:

.. code-block:: python

   def control_system(latency):
       return pulse.ControlSystem(
           controllers=[
               pulse.Controller(
                   clock_ghz=device.clock_ghz,
                   feedback_latency_cycles=latency,
                   max_fine_delay_ns=2.0,
                   drive_lines=list(range(17)),
                   readout_lines=list(range(17)),
               )
           ]
       )


   def run(latency):
       compiled = pulse.compile(
           shot, control_system=control_system(latency), schedule="asap"
       )
       return compiled.lower(device.qudits[0], 0.25, 0.1)


   def pulses(program):
       events = program.export_to_controller()["events"]
       kept = [e for e in events if e["kind"] in ("drive", "readout")]
       return sorted(kept, key=lambda e: e["start_cycles"])


   for event in pulses(run(37)):
       arms = [condition["arm"] for condition in event["conditions"]]
       print(event["kind"], event["start_cycles"], event["duration_cycles"],
             arms)

.. rust-code:: tutorials/calibration_database_readouts.rs
   :region: schedule

.. code-block:: text
   :class: output

   drive 0 40 []
   readout 40 64 []
   drive 141 40 [True]

.. rust-output::

   play 0 40 []
   readout 40 64 []
   play 141 40 [true]

.. lang-only:: rust

   The Rust example reads the controller /2 export, where each drive is
   a ``play`` event. Its conditions identify the readout and the branch arm.

The readout follows the first ``x``: the call of ``mz`` passes the qudit's
drive line, and the readout waits for it, at cycle 40. The correction is
the drive with a condition, the arm where the bit is set. It starts at
cycle 141: the readout ends at 104, and the measurement is known 37 cycles
later. A readout written in place would hold the correction back the same
way.

Change the latency and the correction moves with it:

.. code-block:: python

   for latency in (0, 37, 100):
       corrections = [e for e in pulses(run(latency)) if e["conditions"]]
       print(latency, corrections[0]["start_cycles"])
   # 0 104
   # 37 141
   # 100 204

.. rust-code:: tutorials/calibration_database_readouts.rs
   :region: latencies

.. code-block:: text
   :class: output

   0 104
   37 141
   100 204

Where to go next
----------------

- :doc:`calibration_database_limits` runs these gates on controllers with
  limits and grids, where a call runs a copy of its function.
- :doc:`measure_and_react` branches on a readout in a Python kernel.
- :doc:`../user_guide/calibrations` documents calls of a stored gate: the lines a call
  of a readout definition takes, and the measurements it returns.
