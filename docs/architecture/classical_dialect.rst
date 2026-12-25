..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Classical Dialect
=====================

.. meta::
   :description: The classical MLIR dialect for real-time co-processing: calls from a pulse program to decoders and services on a GPU, host or FPGA while the QPU runs.

The ``classical`` dialect describes the classical services a pulse program
calls while the QPU runs: functions on a GPU, a host or an FPGA that decode
syndromes, update calibrations or receive bulk readout data, and whose
answers later pulses can use. It stands beside the ``pulse`` dialect in one
module (:doc:`pulse_dialect`). This page says how its operations work
together; :doc:`dialects/classical` lists each one, generated from
``core/mlir/include/cudaq-pulse/Dialect/Classical/``.

.. toctree::
   :maxdepth: 1

   dialects/classical

A call
------

``classical.callable`` declares a function at the top of the module: its
name, whose 32-bit FNV-1a hash identifies it on the wire (its
``dispatch_key``), the link it is reached on (``device``), a type
descriptor for each argument and result, and its latency. A call of it is
two timed events. ``classical.submit`` sends the request on the device's
link, ``!classical.link``, a linear value like a line, so the requests on
one link go out in program order; it gives a ``!classical.future``.
``classical.wait`` is the point where the answer is needed, and gives the
values the function returns.

Two readouts sent to a decoder, and the drive its answer chooses:

.. code-block:: mlir

   classical.callable @decode {dispatch_key = 3007678287 : i64, device = 0 : i64,
       args = ["bits:2"], results = ["bits:1"],
       latency_min_ns = 500.0, latency_nominal_ns = 900.0,
       latency_max_ns = 1500.0, mode = "bounded", submit = "eager"}
   %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
   %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
   %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
   %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
   %s0, %v0 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
   %n = arith.constant 400 : i64
   %a = arith.constant 0.1 : f64
   %z = arith.constant 0.0 : f64
   %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
   %r1, %u1, %m0 = pulse.readout %r0, %w, %u0, iq
       : !pulse.readout_line, !pulse.waveform, !pulse.tone
       -> !pulse.readout_line, !pulse.tone, !pulse.measurement
   %s1, %v1, %m1 = pulse.readout %s0, %w, %v0, iq
       : !pulse.readout_line, !pulse.waveform, !pulse.tone
       -> !pulse.readout_line, !pulse.tone, !pulse.measurement
   %link = classical.get_link {device = 0 : i64} : !classical.link
   %link1, %answer = classical.submit %link, @decode(%m0, %m1)
       : (!pulse.measurement, !pulse.measurement) -> (!classical.link, !classical.future)
   %fix = classical.wait %answer, @decode : i1
   %d1, %t1 = scf.if %fix -> (!pulse.drive_line, !pulse.tone) {
     %x = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
     %d, %t = pulse.drive %d0, %x, %t0
         : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
     scf.yield %d, %t : !pulse.drive_line, !pulse.tone
   } else {
     scf.yield %d0, %t0 : !pulse.drive_line, !pulse.tone
   }

The argument ``bits:2`` takes two measurements and sends them as two bits;
the result ``bits:1`` gives one ``i1``. The entry of ``classical.callable``
lists every descriptor.

Timing
------

The submission cannot start before its arguments are available, here the
ends of the two readouts, and it holds the link for the time the request
takes to send. Its future becomes available when the answer is due: the
end of the submission plus the budgeted latency and the link's feedback
latency. The wait is placed there, and pulses whose parameters, tones or
branch conditions are computed from its values start no earlier; pulses
that do not depend on the answer are not delayed. Scheduling records both
events' ``start_cycles``.

The ``mode`` of a function says what is budgeted. ``"bounded"`` assumes the
answer is back within ``latency_max_ns``. ``"timeout"`` budgets
``timeout_ns``, and its wait gives a leading ``i1`` that is false when no
answer came in time. ``"blocking"`` stops the program until the answer
arrives, and its wait starts a new timing segment. ``submit = "eager"``
sends a request as soon as its arguments are known, under every scheduling
policy; ``"lazy"`` lets the policy place it like any timed op.

Passes
------

- The schedule passes place ``classical.submit`` and ``classical.wait`` with
  the pulses; a wait for an answer or for a blocking call holds back only
  the lines of its timeline.
- ``pulse-classical-check`` checks a scheduled module that declares calls:
  slot sizes, deadlines (``deadline_ns``, ``reaction_deadline_ns``), answer
  timing, link capacity and the order of the calls on each link.
  Scheduling such a module runs it.
- ``pulse-unroll-classical-loops`` fully unrolls the loops that hold calls;
  simulation runs it on its copy of the module before scheduling it.

Operations and types
--------------------

- ``classical.callable``: a function the program calls, with its schema
  and timing.
- ``classical.get_link``: the link of a device, at time 0.
- ``classical.submit``: send a request; gives the link and a future.
- ``classical.wait``: take the answer.
- ``!classical.link``: the request channel to one device, linear.
- ``!classical.future``: a request whose answer is still on its way, waited
  on at most once.

:doc:`../user_guide/classical_calls` describes the Python interface, and
``examples/19_classical_calls.py`` (see :doc:`../examples`) uses it end to
end: ``@pulse.classical`` functions on two links, a decoder with a
timeout fallback, an adaptive T1 estimator that sets a variable wait, the
call report, simulation, and the emulation export.
