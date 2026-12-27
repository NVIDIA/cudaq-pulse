..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Breaking a Feedback Round into Its Stages
=========================================

.. meta::
   :description: Break a QEC feedback round into its stages: entangling gates, ancilla readout, feedback latency, decoder answer and correction, from the compiled schedule.

A round of error correction with feedback is as long as its slowest
chain: the gates that entangle an ancilla with its data qubits, the
ancilla's readout, the controller's feedback latency, a decoder's answer
and the correction it decides. This tutorial splits one such round into
those stages, from its compiled schedule, and sees what each latency and
each deadline costs. Nothing on the page simulates.

The code runs on the shipped quantum system ``transmon_surface17``: the
round measures the Z check of its ancilla Z2 on four data qubits and asks
a decoder whether to correct one of them. :doc:`../target` describes the
target.

.. lang-only:: python

   All the code on this page is also one script,
   :download:`round_budget.py <../../../tutorials/scripts/round_budget.py>`.

.. lang-only:: rust

   All the code on this page is also one example,
   :download:`round_budget.rs <../../../rust/tutorials/round_budget.rs>`.

What you'll learn:

- how to split a round's length into the stages that set it;
- what the schedule reserves for a decoder's answer, and where its slack is;
- what feedback latency and a decoder's deadline add to a round.

A round with a decoder
----------------------

The decoder runs on a processor beside the controller, reached over a
link that adds 50 ns to every answer. It takes 300 to 500 ns, 400 ns as a
rule. The numbers are illustrative, not those of a device:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS


   @pulse.classical(
       link="decoder",
       min_latency_ns=300,
       nominal_latency_ns=400,
       max_latency_ns=500,
   )
   def decode(syndrome: pulse.Bits) -> bool:
       return bool(syndrome[0])


   def qpu(feedback_ns):
       """transmon_surface17 under a controller with this much feedback
       latency."""
       control_system = pulse.ControlSystem(
           controllers=[
               pulse.Controller(feedback_latency_cycles=round(2 * feedback_ns))
           ],
           links={"decoder": pulse.Link(feedback_ns=50)},
       )
       return pulse.quantum_system("transmon_surface17").replace(
           control_system=control_system
       )


   system = qpu(100)
   names = {q.index: q.label for q in system.physical_qudits.values()}
   cz_ns = max(
       c.get_calibration(pulse.gates.CZ).duration_ns for c in system.couplings
   )

.. rust-code:: tutorials/round_budget.rs
   :region: setup

The round entangles Z2 with its data qubits through four CZs (on the
built-in system a CZ holds its time and no pulse performs it), reads Z2
out, sends the outcome to the decoder and waits for its answer for at most
``timeout_ns``, a number fixed when the kernel compiles, then flips the first data qubit if the answer, or, when it is
late, the outcome itself, says so:

.. code-block:: python

   @pulse.kernel
   def corrected(timeout_ns: int, ancilla, *data):
       a = get_drive_line(ancilla)
       r = get_readout_line(ancilla)
       lines = [get_drive_line(q) for q in data]
       half = a.get_calibration(pulse.gates.X90)

       drive(a, half)
       for line in lines:
           sync(a, line)
           wait(a, cz_ns * pulse.ns)
           wait(line, cz_ns * pulse.ns)
           sync(a, line)
       drive(a, half)

       sync(a, r)
       outcome = readout(r, r.get_calibration(pulse.gates.READOUT))
       in_time, answer = decode.submit([outcome]).result(
           timeout=timeout_ns * pulse.ns
       )
       sync(a, r, *lines)
       if answer if in_time else outcome:
           drive(lines[0], lines[0].get_calibration(pulse.gates.X))


   def round_on(system, timeout_ns):
       """The round, lowered for Z2 and its data qubits on *system*."""
       ancilla = system.qudit("Z2")
       data = [
           system.qudit(names[d])
           for layer in CZ_LAYERS
           for a, d in layer
           if a == ancilla.index
       ]
       return pulse.compile(corrected, quantum_system=system).lower(
           timeout_ns, ancilla, *data
       )


   program = round_on(system, 1000)
   print(float(program.duration), "ns")  # 1862.5 ns

.. rust-code:: tutorials/round_budget.rs
   :region: round

The round's stages
------------------

Z2's own operations, the readout, the request to the decoder and the
correction form one chain: each starts when the one before it ends. The
schedule gives each operation's start and end in cycles.

.. lang-only:: python

   ``classical_report()`` gives the decoder call's submission and the
   cycle its answer is due.

.. lang-only:: rust

   ``ControllerProgram::calls`` gives the scheduled submission, due,
   and first-use cycles from the controller export.

.. code-block:: python

   clock = system.clock_ghz
   events = list(program.schedule)
   z2 = system.qudit("Z2").index
   z2_pulses = [e for e in events if e.kind == "drive" and e.qudit == z2]
   z2_waits = [e for e in events if e.kind == "wait" and e.qudit == z2]
   measured = next(e for e in events if e.kind == "readout")
   flip = next(e for e in events if e.kind == "drive" and e.qudit != z2)
   call = program.classical_report()[0]

   stages = {
       "turn Z2 to the X basis": (z2_pulses[0].start, z2_pulses[0].end),
       "four CZs": (z2_waits[0].start, z2_waits[-1].end),
       "turn Z2 back": (z2_pulses[1].start, z2_pulses[1].end),
       "read Z2 out": (measured.start, measured.end),
       "feedback latency": (measured.end, call.submit_cycles),
       "decoder's answer": (call.submit_cycles, call.due_cycles),
       "correction": (flip.start, flip.end),
   }
   for stage, (start, end) in stages.items():
       print(f"{stage:23} {(end - start) / clock:7.1f} ns")
   print(
       f"{'the round':23} "
       f"{sum(end - start for start, end in stages.values()) / clock:7.1f} ns"
   )

.. rust-code:: tutorials/round_budget.rs
   :region: stages

.. code-block:: text
   :class: output

   turn Z2 to the X basis     40.0 ns
   four CZs                  392.0 ns
   turn Z2 back               40.0 ns
   read Z2 out               200.0 ns
   feedback latency          100.0 ns
   decoder's answer         1050.5 ns
   correction                 40.0 ns
   the round                1862.5 ns

.. themed-figure:: ../../../tutorials/figures/round_stages.svg
   :alt: The round as one chain of stages, one bar per setting of the controller's feedback latency and the decoder call's timeout. With 100 ns of feedback latency and a 1000 ns timeout the round is 1862.5 ns: turn Z2 to the X basis 40 ns, four CZs 392 ns, turn Z2 back 40 ns, read Z2 out 200 ns, feedback latency 100 ns, decoder's answer 1050.5 ns, correction 40 ns. With 100 ns of feedback latency and a 600 ns timeout the round is 1462.5 ns: turn Z2 to the X basis 40 ns, four CZs 392 ns, turn Z2 back 40 ns, read Z2 out 200 ns, feedback latency 100 ns, decoder's answer 650.5 ns, correction 40 ns. With 400 ns of feedback latency and a 1000 ns timeout the round is 2162.5 ns: turn Z2 to the X basis 40 ns, four CZs 392 ns, turn Z2 back 40 ns, read Z2 out 200 ns, feedback latency 400 ns, decoder's answer 1050.5 ns, correction 40 ns. The decoder's stage is the timeout plus the link's 50 ns and half a nanosecond to send the request.
   :width: 100%

   The round's stages for three settings of feedback latency and timeout.

What to notice: the decoder's stage is the longest, though the decoder
takes 500 ns at most. The schedule reserves what the kernel allows it, its
``timeout``, plus the link's 50 ns, so the round has room for a late answer
too.

The deadline
------------

The timing report says whether the timing can move while the program
runs, and what the schedule reserves for each classical function. A call's
slack is the number of cycles between its answer being due and its first use.

.. code-block:: python

   print(program.timing)
   print("slack:", call.slack_cycles, "cycles")

.. rust-code:: tutorials/round_budget.rs
   :region: deadline

.. code-block:: text
   :class: output

   exact: no point where timing can move
   reserved for answers, part of the schedule:
     decode: 2101 cycles from submit to answer
   slack: 0 cycles

The answer is due at the timeout, and the correction is placed right then:
the slack is 0, so nothing in the schedule waits longer than it must. The
round is exact: the answer's arrival moves no operation.

What each latency costs
-----------------------

Change the controller's feedback latency and the call's timeout, and read
the round's length again. A timeout below the decoder's 500 ns means some
answers are late, and the round falls back to the raw outcome:

.. code-block:: python

   lengths = {}
   for feedback_ns in (100, 200, 400):
       for timeout_ns in (1000, 600, 400):
           lengths[feedback_ns, timeout_ns] = float(
               round_on(qpu(feedback_ns), timeout_ns).duration
           )
           print(
               f"feedback {feedback_ns} ns, timeout {timeout_ns} ns: "
               f"{lengths[feedback_ns, timeout_ns]:g} ns"
           )

.. rust-code:: tutorials/round_budget.rs
   :region: latencies

.. code-block:: text
   :class: output

   feedback 100 ns, timeout 1000 ns: 1862.5 ns
   feedback 100 ns, timeout 600 ns: 1462.5 ns
   feedback 100 ns, timeout 400 ns: 1262.5 ns
   feedback 200 ns, timeout 1000 ns: 1962.5 ns
   feedback 200 ns, timeout 600 ns: 1562.5 ns
   feedback 200 ns, timeout 400 ns: 1362.5 ns
   feedback 400 ns, timeout 1000 ns: 2162.5 ns
   feedback 400 ns, timeout 600 ns: 1762.5 ns
   feedback 400 ns, timeout 400 ns: 1562.5 ns

What to notice: each nanosecond of feedback latency and of timeout adds a
nanosecond to the round. They are the two numbers to bring down first: a
control system with less feedback latency, and a decoder fast enough for
a shorter deadline.

Where to go next
----------------

- :doc:`classical_calls` and :doc:`realtime_decoding` call a decoder with a
  deadline and fall back when it is late, and simulate the round.
- :doc:`control_systems` compares the rounds of five control systems.
- :doc:`../../../tutorials/schedule_resources` reads a round's lines, lanes
  and loops with ``summary()``.
- "Timing" in :doc:`../../../user_guide/timing` describes where a program's
  timing can move and what ``program.timing`` reports.
