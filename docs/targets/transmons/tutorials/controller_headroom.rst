..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Checking a Program Against Controller Limits
============================================

.. meta::
   :description: Check a QEC round against a controller's limits: pulses, instructions, waveform samples and tones per line, what fails past a limit, and what loops save.

A controller holds a program in fixed memories and runs it within fixed
limits: so many pulses, so many instructions, so many waveform samples per
line, so many tones per line, a longest program. This tutorial describes a
small controller, compiles a round of error correction for it, and reads
how much of each limit the round uses, what happens past a limit, and what
a kept loop and the structured export save. Nothing on the page simulates.

The code runs on the shipped quantum system ``transmon_surface17``: the
round measures the Z check of its ancilla Z2 on four data qubits.
:doc:`../target` describes the target.

.. lang-only:: python

   All the code on this page is in one Python script.
   :download:`controller_headroom.py <../../../tutorials/scripts/controller_headroom.py>`

.. lang-only:: rust

   From the repository root, run
   ``cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets
   --example tutorials--controller_headroom``.
   :download:`Rust tutorial source <../../../rust/tutorials/controller_headroom.rs>`

What you'll learn:

- how to state a controller's limits and read how much of each a program
  uses;
- what a program past a limit gives you, before it runs;
- how many rounds a controller's longest program holds, and what a kept
  loop holds;
- how large the program a backend receives is, in each export form.

The controller and the round
----------------------------

A ``pulse.Controller`` states its limits in its own cycles, here the
program clock of 2 GHz: 64 pulses, 400 instructions, 1024 waveform samples
per line, 2 tones per line, programs of at most 100 µs, and 100 ns of
feedback latency. Its control system runs 4 drives at once. The numbers are
illustrative, not those of an instrument:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS
   from cudaq_pulse.summary import summary

   longest = 100 * pulse.us
   box = pulse.Controller(
       max_pulses=64,
       max_instructions=400,
       waveform_memory_samples=1024,
       max_frequencies_per_line=2,
       max_program_duration=longest,
       feedback_latency_cycles=200,
   )
   control_system = pulse.ControlSystem(
       controllers=[box], max_concurrent_drives=4
   )
   system = pulse.quantum_system("transmon_surface17").replace(
       control_system=control_system
   )

   names = {q.index: q.label for q in system.physical_qudits.values()}
   ancilla = system.qudit("Z2")
   data = [
       system.qudit(names[d])
       for layer in CZ_LAYERS
       for a, d in layer
       if a == ancilla.index
   ]
   cz_ns = max(
       c.get_calibration(pulse.gates.CZ).duration_ns for c in system.couplings
   )

.. rust-code:: tutorials/controller_headroom.rs
   :region: setup

The round turns Z2 to the X basis, waits out a CZ with each data qubit (on
the built-in system a CZ holds its time and no pulse performs it), turns
Z2 back, echoes the data qubits and reads Z2 out, then flips Z2 back if it
read 1. A second kernel runs it a number of rounds:

.. code-block:: python

   @pulse.kernel
   def check(ancilla, *data):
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
       for line in lines:
           drive(line, line.get_calibration(pulse.gates.X))

       sync(a, r)
       outcome = readout(r, r.get_calibration(pulse.gates.READOUT))
       sync(a, r)
       if outcome:
           drive(a, a.get_calibration(pulse.gates.X))


   @pulse.kernel
   def rounds_of(rounds: int, ancilla, *data):
       for _ in range(rounds):
           check(ancilla, *data)


   compiled = pulse.compile(rounds_of, quantum_system=system)

.. rust-code:: tutorials/controller_headroom.rs
   :region: kernel

How much of each limit
----------------------

.. lang-only:: python

   Compiling for the control system checks every limit. ``summary(program)``
   reports resource use, and the export lists the instructions the
   controller holds, with a kept loop's body counted once.

.. lang-only:: rust

   The attached duration limit is checked during scheduling, and
   ``Schedule::AlapRcp`` applies the lane limit. Use
   ``Scheduled::check_limits`` to check pulses, waveform memory and tones
   in this round. Count the controller's stored instructions from the
   structured export.

The instruction count includes drives, readouts, waits, syncs and separate
updates to a tone. Compare the round's use against each bound:

.. code-block:: python

   def instructions(program):
       events = program.export_to_controller()["events"]
       return sum(1 for event in events if not any(event["iteration"]))


   program = compiled.lower(1, ancilla, *data)
   row = summary(program)
   lines = row["lines"]

   used = {
       "max_pulses": (row["pulses"], box.max_pulses),
       "max_instructions": (instructions(program), box.max_instructions),
       "waveform_memory_samples": (
           max(line["waveform_samples"] for line in lines),
           box.waveform_memory_samples,
       ),
       "max_frequencies_per_line": (
           max(line["tones"] for line in lines),
           box.max_frequencies_per_line,
       ),
       "max_concurrent_drives": (
           row["lanes"]["drive"]["peak"],
           row["lanes"]["drive"]["most"],
       ),
       "max_program_duration (ns)": (
           row["duration_cycles"] / row["clock_ghz"],
           float(longest),
       ),
   }
   for limit, (value, bound) in used.items():
       print(
           f"{limit:26} {value:>8g} of {bound:>8g}  "
           f"({100 * value / bound:5.1f}%)"
       )

.. rust-code:: tutorials/controller_headroom.rs
   :region: usage

.. code-block:: text
   :class: output

   max_pulses                        8 of       64  ( 12.5%)
   max_instructions                 26 of      400  (  6.5%)
   waveform_memory_samples         400 of     1024  ( 39.1%)
   max_frequencies_per_line          1 of        2  ( 50.0%)
   max_concurrent_drives             4 of        4  (100.0%)
   max_program_duration (ns)       812 of   100000  (  0.8%)

.. themed-figure:: ../../../tutorials/figures/headroom_round.svg
   :alt: One bar per limit of the controller and its control system, filled to the share of it one round uses: max_pulses 8 of 64, 12.5%; max_instructions 26 of 400, 6.5%; waveform_memory_samples 400 of 1024, 39.1%; max_frequencies_per_line 1 of 2, 50.0%; max_concurrent_drives 4 of 4, 100.0%; max_program_duration (ns) 812 of 100000, 0.8%. The lanes are full; the round uses under half of every other limit.
   :width: 100%

   How much of each limit one round uses, from ``used``.

What to notice:

- The lanes are full: the five drives at the end of the round would run at
  once, and with 4 lanes stated the compiler places them 4 at a time.
- Of the controller's memories, the waveform memory is the fullest: Z2's
  readout line holds one 400-sample readout pulse, every other line less.
- The round is 812 ns, not the 712 ns it lasts without a controller: the
  controller's 100 ns of feedback latency sits between Z2's readout and
  the flip that depends on it.

Past a limit
------------

.. lang-only:: python

   ``compiled.lower(...)`` raises ``ControllerLimitError`` for a program
   past a limit. ``summary(compiled, *args)`` gives the refused schedule's
   summary, with its resource violations in ``exceeded``.

.. lang-only:: rust

   ``Scheduled::check_limits`` reports violations on the concrete schedule.
   The report lets you inspect the program and the diagnostics together.

Try a controller that holds six pulses and has two drive lanes:

.. code-block:: python

   small = pulse.Controller(max_pulses=6, feedback_latency_cycles=200)
   two_lanes = pulse.ControlSystem(
       controllers=[small], max_concurrent_drives=2
   )
   tight = system.replace(control_system=two_lanes)
   handles = [tight.qudit(names[q.index]) for q in data]
   refused = pulse.compile(rounds_of, quantum_system=tight, schedule="asap")

   row = summary(refused, 1, tight.qudit("Z2"), *handles)
   for entry in row["exceeded"]:
       print(
           entry["where"],
           entry["limit"],
           entry["value"],
           "of",
           entry["bound"],
           entry["unit"],
       )

.. rust-code:: tutorials/controller_headroom.rs
   :region: past_limit

.. code-block:: text
   :class: output

   controllers[0] max_pulses 8 of 6 pulses

.. rust-output::

   controllers[0]: 8 drives and readouts, a rolled loop's body counted once; the controller holds at most 6

.. lang-only:: python

   ``max_instructions`` is checked on the schedule as ``max_pulses`` is,
   and appears in ``exceeded`` too.

The compiler checks ``max_program_duration`` while scheduling. A longer
program produces a diagnostic with its length.

Many rounds
-----------

A controller that runs a kept loop can store each copy of its body once.
Ten and 100 rounds keep the same number of instructions. Twenty rounds
written out exceed three limits.

.. lang-only:: python

   Python keeps loops of more than eight rounds by default.
   ``unroll_threshold`` sets how many rounds are written out.

.. lang-only:: rust

   Record a counted loop with ``KernelBuilder::repeat`` or record each
   round in the builder. Count stored instructions from the bodies in the
   structured export. The native pulse limit check counts pulse executions,
   so this example uses it for the 20 written-out rounds.

.. code-block:: python

   for rounds in (10, 100):
       kept = compiled.lower(rounds, ancilla, *data)
       print(
           rounds,
           "rounds kept in a loop:",
           instructions(kept),
           "instructions held",
       )

   from cudaq_pulse.controller import ControllerLimitError

   written_out = pulse.compile(
       rounds_of, quantum_system=system, unroll_threshold=1000
   )
   try:
       written_out.lower(20, ancilla, *data)
   except ControllerLimitError as error:
       for violation in error.violations:
           print(violation.split("; the")[0])

.. rust-code:: tutorials/controller_headroom.rs
   :region: many_rounds

.. code-block:: text
   :class: output

   10 rounds kept in a loop: 52 instructions held
   100 rounds kept in a loop: 52 instructions held
   160 drives and readouts, a rolled loop's body counted once
   520 instructions, a rolled loop's body counted once
   5 drives play at once from cycle 32400

.. rust-output::

   10 rounds kept in a loop: 52 instructions held
   100 rounds kept in a loop: 52 instructions held
   160 drives and readouts; the controller plays at most 64
   520 instructions of 400
   5 drives play at once from cycle 32400

A kept loop leaves ``max_program_duration`` as the limit on rounds. One
round of the loop lasts its period, so the most rounds are the longest
program over the period:

.. code-block:: python

   period = summary(
       compiled.lower(10, ancilla, *data)
   )["loops"][0]["period_cycles"]
   most_cycles = float(longest) * system.clock_ghz
   most = int(most_cycles // period)
   print(f"a round is {period} cycles; at most {most} rounds")

   print(
       summary(compiled.lower(most, ancilla, *data))["duration_cycles"],
       "cycles",
   )
   try:
       compiled.lower(most + 1, ancilla, *data)
   except pulse.CompilationError as error:
       print(str(error).split(" (")[0])

.. rust-code:: tutorials/controller_headroom.rs
   :region: duration

.. code-block:: text
   :class: output

   a round is 1624 cycles; at most 123 rounds
   199752 cycles
   kernel 'rounds_of' lasts 201376 cycles, more than controllers[0]'s max_program_duration of 100000 ns

What the backend receives
-------------------------

.. lang-only:: python

   ``program.export_to_controller()`` writes every execution of every
   operation in format ``/1``. ``version=2`` keeps loops rolled and lists
   each waveform once. Measure both as JSON.

.. lang-only:: rust

   ``Scheduled::export_v2`` returns the structured format as canonical JSON
   bytes. Measure those bytes for the same round counts.

.. code-block:: python

   import json

   plain = pulse.quantum_system("transmon_surface17").replace(
       control_system=pulse.ControlSystem(
           controllers=[pulse.Controller(feedback_latency_cycles=200)]
       )
   )
   plain_handles = [plain.qudit(names[q.index]) for q in data]
   unlimited = pulse.compile(rounds_of, quantum_system=plain)

   sizes = {}
   for rounds in (1, 10, 100, 1000):
       many = unlimited.lower(rounds, plain.qudit("Z2"), *plain_handles)
       flat = len(json.dumps(many.export_to_controller()))
       structured = len(json.dumps(many.export_to_controller(version=2)))
       sizes[rounds] = (flat, structured)
       print(
           f"{rounds:>4} rounds: /1 {flat:>9,} bytes, "
           f"/2 {structured:>6,} bytes"
       )

.. rust-code:: tutorials/controller_headroom.rs
   :region: export

.. code-block:: text
   :class: output

      1 rounds: /1     8,001 bytes, /2  5,521 bytes
     10 rounds: /1    67,991 bytes, /2  9,110 bytes
    100 rounds: /1   677,320 bytes, /2  9,138 bytes
   1000 rounds: /1 6,866,291 bytes, /2  9,166 bytes

.. rust-output::

      1 rounds: /2 4994 bytes
     10 rounds: /2 8221 bytes
    100 rounds: /2 8249 bytes
   1000 rounds: /2 8277 bytes

.. themed-figure:: ../../../tutorials/figures/headroom_export.svg
   :alt: The size of the program a backend receives, as JSON, against the number of rounds, on log axes. The flat form /1 grows from 8,001 bytes at 1 round to 6,866,291 at 1,000, about 6.9 kB a round; the structured form /2 stays between 9,110 and 9,166 bytes from 10 rounds on.
   :width: 100%

   Export sizes as measured with Python's JSON formatting.

The structured export grows by just 56 bytes from ten to 1,000 rounds.
The kept body remains the same size throughout the sweep. The flat form
stores each execution and grows by about 6.9 kB per round.

Where to go next
----------------

- :doc:`../../../tutorials/control_electronics` describes a control system
  field by field and lowers a program to sequencer instructions.
- :doc:`../../../tutorials/isa_limits` shows what the compiler does about
  six controller limits, so a small instruction set is enough.
- :doc:`control_systems` puts five control systems under the same chip.
- "Summarize a schedule" in :doc:`../../../user_guide/scheduling` describes
  every key of a summary and of ``exceeded``; :doc:`../../../performance`
  measures the export at up to 100,000 rounds.
