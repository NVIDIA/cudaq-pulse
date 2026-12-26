..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

What a Program Takes: Reading a Schedule's Resources
====================================================

.. meta::
   :description: Read what a compiled pulse program takes before it runs: its length, pulse count, line occupancy and parallel drives, for one round of a parity check.

A compiled program already says what it takes, before it runs on a QPU or
in a simulator: how long it lasts, how many pulses it holds, how busy each
line is and how many drives run at once. This tutorial reads those
numbers from one round of a parity check, with ``summary()``, and sees how
they change under a limit on drives at once and over many rounds.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The code runs on the shipped quantum system ``transmon_surface17``:
      the round measures the Z check of its ancilla Z2 on four data
      qubits. :doc:`../targets/transmons/target` describes the target.

      All the code of this tab is also one Python script,
      :download:`schedule_resources-transmons.py <scripts/schedule_resources-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code runs on a quantum system built in Python with
      ``OscillatorModel``: a storage mode and a transmon ancilla that reads
      its photon-number parity. The target is in development:
      :doc:`../targets/cat_qubits/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`schedule_resources-cat-qubits.py <scripts/schedule_resources-cat-qubits.py>`.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The code runs on a quantum system built in Python with
      ``NeutralAtomModel``: two atoms at sites 3 µm apart, close enough for the
      blockade, each read out by fluorescence imaging. The target is in
      development: :doc:`../targets/neutral_atoms/target` says what of it runs
      today.

      All the code of this tab is also one Python script,
      :download:`schedule_resources-neutral-atoms.py <scripts/schedule_resources-neutral-atoms.py>`.

.. lang-only:: rust

   The :download:`complete Rust example <../rust/tutorials/schedule_resources.rs>`
   records repeated rounds with ``LoopMode::Recorded``. It reads timings
   from ``Scheduled`` and waveform and line data from a
   controller /2 export. It counts each distinct waveform shape and
   length once per line.

What you'll learn:

- how long a program lasts and how many pulses it holds, before it runs;
- how busy and how idle each line is, with its tones and waveform samples;
- how many drives run at once, and what a limit on them costs;
- why a program of ten thousand rounds is as quick to read as one of ten.

Nothing on this page simulates: every number comes from the compiled
schedule.

A round to size
---------------

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The round turns Z2 to the X basis, waits out a CZ with each of its
      four data qubits, turns it back, echoes the data qubits and reads Z2
      out, then flips Z2 back if it read 1. On the built-in system a CZ
      holds its duration in the schedule and no pulse performs it, so the
      kernel waits for it on both qudits:

      .. code-block:: python

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS
         from cudaq_pulse.summary import summary

         system = pulse.quantum_system("transmon_surface17")
         names = {q.index: q.label for q in system.physical_qudits.values()}
         ancilla = system.qudit("Z2")
         data = [
             system.qudit(names[d])
             for layer in CZ_LAYERS
             for a, d in layer
             if a == ancilla.index
         ]
         cz_ns = max(
             c.get_calibration(pulse.gates.CZ).duration_ns
             for c in system.couplings
         )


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


         print([names[q.index] for q in data])  # ['D5', 'D8', 'D4', 'D7']

      .. rust-code:: tutorials/schedule_resources.rs
         :region: transmon_kernel

      .. code-block:: text
         :class: output

         ['D5', 'D8', 'D4', 'D7']

      .. rust-output::

         ["D5", "D8", "D4", "D7"]

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The shipped two-cat system ``cat_chain:2``: the storage ``C0`` and
      the ancilla ``A01`` between the two cats, which each storage shifts
      by 1 MHz per photon. The round displaces the storage while the
      ancilla takes its first quarter turn, waits for the storage's
      photon-number parity to turn the ancilla, turns it again and reads
      the ancilla out, then flips the ancilla back if it read 1:

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.summary import summary

         system = pulse.quantum_system("cat_chain:2")
         names = {q.index: q.label for q in system.physical_qudits.values()}
         storage, ancilla = system.qudit("C0"), system.qudit("A01")
         quarter_ns, wait_ns = 20.0, 480.0
         # A quarter turn of the ancilla: amplitude times scale times time.
         ancilla_drive = system.physical_qudits[ancilla.index].drive
         assert ancilla_drive is not None
         assert ancilla_drive.amplitude_scale_rad_per_ns is not None
         scale: float = ancilla_drive.amplitude_scale_rad_per_ns


         @pulse.kernel
         def check(mode, aux):
             s = get_drive_line(mode)
             d = get_drive_line(aux)
             r = get_readout_line(aux)
             rate = (math.pi / 2) / quarter_ns / scale
             quarter = square(quarter_ns * pulse.ns, rate)

             drive(s, square(40 * pulse.ns, 0.05))
             drive(d, quarter)
             sync(s, d)
             wait(d, wait_ns * pulse.ns)
             drive(d, quarter)

             sync(s, d, r)
             odd = readout(r, square(200 * pulse.ns, 0.05))
             sync(d, r)
             if odd:
                 drive(d, square(2 * quarter_ns * pulse.ns, rate))

      .. rust-code:: tutorials/schedule_resources.rs
         :region: cat_kernel

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Two atoms, each with a ground level 0 and a Rydberg level 1. The round
      drives both at once for 250 ns, then images both. The numbers are
      illustrative, not those of a device:

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
         from cudaq_pulse.quantum_systems.neutral_atom import (
             FluorescenceReadout,
             NeutralAtomModel,
         )
         from cudaq_pulse.summary import summary

         system = pulse.quantum_system(
             name="atom-pair",
             qudits={
                 k: PhysicalQudit(
                     k,
                     None,
                     t1_us=150.0,
                     t2_star_us=4.0,
                     label=f"A{k + 1}",
                     drive=Drive(
                         amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
                     ),
                     readout=FluorescenceReadout(
                         error_1to0=0.02, error_0to1=0.01
                     ),
                     site=k,
                 )
                 for k in range(2)
             },
             sites=[(0.0, 0.0), (3.0, 0.0)],
             model=NeutralAtomModel(c6_hz_um6=862.69e9),
             clock_ghz=1.0,
         )
         names = {q.index: q.label for q in system.physical_qudits.values()}


         @pulse.kernel
         def check(a, b):
             da, db = get_drive_line(a), get_drive_line(b)
             ra, rb = get_readout_line(a), get_readout_line(b)

             drive(da, square(250 * pulse.ns, 1.0))
             drive(db, square(250 * pulse.ns, 1.0))
             sync(da, db, ra, rb)
             readout(ra, square(10 * pulse.us, 0.1))
             readout(rb, square(10 * pulse.us, 0.1))
             sync(da, db, ra, rb)

      .. rust-code:: tutorials/schedule_resources.rs
         :region: atom_kernel

Its length and its pulses
-------------------------

Lower the kernel for its qudits. ``program.duration`` is how long the
schedule lasts, and ``program.schedule`` lists every timed operation.
``summary(program)`` gives the rest as plain data: a ``dict`` of numbers
and, per resource, a tuple of small dicts.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         program = check.lower(ancilla, *data)
         row = summary(program)

         print(
             f"{float(program.duration):g} ns, "
             f"{len(program.schedule)} operations"
         )
         print(row["duration_cycles"], "cycles at", row["clock_ghz"], "GHz")
         print(row["pulses"], "pulses on", len(row["lines"]), "lines")

      .. rust-code:: tutorials/schedule_resources.rs
         :region: transmon_length

      .. code-block:: text
         :class: output

         712 ns, 16 operations
         1424 cycles at 2.0 GHz
         8 pulses on 6 lines

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         program = check.lower(storage, ancilla)
         row = summary(program)

         print(
             f"{float(program.duration):g} ns, "
             f"{len(program.schedule)} operations"
         )
         print(row["duration_cycles"], "cycles at", row["clock_ghz"], "GHz")
         print(row["pulses"], "pulses on", len(row["lines"]), "lines")

      .. rust-code:: tutorials/schedule_resources.rs
         :region: cat_length

      .. code-block:: text
         :class: output

         780 ns, 6 operations
         780 cycles at 1.0 GHz
         5 pulses on 3 lines

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         program = check.lower(*system.qudits)
         row = summary(program)

         print(
             f"{float(program.duration):g} ns, "
             f"{len(program.schedule)} operations"
         )
         print(row["duration_cycles"], "cycles at", row["clock_ghz"], "GHz")
         print(row["pulses"], "pulses on", len(row["lines"]), "lines")

      .. rust-code:: tutorials/schedule_resources.rs
         :region: atom_length

      .. code-block:: text
         :class: output

         10250 ns, 4 operations
         10250 cycles at 1.0 GHz
         4 pulses on 4 lines

Times in a summary are clock cycles of the program (its keys end in
``_cycles``), and ``clock_ghz`` is there once, so ``cycles / clock_ghz`` is
nanoseconds. The operations count the waits; the pulses count only the
drives and the readouts. A branch counts as its busier arm, so the flip
after a readout of 1 is one of the pulses.

What each line does
-------------------

``row["lines"]`` has one entry per control line, ordered by qudit and role:
its pulses, the cycles it is busy and idle, its distinct tones, and the
samples of its distinct waveforms, which is what the line's waveform memory
would hold.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         for line in row["lines"]:
             who = f"{names[line['qudit']]} {line['role']}"
             print(
                 f"{who:11} {line['pulses']} pulses, "
                 f"busy {line['busy_cycles']:3}, "
                 f"idle {line['idle_cycles']:4}, {line['tones']} tone, "
                 f"{line['waveform_samples']} samples"
             )

      .. rust-code:: tutorials/schedule_resources.rs
         :region: transmon_lines

      .. code-block:: text
         :class: output

         D4 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
         D5 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
         D7 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
         D8 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
         Z2 drive    3 pulses, busy 240, idle 1184, 1 tone, 80 samples
         Z2 readout  1 pulses, busy 400, idle 1024, 1 tone, 400 samples

      .. themed-figure:: figures/resources_round.svg
         :alt: Bars for each line of the transmon round on Z2 and its four data qubits, the length of the round, 712 ns: the busy part solid, the idle part hatched. D4 drive busy 40 ns in 1 pulse; D5 drive busy 40 ns in 1 pulse; D7 drive busy 40 ns in 1 pulse; D8 drive busy 40 ns in 1 pulse; Z2 drive busy 120 ns in 3 pulses; Z2 readout busy 200 ns in 1 pulse. Every line is idle for most of the round.
         :width: 100%

         Each line's busy and idle time in one round on Z2, from ``row["lines"]``.

      What to notice:

      - Every line is idle for most of the round. Busy time counts the
        pulses on a line; the waits that hold the CZs are idle time.
      - Waveform samples count each distinct shape once, at any amplitude:
        Z2's two X90 and its X are one 80-sample shape at two amplitudes.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         for line in row["lines"]:
             who = f"{names[line['qudit']]} {line['role']}"
             print(
                 f"{who:15} {line['pulses']} pulses, "
                 f"busy {line['busy_cycles']:3}, "
                 f"idle {line['idle_cycles']:4}, {line['tones']} tone, "
                 f"{line['waveform_samples']} samples"
             )

      .. rust-code:: tutorials/schedule_resources.rs
         :region: cat_lines

      .. code-block:: text
         :class: output

         C0 drive        1 pulses, busy  40, idle  740, 1 tone, 40 samples
         A01 drive       3 pulses, busy  80, idle  700, 1 tone, 60 samples
         A01 readout     1 pulses, busy 200, idle  580, 1 tone, 200 samples

      .. themed-figure:: figures/resources_parity.svg
         :alt: Bars for each line of the cat-qubit parity round, the length of the round, 780 ns: the busy part solid, the idle part hatched. C0 drive busy 40 ns in 1 pulse; A01 drive busy 80 ns in 3 pulses; A01 readout busy 200 ns in 1 pulse. Every line is idle for most of the round.
         :width: 100%

         Each line's busy and idle time in one parity round, from ``row["lines"]``.

      What to notice:

      - Every line is idle for most of the round. Busy time counts the
        pulses on a line; the wait in which the storage's parity turns the
        ancilla is idle time.
      - Waveform samples count each distinct shape once, at any amplitude:
        the ancilla's two quarter turns share a 20-sample shape, and its
        flip is another of 40.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         for line in row["lines"]:
             who = f"{names[line['qudit']]} {line['role']}"
             print(
                 f"{who:11} {line['pulses']} pulses, "
                 f"busy {line['busy_cycles']:5}, "
                 f"idle {line['idle_cycles']:5}, {line['tones']} tone, "
                 f"{line['waveform_samples']} samples"
             )

      .. rust-code:: tutorials/schedule_resources.rs
         :region: atom_lines

      .. code-block:: text
         :class: output

         A1 drive    1 pulses, busy   250, idle 10000, 1 tone, 250 samples
         A1 readout  1 pulses, busy 10000, idle   250, 1 tone, 10000 samples
         A2 drive    1 pulses, busy   250, idle 10000, 1 tone, 250 samples
         A2 readout  1 pulses, busy 10000, idle   250, 1 tone, 10000 samples

      .. themed-figure:: figures/resources_atoms.svg
         :alt: Bars for each line of the neutral-atom round on two atoms, the length of the round, 10250 ns: the busy part solid, the idle part hatched. A1 drive busy 250 ns in 1 pulse; A1 readout busy 10000 ns in 1 pulse; A2 drive busy 250 ns in 1 pulse; A2 readout busy 10000 ns in 1 pulse. The imaging lines are busy for almost all of the round; the drive lines idle for most of it.
         :width: 100%

         Each line's busy and idle time in one round on the two atoms, from ``row["lines"]``.

      What to notice:

      - The imaging lines are busy for almost all of the round: fluorescence
        imaging takes 10 µs, forty times the drive.
      - Waveform samples count each distinct shape once: a readout line holds
        its 10 µs pulse as 10,000 samples at the 1 GHz clock.

How many at once
----------------

``row["lanes"]`` gives the most drives and the most readouts that run at
once (``peak``), against what the control system runs at once (``most``,
``None`` where it states none). Control electronics often run fewer
drives at once than a program asks for. Give the control system a limit,
and schedule with ``"rcp"``, which places a pulse when a lane is free.
Two summaries of one kernel compare with ``==``, so the keys that differ
say what the limit costs:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         lanes = pulse.ControlSystem(max_concurrent_drives=2)
         two_lanes = system.replace(control_system=lanes)
         limited = pulse.compile(check, quantum_system=two_lanes, schedule="rcp")
         handles = [two_lanes.qudit(names[q.index]) for q in data]
         row_two = summary(limited.lower(two_lanes.qudit("Z2"), *handles))

         print(row["lanes"]["drive"], row["duration_cycles"])
         print(row_two["lanes"]["drive"], row_two["duration_cycles"])
         print([key for key in row if row[key] != row_two[key]])

      .. rust-code:: tutorials/schedule_resources.rs
         :region: transmon_limit

      .. code-block:: text
         :class: output

         {'peak': 5, 'most': None} 1424
         {'peak': 2, 'most': 2} 1424
         ['lanes']

      .. rust-output::

         5 drives at once, 1424 cycles
         2 drives at once, 1424 cycles

      .. themed-figure:: figures/resources_at_once.svg
         :alt: The number of drives that run at once over the 712 ns round, as late as possible without a limit and with rcp on two drive lanes. Without a limit, the four data qubits' echoes and Z2's flip run together at the end, 5 at once from 672 ns, after Z2's readout from 472 to 672 ns. With two lanes, each echo starts as soon as its CZ is done, and never more than 2 drives overlap (from 432 ns). Both rounds are 712 ns long.
         :width: 100%

         The drives that run at once in the round, as late as possible and with two drive lanes.

      What to notice: the limit costs no time here. As late as possible,
      the four echoes of the data qubits run at the end of the round,
      together with Z2's flip after a readout of 1: five drives at once.
      ``"rcp"`` starts each echo as soon as its CZ is done instead, so no
      more than two drives ever overlap. Only the lanes differ between the
      two summaries.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         lanes = pulse.ControlSystem(max_concurrent_drives=1)
         one_lane = system.replace(control_system=lanes)
         limited = pulse.compile(check, quantum_system=one_lane, schedule="rcp")
         handles = one_lane.qudit("C0"), one_lane.qudit("A01")
         row_two = summary(limited.lower(*handles))

         print(row["lanes"]["drive"], row["duration_cycles"])
         print(row_two["lanes"]["drive"], row_two["duration_cycles"])
         print([key for key in row if row[key] != row_two[key]])

         for before, after in zip(row["lines"], row_two["lines"]):
             changed = {
                 k: (before[k], after[k])
                 for k in before
                 if before[k] != after[k]
             }
             print(names[before["qudit"]], before["role"], changed)

      .. rust-code:: tutorials/schedule_resources.rs
         :region: cat_limit

      .. code-block:: text
         :class: output

         {'peak': 2, 'most': None} 780
         {'peak': 1, 'most': 1} 800
         ['duration_cycles', 'lanes', 'lines']
         C0 drive {'idle_cycles': (740, 760)}
         A01 drive {'idle_cycles': (700, 720)}
         A01 readout {'idle_cycles': (580, 600)}

      .. rust-output::

         2 drives at once, 780 cycles
         1 drives at once, 800 cycles
         C0 drive        1 pulses, busy  40, idle  760, 1 tone, 40 samples
         A01 drive       3 pulses, busy  80, idle  720, 1 tone, 60 samples
         A01 readout     1 pulses, busy 200, idle  600, 1 tone, 200 samples

      What to notice: with one lane, the ancilla's quarter turn waits for
      the storage's displacement, and the round is 20 cycles (20 ns)
      longer. No line gets a pulse more; every line idles 20 cycles more.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         lanes = pulse.ControlSystem(max_concurrent_drives=1)
         one_lane = system.replace(control_system=lanes)
         limited = pulse.compile(check, quantum_system=one_lane, schedule="rcp")
         row_two = summary(limited.lower(*one_lane.qudits))

         print(row["lanes"]["drive"], row["duration_cycles"])
         print(row_two["lanes"]["drive"], row_two["duration_cycles"])
         print([key for key in row if row[key] != row_two[key]])

      .. rust-code:: tutorials/schedule_resources.rs
         :region: atom_limit

      .. code-block:: text
         :class: output

         {'peak': 2, 'most': None} 10250
         {'peak': 1, 'most': 1} 10500
         ['duration_cycles', 'lanes', 'lines']

      .. rust-output::

         2 drives at once, 10250 cycles
         1 drives at once, 10500 cycles

      What to notice: with one lane, the second atom's drive waits for the
      first, and the round is 250 ns longer. It also changes the program: the
      two atoms are no longer driven at the same time.

Many rounds
-----------

Error correction and repeated measurements run the same round many times.
Put the round in a loop: up to 8 rounds the compiler writes the loop out,
and past that it keeps one loop, which the summary reads once, whatever its
trip count. ``row["loops"]`` lists each kept loop with its period, and the
compile's ``metrics.op_count`` counts the operations the program holds:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         @pulse.kernel
         def rounds_of(rounds: int, ancilla, *data):
             for _ in range(rounds):
                 check(ancilla, *data)


         for rounds in (1, 10, 10_000):
             many = rounds_of.lower(rounds, ancilla, *data)
             found = summary(many)
             periods = [loop["period_cycles"] for loop in found["loops"]]
             us = found["duration_cycles"] / found["clock_ghz"] / 1000
             held = many.metrics.op_count
             print(
                 f"{rounds:>5} rounds: {us:.2f} us, {found['pulses']} pulses, "
                 f"{held} operations held, loop periods {periods}"
             )

      .. rust-code:: tutorials/schedule_resources.rs
         :region: transmon_rounds

      .. code-block:: text
         :class: output

             1 rounds: 0.71 us, 8 pulses, 43 operations held, loop periods []
            10 rounds: 7.12 us, 80 pulses, 45 operations held, loop periods [1424]
         10000 rounds: 7120.00 us, 80000 pulses, 45 operations held, loop periods [1424]

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         @pulse.kernel
         def rounds_of(rounds: int, mode, aux):
             for _ in range(rounds):
                 check(mode, aux)


         for rounds in (1, 10, 10_000):
             many = rounds_of.lower(rounds, storage, ancilla)
             found = summary(many)
             periods = [loop["period_cycles"] for loop in found["loops"]]
             us = found["duration_cycles"] / found["clock_ghz"] / 1000
             held = many.metrics.op_count
             print(
                 f"{rounds:>5} rounds: {us:.2f} us, {found['pulses']} pulses, "
                 f"{held} operations held, loop periods {periods}"
             )

      .. rust-code:: tutorials/schedule_resources.rs
         :region: cat_rounds

      .. code-block:: text
         :class: output

             1 rounds: 0.78 us, 5 pulses, 19 operations held, loop periods []
            10 rounds: 7.62 us, 50 pulses, 21 operations held, loop periods [760]
         10000 rounds: 7600.02 us, 50000 pulses, 21 operations held, loop periods [760]

      A round in the loop is 760 cycles, 20 fewer than one round alone:
      the next round's displacement starts during this round's last flip.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         @pulse.kernel
         def rounds_of(rounds: int, a, b):
             for _ in range(rounds):
                 check(a, b)


         for rounds in (1, 10, 10_000):
             many = rounds_of.lower(rounds, *system.qudits)
             found = summary(many)
             periods = [loop["period_cycles"] for loop in found["loops"]]
             us = found["duration_cycles"] / found["clock_ghz"] / 1000
             held = many.metrics.op_count
             print(
                 f"{rounds:>5} rounds: {us:.2f} us, {found['pulses']} pulses, "
                 f"{held} operations held, loop periods {periods}"
             )

      .. rust-code:: tutorials/schedule_resources.rs
         :region: atom_rounds

      .. code-block:: text
         :class: output

             1 rounds: 10.25 us, 4 pulses, 14 operations held, loop periods []
            10 rounds: 102.50 us, 40 pulses, 16 operations held, loop periods [10250]
         10000 rounds: 102500.00 us, 40000 pulses, 16 operations held, loop periods [10250]

What to notice: the length and the pulses grow with the rounds; the
operations the program holds do not, once the loop is kept. A controller
that runs loops holds the round once, and reading the summary costs the
same at ten thousand rounds as at ten.

Where to go next
----------------

- "Summarize a schedule" in :doc:`../user_guide/scheduling` describes every
  key of a summary, and how a summary reads a schedule its control system
  refuses.
- ``program.exposure`` counts each qudit's driven, read out and idle cycles
  per round, with what the idle time costs at its T1 and T2 star: see
  "Inspecting a compilation" in :doc:`../user_guide/compilation`.
- :doc:`../targets/transmons/tutorials/control_systems` puts five control
  systems under one chip and compares the rounds they give.
- :doc:`../performance` says what compiling, checking and exporting a
  program cost.
