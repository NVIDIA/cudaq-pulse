..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Budgeting a Round's Errors from Coherence and Readout
=====================================================

.. meta::
   :description: Budget a QEC round's errors before it runs: T1 relaxation, T2* dephasing, readout error and pulse time, per qubit and per round, checked by simulation.

A round of error correction loses some of its qubits' state while they
wait: an excited qubit relaxes at its T1, and a superposition dephases at
its T2 star. Its readouts misreport some outcomes, and its pulses take time
in which the qubits decay too. This tutorial reads each of those from the
compiled round, before anything runs, adds them into a budget per qubit and
per round, and checks the idle part against a simulation.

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
      :download:`error_budget-transmons.py <scripts/error_budget-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code runs on a quantum system built in Python with
      ``OscillatorModel``: a storage mode and a transmon ancilla that reads
      its photon-number parity. The target is in development:
      :doc:`../targets/cat_qubits/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`error_budget-cat-qubits.py <scripts/error_budget-cat-qubits.py>`.

What you'll learn:

- what each qubit's idle time in a round costs at its T1 and T2 star;
- how a readout's assignment errors and a bound for the time in pulses
  join the idle error in one budget;
- what a slower control system and many rounds do to the budget;
- how the idle error compares with a simulation of the same wait.

The round and its idle time
---------------------------

``program.exposure`` reads, per qudit, the cycles of the round in which
it is driven, read out and idle, and what the idle time costs: ``decay``,
the probability ``1 - exp(-t / T1)`` that an excited qudit relaxes, and
``dephasing``, the probability of a phase flip from pure dephasing.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The round runs on a controller with 100 ns of feedback latency, the
      time from the end of Z2's readout to the flip that depends on it:

      .. code-block:: python

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS


         def qpu(feedback_ns):
             """transmon_surface17 under a controller with this much feedback
             latency."""
             controller = pulse.Controller(
                 feedback_latency_cycles=round(2 * feedback_ns)
             )
             control_system = pulse.ControlSystem(controllers=[controller])
             return pulse.quantum_system("transmon_surface17").replace(
                 control_system=control_system
             )


         system = qpu(100)
         names = {q.index: q.label for q in system.physical_qudits.values()}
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


         def round_on(system):
             """The round, lowered for Z2 and its data qubits on *system*."""
             ancilla = system.qudit("Z2")
             data = [
                 system.qudit(names[d])
                 for layer in CZ_LAYERS
                 for a, d in layer
                 if a == ancilla.index
             ]
             return check.lower(ancilla, *data)


         program = round_on(system)
         print(program.exposure)

      .. rust-code:: tutorials/error_budget.rs
         :region: transmon_round

      .. code-block:: text
         :class: output

         qudit  loop  rounds  cycles  drive  readout  idle  idle %  exact     decay  dephasing
             3     -       1    1624     80        0  1544    95.1    yes  1.29e-02   1.94e-03
             4     -       1    1624     80        0  1544    95.1    yes  2.37e-02   2.37e-03
             6     -       1    1624     80        0  1544    95.1    yes  2.12e-02   0.00e+00
             7     -       1    1624     80        0  1544    95.1    yes  2.31e-02   3.48e-03
            14     -       1    1624    160      400  1064    65.5     no  1.24e-02   4.90e-03

      .. rust-output::

         round: 1624 cycles
         qudit  drive  readout  idle  exact
         D4        80        0  1544    yes
         D5        80        0  1544    yes
         D7        80        0  1544    yes
         D8        80        0  1544    yes
         Z2       160      400  1064    no

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      Take the storage ``C0`` of the shipped two-cat system and the
      ancilla ``A01`` that reads its parity. The storage loses one photon
      at a time at its ``t1_us``, and the ancilla relaxes at its own. The
      system's values are illustrative, of the order the public literature
      reports, not those of a device:

      .. code-block:: python

         import math

         import cudaq_pulse as pulse

         system = pulse.quantum_system("cat_chain:2")
         names = {q.index: q.label for q in system.physical_qudits.values()}
         storage, ancilla = system.qudit("C0"), system.qudit("A01")
         for qudit in (storage, ancilla):
             q = system.physical_qudits[qudit.index]
             print(f"{q.label}: T1 {q.t1_us:g} us, T2* {q.t2_star_us:g} us")
         quarter_ns, wait_ns = 20.0, 480.0
         # A quarter turn of the ancilla: amplitude times scale times time.
         scale = system.drive_amplitude_scale(ancilla.index)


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


         program = check.lower(storage, ancilla)
         print(program.exposure)

      .. rust-code:: tutorials/error_budget.rs
         :region: cat_round

      .. code-block:: text
         :class: output

         C0: T1 100 us, T2* 150 us
         A01: T1 50 us, T2* 30 us
         qudit  loop  rounds  cycles  drive  readout  idle  idle %  exact     decay  dephasing
             0     -       1     780     40        0   740    94.9    yes  7.37e-03   6.16e-04
             4     -       1     780     40      200   540    69.2     no  1.07e-02   6.26e-03

      .. rust-output::

         C0: T1 100 us, T2* 150 us
         A01: T1 50 us, T2* 30 us
         round: 780 cycles
         qudit  drive  readout  idle  exact
         C0        40        0   740    yes
         A01       40      200   540    no

.. lang-only:: rust

   The Rust code reads pulse intervals and the conditional reset from the
   typed controller program for each single round. Its idle bound uses the
   full round length and counts the pulses in the arm without the reset.

What to notice: the rows say ``exact: no`` where a branch keeps the qudit
busy for different lengths; ``exposure`` then counts the less busy arm, so
the idle time it reports is the most the qudit idles.

A budget per qubit
------------------

The idle error is one part. Two more come from the same program and the
system's description:

- **Readout.** A readout reports the wrong level with the probabilities of
  its ``DispersiveReadout``'s ``confusion``: ``confusion[k][r]`` is the
  chance that level ``k`` is reported ``r``.
- **Time in pulses.** ``exposure`` leaves out what a pulse costs. A bound,
  labelled as one: treat the qudit as excited and idle for all of its
  driven and read-out cycles too, ``1 - exp(-t / T1)`` of them. The true
  cost of a pulse depends on its shape and the state it drives, which only
  a simulation says.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         import math


         def budget(program, system):
             """Per qudit: idle decay, idle dephasing, the pulse-time bound and
             readout error."""
             clock_ghz = system.clock_ghz
             rows = {}
             for row in program.exposure:
                 qudit = system.physical_qudits[row.qudit]
                 busy_us = (
                     (row.drive_cycles + row.readout_cycles) / clock_ghz / 1000
                 )
                 pulses = -math.expm1(-busy_us / qudit.t1_us)
                 reads = 0.0
                 confusion = getattr(qudit.readout, "confusion", None)
                 if row.readout_cycles and confusion is not None:
                     reads = max(1 - confusion[0][0], 1 - confusion[1][1])
                 rows[qudit.label] = (row.decay, row.dephasing, pulses, reads)
             return rows


         rows = budget(program, system)
         print(
             f"{'qudit':5} {'decay':>9} {'dephase':>9} "
             f"{'pulses':>9} {'readout':>9} {'sum':>9}"
         )
         for label, parts in rows.items():
             print(
                 f"{label:5}"
                 + "".join(f" {part:9.2e}" for part in parts)
                 + f" {sum(parts):9.2e}"
             )

      .. rust-code:: tutorials/error_budget.rs
         :region: transmon_budget

      .. code-block:: text
         :class: output

         qudit     decay   dephase    pulses   readout       sum
         D4     1.29e-02  1.94e-03  6.74e-04  0.00e+00  1.55e-02
         D5     2.37e-02  2.37e-03  1.24e-03  0.00e+00  2.73e-02
         D7     2.12e-02  0.00e+00  1.11e-03  0.00e+00  2.23e-02
         D8     2.31e-02  3.48e-03  1.21e-03  0.00e+00  2.77e-02
         Z2     1.24e-02  4.90e-03  6.54e-03  1.32e-03  2.51e-02

      .. rust-output::

         qudit     decay   dephase    pulses   readout       sum
         D4      1.29e-2   1.94e-3   6.74e-4    0.00e0   1.55e-2
         D5      2.37e-2   2.37e-3   1.24e-3    0.00e0   2.73e-2
         D7      2.12e-2    0.00e0   1.11e-3    0.00e0   2.23e-2
         D8      2.31e-2   3.48e-3   1.21e-3    0.00e0   2.77e-2
         Z2      1.24e-2   4.90e-3   6.54e-3   1.32e-3   2.51e-2

      .. themed-figure:: figures/error_budget_round.svg
         :alt: One bar per qudit of the transmon round, its error a round split into its parts: D4: idle decay 1.29%, idle dephasing 0.19%, pulse time, a bound 0.07%, readout 0.00%, 1.55% in all; D5: idle decay 2.37%, idle dephasing 0.24%, pulse time, a bound 0.12%, readout 0.00%, 2.73% in all; D7: idle decay 2.12%, idle dephasing 0.00%, pulse time, a bound 0.11%, readout 0.00%, 2.23% in all; D8: idle decay 2.31%, idle dephasing 0.35%, pulse time, a bound 0.12%, readout 0.00%, 2.77% in all; Z2: idle decay 1.24%, idle dephasing 0.49%, pulse time, a bound 0.65%, readout 0.13%, 2.51% in all.
         :width: 100%

         Each qudit's error a round, from ``budget``: idle decay and dephasing, the pulse-time bound and readout.

      What to notice: each data qubit's budget is idle time, 1.5 to
      2.8 % a round. Z2 is busy longest, so its pulse-time bound is the
      largest, and its readout error is small next to its idle error.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         def budget(program, system):
             """Per qudit: idle decay, idle dephasing, the pulse-time bound and
             readout error."""
             clock_ghz = system.clock_ghz
             rows = {}
             for row in program.exposure:
                 qudit = system.physical_qudits[row.qudit]
                 busy_us = (
                     (row.drive_cycles + row.readout_cycles) / clock_ghz / 1000
                 )
                 pulses = -math.expm1(-busy_us / qudit.t1_us)
                 reads = 0.0
                 confusion = getattr(qudit.readout, "confusion", None)
                 if row.readout_cycles and confusion is not None:
                     reads = max(1 - confusion[0][0], 1 - confusion[1][1])
                 rows[qudit.label] = (row.decay, row.dephasing, pulses, reads)
             return rows


         rows = budget(program, system)
         print(
             f"{'qudit':7} {'decay':>9} {'dephase':>9} "
             f"{'pulses':>9} {'readout':>9} {'sum':>9}"
         )
         for label, parts in rows.items():
             print(
                 f"{label:7}"
                 + "".join(f" {part:9.2e}" for part in parts)
                 + f" {sum(parts):9.2e}"
             )
         print(f"A01 / C0: {sum(rows['A01']) / sum(rows['C0']):.1f}")

      .. rust-code:: tutorials/error_budget.rs
         :region: cat_budget

      .. code-block:: text
         :class: output

         qudit       decay   dephase    pulses   readout       sum
         C0       7.37e-03  6.16e-04  4.00e-04  0.00e+00  8.39e-03
         A01      1.07e-02  6.26e-03  4.79e-03  2.00e-02  4.18e-02
         A01 / C0: 5.0

      .. rust-output::

         qudit     decay   dephase    pulses   readout       sum
         C0      7.37e-3   6.16e-4   4.00e-4    0.00e0   8.39e-3
         A01     1.07e-2   6.26e-3   4.79e-3   2.00e-2   4.18e-2
         A01 / C0: 5.0

      For the storage, ``decay`` is the probability that one photon is
      lost. A state of mean photon number ``n`` loses one about ``n`` times
      as often, and a lost photon flips the cat's parity: the storage's
      budget grows with the cat's size.

      .. themed-figure:: figures/error_budget_parity.svg
         :alt: One bar per qudit of the cat-qubit parity round, its error a round split into its parts: C0: idle decay 0.74%, idle dephasing 0.06%, pulse time, a bound 0.04%, readout 0.00%, 0.84% in all; A01: idle decay 1.07%, idle dephasing 0.63%, pulse time, a bound 0.48%, readout 2.00%, 4.18% in all.
         :width: 100%

         The storage's and the ancilla's error a round, from ``budget``.

      What to notice: the ancilla's budget is about five times the
      storage's, and its largest part is the readout: the larger of the
      two readout errors the system states for the ancilla. The storage is
      not read out, so its readout column is 0.

A slower control system
-----------------------

A control system with more feedback latency makes the round longer, and
every qudit waits longer in it:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         for feedback_ns in (100, 400):
             slower = qpu(feedback_ns)
             longer = round_on(slower)
             data_rows = [
                 r for r in longer.exposure if names[r.qudit].startswith("D")
             ]
             mean = sum(r.decay for r in data_rows) / len(data_rows)
             print(
                 f"{feedback_ns} ns of feedback: {float(longer.duration):g} ns, "
                 f"mean data decay {mean:.2e}"
             )

      .. rust-code:: tutorials/error_budget.rs
         :region: transmon_feedback

      .. code-block:: text
         :class: output

         100 ns of feedback: 812 ns, mean data decay 2.02e-02
         400 ns of feedback: 1112 ns, mean data decay 2.80e-02

      .. rust-output::

         100 ns of feedback: 812 ns, mean data decay 2.02e-2
         400 ns of feedback: 1112 ns, mean data decay 2.80e-2

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         for feedback_ns in (100, 400):
             controller = pulse.Controller(
                 feedback_latency_cycles=round(feedback_ns * system.clock_ghz)
             )
             slower = system.replace(
                 control_system=pulse.ControlSystem(controllers=[controller])
             )
             longer = check.lower(slower.qudit("C0"), slower.qudit("A01"))
             mode = next(r for r in longer.exposure if names[r.qudit] == "C0")
             print(
                 f"{feedback_ns} ns of feedback: {float(longer.duration):g} ns, "
                 f"storage decay {mode.decay:.2e}"
             )

      .. rust-code:: tutorials/error_budget.rs
         :region: cat_feedback

      .. code-block:: text
         :class: output

         100 ns of feedback: 880 ns, storage decay 8.36e-03
         400 ns of feedback: 1180 ns, storage decay 1.13e-02

      .. rust-output::

         100 ns of feedback: 880 ns, storage decay 8.36e-3
         400 ns of feedback: 1180 ns, storage decay 1.13e-2

Many rounds
-----------

In a kept loop, ``exposure`` gives one row per loop, with its ``rounds``
and the figures of one round. The per-round budget is the number to keep:
over ``N`` rounds, the chance that a qudit decays at least once is
``1 - (1 - p) ** N``, which nears 1 for any ``p`` given rounds enough.

.. lang-only:: rust

   These examples use the controller export's retained loops to find the
   period and trip count. The helper totals the selected carrier's pulse
   intervals in a round and separately accounts for time outside the loop.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         @pulse.kernel
         def rounds_of(rounds: int, ancilla, *data):
             for _ in range(rounds):
                 check(ancilla, *data)


         z2 = system.qudit("Z2")
         data = [
             system.qudit(names[d])
             for layer in CZ_LAYERS
             for a, d in layer
             if a == z2.index
         ]
         many = rounds_of.lower(100, z2, *data)
         for row in many.exposure:
             if names[row.qudit] == "D5":
                 at_least_once = 1 - (1 - row.decay) ** row.rounds
                 print(
                     f"D5, loop {row.loop}: {row.rounds} rounds, "
                     f"{row.decay:.2e} a round, "
                     f"{at_least_once:.2f} at least once"
                 )

      .. rust-code:: tutorials/error_budget.rs
         :region: transmon_many

      .. code-block:: text
         :class: output

         D5, loop None: 1 rounds, 2.37e-02 a round, 0.02 at least once
         D5, loop 0: 99 rounds, 2.37e-02 a round, 0.91 at least once

      .. rust-output::

         D5, loop None: 1 rounds, 2.37e-2 a round, 0.02 at least once
         D5, loop 0: 99 rounds, 2.37e-2 a round, 0.91 at least once

      The compiler keeps 99 rounds in the loop and writes one out beside
      it; both rows have the same per-round figures.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         @pulse.kernel
         def rounds_of(rounds: int, mode, aux):
             for _ in range(rounds):
                 check(mode, aux)


         many = rounds_of.lower(100, storage, ancilla)
         for row in many.exposure:
             if names[row.qudit] == "C0":
                 at_least_once = 1 - (1 - row.decay) ** row.rounds
                 print(
                     f"C0, loop {row.loop}: {row.rounds} rounds of "
                     f"{row.cycles / system.clock_ghz:g} ns, "
                     f"{row.decay:.2e} a round, "
                     f"{at_least_once:.2f} at least once"
                 )

      .. rust-code:: tutorials/error_budget.rs
         :region: cat_many

      .. code-block:: text
         :class: output

         C0, loop None: 1 rounds of 20 ns, 2.00e-04 a round, 0.00 at least once
         C0, loop 0: 100 rounds of 760 ns, 7.17e-03 a round, 0.51 at least once

      .. rust-output::

         C0, loop None: 1 rounds of 20 ns, 2.00e-4 a round, 0.00 at least once
         C0, loop 0: 100 rounds of 760 ns, 7.17e-3 a round, 0.51 at least once

      All 100 rounds are in the loop. The row outside it is the 20 ns the
      last round runs on past the loop's period.

``exposure`` reads the loop once, however many rounds it holds.

Check the idle error against a simulation
-----------------------------------------

``exposure`` computes the idle error from the coherence times alone. A
simulation of the same wait gives it from the model's evolution. Hold a
qudit in its excited level for the round's idle time, with a kernel whose
wait a float sets, and compare:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The model relaxes a qudit toward its thermal mixture, down at
      ``(1 - p) / T1`` and up at ``p / T1`` for its thermal population
      ``p``, while ``decay`` counts every way out of level 1 at ``1 / T1``.
      So at two levels the simulation's ``P(0)`` is ``(1 - p)`` times the
      decay:

      .. code-block:: python

         d5 = system.qudit("D5")
         idle_cycles = next(
             r.idle_cycles for r in program.exposure if names[r.qudit] == "D5"
         )
         idle_ns = idle_cycles / system.clock_ghz


         @pulse.kernel
         def hold(qudit, wait_ns: float):
             wait(get_drive_line(qudit), wait_ns * pulse.ns)


         held = hold.lower(d5, idle_ns)
         decay = held.exposure[0].decay
         thermal = system.physical_qudits[d5.index].thermal_population
         relaxed = pulse.simulate(
             held, initial_state=[0.0, 1.0], levels=2
         ).level_population(0)
         print(
             f"idle {idle_ns:g} ns: decay {decay:.4e}, "
             f"(1 - p) x decay {(1 - thermal) * decay:.4e}"
         )
         print(f"simulated P(0): {relaxed:.4e}")

      .. rust-code:: tutorials/error_budget.rs
         :region: transmon_idle

      .. code-block:: text
         :class: output

         idle 772 ns: decay 2.3690e-02, (1 - p) x decay 2.3050e-02
         simulated P(0): 2.3050e-02

      .. rust-output::

         idle 772 ns: decay 2.3690e-2, (1 - p) x decay 2.3050e-2
         simulated P(0): 2.3050e-2

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      For the storage, start from a coherent state of mean photon number 4
      and compare the photons lost with ``n`` times ``exposure``'s decay:

      .. code-block:: python

         import numpy as np

         idle_cycles = next(
             r.idle_cycles
             for r in program.exposure
             if names[r.qudit] == "C0"
         )
         idle_ns = idle_cycles / system.clock_ghz


         @pulse.kernel
         def hold(mode, wait_ns: float):
             wait(get_drive_line(mode), wait_ns * pulse.ns)


         beta, levels = 2.0, 20
         amplitudes = np.array(
             [beta**k / math.sqrt(math.factorial(k)) for k in range(levels)]
         )
         start = amplitudes / np.linalg.norm(amplitudes)
         number = np.diag(np.arange(levels, dtype=float))

         held = hold.lower(storage, idle_ns)
         rho = pulse.simulate(held, initial_state=start).density_matrix
         lost = beta**2 - float(np.real(np.trace(rho @ number)))
         print(
             f"idle {idle_ns:g} ns: "
             f"n x exposure {beta**2 * held.exposure[0].decay:.4e}, "
             f"simulated {lost:.4e}"
         )

      .. rust-code:: tutorials/error_budget.rs
         :region: cat_idle

      .. code-block:: text
         :class: output

         idle 740 ns: n x exposure 2.9491e-02, simulated 2.9491e-02

      .. rust-output::

         idle 740 ns: n x exposure 2.9491e-2, simulated 2.9491e-2

What to notice: the idle error ``exposure`` computes is what the model
evolves. ``exposure`` reads a wait a float sets at the call's own length,
so the kernel gives the idle error of the time it waits.

Where to go next
----------------

- :doc:`../targets/transmons/tutorials/coherence` measures T1, Ramsey
  fringes and an echo on a simulated qubit: the times this budget reads.
- :doc:`../targets/transmons/tutorials/idle_replacement` fills a qudit's
  idle window with echo pulses during a neighbour's readout.
- :doc:`../targets/transmons/tutorials/control_systems` compares the
  rounds of five control systems.
- "Inspecting a compilation" in :doc:`../user_guide/compilation` describes
  every field of ``exposure``.
