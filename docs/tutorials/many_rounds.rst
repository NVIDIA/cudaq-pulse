..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. The address this page's title had before it was shortened.
.. _many-rounds-kept-loops-a-stated-period-and-an-early-exit:

Many Rounds: Kept Loops, Periods and Early Exits
==========================================================

.. meta::
   :description: Run many rounds of error correction or calibration as one kept loop: read its cost, hold each round to a fixed period, and exit early on a readout.

Error correction, repeated calibration and repeat-until-success all run a
round many times: a gate, a readout and a correction that depends on it. A
round written as a ``for`` loop over ``range(n)`` stays one loop in the
program, however many rounds it has, and the controller repeats it. This
tutorial reads what such a loop takes, holds it to a fixed period, and
leaves it early when a readout says so.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The code runs on the shipped quantum system ``transmon_surface17``,
      on its ancilla Z2. :doc:`../targets/transmons/target` describes the
      target.

      All the code of this tab is also one Python script,
      :download:`many_rounds-transmons.py <scripts/many_rounds-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code runs on the shipped two-cat system ``cat_chain:2``, on the
      ancilla ``A01`` between the two cats. The target is in development:
      :doc:`../targets/cat_qubits/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`many_rounds-cat-qubits.py <scripts/many_rounds-cat-qubits.py>`.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The code runs on the shipped system ``atom_array:2``, on its first
      atom, read out by fluorescence imaging. The target is in development:
      :doc:`../targets/neutral_atoms/target` says what of it runs today.

      All the code of this tab is also one Python script,
      :download:`many_rounds-neutral-atoms.py <scripts/many_rounds-neutral-atoms.py>`.

.. lang-only:: rust

   The :download:`complete Rust example <../rust/tutorials/many_rounds.rs>`
   compiles a thousand rounds on all three targets.

What you'll learn:

- how a loop of a thousand rounds compiles to one loop, and what
  ``program.timing.loops`` says about it;
- how ``pulse.round_period`` holds every round to a fixed period, and what
  a period too short for the round gives;
- how a loop that is left on a readout (``if outcome: break``) compiles,
  with ``loop_exit="run_out"``.

Nothing on this page simulates: every number comes from the compiled
schedule. :doc:`../user_guide/scheduling` is the reference for loops and
periods, and :doc:`../user_guide/kernels` for loops a kernel leaves.

A round, a thousand times
-------------------------

The round turns the qubit a quarter turn, reads it out, and flips it back
if it read 1. The pulses' lengths are the target's own:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         import math

         import cudaq_pulse as pulse

         chip = pulse.quantum_system("transmon_surface17")
         qubit = chip.qudit("Z2")
         turn_ns, probe_ns, probe_amplitude = 20, 400, 0.05
         period = 1 * pulse.us
         # A drive of amplitude A for T ns turns the qubit by A * scale * T.
         rate = (math.pi / 2) / turn_ns / chip.drive_amplitude_scale(qubit.index)
         print(chip.name, chip.clock_ghz)

      .. rust-code:: tutorials/many_rounds.rs
         :region: transmon_target

      .. code-block:: text
         :class: output

         transmon_surface17 2.0

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         import math

         import cudaq_pulse as pulse

         chip = pulse.quantum_system("cat_chain:2")
         qubit = chip.qudit("A01")
         turn_ns, probe_ns, probe_amplitude = 20, 200, 0.05
         period = 1 * pulse.us
         # A drive of amplitude A for T ns turns the qubit by A * scale * T.
         rate = (math.pi / 2) / turn_ns / chip.drive_amplitude_scale(qubit.index)
         print(chip.name, chip.clock_ghz)

      .. rust-code:: tutorials/many_rounds.rs
         :region: cat_target

      .. code-block:: text
         :class: output

         cat_chain:2 1.0

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         import math

         import cudaq_pulse as pulse

         chip = pulse.quantum_system("atom_array:2")
         qubit = chip.qudits[0]
         turn_ns, probe_ns, probe_amplitude = 125, 10_000, 0.1
         period = 20 * pulse.us
         # A drive of amplitude A for T ns turns the qubit by A * scale * T.
         rate = (math.pi / 2) / turn_ns / chip.drive_amplitude_scale(qubit.index)
         print(chip.name, chip.clock_ghz)

      .. rust-code:: tutorials/many_rounds.rs
         :region: atom_target

      .. code-block:: text
         :class: output

         atom_array:2 1.0

The kernel is the same on every target.

.. lang-only:: rust

   Use ``repeat`` with ``LoopMode::Recorded`` to keep a single loop body.

.. code-block:: python

   @pulse.kernel
   def rounds(qudit):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       for _ in range(1000):
           drive(drive_line, square(turn_ns * pulse.ns, rate))
           sync(drive_line, readout_line)
           if readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude)):
               drive(drive_line, square(2 * turn_ns * pulse.ns, rate))
           sync(drive_line, readout_line)

.. rust-code:: tutorials/many_rounds.rs
   :region: rounds

A loop whose variable the body never reads stays one loop when it is
longer than ``unroll_threshold`` (8 calls by default). ``timing.loops`` has
one entry per loop kept as a loop: its rounds, the most cycles one round
holds one line (no shorter period is accepted, and a ``sync`` between
lines can ask more) and the period the loop states, if any:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         program = rounds.lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles, loop.period_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: transmon_free

      .. code-block:: text
         :class: output

         1000 920 None
         460 us

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         program = rounds.lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles, loop.period_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: cat_free

      .. code-block:: text
         :class: output

         1000 260 None
         260 us

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         program = rounds.lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles, loop.period_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: atom_free

      .. code-block:: text
         :class: output

         1000 10375 None
         10.375 ms

Without a stated period (``None``), each round starts as soon as the one
before has let go of its lines. A round in which the readout read 1 holds
the drive line longer, so the program is as long as a thousand of the
longest rounds.

Hold the rounds to a period
---------------------------

A decoder that expects a round every so many nanoseconds, or a gate that
is recalibrated to a new length, needs the rounds to come at a fixed rate
whatever they hold. ``pulse.round_period(duration)``, once at the top of
the loop's body, states it:

.. code-block:: python

   @pulse.kernel
   def held(qudit):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       for _ in range(1000):
           pulse.round_period(period)
           drive(drive_line, square(turn_ns * pulse.ns, rate))
           sync(drive_line, readout_line)
           if readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude)):
               drive(drive_line, square(2 * turn_ns * pulse.ns, rate))
           sync(drive_line, readout_line)

.. rust-code:: tutorials/many_rounds.rs
   :region: held

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         program = held.lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles, loop.period_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: transmon_held

      .. code-block:: text
         :class: output

         1000 920 2000
         999.46 us

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         program = held.lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles, loop.period_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: cat_held

      .. code-block:: text
         :class: output

         1000 260 1000
         999.26 us

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         program = held.lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles, loop.period_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: atom_held

      .. code-block:: text
         :class: output

         1000 10375 20000
         19.990375 ms

Every round now starts a period after the one before; the program ends
when the last round lets go of its lines, before its period is over.

A period shorter than a round is refused, with the least period the round
takes:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         @pulse.kernel
         def too_fast(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             for _ in range(1000):
                 pulse.round_period(probe_ns // 2 * pulse.ns)
                 drive(drive_line, square(turn_ns * pulse.ns, rate))
                 sync(drive_line, readout_line)
                 readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude))
                 sync(drive_line, readout_line)


         try:
             too_fast.lower(qubit)
         except pulse.CompilationError as error:
             message = str(error)
             print(message[message.index("this loop") :])

      .. rust-code:: tutorials/many_rounds.rs
         :region: transmon_short

      .. code-block:: text
         :class: output abridged

         this loop states a period of 400 cycles, and one round of it needs
           840 (440 more); raise its pulse.round_period() to at least 420 ns,
           or shorten the round

      .. rust-output::
         :class: abridged

         this loop states a period of 400 cycles, and one round of it needs
         840 (440 more); raise pulse.period_cycles or shorten the round

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         @pulse.kernel
         def too_fast(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             for _ in range(1000):
                 pulse.round_period(probe_ns // 2 * pulse.ns)
                 drive(drive_line, square(turn_ns * pulse.ns, rate))
                 sync(drive_line, readout_line)
                 readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude))
                 sync(drive_line, readout_line)


         try:
             too_fast.lower(qubit)
         except pulse.CompilationError as error:
             message = str(error)
             print(message[message.index("this loop") :])

      .. rust-code:: tutorials/many_rounds.rs
         :region: cat_short

      .. code-block:: text
         :class: output abridged

         this loop states a period of 100 cycles, and one round of it needs
           220 (120 more); raise its pulse.round_period() to at least 220 ns,
           or shorten the round

      .. rust-output::
         :class: abridged

         this loop states a period of 100 cycles, and one round of it needs
         220 (120 more); raise pulse.period_cycles or shorten the round

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         @pulse.kernel
         def too_fast(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             for _ in range(1000):
                 pulse.round_period(probe_ns // 2 * pulse.ns)
                 drive(drive_line, square(turn_ns * pulse.ns, rate))
                 sync(drive_line, readout_line)
                 readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude))
                 sync(drive_line, readout_line)


         try:
             too_fast.lower(qubit)
         except pulse.CompilationError as error:
             message = str(error)
             print(message[message.index("this loop") :])

      .. rust-code:: tutorials/many_rounds.rs
         :region: atom_short

      .. code-block:: text
         :class: output abridged

         this loop states a period of 5000 cycles, and one round of it needs
           10125 (5125 more); raise its pulse.round_period() to at least
           10125 ns, or shorten the round

      .. rust-output::
         :class: abridged

         this loop states a period of 5000 cycles, and one round of it needs
         10125 (5125 more); raise pulse.period_cycles or shorten the round

Leave the loop on a readout
---------------------------

A repeat-until-success loop stops once a readout says the round
succeeded: ``if outcome: break``. Whether the loop goes on is known only
while the program runs, and no control system leaves a counted loop early
yet, so the kernel is refused until it says what to do instead:

.. code-block:: python

   @pulse.kernel
   def until_one(qudit):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       for _ in range(1000):
           drive(drive_line, square(turn_ns * pulse.ns, rate))
           sync(drive_line, readout_line)
           if readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude)):
               break
           sync(drive_line, readout_line)

.. rust-code:: tutorials/many_rounds.rs
   :region: until_one

.. code-block:: python

   try:
       until_one.lower(qubit)
   except pulse.CompilationError as error:
       print(str(error).split(";")[0])

.. rust-code:: tutorials/many_rounds.rs
   :region: leave_refused

.. code-block:: text
   :class: output abridged

   this loop is left when the program runs (line 8), and the control system cannot
     leave a counted loop early (it does not support "loop_exit")

.. rust-output::
   :class: abridged

   a loop that is left at run time (pulse.leave_if) is not scheduled yet;
   pulse-verify cannot take it

With ``loop_exit="run_out"`` the loop runs its whole budget: once it is
left, the rounds that remain do nothing and take the time they would have
taken, so the program always lasts as long:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         program = pulse.compile(until_one, loop_exit="run_out").lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: transmon_run_out

      .. code-block:: text
         :class: output

         1000 800
         420 us

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         program = pulse.compile(until_one, loop_exit="run_out").lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: cat_run_out

      .. code-block:: text
         :class: output

         1000 200
         220 us

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         program = pulse.compile(until_one, loop_exit="run_out").lower(qubit)
         loop = program.timing.loops[0]
         print(loop.trips, loop.held_cycles)
         print(program.duration)

      .. rust-code:: tutorials/many_rounds.rs
         :region: atom_run_out

      .. code-block:: text
         :class: output

         1000 10000
         10.125 ms

The loop is still one loop of a thousand rounds, each as long as a round
that reads 0. ``loop_exit="host"``, where the host stops the program and
starts the next shot, is not available yet.

Where to go next
----------------

- :doc:`../user_guide/scheduling`: how a stated period places each
  operation, over several controllers too.
- :doc:`../user_guide/kernels`: loops, ``unroll_threshold`` and
  ``loop_exit``.
- :doc:`../user_guide/timing`: where a compiled program's timing is exact
  and where it can move.
- :doc:`../targets/transmons/tutorials/t_state_injection`: a heralded
  repeat-until-success loop, simulated.
