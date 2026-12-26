..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Compose Your Control Hardware from Parts
========================================

.. meta::
   :description: Declare your control hardware from parts (sequencers, converters, tone banks, cables, amplifiers) and derive the control system a pulse kernel compiles against.

You know your rack: sequencers locked to a reference clock, converters, a
bank of tones, waveform memory, cables and attenuators down to the chip, an
amplifier on the way back, and a digital link that carries a readout's bit
to the core that acts on it. This tutorial declares those parts once, wires
them to the chip, and lets ``pulse.electronics`` derive the control system a
kernel compiles against: each controller's clock, timestep, shortest
pulse, tones, line delays and feedback latency, every number with the parts
it comes from.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The code runs on the shipped quantum system ``transmon_surface17``:
      the rack drives the ancilla Z2 and the data qubit D5 and reads Z2
      out. :doc:`../targets/transmons/target` describes the target.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`compose_control_hardware-transmons.py <scripts/compose_control_hardware-transmons.py>`.

      .. lang-only:: rust

         :download:`compose_control_hardware.rs <../rust/tutorials/compose_control_hardware.rs>`
         runs both kinds of qubit.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code runs on the shipped two-cat system ``cat_chain:2``: the rack
      drives the storage ``C0`` and the ancilla ``A01`` and reads ``A01``
      out. The target is in development:
      :doc:`../targets/cat_qubits/target` says what of it runs today.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`compose_control_hardware-cat-qubits.py <scripts/compose_control_hardware-cat-qubits.py>`.

      .. lang-only:: rust

         :download:`compose_control_hardware.rs <../rust/tutorials/compose_control_hardware.rs>`
         runs both kinds of qubit.

What you'll learn:

- how to declare an instrument once and make as many as the rack holds;
- how to wire outputs and inputs to the chip through cables, attenuators
  and amplifiers, and a readout's bit back over a digital link;
- where each number of the derived control system comes from;
- how a feedback round compiles against it, and where the link's latency
  shows in the schedule;
- how a re-measured latency moves the program, and what the parts refuse.

Nothing on this page simulates: every number comes from the parts and the
compiled schedule. :doc:`../user_guide/hardware_composition` is the
reference for every part and rule used here.

The instruments
---------------

An instrument is a ``Component``: a class whose class attributes are its
parts. Each call of the class is a new instrument with its own copies of
the parts, and an object given to two parts is one part they share. A core
of this AWG has a 500 MHz sequencer locked to the lab's 100 MHz reference,
I and Q converters at 2 GSa/s that start a waveform every 8 samples and output
at least 32, a bank of four tones and a waveform memory. The readout unit's
probe output and its input share one bank of eight tones, and its
discriminator answers 140 ns after the ADC:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.electronics import (
       ADC,
       DAC,
       Amplifier,
       Attenuator,
       Cable,
       Component,
       DigitalLink,
       Discriminator,
       Input,
       Line,
       Memory,
       Output,
       QuantumElement,
       Reference,
       Sequencer,
       System,
       Tones,
       Wire,
   )

   lab_clock = Reference(0.1)


   class AWGCore(Component):
       sequencer = Sequencer(0.5, reference=lab_clock)
       tones = Tones(4)
       memory = Memory(64_000_000)
       i = DAC(2.0, grid_samples=8, min_samples=32)
       q = DAC(2.0, grid_samples=8, min_samples=32)
       out = Output(sequencer, (i, q), tones, memory)


   class TwoCoreAWG(Component):
       cores = [AWGCore(), AWGCore()]


   class ReadoutUnit(Component):
       sequencer = Sequencer(0.5, reference=lab_clock, issue_cycles=4)
       tones = Tones(8)
       probe = Output(sequencer, (DAC(2.0),), tones, Memory(1 << 20))
       discriminator = Discriminator(140.0)
       read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, tones)


   awg, qa = TwoCoreAWG(), ReadoutUnit()
   print(awg.cores[0].tones is awg.cores[1].tones)  # False: each core has its own bank
   print(qa.probe.tones is qa.read.tones)  # True: one bank, shared
   print(awg.cores[1].sequencer.reference is lab_clock)  # True: one reference for all

.. rust-code:: tutorials/compose_control_hardware.rs
   :region: instruments

.. rust-output::

   false
   true
   true

.. lang-only:: rust

   Each AWG core starts with its own tone bank and waveform memory. The
   shared ``Rc`` for the laboratory reference says the instruments lock to
   one clock.

   .. literalinclude:: ../../examples/rust/src/electronics.rs
      :language: rust
      :start-after: // [docs:awg_core]
      :end-before: // [/docs:awg_core]

Wire them to the chip
---------------------

A ``Line`` runs from an output to an element's drive port, from an output
to its readout port (the probe of a readout), or from its readout port back
to an input (the return), through the stages between them. A ``Wire``
carries the input's bit to each core's sequencer over a 100 ns digital
link; the link to the first core was measured at 330 ns from the end of a
probe to the first cycle the core can act:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         chip = pulse.quantum_system("transmon_surface17")
         ancilla, data = chip.qudit("Z2"), chip.qudit("D5")
         a, d = QuantumElement(ancilla.index), QuantumElement(data.index)

         links = [Wire(qa.read, core.sequencer, via=DigitalLink(100.0)) for core in awg.cores]
         rack = System(
             parts={"lab_clock": lab_clock, "awg": awg, "qa": qa},
             lines=[
                 Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), a.drive),
                 Line(awg.cores[1].out, Attenuator(20), Cable(20.0, loss_db=3), d.drive),
                 Line(qa.probe, Cable(12.0), a.readout),
                 Line(a.readout, Cable(16.0), Amplifier(40), qa.read),
             ],
             wires=links,
             measured={links[0]: 330.0},
         )
         print(rack.graph())

      .. rust-code:: tutorials/compose_control_hardware.rs
         :region: transmon_wiring

      .. code-block:: text
         :class: output abridged

         shared (one object, used by several):
           qa.sequencer: qa.probe, qa.read
           qa.tones: qa.probe, qa.read
         wires:
           qa.read -> awg.cores[0].sequencer via link 100 ns
           qa.read -> awg.cores[1].sequencer via link 100 ns
         lines:
           awg.cores[0].out -> element 14 drive via Attenuator 0, Cable 20:
             20 ns, -23 dB
           awg.cores[1].out -> element 4 drive via Attenuator 0, Cable 20: 20
             ns, -23 dB
           qa.probe -> element 14 readout via Cable 12: 12 ns, +0 dB
           element 14 readout -> qa.read via Cable 16, Amplifier 0: 16 ns, +40 dB

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         chip = pulse.quantum_system("cat_chain:2")
         storage, ancilla = chip.qudit("C0"), chip.qudit("A01")
         a, s = QuantumElement(ancilla.index), QuantumElement(storage.index)

         links = [Wire(qa.read, core.sequencer, via=DigitalLink(100.0)) for core in awg.cores]
         rack = System(
             parts={"lab_clock": lab_clock, "awg": awg, "qa": qa},
             lines=[
                 Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), a.drive),
                 Line(awg.cores[1].out, Attenuator(20), Cable(20.0, loss_db=3), s.drive),
                 Line(qa.probe, Cable(12.0), a.readout),
                 Line(a.readout, Cable(16.0), Amplifier(40), qa.read),
             ],
             wires=links,
             measured={links[0]: 330.0},
         )
         print(rack.graph())

      .. rust-code:: tutorials/compose_control_hardware.rs
         :region: cat_wiring

      .. code-block:: text
         :class: output abridged

         shared (one object, used by several):
           qa.sequencer: qa.probe, qa.read
           qa.tones: qa.probe, qa.read
         wires:
           qa.read -> awg.cores[0].sequencer via link 100 ns
           qa.read -> awg.cores[1].sequencer via link 100 ns
         lines:
           awg.cores[0].out -> element 4 drive via Attenuator 0, Cable 20: 20
             ns, -23 dB
           awg.cores[1].out -> element 0 drive via Attenuator 0, Cable 20: 20
             ns, -23 dB
           qa.probe -> element 4 readout via Cable 12: 12 ns, +0 dB
           element 4 readout -> qa.read via Cable 16, Amplifier 0: 16 ns, +40 dB

.. lang-only:: rust

   The rack lists the ordered sequencers, the analog lines and the digital
   wires. Its two outputs reach the elements through separate stage lists.

   .. literalinclude:: ../rust/tutorials/compose_control_hardware.rs
      :language: rust
      :start-after: // [docs:wire_rack]
      :end-before: // [/docs:wire_rack]

``graph()`` lists the parts several others share, the wires and the lines:
each line's stages with their delays in ns (an attenuator and an amplifier
take none), then the line's delay and gain. A part is named by where it is reached from
``parts``: ``awg.cores[0].out``.

Where each number comes from
----------------------------

``explain()`` derives the control system and says where each of its
numbers comes from. Here are its lines on the timestep, the shortest
pulse, the readout's round trip and the two links:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         keys = ("timestep", "shortest", "round trip", "feedback", "wire")
         for line in rack.explain().splitlines():
             if line.strip().startswith(keys):
                 print(line.strip())

      .. rust-code:: tutorials/compose_control_hardware.rs
         :region: transmon_explanation

      .. code-block:: text
         :class: output abridged

         timestep 2 cycles <- lcm of 8-sample grid of awg.cores[0].i at 4
           samples per cycle = 2; 8-sample grid of awg.cores[0].q at 4
           samples per cycle = 2; issue every 1
         shortest pulse 8 cycles <- 32 samples of awg.cores[0].i at 4 samples
           per cycle
         timestep 2 cycles <- lcm of 8-sample grid of awg.cores[1].i at 4
           samples per cycle = 2; 8-sample grid of awg.cores[1].q at 4
           samples per cycle = 2; issue every 1
         shortest pulse 8 cycles <- 32 samples of awg.cores[1].i at 4 samples
           per cycle
         timestep 4 cycles <- lcm of 1-sample grid of qa.probe.dacs[0] at 4
           samples per cycle = 1; issue every 4
         round trip of element 14: 28 ns = probe 12 ns derived + return 16 ns
           derived; return delay 28 ns
         feedback 228 ns = 114 cycles <- round trip 28 + ADC 60 +
           discriminator 140 (qa.read)
         wire qa.read -> awg.cores[0].sequencer via link 100 ns: measured 330
           ns, 2 ns above the 328 ns derived (probe line 12 + return line 16
           + ADC 60 + discriminator 140 + link 100); using 330 ns = 165
           cycles
         wire qa.read -> awg.cores[1].sequencer via link 100 ns: 328 ns
           derived (round trip 28 + ADC 60 + discriminator 140 + link 100),
           not measured; using 328 ns = 164 cycles

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         keys = ("timestep", "shortest", "round trip", "feedback", "wire")
         for line in rack.explain().splitlines():
             if line.strip().startswith(keys):
                 print(line.strip())

      .. rust-code:: tutorials/compose_control_hardware.rs
         :region: cat_explanation

      .. code-block:: text
         :class: output abridged

         timestep 2 cycles <- lcm of 8-sample grid of awg.cores[0].i at 4
           samples per cycle = 2; 8-sample grid of awg.cores[0].q at 4
           samples per cycle = 2; issue every 1
         shortest pulse 8 cycles <- 32 samples of awg.cores[0].i at 4 samples
           per cycle
         timestep 2 cycles <- lcm of 8-sample grid of awg.cores[1].i at 4
           samples per cycle = 2; 8-sample grid of awg.cores[1].q at 4
           samples per cycle = 2; issue every 1
         shortest pulse 8 cycles <- 32 samples of awg.cores[1].i at 4 samples
           per cycle
         timestep 4 cycles <- lcm of 1-sample grid of qa.probe.dacs[0] at 4
           samples per cycle = 1; issue every 4
         round trip of element 4: 28 ns = probe 12 ns derived + return 16 ns
           derived; return delay 28 ns
         feedback 228 ns = 114 cycles <- round trip 28 + ADC 60 +
           discriminator 140 (qa.read)
         wire qa.read -> awg.cores[0].sequencer via link 100 ns: measured 330
           ns, 2 ns above the 328 ns derived (probe line 12 + return line 16
           + ADC 60 + discriminator 140 + link 100); using 330 ns = 165
           cycles
         wire qa.read -> awg.cores[1].sequencer via link 100 ns: 328 ns
           derived (round trip 28 + ADC 60 + discriminator 140 + link 100),
           not measured; using 328 ns = 164 cycles

Each core's timestep is 2 cycles, the fewest whole cycles that are whole
8-sample grids, and its shortest pulse 8 cycles, its 32 samples. The round
trip of the readout is the probe's 12 ns out and the return's 16 ns back,
and the bit is known at the readout unit 228 ns after a probe ends, once
the ADC's pipeline and the discriminator are added. The link to the first
core was measured 2 ns above what its parts add up to, so the measurement
is used; the second core's is derived.

Compile a feedback round against it
-----------------------------------

``rack.control_system`` is a ``pulse.ControlSystem`` like one written by
hand, and plugs into the quantum system the same way. With no program clock
stated, the quantum system takes the fastest controller clock, 0.5 GHz here,
and kernels count its cycles. The round drives, reads out and drives again
if the readout read 1:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         chip = chip.replace(control_system=rack.control_system)
         print(chip.clock_ghz)  # 0.5


         @pulse.kernel
         def reset_round(qudit):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             flip = drive_line.get_calibration(pulse.gates.X)

             drive(drive_line, flip)
             sync(drive_line, readout_line)
             if readout(readout_line, readout_line.get_calibration(pulse.gates.READOUT)):
                 drive(drive_line, flip)


         def handles(system):
             return (system.qudit("Z2"),)


         program = reset_round.lower(*handles(chip))
         for event in program.schedule:
             start, end = event.start / chip.clock_ghz, event.end / chip.clock_ghz
             print(f"{event.kind:8} qudit {event.qudit:2}  {start:6.1f} -> {end:6.1f} ns")

      .. rust-code:: tutorials/compose_control_hardware.rs
         :region: transmon_schedule

      .. code-block:: text
         :class: output

         0.5
         drive    qudit 14     0.0 ->   40.0 ns
         readout  qudit 14    48.0 ->  248.0 ns
         drive    qudit 14   580.0 ->  620.0 ns

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         import math

         chip = chip.replace(control_system=rack.control_system)
         print(chip.clock_ghz)  # 0.5
         # A drive of amplitude A for T ns turns the ancilla by A * scale * T.
         quarter_rate = (math.pi / 2) / 20 / chip.drive_amplitude_scale(ancilla.index)


         @pulse.kernel
         def reset_round(mode, aux):
             storage_drive = get_drive_line(mode)
             ancilla_drive = get_drive_line(aux)
             ancilla_readout = get_readout_line(aux)
             quarter_turn = square(20 * pulse.ns, quarter_rate)

             drive(storage_drive, square(40 * pulse.ns, 0.6))
             sync(storage_drive, ancilla_drive)
             drive(ancilla_drive, quarter_turn)
             wait(ancilla_drive, 480 * pulse.ns)
             drive(ancilla_drive, quarter_turn)
             sync(ancilla_drive, ancilla_readout)
             if readout(ancilla_readout, square(200 * pulse.ns, 0.05)):
                 drive(ancilla_drive, square(40 * pulse.ns, quarter_rate))


         def handles(system):
             return system.qudit("C0"), system.qudit("A01")


         program = reset_round.lower(*handles(chip))
         for event in program.schedule:
             start, end = event.start / chip.clock_ghz, event.end / chip.clock_ghz
             print(f"{event.kind:8} qudit {event.qudit:2}  {start:6.1f} -> {end:6.1f} ns")

      .. rust-code:: tutorials/compose_control_hardware.rs
         :region: cat_schedule

      .. code-block:: text
         :class: output

         0.5
         drive    qudit  0     0.0 ->   40.0 ns
         drive    qudit  4    40.0 ->   60.0 ns
         wait     qudit  4    60.0 ->  540.0 ns
         drive    qudit  4   540.0 ->  560.0 ns
         readout  qudit  4   568.0 ->  768.0 ns
         drive    qudit  4  1100.0 -> 1140.0 ns

.. lang-only:: rust

   The example checks the independently derived limits and wiring against
   each calibrated target exported by Python, then records the feedback
   round with the Rust builder. The transmon round uses the target's
   calibrated drive and readout pulses.

   .. literalinclude:: ../rust/tutorials/compose_control_hardware.rs
      :language: rust
      :start-after: // [docs:transmon_kernel]
      :end-before: // [/docs:transmon_kernel]

A start is when a pulse leaves its output. The probe line is 8 ns shorter
than the drive lines, so the readout unit holds the probe 8 ns: it leaves
8 ns after the drive ends, and both reach the element 20 ns after they
leave an undelayed line. The conditional drive leaves the core on its
grid, at least the link's measured 330 ns after the probe ends.

A latency drifts
----------------

What the parts add up to is a lower bound; a link's latency is measured
and drifts. ``with_measured`` derives the same rack again with new
measurements merged into its own, and the program compiled against it
waits the new latency:

.. code-block:: python

   later = rack.with_measured({links[0]: 410.0})
   for latency, parts in ((330, rack), (410, later)):
       on_chip = chip.replace(control_system=parts.control_system)
       *_, probe, act = reset_round.lower(*handles(on_chip)).schedule
       gap_ns = (act.start - probe.end) / on_chip.clock_ghz
       print(f"link measured at {latency} ns: the drive leaves {gap_ns:g} ns after the probe ends")

.. rust-code:: tutorials/compose_control_hardware.rs
   :region: latency_drift

.. code-block:: text
   :class: output

   link measured at 330 ns: the drive leaves 332 ns after the probe ends
   link measured at 410 ns: the drive leaves 412 ns after the probe ends

What the parts refuse
---------------------

A measurement below what the parts add up to means a measurement or a part
is wrong, and the rack refuses it, naming the link and both numbers:

.. code-block:: python

   try:
       rack.with_measured({links[1]: 300.0})
   except pulse.InvalidValueError as error:
       print(error)

.. rust-code:: tutorials/compose_control_hardware.rs
   :region: bad_measurement

.. code-block:: text
   :class: output abridged

   wire qa.read -> awg.cores[1].sequencer via link 100 ns: measured 300 ns, below
     the 328 ns its parts take (probe line 12 + return line 16 + ADC 60 +
     discriminator 140 + link 100); a measured latency is at least what the parts
     derive: check the measurement or the parts

A 12 ns pulse is shorter than a core's 32 samples:

.. code-block:: python

   from cudaq_pulse.controller import ControllerLimitError


   @pulse.kernel
   def blip(qudit):
       drive(get_drive_line(qudit), square(12 * pulse.ns, 0.1))


   try:
       blip.lower(handles(chip)[-1])
   except ControllerLimitError as error:
       print(sorted({entry["limit"] for entry in error.exceeded}))

.. rust-code:: tutorials/compose_control_hardware.rs
   :region: short_pulse

.. code-block:: text
   :class: output

   ['min_pulse_cycles']

.. lang-only:: rust

   The Rust example checks the requested width against the minimum it
   derived for the core.

Your rack
---------

To describe your own hardware, write a component for each instrument from
its data sheet: the sequencer's clock and reference, each converter's rate,
sample grid and shortest waveform, the tone bank, the memory, the ADC's
pipeline and the discriminator's time. Give each line its stages, and each
link that carries a bit its wire. Then measure what you can (a link from
the end of a probe to the first cycle its core acts, a readout's round
trip, the probe line alone) and put it in ``measured``; ``explain()`` shows
each measurement next to what the parts derive.

What is not composed yet
------------------------

The derived control system is what ``pulse.Controller`` states, and no
more:

- An element's ports are its drive and its readout. A coupling line, a
  global laser that reaches several atoms, a deflector's spots and a camera
  are not parts yet: write those controllers by hand, as
  :doc:`../user_guide/control_systems` shows.
- Lines that share a bank of tones are each held to the bank's count; the
  tones they use at once are not checked together yet, and ``explain()``
  says so for each shared bank.
- A ``Memory`` read by outputs of two sequencers is refused.

Where to go next
----------------

- :doc:`../user_guide/hardware_composition`: every part, swapping a part
  with ``replace``, measured round trips and fine delay.
- :example:`35_compose_control_hardware.py`: a four-core AWG, a readout
  unit and a bespoke tile whose outputs share a bank and a memory.
- :doc:`control_electronics`: lower a compiled program to per-channel
  sequencer instructions.
- :doc:`../api/electronics`: the API of every part.
