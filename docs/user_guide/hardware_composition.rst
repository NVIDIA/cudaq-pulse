..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Compose Control Hardware from Parts
===================================

.. meta::
   :description: Compose control hardware from parts with pulse.electronics: sequencers, converters, tone banks, memories and cables, deriving each controller's limits.

This page covers ``pulse.electronics``: describing control electronics as the parts
they are made of (sequencers, converters, tone banks, memories, cables,
wires) and letting the library derive the ``pulse.ControlSystem`` that
:doc:`control_systems` describes field by field. It is for people who own
the control electronics and would rather state what is in the rack than
work out each controller's limits by hand.

.. contents:: On this page
   :local:
   :depth: 1

What it derives
---------------

A ``pulse.electronics.System`` of parts, lines and wires derives a
``pulse.ControlSystem``: one ``pulse.Controller`` for each sequencer that
plays a line, with these fields.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - ``Controller`` field
     - Derived from
   * - ``clock_ghz``
     - The ``Sequencer``'s clock.
   * - ``sample_rate_ghz``
     - The rate of its ``DAC`` and ``ADC`` parts, which must agree.
   * - ``cycles_per_timestep``
     - The least common multiple of each DAC's grid in sequencer cycles
       (the fewest whole cycles that are whole grids: 5 cycles for a
       2.4 GSa/s DAC on a 1 GHz sequencer) and the sequencer's
       ``issue_cycles``.
   * - ``min_pulse_cycles``
     - The largest ``min_samples`` of its DACs, in cycles, rounded up to
       whole timesteps.
   * - ``waveform_memory_samples`` and ``waveform_memory``
     - The smallest ``Memory`` of its outputs; ``"shared"`` when two of its
       lines read one ``Memory`` object.
   * - ``max_frequencies_per_line``
     - The ``count`` of the ``Tones`` banks its lines use, which must hold
       one count.
   * - ``drive_lines`` and ``readout_lines``
     - A ``DriveLine`` for each output that drives and a ``ReadoutLine``
       for each output that probes, whose ``delay_ns`` is the delay its
       controller adds so that every line reaches its element at once: the
       longest drive or probe line's delay minus the line's own (the sum of
       its stages, or a measured probe half). A ``ReadoutLine``'s
       ``return_delay_ns`` holds each element's round trip, its probe line
       and its return line (or a measured round trip), each element of a
       shared line its own.
   * - ``max_fine_delay_ns`` and ``fine_delay_step_ns``
     - The range and the step of its outputs' ``FineDelay`` parts (0
       without one).
   * - ``feedback_latency_cycles``
     - From the end of a probe at its output: the round trip, the probe
       output's ``FineDelay`` range, the ADC's ``pipeline_ns`` and the
       ``Discriminator``'s ``latency_ns``, in cycles, rounded up.
   * - ``peer_latency_cycles``
     - Per ``Wire``: the cycles from the end of the probe at its output to
       the target's first chance to act, beyond the feedback latency.

The control system's ``reference_clock_ghz`` is the ``Reference`` that all
the sequencers share, when they share one. ``model`` of each controller is
the name of its sequencer, so that compile errors name the part.

Declare a component
-------------------

Python components declare parts as class attributes. Rust components
declare named fields with ``#[derive(Component)]``. Reuse one part
wherever the instruments share it:

.. code-block:: python

   import math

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
       FineDelay,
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
       replace,
   )
   from cudaq_pulse.controller import ReadoutLine
   from cudaq_pulse.quantum_systems import PhysicalQudit

   lab_clock = Reference(0.1)


   class AWGCore(Component):
       sequencer = Sequencer(0.3, reference=lab_clock)
       tones = Tones(4)
       memory = Memory(64_000_000)
       i = DAC(2.4, grid_samples=16, min_samples=32)
       q = DAC(2.4, grid_samples=16, min_samples=32)
       out = Output(sequencer, (i, q), tones, memory)


   class FourCoreAWG(Component):
       cores = [AWGCore(), AWGCore(), AWGCore(), AWGCore()]


   class ReadoutUnit(Component):
       sequencer = Sequencer(0.5, reference=lab_clock, issue_cycles=4)
       tones = Tones(8)
       probe = Output(sequencer, (DAC(2.0),), tones, Memory(1 << 20))
       discriminator = Discriminator(140.0)
       read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, tones)

.. rust-code:: user_guide/hardware_composition.rs
   :region: components

Each Python instance copies its owned parts and preserves shared
references. In Rust, share a part with ``Rc::clone`` and allocate a new
``Rc`` for each independent part. Every core locks to the same
``lab_clock``:

.. code-block:: python

   awg = FourCoreAWG()
   assert awg.cores[0].tones is not awg.cores[1].tones
   assert awg.cores[0].out.tones is awg.cores[0].tones
   assert awg.cores[0].sequencer.reference is lab_clock

.. rust-code:: user_guide/hardware_composition.rs
   :region: identity

Parts are frozen dataclasses compared by identity, and a component is
read-only.

Swap a part
-----------

``AWGCore(tones=Tones(16))`` is a core whose declared part ``tones`` is the
given bank: every part that used the old bank, ``out`` here, uses the new
one. A swap must be of the declared part's type, and an unknown name is an
error that lists the parts. A swap built from the class's parts,
``AWGCore(out=Output(AWGCore.sequencer, ...))``, is copied with each
instance and uses that instance's parts; a swap that uses none of them is
used as given, so one bank given to two instances is shared by both.

Both libraries return a changed copy when you replace a part. Python
selects the part with a function. Rust selects it from the named ``Parts``
collection:

.. code-block:: python

   larger = replace(awg, lambda h: h.cores[2].tones, Tones(16))
   assert larger.cores[2].out.tones.count == 16
   assert awg.cores[2].tones.count == 4

.. rust-code:: user_guide/hardware_composition.rs
   :region: replace

A selector that returns a list or a tuple replaces each part in it: each
gets its own copy of the one part given, or, given a list of as many parts,
the part at the same place (the same object twice to share it).

A part beside a swapped one that uses a part inside it follows the swap.
In a rack that declares a readout unit, two cores and a wire from the unit's
input to the first core, ``Rack(qa=ReadoutUnit())`` gives a wire from the
new unit's input, and ``Rack(cores=[...])`` a wire to the new first core.
When the new part has nothing at that place (a wire to ``cores[1]``, and one
core swapped in), the swap is an ``InvalidValueError`` that names the use
and the place.

Ports, lines and wires
----------------------

Every part a line or a wire ends on is a port or a part. A bank of tones is
indexed by tone, ``core.tones[2]``, and an index past its end is an
``IndexError`` that gives the bank's size. An element of the quantum chip
is reached through ``QuantumElement(k)``, whose ports are ``drive`` and
``readout``.

A ``Line`` runs through stages between an output or input and an element's
port. Its kind comes from its ends:

- ``"drive"``: from an ``Output`` to an element's drive port.
- ``"probe"``: from an ``Output`` to an element's readout port, the
  outgoing half of a readout.
- ``"return"``: from an element's readout port to an ``Input``, the half
  that comes back.

The sum of a line's stages' delays is the time a signal takes along it.
Each controller adds to a drive or probe line the longest such line's delay
minus its own, its ``DriveLine``'s or ``ReadoutLine``'s ``delay_ns``, so
that operations scheduled together reach their elements together: every
line arrives the longest line's delay after it is scheduled. A probe and
its return are the readout's round trip, the ``return_delay_ns`` of its
``ReadoutLine``: a window of ``pulse.acquire`` opens that long after its
offset, when what the element sends back reaches the input. The bit is
known after the round trip, the ADC's pipeline and the discriminator: the
feedback latency. The pipeline does not move the window.

An element read out has one probe line and one return line, on one
sequencer, and an output drives or probes, not both. The stages are
``Cable``, ``Attenuator``, ``Amplifier`` and the generic ``Stage``
(``delay_ns``, ``gain_db``, ``band_hz``). Lines of one ``Output`` to
several elements become one shared line, which plays as many tones at once
as it has elements, up to the count of its bank, and must have one delay
(to within 1e-9 ns). The return lines into one ``Input`` may differ: the
feedback latency takes the longest.

A ``Wire`` carries the measured bit of an ``Input`` (or its
``Discriminator``) to a ``Sequencer`` (or an ``Output``'s) over a ``DigitalLink``.
Its latency is per wire, not per controller:

.. code-block:: python

   qa = ReadoutUnit()
   dio = Wire(qa.read, awg.cores[0].sequencer, via=DigitalLink(100.0))
   system = System(
       parts={"lab_clock": lab_clock, "awg": awg, "qa": qa},
       lines=[
           Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), QuantumElement(0).drive),
           Line(qa.probe, Cable(12.0), QuantumElement(0).readout),
           Line(QuantumElement(0).readout, Cable(16.0), Amplifier(40), qa.read),
       ],
       wires=[dio],
       measured={dio: 330.0},
   )
   print(system.graph())

.. rust-code:: user_guide/hardware_composition.rs
   :region: wiring

.. code-block:: text
   :class: output

   shared (one object, used by several):
     qa.sequencer: qa.probe, qa.read
     qa.tones: qa.probe, qa.read
   wires:
     qa.read -> awg.cores[0].sequencer via link 100 ns
   lines:
     awg.cores[0].out -> element 0 drive via Attenuator 0, Cable 20: 20 ns, -23 dB
     qa.probe -> element 0 readout via Cable 12: 12 ns, +0 dB
     element 0 readout -> qa.read via Cable 16, Amplifier 0: 16 ns, +40 dB

``graph()`` lists the parts that several others share, the wires and the
lines in one listing. Errors and listings name each part by where it is
reached first from ``parts`` through the parts that own it:
``awg.cores[0].tones``. A part only referred to, such as the reference
clock a sequencer locks to, is named when it is in ``parts`` itself. The
parts a line or a wire ends on must be among ``parts``.

Where each number comes from
----------------------------

``explain()`` gives each derived number with the parts it comes from:

.. code-block:: python

   print(system.explain())

.. rust-code:: user_guide/hardware_composition.rs
   :region: explain

.. code-block:: text
   :class: output abridged

   line delays: each controller adds to a line the longest line's 20 ns (drive line
     of element 0) minus its own, so that every line reaches its element at once
   qa.tones: one bank of 8 tones shared by qa.probe, qa.read; each line is held to
     8 (max_frequencies_per_line); the check of the tones they use at once comes in
     a later release
   awg.cores[0].sequencer -> controllers[0] at 0.3 GHz
     sample rate 2.4 GHz <- awg.cores[0].i, awg.cores[0].q
     timestep 2 cycles <- lcm of 16-sample grid of awg.cores[0].i at 8 samples per
       cycle = 2; 16-sample grid of awg.cores[0].q at 8 samples per cycle = 2;
       issue every 1
     line delays on timesteps of 6.66667 ns at a program clock that is a whole
       multiple of 0.15 GHz; at another, the program compiles them on the fewest
       whole program cycles that are whole timesteps
     shortest pulse 4 cycles <- 32 samples of awg.cores[0].i at 8 samples per cycle
     waveform memory per line, 64000000 samples <- awg.cores[0].memory
     tones per line 4 <- awg.cores[0].tones (4)
     drive line of element 0: 20 ns <- Attenuator 0 + Cable 20; delay 0 ns = 20 ns
       - 20 ns
   qa.sequencer -> controllers[1] at 0.5 GHz
     sample rate 2 GHz <- qa.probe.dacs[0], qa.read.adc
     timestep 4 cycles <- lcm of 1-sample grid of qa.probe.dacs[0] at 4 samples per
       cycle = 1; issue every 4
     line delays on timesteps of 8 ns at a program clock that is a whole multiple
       of 0.125 GHz; at another, the program compiles them on the fewest whole
       program cycles that are whole timesteps
     waveform memory per line, 1048576 samples <- qa.probe.memory
     tones per line 8 <- qa.tones (8)
     probe line of element 0: 12 ns <- Cable 12; delay 8 ns = 20 ns - 12 ns = 1
       timesteps of 8 ns
       round trip of element 0: 28 ns = probe 12 ns derived + return 16 ns derived;
         return delay 28 ns
     feedback 228 ns = 114 cycles <- round trip 28 + ADC 60 + discriminator 140
       (qa.read)
     wire qa.read -> awg.cores[0].sequencer via link 100 ns: measured 330 ns, 2 ns
       above the 328 ns derived (probe line 12 + return line 16 + ADC 60 +
       discriminator 140 + link 100); using 330 ns = 165 cycles
     peer latency, cycles after the feedback latency <- controllers[0] 51
   reference clock 0.1 GHz <- lab_clock, shared by every sequencer

The compiler moves a line by whole program cycles, so the split of a
line's delay on its sequencer's timestep holds at a program clock on which
a timestep is whole program cycles. At another, the timestep in program
cycles is the fewest whole program cycles that are whole timesteps (2
cycles at 0.3 GHz are 20 program cycles at 1 GHz), and a delay that does
not fit that grid and the fine delay fails to compile, with an error that
says so and names the program clocks that keep the timestep.

Python passes ``control_system`` into the quantum system. For a composed
multi-controller rack, the Rust example reads the calibrated ``target/1``
fixture and checks its controller settings against the derived system
before compiling:

.. code-block:: python

   qs = pulse.quantum_system(
       name="composed",
       qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8)},
       clock_ghz=3.0,
       control_system=system.control_system,
   )


   @pulse.kernel
   def active_reset(qudit):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       pi = gaussian(40 * pulse.ns, 0.5, 10.0)
       drive(drive_line, pi)
       sync(drive_line, readout_line)
       if readout(readout_line, square(400 * pulse.ns, 0.05)):
           drive(drive_line, pi)


   first, probe, conditional = active_reset.lower(qs.qudits[0]).schedule
   # Program cycles at 3 GHz: the probe leaves 8 ns (its line's delay) after
   # the drive ends, and both reach the element 20 ns after they are scheduled.
   assert probe.start == first.end + 8 * 3
   assert conditional.start == math.ceil((probe.end + 330 * 3) / 20) * 20

.. rust-code:: user_guide/hardware_composition.rs
   :region: compile

A start is when the operation leaves its output, its line's delay added.
The conditional drive leaves the core on its grid (2 cycles at 0.3 GHz,
20 program cycles), the wire's measured 330 ns after the probe ends.

Measured latencies
------------------

What the parts add up to is a lower bound. ``measured`` maps a wire to the
time from the end of a probe at its output to the first cycle the wire's
target can act on its bit; an element's readout port, ``QuantumElement(k).readout``, to
the readout's round trip from the probe output to the input; and its probe
half, ``QuantumElement(k).readout.probe``, to the delay of the probe line
alone. Each must be a finite number of ns:

- below the bound, it is an ``InvalidValueError`` that names the wire or
  the element and both values: a measurement or a part is wrong;
- above it, the measured value is used, and ``explain()`` reports the gap.

Every measured wire is checked, also one whose input reads no line. A
measured probe half is the probe line's own delay, from which its
controller's delay to the longest line follows. A round trip cannot tell
its two halves apart: the probe keeps its delay, measured or derived, and
the return line takes the rest. Neither half may fall below its line's
bound, and ``explain()`` says which halves were measured and which derived:

.. code-block:: python

   q0 = QuantumElement(0)
   halves = system.with_measured({q0.readout.probe: 20.0, q0.readout: 44.0})
   assert tuple(halves.control_system.controllers[1].readout_lines) == (
       ReadoutLine(0, return_delay_ns=44.0),
   )
   print(next(line.strip() for line in halves.explain().splitlines() if "round trip" in line))

.. rust-code:: user_guide/hardware_composition.rs
   :region: measured

.. code-block:: text
   :class: output abridged

   round trip of element 0: 44 ns = probe 20 ns measured, 8 ns above the 12 ns
     derived + return 24 ns of the measured round trip 44 ns, 8 ns above the 16 ns
     derived; return delay 44 ns

The probe now takes as long as the drive line, so neither is delayed. The
round trip, measured or derived, is the element's ``return_delay_ns`` on
the ``ReadoutLine``: a window of ``pulse.acquire`` opens the line's fine
delay and the return delay after its offset, when what the element sends
back reaches the input, and ``ScheduledKernel.detail()`` places it so. A
plain ``readout()`` has no window to place, and the feedback latency
already counts the round trip.

Latencies drift: ``system.with_measured({wire: ns})`` is the same system
derived again with these values merged into its own. Re-measuring them as
the system runs is not done for you.

Fine delay
----------

An output may hold a ``FineDelay(step_ns, range_ns)``: a delay below its
sequencer's timestep, in steps of ``step_ns`` up to ``range_ns``. A line's
delay goes on the timestep grid in whole timesteps and the rest into the
fine delay, and ``explain()`` shows the split. Beside a 31.5 ns line of
another instrument, a 10 ns line is delayed 21.5 ns:

.. code-block:: python

   tuned = Output(
       Sequencer(0.3), (DAC(2.4, grid_samples=16),), Tones(2), Memory(1 << 20),
       FineDelay(0.5, 4.0),
   )
   far = Output(Sequencer(1.0), (DAC(1.0),), Tones(2), Memory(64))
   fine = System(
       parts={"tuned": tuned, "far": far},
       lines=[
           Line(tuned, Cable(10.0), QuantumElement(0).drive),
           Line(far, Cable(31.5), QuantumElement(1).drive),
       ],
   )
   assert fine.control_system.controllers[0].max_fine_delay_ns == 4.0
   print(next(line.strip() for line in fine.explain().splitlines() if "element 0" in line))

.. rust-code:: user_guide/hardware_composition.rs
   :region: fine

.. code-block:: text
   :class: output abridged

   drive line of element 0: 10 ns <- Cable 10; delay 21.5 ns = 31.5 ns - 10 ns = 3
     timesteps of 6.66667 ns + 1.5 ns fine delay (tuned.fine_delay)

The fine delay is the whole number of steps nearest the rest, up to the
range in whole steps, and ``explain()`` shows what is left over. A rest
more than half a step from every step the fine delay can add (past its
range, say) is an ``InvalidValueError`` when the system is made, which
gives the nearest delays that fit; so is a delay off the grid on an output
without a ``FineDelay``. A ``FineDelay``'s step is at most its range. A
controller adds fine delay to all its lines or none, so an output without
one beside an output with one must have its lines on the grid; the range
is the shortest of the sequencer's outputs, and their fine delays come in
one step. The controller states both, ``max_fine_delay_ns`` and
``fine_delay_step_ns``, and the compiler rounds every line's fine delay by
the same rule, as it does for a controller written by hand.

Clock rules
-----------

They are checked when the system is made, and the error names the part:

- a sequencer's clock must be a whole multiple of its ``Reference``
  (``core.sequencer: its 0.35 GHz clock is not a whole multiple of its
  0.1 GHz reference lab_clock``);
- a DAC's rate must be a ratio of small whole numbers to its sequencer's
  clock; the timestep is then the fewest whole cycles that are whole sample
  grids (a 12-sample grid at 8 samples per cycle is 3 cycles);
- the converters of one sequencer run at one rate.

The program clock of the quantum system must be a whole-cycle ratio of
every controller's clock, as for any control system.

What is not checked yet
-----------------------

The derived controller is what today's ``pulse.Controller`` can state, and
no more:

- Lines that share a ``Tones`` bank are each held to the bank's count of
  tones (``max_frequencies_per_line``). The check of the tones all the
  bank's lines use at once comes in a later release, and ``explain()`` says
  so for each shared bank.
- A ``Memory`` shared by two lines of one sequencer makes the controller's
  memory ``"shared"``; memories of different sizes on one sequencer are
  held to the smallest. A ``Memory`` read by outputs of two sequencers is
  refused until the check of what it holds for all of them comes, in a
  later release.
- One controller holds all its lines to one count of tones, so the banks of
  one sequencer must hold one count.
- The quantum side is an element's drive and readout ports. Coupling lines
  and other modalities are not composed yet.
- The planned MLIR form is a standalone ``electronics`` dialect (ops
  ``electronics.component``, ``electronics.instance``, ``electronics.line``
  and ``electronics.wire``; attributes ``#electronics.*``), which does not
  depend on Pulse and which Pulse depends on, in a later release.
