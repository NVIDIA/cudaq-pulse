# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose control hardware from parts, and compile against what it derives.

A four-core AWG is declared once as a component
(each core a sequencer, two DACs, a bank of tones and a waveform memory),
beside a readout unit and a bespoke tile whose two outputs share one tone
bank and one memory. Drive lines run from outputs to the quantum elements;
each readout has a probe line from the readout unit to the element and a
return line back to it. Wires carry the measured bit to the AWG core and to
the tile, one of them with a measured latency. The system derives a
``pulse.ControlSystem`` (each controller delays its lines so that all
reach the elements at once), says where each number comes from, and an
active reset across instruments compiles against it: the conditional drive
leaves the core on its grid, the wire's latency after the probe ends.
"""

import math

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, ReadoutLine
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
    replace,
)
from cudaq_pulse.quantum_systems import PhysicalQudit

lab_clock = Reference(0.1)  # a 100 MHz reference every instrument locks to


class AWGCore(Component):
    """One core: a 300 MHz sequencer, I and Q DACs at 2.4 GSa/s that start
    waveforms every 16 samples and play at least 32, and four tones."""

    sequencer = Sequencer(0.3, reference=lab_clock)
    tones = Tones(4)
    memory = Memory(64_000_000)
    i = DAC(2.4, grid_samples=16, min_samples=32)
    q = DAC(2.4, grid_samples=16, min_samples=32)
    out = Output(sequencer, (i, q), tones, memory)


class FourCoreAWG(Component):
    cores = [AWGCore(), AWGCore(), AWGCore(), AWGCore()]


class ReadoutUnit(Component):
    """A readout unit: one bank of eight tones that the probe output plays
    and the input demodulates, and a discriminator 140 ns after the ADC."""

    sequencer = Sequencer(0.5, reference=lab_clock, issue_cycles=4)
    tones = Tones(8)
    probe = Output(sequencer, (DAC(2.0),), tones, Memory(1 << 20))
    discriminator = Discriminator(140.0)
    read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, tones)


class Tile(Component):
    """A bespoke tile: two outputs of one sequencer share one bank of tones
    and one waveform memory, because they are given the same objects."""

    sequencer = Sequencer(0.6, reference=lab_clock)
    tones = Tones(4)
    memory = Memory(1 << 20)
    a = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)
    b = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)


awg, qa, tile = FourCoreAWG(), ReadoutUnit(), Tile()
assert awg.cores[0].tones is not awg.cores[1].tones  # each core owns its bank
assert tile.a.tones is tile.b.tones  # the tile's outputs share theirs

# A core with a larger bank, swapped deep inside a copy; the original keeps four.
larger = replace(awg, lambda h: h.cores[3].tones, Tones(16))
assert larger.cores[3].out.tones.count == 16 and awg.cores[3].tones.count == 4

q = [QuantumElement(k) for k in range(3)]
dio = Wire(qa.read, awg.cores[0].sequencer, via=DigitalLink(100.0))
serdes = Wire(qa.discriminator, tile.sequencer, via=DigitalLink(30.0))
system = System(
    parts={"lab_clock": lab_clock, "awg": awg, "qa": qa, "tile": tile},
    lines=[
        Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), q[0].drive),
        Line(tile.a, Cable(10.0, loss_db=1), q[1].drive),
        Line(tile.b, Cable(10.0, loss_db=1), q[2].drive),
        *[Line(qa.probe, Cable(12.0), q[k].readout) for k in range(3)],
        *[Line(q[k].readout, Cable(16.0), Amplifier(40), qa.read) for k in range(3)],
    ],
    wires=[dio, serdes],
    measured={dio: 330.0},  # 2 ns above what the parts add up to
)
print(system.graph())
print()
print(system.explain())
print()

control_system = system.control_system
core, readout_unit, bespoke = control_system.controllers
assert core.cycles_per_timestep == 2 and core.min_pulse_cycles == 4
# 228 ns at 0.5 GHz, from the end of a probe at its output: the round trip
# (12 ns out, 16 ns back), the ADC and the discriminator.
assert readout_unit.feedback_latency_cycles == 114
assert readout_unit.peer_latency_cycles == {0: 51, 2: 15}
# Each controller adds to a line the longest line's 20 ns minus its own, so
# every line reaches its element at once: 8 ns to the 12 ns probe line, 10
# ns to the tile's 10 ns lines, none to the core's 20 ns line. The return
# delay of each element is its round trip: an acquisition of its probe
# opens that long after its offset, when what comes back reaches the input.
assert tuple(readout_unit.readout_lines) == (
    ReadoutLine([0, 1, 2], delay_ns=8.0, max_concurrent_tones=3, return_delay_ns=28.0),
)
assert tuple(core.drive_lines) == (DriveLine(0),)
assert tuple(bespoke.drive_lines) == (DriveLine(1, delay_ns=10.0), DriveLine(2, delay_ns=10.0))
assert bespoke.waveform_memory == "shared" and bespoke.max_frequencies_per_line == 4

qudits = {
    k: PhysicalQudit(k, 5.0e9 + 0.2e9 * k, 50.0, 30.0, anharmonicity_hz=-2.0e8) for k in range(3)
}
qs = pulse.quantum_system(
    name="composed", qudits=qudits, clock_ghz=3.0, control_system=control_system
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


scheduled = active_reset.lower(qs.qudits[0])
for event in scheduled.schedule:
    print(
        f"{event.kind:8} qudit {event.qudit}  {event.start / 3.0:7.2f} -> {event.end / 3.0:7.2f} ns"
    )

# Program cycles at 3 GHz. Each start is when the pulse leaves its
# controller, its line's delay added: the probe leaves the readout unit 8 ns
# after the drive ends at the core, and both reach the qudit 20 ns after
# they leave an undelayed line, the probe 12 ns after it leaves. The
# conditional drive leaves the core on its grid of 2 cycles at 0.3 GHz (20
# program cycles), at least the wire's 330 ns after the probe ends.
first, probe, conditional = scheduled.schedule
assert probe.start == first.end + 8 * 3
assert first.end + 20 * 3 == probe.start + 12 * 3  # one time at the qudit
assert conditional.start == math.ceil((probe.end + 330 * 3) / 20) * 20
print(
    f"the conditional drive leaves the core {(conditional.start - probe.end) / 3.0:.2f} ns "
    "after the probe ends"
)
