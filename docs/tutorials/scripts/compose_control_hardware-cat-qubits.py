# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose Your Control Hardware from Parts (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/compose_control_hardware.html?target=cat-qubits

Generated from docs/tutorials/compose_control_hardware.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The instruments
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


# %% Wire them to the chip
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

# Prints, wrapped here, with ... for text left out:
#   shared (one object, used by several):
#     qa.sequencer: qa.probe, qa.read
#     qa.tones: qa.probe, qa.read
#   wires:
#     qa.read -> awg.cores[0].sequencer via link 100 ns
#     qa.read -> awg.cores[1].sequencer via link 100 ns
#   lines:
#     awg.cores[0].out -> element 4 drive via Attenuator 0, Cable 20: 20
#       ns, -23 dB
#     awg.cores[1].out -> element 0 drive via Attenuator 0, Cable 20: 20
#       ns, -23 dB
#     qa.probe -> element 4 readout via Cable 12: 12 ns, +0 dB
#     element 4 readout -> qa.read via Cable 16, Amplifier 0: 16 ns, +40 dB


# %% Where each number comes from
keys = ("timestep", "shortest", "round trip", "feedback", "wire")
for line in rack.explain().splitlines():
    if line.strip().startswith(keys):
        print(line.strip())

# Prints, wrapped here, with ... for text left out:
#   timestep 2 cycles <- lcm of 8-sample grid of awg.cores[0].i at 4
#     samples per cycle = 2; 8-sample grid of awg.cores[0].q at 4
#     samples per cycle = 2; issue every 1
#   shortest pulse 8 cycles <- 32 samples of awg.cores[0].i at 4 samples
#     per cycle
#   timestep 2 cycles <- lcm of 8-sample grid of awg.cores[1].i at 4
#     samples per cycle = 2; 8-sample grid of awg.cores[1].q at 4
#     samples per cycle = 2; issue every 1
#   shortest pulse 8 cycles <- 32 samples of awg.cores[1].i at 4 samples
#     per cycle
#   timestep 4 cycles <- lcm of 1-sample grid of qa.probe.dacs[0] at 4
#     samples per cycle = 1; issue every 4
#   round trip of element 4: 28 ns = probe 12 ns derived + return 16 ns
#     derived; return delay 28 ns
#   feedback 228 ns = 114 cycles <- round trip 28 + ADC 60 +
#     discriminator 140 (qa.read)
#   wire qa.read -> awg.cores[0].sequencer via link 100 ns: measured 330
#     ns, 2 ns above the 328 ns derived (probe line 12 + return line 16
#     + ADC 60 + discriminator 140 + link 100); using 330 ns = 165
#     cycles
#   wire qa.read -> awg.cores[1].sequencer via link 100 ns: 328 ns
#     derived (round trip 28 + ADC 60 + discriminator 140 + link 100),
#     not measured; using 328 ns = 164 cycles


# %% Compile a feedback round against it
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

# Prints:
#   0.5
#   drive    qudit  0     0.0 ->   40.0 ns
#   drive    qudit  4    40.0 ->   60.0 ns
#   wait     qudit  4    60.0 ->  540.0 ns
#   drive    qudit  4   540.0 ->  560.0 ns
#   readout  qudit  4   568.0 ->  768.0 ns
#   drive    qudit  4  1100.0 -> 1140.0 ns


# %% A latency drifts
later = rack.with_measured({links[0]: 410.0})
for latency, parts in ((330, rack), (410, later)):
    on_chip = chip.replace(control_system=parts.control_system)
    *_, probe, act = reset_round.lower(*handles(on_chip)).schedule
    gap_ns = (act.start - probe.end) / on_chip.clock_ghz
    print(f"link measured at {latency} ns: the drive leaves {gap_ns:g} ns after the probe ends")

# Prints:
#   link measured at 330 ns: the drive leaves 332 ns after the probe ends
#   link measured at 410 ns: the drive leaves 412 ns after the probe ends


# %% What the parts refuse
try:
    rack.with_measured({links[1]: 300.0})
except pulse.InvalidValueError as error:
    print(error)

# Prints, wrapped here, with ... for text left out:
#   wire qa.read -> awg.cores[1].sequencer via link 100 ns: measured 300 ns, below
#     the 328 ns its parts take (probe line 12 + return line 16 + ADC 60 +
#     discriminator 140 + link 100); a measured latency is at least what the parts
#     derive: check the measurement or the parts


from cudaq_pulse.controller import ControllerLimitError


@pulse.kernel
def blip(qudit):
    drive(get_drive_line(qudit), square(12 * pulse.ns, 0.1))


try:
    blip.lower(handles(chip)[-1])
except ControllerLimitError as error:
    print(sorted({entry["limit"] for entry in error.exceeded}))

# Prints:
#   ['min_pulse_cycles']
