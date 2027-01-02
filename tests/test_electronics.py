# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pulse.electronics: control hardware composed from parts, and the control system it derives."""

import math
import subprocess
import sys
from collections import UserList
from typing import Any

import cudaq_pulse as pulse
import numpy as np
import pytest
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
    FineDelay,
    Input,
    Line,
    Memory,
    Output,
    Port,
    QuantumElement,
    Reference,
    Sequencer,
    Stage,
    System,
    Tones,
    Wire,
    replace,
)
from cudaq_pulse.quantum_systems import PhysicalQudit

LAB_CLOCK = Reference(0.1)


class AWGCore(Component):
    sequencer = Sequencer(0.3, reference=LAB_CLOCK)
    tones = Tones(4)
    memory = Memory(64_000_000)
    i = DAC(2.4, grid_samples=16, min_samples=32)
    q = DAC(2.4, grid_samples=16, min_samples=32)
    out = Output(sequencer, (i, q), tones, memory)


class FourCoreAWG(Component):
    cores = [AWGCore(), AWGCore(), AWGCore(), AWGCore()]


class ReadoutUnit(Component):
    sequencer = Sequencer(0.5, reference=LAB_CLOCK, issue_cycles=4)
    tones = Tones(8)
    probe = Output(sequencer, (DAC(2.0),), tones, Memory(1 << 20))
    discriminator = Discriminator(140.0)
    read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, tones)


class Tile(Component):
    sequencer = Sequencer(0.6, reference=LAB_CLOCK)
    tones = Tones(4)
    memory = Memory(1 << 20)
    a = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)
    b = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)


def _system(measured_ns=330.0):
    awg, qa, tile = FourCoreAWG(), ReadoutUnit(), Tile()
    q = [QuantumElement(k) for k in range(3)]
    dio = Wire(qa.read, awg.cores[0].sequencer, via=DigitalLink(100.0))
    serdes = Wire(qa.discriminator, tile.sequencer, via=DigitalLink(30.0))
    system = System(
        parts={"lab_clock": LAB_CLOCK, "awg": awg, "qa": qa, "tile": tile},
        lines=[
            Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), q[0].drive),
            Line(tile.a, Cable(10.0), q[1].drive),
            Line(tile.b, Cable(10.0), q[2].drive),
            *[Line(qa.probe, Cable(12.0), q[k].readout) for k in range(3)],
            *[Line(q[k].readout, Cable(16.0), Amplifier(40), qa.read) for k in range(3)],
        ],
        wires=[dio, serdes],
        measured={} if measured_ns is None else {dio: measured_ns},
    )
    return system, dio, serdes


# ---- ownership, swaps, the selector, sharing -----------------------------------


def test_each_instance_owns_a_copy_and_keeps_the_sharing_inside():
    a, b = AWGCore(), AWGCore()
    assert a.tones is not b.tones and a.sequencer is not b.sequencer
    assert a.out.tones is a.tones and a.out.sequencer is a.sequencer
    assert a.out.dacs == (a.i, a.q)
    # A part only referred to stays the same object.
    assert a.sequencer.reference is b.sequencer.reference is LAB_CLOCK
    # The class's own parts are a template, never used by an instance.
    assert a.tones is not AWGCore.tones


def test_parts_made_inside_a_declared_part_are_owned_too():
    one, two = Tile(), Tile()
    assert one.a.dacs[0] is not two.a.dacs[0]
    assert one.a.tones is one.b.tones and one.a.memory is one.b.memory
    first, second = ReadoutUnit(), ReadoutUnit()
    assert first.read.adc is not second.read.adc


def test_nested_components_are_copied_whole():
    one, two = FourCoreAWG(), FourCoreAWG()
    assert one.cores[0] is not two.cores[0]
    assert one.cores[0].tones is not one.cores[1].tones
    assert one.cores[3].out.tones is one.cores[3].tones


def test_a_swap_replaces_the_part_everywhere_it_was_used():
    bank = Tones(16)
    core = AWGCore(tones=bank)
    assert core.tones is bank and core.out.tones is bank
    assert AWGCore().tones.count == 4


def test_a_swap_names_a_declared_part_of_the_same_type():
    with pytest.raises(pulse.InvalidValueError, match="AWGCore has no part 'nco'; its parts are"):
        AWGCore(nco=Tones(2))
    with pytest.raises(pulse.InvalidTypeError, match="AWGCore.tones is a Tones; a swap must"):
        AWGCore(tones=Memory(8))


def test_a_component_is_read_only():
    core = AWGCore()
    with pytest.raises(AttributeError, match="read-only"):
        core.tones = Tones(8)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        core.sequencer.clock_ghz = 1.0  # type: ignore[misc]


def test_the_selector_replaces_a_deep_part_in_a_copy():
    awg = FourCoreAWG()
    bigger = replace(awg, lambda h: h.cores[2].tones, Tones(16))
    assert bigger.cores[2].tones.count == 16 and bigger.cores[2].out.tones is bigger.cores[2].tones
    assert awg.cores[2].tones.count == 4
    assert bigger.cores[0] is not awg.cores[0] and bigger.cores[0].tones.count == 4
    assert bigger.cores[0].sequencer.reference is LAB_CLOCK


def test_a_replacement_of_the_wrong_type_names_where_the_part_sits():
    awg = FourCoreAWG()
    with pytest.raises(pulse.InvalidTypeError, match=r"^cores\[1\]\.tones is a Tones; .*got 5$"):
        replace(awg, lambda h: h.cores[1].tones, 5)
    # The object given is itself the part replaced: it has no address.
    with pytest.raises(pulse.InvalidTypeError, match="^Tones is a Tones; a swap must"):
        replace(Tones(4), lambda t: t, 5)


def test_a_selector_that_returns_a_list_replaces_each_part():
    awg = FourCoreAWG()
    each = replace(awg, lambda h: [c.tones for c in h.cores[:2]], Tones(8))
    assert [c.tones.count for c in each.cores] == [8, 8, 4, 4]
    assert each.cores[0].tones is not each.cores[1].tones
    bank = Tones(8)
    shared = replace(awg, lambda h: [c.tones for c in h.cores[:2]], [bank, bank])
    assert shared.cores[0].tones is shared.cores[1].tones
    # A copy of the given part: another call given it does not share it.
    assert shared.cores[0].tones is not bank
    assert shared.cores[1].out.tones is shared.cores[1].tones


@pytest.mark.parametrize("select", ["tones", None])
def test_replace_requires_a_callable_selector(select):
    with pytest.raises(pulse.InvalidTypeError, match="lambda") as exc:
        replace(AWGCore(), select, Tones(8))
    assert repr(select) in str(exc.value)


def test_replace_passes_on_errors_from_the_selector():
    with pytest.raises(AttributeError, match="tonse"):
        replace(AWGCore(), lambda c: c.tonse, Tones(8))  # type: ignore[attr-defined]


def test_the_selector_must_pick_a_part_the_object_owns():
    awg = FourCoreAWG()
    with pytest.raises(pulse.InvalidValueError, match="not a part FourCoreAWG owns"):
        replace(awg, lambda h: Tones(3), Tones(8))
    with pytest.raises(pulse.InvalidValueError, match="picked 2 parts and 1 replacements"):
        replace(awg, lambda h: [h.cores[0].tones, h.cores[1].tones], [Tones(8)])


def test_sharing_and_wires_are_in_one_graph_listing():
    system, _, _ = _system()
    text = system.graph()
    assert "  tile.tones: tile.a, tile.b" in text
    assert "  tile.memory: tile.a, tile.b" in text
    assert "  qa.read -> awg.cores[0].sequencer via link 100 ns" in text
    assert "  qa.discriminator -> tile.sequencer via link 30 ns" in text
    assert "  awg.cores[0].out -> element 0 drive via Attenuator 0, Cable 20: 20 ns, -23 dB" in text
    assert "  qa.probe -> element 1 readout via Cable 12: 12 ns, +0 dB" in text
    assert "  element 2 readout -> qa.read via Cable 16, Amplifier 0: 16 ns, +40 dB" in text


def test_a_wire_declared_inside_a_component_is_found():
    class Instrument(Component):
        sequencer = Sequencer(0.5)
        discriminator = Discriminator(40.0)
        tones = Tones(2)
        read = Input(sequencer, ADC(2.0), discriminator, tones)
        out = Output(sequencer, (DAC(2.0),), tones, Memory(1024))
        probe = Output(sequencer, (DAC(2.0),), tones, Memory(1024))
        loop = Wire(read, sequencer)

    unit = Instrument()
    assert unit.loop.source is unit.read and unit.loop.target is unit.sequencer
    system = System(
        parts={"unit": unit},
        lines=[
            Line(unit.out, QuantumElement(0).drive),
            Line(unit.probe, QuantumElement(0).readout),
            Line(QuantumElement(0).readout, unit.read),
        ],
    )
    assert system.wires == (unit.loop,)
    assert system.control_system.controllers[0].feedback_latency_cycles == 20


# ---- ports and lines -----------------------------------------------------------


def test_a_bank_is_indexed_by_tone_with_bounds():
    bank = Tones(4)
    assert bank[2] == Port(bank, "tone", 2)
    assert len(bank) == 4 and list(bank)[3] == bank[3]
    with pytest.raises(pulse.IndexOutOfRangeError, match=r"tones\[4\] is out of range: .* 4 tones"):
        bank[4]
    with pytest.raises(IndexError):
        bank[-1]


def test_element_ports_compare_by_index():
    assert QuantumElement(3).drive == QuantumElement(3).drive
    assert QuantumElement(3).drive != QuantumElement(3).readout
    assert repr(QuantumElement(3).readout) == "QuantumElement(3).readout"


def test_a_line_takes_its_kind_and_delay_from_its_ends_and_stages():
    core, qa = AWGCore(), ReadoutUnit()
    drive = Line(core.out, Attenuator(20), Cable(14.2, loss_db=3), QuantumElement(0).drive)
    assert (drive.kind, drive.element, drive.hardware) == ("drive", 0, core.out)
    assert drive.delay_ns == pytest.approx(14.2) and drive.gain_db == pytest.approx(-23)
    read = Line(
        QuantumElement(1).readout,
        Stage(delay_ns=2.0, band_hz=(4e9, 8e9)),
        Amplifier(30, delay_ns=1.5),
        qa.read,
    )
    assert (read.kind, read.element, read.delay_ns) == ("return", 1, 3.5)
    probe = Line(qa.probe, Cable(9.0), QuantumElement(1).readout)
    assert (probe.kind, probe.element, probe.hardware) == ("probe", 1, qa.probe)


def test_a_line_must_end_on_the_right_port():
    core, qa = AWGCore(), ReadoutUnit()
    with pytest.raises(pulse.InvalidTypeError, match="from an Output to an element's port"):
        Line(qa.read, QuantumElement(0).drive)
    with pytest.raises(
        pulse.InvalidValueError, match="one into an Input starts from its readout port"
    ):
        Line(QuantumElement(0).drive, qa.read)
    with pytest.raises(pulse.InvalidTypeError, match="stage 0 of a Line must be a Stage"):
        Line(core.out, core.tones, QuantumElement(0).drive)  # type: ignore[arg-type]


def test_part_values_are_checked_where_they_are_made():
    with pytest.raises(pulse.InvalidValueError, match="Sequencer.clock_ghz must be positive"):
        Sequencer(0.0)
    with pytest.raises(pulse.InvalidValueError, match="Tones.count must be at least 1"):
        Tones(0)
    with pytest.raises(pulse.InvalidTypeError, match="Output.tones must be a Tones"):
        Output(Sequencer(1.0), (DAC(1.0),), Memory(4), Memory(4))  # type: ignore[arg-type]


def test_output_dacs_validation():
    sequencer = Sequencer(1.0)
    tones = Tones(2)
    memory = Memory(1024)
    i = DAC(2.0)
    q = DAC(2.0)

    assert Output(sequencer, (i,), tones, memory).dacs == (i,)
    assert Output(sequencer, (i, q), tones, memory).dacs == (i, q)

    with pytest.raises(pulse.InvalidValueError, match="one or two DACs"):
        Output(sequencer, (i, q, DAC(2.0)), tones, memory)

    with pytest.raises(pulse.InvalidValueError, match="separate DACs"):
        Output(sequencer, (i, i), tones, memory)


def test_parts_take_numpy_numbers_and_store_plain_ones():
    n: Any = np.int64(4)
    x: Any = np.float32(2.5)
    band: Any = np.array([4e9, 8e9])
    # The repr of a NumPy number names its type, so equal reprs mean plain numbers.
    for made, plain in (
        (Tones(n), Tones(4)),
        (Tones(8)[n], Tones(8)[4]),
        (Memory(n), Memory(4)),
        (Sequencer(x, issue_cycles=n), Sequencer(2.5, issue_cycles=4)),
        (DAC(x, grid_samples=n, min_samples=n), DAC(2.5, grid_samples=4, min_samples=4)),
        (QuantumElement(n), QuantumElement(4)),
        (Stage(x, gain_db=-x, band_hz=band), Stage(2.5, gain_db=-2.5, band_hz=(4e9, 8e9))),
        (Stage(band_hz=(n, x * 2)), Stage(band_hz=(4, 5))),
    ):
        assert repr(made) == repr(plain)
    # An index is written into its repr as text, so its type is checked here.
    assert type(Tones(8)[n].index) is int and type(QuantumElement(n).index) is int


def test_parts_refuse_numpy_values_of_the_wrong_kind():
    yes: Any = np.bool_(True)
    x: Any = np.float32(4)
    for make in (
        lambda: Tones(yes),
        lambda: Tones(4)[yes],
        lambda: DAC(yes),
        lambda: Tones(x),
        lambda: Tones(8)[x],
    ):
        with pytest.raises(pulse.InvalidTypeError):
            make()
    bands: Any = (np.array([4e9]), np.array([True, True]), np.zeros((2, 2)), np.float64(4e9))
    for band in bands:
        with pytest.raises(pulse.InvalidTypeError, match=r"Stage.band_hz must be \(low, high\)"):
            Stage(band_hz=band)


# ---- clock rules ---------------------------------------------------------------


def test_a_sequencer_clock_must_be_a_whole_multiple_of_its_reference():
    core = AWGCore(sequencer=Sequencer(0.35, reference=LAB_CLOCK))
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"core\.sequencer: its 0\.35 GHz clock is not a whole multiple of its 0\.1 GHz "
        r"reference lab_clock",
    ):
        System(
            parts={"lab_clock": LAB_CLOCK, "core": core},
            lines=[Line(core.out, QuantumElement(0).drive)],
        )


def test_a_timestep_is_the_fewest_whole_cycles_that_are_whole_sample_grids():
    # A 12-sample grid at 8 samples per cycle is 3 cycles (two grids).
    core = AWGCore(i=DAC(2.4, grid_samples=12), q=DAC(2.4, grid_samples=12))
    system = System(parts={"core": core}, lines=[Line(core.out, QuantumElement(0).drive)])
    assert system.control_system.controllers[0].cycles_per_timestep == 3
    assert "12-sample grid of core.i at 8 samples per cycle = 3" in system.explain()
    # 2.4 GS/s on a 1 GHz sequencer, as a Controller takes it: 5 cycles are
    # 12 samples.
    out = Output(Sequencer(1.0), (DAC(2.4),), Tones(1), Memory(64))
    (made,) = System(
        parts={"out": out}, lines=[Line(out, QuantumElement(0).drive)]
    ).control_system.controllers
    assert (made.sample_rate_ghz, made.cycles_per_timestep) == (2.4, 5)
    with pytest.raises(
        pulse.InvalidValueError, match=r"its 2\.4000001 GHz rate has no whole-sample"
    ):
        odd = Output(Sequencer(1.0), (DAC(2.4000001),), Tones(1), Memory(64))
        System(parts={"odd": odd}, lines=[Line(odd, QuantumElement(0).drive)])


def test_the_lines_of_one_sequencer_sample_at_one_rate():
    core = AWGCore(q=DAC(1.2, grid_samples=8))
    with pytest.raises(
        pulse.InvalidValueError, match=r"core\.i runs at 2\.4 GHz and core\.q at 1\.2"
    ):
        System(parts={"core": core}, lines=[Line(core.out, QuantumElement(0).drive)])


# ---- what a system checks ------------------------------------------------------


def test_system_parts_validation():
    out = Output(Sequencer(1.0), DAC(2.0), Tones(2), Memory(1024))
    lines = [Line(out, QuantumElement(0).drive)]

    assert System(parts={"out": out}, lines=lines).lines == tuple(lines)

    with pytest.raises(pulse.InvalidTypeError, match=r"System\.parts\['spare'\].*got 3"):
        System(parts={"out": out, "spare": 3}, lines=lines)

    with pytest.raises(pulse.InvalidTypeError, match=r"System\.parts\['notes'\].*rack 2"):
        System(parts={"out": out, "notes": "rack 2"}, lines=lines)

    with pytest.raises(pulse.InvalidValueError, match="name must not be empty"):
        System(parts={"out": out, "": Tones(2)}, lines=lines)

    with pytest.raises(pulse.InvalidTypeError, match="keyed by name"):
        System(parts={"out": out, 1: Tones(2)}, lines=lines)


@pytest.mark.parametrize("spare", [[], ()])
def test_system_accepts_empty_part_collections(spare):
    out = Output(Sequencer(1.0), DAC(2.0), Tones(2), Memory(1024))
    lines = [Line(out, QuantumElement(0).drive)]

    system = System(parts={"out": out, "spare": spare}, lines=lines)
    assert system.parts["spare"] == ()
    assert system.lines == tuple(lines)


def test_a_line_from_hardware_outside_the_parts_is_refused():
    core = AWGCore()
    with pytest.raises(
        pulse.InvalidValueError, match="the Output of the drive line of element 0 is not"
    ):
        System(parts={}, lines=[Line(core.out, QuantumElement(0).drive)])


def test_lines_and_wires_are_lists_not_a_single_object_or_none():
    sequencer, tones = Sequencer(1.0), Tones(2)
    out = Output(sequencer, DAC(2.0), tones, Memory(1024))
    read = Input(sequencer, ADC(2.0), Discriminator(100.0), tones)
    drive = Line(out, QuantumElement(0).drive)
    wire = Wire(read, sequencer)
    parts = {"out": out, "read": read}
    with pytest.raises(pulse.InvalidTypeError, match=r"System\.lines .*give lines=\[line\]"):
        System(parts=parts, lines=drive)
    with pytest.raises(pulse.InvalidTypeError, match=r"System\.lines .*None"):
        System(parts=parts, lines=None)
    with pytest.raises(pulse.InvalidTypeError, match=r"System\.wires .*give wires=\[wire\]"):
        System(parts=parts, lines=[drive], wires=wire)
    # A tuple works as a list does.
    assert System(parts=parts, lines=(drive,)).lines == (drive,)
    assert System(parts=parts, lines=UserList([drive]), wires=UserList()).lines == (drive,)


def test_an_element_has_one_line_of_each_kind():
    core = AWGCore()
    with pytest.raises(pulse.InvalidValueError, match="element 0 has two drive lines"):
        System(
            parts={"core": core},
            lines=[
                Line(core.out, QuantumElement(0).drive),
                Line(core.out, QuantumElement(0).drive),
            ],
        )


def test_one_output_to_several_elements_is_one_shared_line_of_one_delay():
    core = AWGCore()
    system = System(
        parts={"core": core},
        lines=[
            Line(core.out, Cable(20.0), QuantumElement(0).drive),
            Line(core.out, Cable(20.0), QuantumElement(1).drive),
        ],
    )
    (line,) = system.control_system.controllers[0].drive_lines
    # The longest line: its controller adds no delay.
    assert line == DriveLine([0, 1], max_concurrent_tones=2)
    with pytest.raises(
        pulse.InvalidValueError, match=r"over drive lines of different delays \(20 ns, 10 ns\)"
    ):
        System(
            parts={"core": core},
            lines=[
                Line(core.out, Cable(20.0), QuantumElement(0).drive),
                Line(core.out, Cable(10.0), QuantumElement(1).drive),
            ],
        )


# ---- measured values -----------------------------------------------------------


def test_a_measured_latency_below_the_derived_bound_is_an_error_naming_the_wire():
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"wire qa\.read -> awg\.cores\[0\]\.sequencer via link 100 ns: measured 250 ns, "
        r"below the 328 ns its parts take \(probe line 12 \+ return line 16 \+ ADC 60 \+ "
        r"discriminator 140 \+ link 100\)",
    ):
        _system(measured_ns=250.0)


def test_a_measured_latency_above_the_bound_is_used_and_the_gap_reported():
    system, dio, _ = _system(measured_ns=330.0)
    assert "measured 330 ns, 2 ns above the 328 ns derived" in system.explain()
    qa = system.control_system.controllers[1]
    # 330 ns at 0.5 GHz is 165 cycles, 114 of them the feedback latency
    # (228 ns: the round trip, the ADC and the discriminator).
    assert qa.feedback_latency_cycles == 114
    assert qa.peer_latency_cycles == {0: 51, 2: 15}
    # Re-measured: the same system derived again.
    later = system.with_measured({dio: 340.0})
    assert later.control_system.controllers[1].peer_latency_cycles == {0: 56, 2: 15}
    assert system.measured == {dio: 330.0}


def test_measured_names_a_wire_of_the_system():
    system, _, _ = _system()
    stray = Wire(Discriminator(1.0), Sequencer(1.0))
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"measured names wire Discriminator\(latency_ns=1\.0\) -> "
        r"Sequencer\(clock_ghz=1\.0, .*\), which the system does not have",
    ):
        system.with_measured({stray: 10.0})


# ---- provenance and lowering ---------------------------------------------------


def test_every_derived_number_says_where_it_comes_from():
    system, _, _ = _system()
    text = system.explain()
    for line in (
        "awg.cores[0].sequencer -> controllers[0] at 0.3 GHz",
        "  sample rate 2.4 GHz <- awg.cores[0].i, awg.cores[0].q",
        "  timestep 2 cycles <- lcm of 16-sample grid of awg.cores[0].i at 8 samples per cycle "
        "= 2; 16-sample grid of awg.cores[0].q at 8 samples per cycle = 2; issue every 1",
        "  shortest pulse 4 cycles <- 32 samples of awg.cores[0].i at 8 samples per cycle",
        "line delays: each controller adds to a line the longest line's 20 ns (drive line of "
        "element 0) minus its own, so that every line reaches its element at once",
        "  drive line of element 0: 20 ns <- Attenuator 0 + Cable 20; delay 0 ns = 20 ns - 20 ns",
        "  probe line of elements 0, 1, 2: 12 ns <- Cable 12; delay 8 ns = 20 ns - 12 ns = 1 "
        "timesteps of 8 ns",
        "    round trip of element 1: 28 ns = probe 12 ns derived + return 16 ns derived; "
        "return delay 28 ns",
        "  feedback 228 ns = 114 cycles <- round trip 28 + ADC 60 + discriminator 140 (qa.read)",
        "  drive line of element 1: 10 ns <- Cable 10; delay 10 ns = 20 ns - 10 ns = 3 timesteps "
        "of 3.33333 ns",
        "  waveform memory shared, 1048576 samples <- tile.memory used by tile.a, tile.b",
        "reference clock 0.1 GHz <- lab_clock, shared by every sequencer",
    ):
        assert line in text.splitlines(), line
    assert "tile.tones: one bank of 4 tones shared by tile.a, tile.b" in text
    assert "comes in a later release" in text


def test_the_system_lowers_to_todays_controllers():
    system, _, _ = _system()
    cs = system.control_system
    assert isinstance(cs, pulse.ControlSystem) and cs.reference_clock_ghz == 0.1
    core, qa, tile = cs.controllers
    assert (core.model, qa.model, tile.model) == (
        "awg.cores[0].sequencer",
        "qa.sequencer",
        "tile.sequencer",
    )
    assert (core.clock_ghz, core.sample_rate_ghz, core.cycles_per_timestep) == (0.3, 2.4, 2)
    assert (core.min_pulse_cycles, core.max_frequencies_per_line) == (4, 4)
    assert (core.waveform_memory, core.waveform_memory_samples) == ("per_line", 64_000_000)
    # Each line is delayed to the longest, the core's 20 ns.
    assert tuple(core.drive_lines) == (DriveLine(0),)
    assert core.max_fine_delay_ns == 0
    assert (qa.clock_ghz, qa.sample_rate_ghz, qa.cycles_per_timestep) == (0.5, 2.0, 4)
    assert tuple(qa.readout_lines) == (
        ReadoutLine([0, 1, 2], delay_ns=8.0, max_concurrent_tones=3, return_delay_ns=28.0),
    )
    assert tile.waveform_memory == "shared" and tile.max_frequencies_per_line == 4
    assert tuple(tile.drive_lines) == (DriveLine(1, delay_ns=10.0), DriveLine(2, delay_ns=10.0))
    # The other cores play no line and are not lowered.
    assert len(cs.controllers) == 3


def test_sequencers_without_one_reference_lower_without_a_reference_clock():
    core = AWGCore(sequencer=Sequencer(0.3))
    system = System(parts={"core": core}, lines=[Line(core.out, QuantumElement(0).drive)])
    assert system.control_system.reference_clock_ghz is None
    assert "reference clock none" in system.explain()


# ---- end to end ----------------------------------------------------------------


def _reset(system, target):
    """The schedule of a reset of qudit *target* on the readout of qudit 0."""
    qudits = {
        k: PhysicalQudit(k, 5.0e9 + 0.2e9 * k, 50.0, 30.0, anharmonicity_hz=-2.0e8)
        for k in range(3)
    }
    qs = pulse.quantum_system(
        name="composed", qudits=qudits, clock_ghz=3.0, control_system=system.control_system
    )

    @pulse.kernel
    def reset_self(q0):
        d0 = get_drive_line(q0)  # noqa: F821
        r0 = get_readout_line(q0)  # noqa: F821
        pi = gaussian(40 * pulse.ns, 0.5, 10.0)  # noqa: F821
        drive(d0, pi)  # noqa: F821
        sync(d0, r0)  # noqa: F821
        if readout(r0, square(400 * pulse.ns, 0.05)):  # noqa: F821
            drive(d0, pi)  # noqa: F821

    @pulse.kernel
    def reset_other(q0, q):
        d0 = get_drive_line(q0)  # noqa: F821
        d = get_drive_line(q)  # noqa: F821
        r0 = get_readout_line(q0)  # noqa: F821
        pi = gaussian(40 * pulse.ns, 0.5, 10.0)  # noqa: F821
        drive(d0, pi)  # noqa: F821
        sync(d0, r0)  # noqa: F821
        if readout(r0, square(400 * pulse.ns, 0.05)):  # noqa: F821
            drive(d, pi)  # noqa: F821

    if target == 0:
        events = reset_self.lower(qs.qudits[0]).schedule
    else:
        events = reset_other.lower(qs.qudits[0], qs.qudits[target]).schedule
    (measured,) = [e for e in events if e.kind == "readout"]
    return measured, [e for e in events if e.kind == "drive" and e.qudit == target][-1]


@pytest.mark.parametrize(
    ("measured_ns", "target", "latency_ns", "delay_ns", "grid"),
    [
        # The core's grid: 2 cycles at 0.3 GHz, 20 program cycles at 3 GHz.
        # Its line is the longest, so its controller adds no delay to it.
        pytest.param(330.0, 0, 330.0, 0.0, 20, id="core-measured"),
        pytest.param(None, 0, 328.0, 0.0, 20, id="core-derived"),
        # The tile's: 2 cycles at 0.6 GHz, 10 program cycles; its 10 ns
        # line is delayed 10 ns to the longest's 20.
        pytest.param(None, 2, 258.0, 10.0, 10, id="tile-derived"),
    ],
)
def test_a_cross_instrument_reset_waits_the_wire_latency_on_the_grid(
    measured_ns, target, latency_ns, delay_ns, grid
):
    system, _, _ = _system(measured_ns)
    ended, conditional = _reset(system, target)
    # Program cycles at 3 GHz. A start is when the pulse leaves its output,
    # its line's delay added to the time it is scheduled at: the first step
    # of its sequencer's grid at least the wire's latency after the probe
    # ends at its output.
    scheduled = conditional.start - round(delay_ns * 3)
    assert scheduled == math.ceil((ended.end + latency_ns * 3) / grid) * grid


# ---- loading -------------------------------------------------------------------


def test_importing_cudaq_pulse_does_not_load_electronics():
    code = (
        "import sys, cudaq_pulse as p\n"
        "before = 'cudaq_pulse.electronics' in sys.modules\n"
        "p.electronics.Tones(2)\n"
        "print(before, 'cudaq_pulse.electronics' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False True"


def test_a_list_of_parts_is_swapped_for_a_list_of_the_same_kind():
    eight = FourCoreAWG(cores=[AWGCore() for _ in range(8)])
    assert len(eight.cores) == 8 and eight.cores[7].out.tones is eight.cores[7].tones
    with pytest.raises(
        pulse.InvalidTypeError, match=r"FourCoreAWG.cores is a list of AWGCore; item 1"
    ):
        FourCoreAWG(cores=[AWGCore(), Tile()])


# ---- swaps keep the parts beside them on the new part --------------------------


class Rack(Component):
    qa = ReadoutUnit()
    cores = [AWGCore(), AWGCore()]
    dio = Wire(qa.read, cores[0].sequencer, via=DigitalLink(50.0))
    trigger = Wire(qa.discriminator, cores[1].sequencer)


def test_a_swap_moves_the_wires_beside_it_onto_the_new_part():
    rack = Rack(qa=ReadoutUnit())
    assert rack.dio.source is rack.qa.read and rack.trigger.source is rack.qa.discriminator
    more = Rack(cores=[AWGCore(), AWGCore(), AWGCore()])
    assert more.dio.target is more.cores[0].sequencer
    assert more.trigger.target is more.cores[1].sequencer
    deep = replace(Rack(), lambda r: r.qa, ReadoutUnit())
    assert deep.dio.source is deep.qa.read
    # The swapped-in parts are lowered with the wire, which an orphan was not.
    system = System(
        parts={"rack": rack},
        lines=[
            Line(rack.cores[0].out, QuantumElement(0).drive),
            Line(rack.qa.probe, QuantumElement(0).readout),
            Line(QuantumElement(0).readout, rack.qa.read),
        ],
    )
    # Its controllers follow the parts: rack.qa first, then rack.cores[0].
    assert system.control_system.controllers[0].peer_latency_cycles == {1: 25}
    assert "wire rack.qa.read -> rack.cores[0].sequencer via link 50 ns" in system.explain()


def test_a_swap_that_takes_away_a_part_a_wire_uses_names_both():
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"Rack\(cores=\.\.\.\): trigger\.target uses cores\[1\]\.sequencer, which the swap "
        r"of cores takes away: the new part has no Sequencer at \[1\]\.sequencer",
    ):
        Rack(cores=[AWGCore()])


def test_a_part_reached_only_through_a_wire_is_not_named_and_is_refused():
    outside = ReadoutUnit()

    class Box(Component):
        core = AWGCore()
        hook = Wire(outside.read, core.sequencer)

    box = Box()
    assert box.hook.source is outside.read
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"the source of wire Input\(.*\) -> box\.core\.sequencer is not among the "
        "system's parts",
    ):
        System(parts={"box": box}, lines=[Line(box.core.out, QuantumElement(0).drive)])


def test_replace_takes_a_tuple_from_the_selector():
    core = AWGCore()
    faster = replace(core, lambda c: c.out.dacs, DAC(4.8, grid_samples=16))
    assert [d.rate_ghz for d in faster.out.dacs] == [4.8, 4.8]
    assert faster.out.dacs == (faster.i, faster.q) and faster.i is not faster.q


# ---- measured values are numbers, each against its bound -----------------------


def test_a_measured_value_must_be_finite():
    with pytest.raises(pulse.InvalidValueError, match="must be a finite number of ns, .* inf"):
        _system(measured_ns=math.inf)


def test_a_measured_wire_is_checked_even_when_its_input_reads_no_line():
    core, qa = AWGCore(), ReadoutUnit()
    dio = Wire(qa.read, core.sequencer, via=DigitalLink(100.0))
    with pytest.raises(
        pulse.InvalidValueError, match=r"measured 1 ns, below the 300 ns its parts take"
    ):
        System(
            parts={"core": core, "qa": qa},
            lines=[Line(core.out, QuantumElement(0).drive)],
            wires=[dio],
            measured={dio: 1.0},
        )
    system = System(
        parts={"core": core, "qa": qa},
        lines=[Line(core.out, QuantumElement(0).drive)],
        wires=[dio],
        measured={dio: 305.0},
    )
    assert "its source reads no line, not lowered" in system.explain()


def test_with_measured_merges_into_the_measured_values():
    system, dio, serdes = _system(measured_ns=330.0)
    later = system.with_measured({serdes: 260.0})
    assert later.measured == {dio: 330.0, serdes: 260.0}
    assert later.control_system.controllers[1].peer_latency_cycles == {0: 51, 2: 16}


@pytest.mark.parametrize("bad", [[1], [], "x", 5])
def test_measured_must_be_a_mapping_in_system_and_with_measured(bad):
    system, _, _ = _system()
    expected = (
        "System.measured maps a Wire or a readout Port to its measured latency in ns, "
        f"got {type(bad).__name__} {bad!r}"
    )
    with pytest.raises(pulse.InvalidTypeError) as info:
        System(parts=system.parts, lines=system.lines, wires=system.wires, measured=bad)
    assert str(info.value) == expected

    with pytest.raises(pulse.InvalidTypeError) as info:
        system.with_measured(bad)
    assert str(info.value) == expected


def test_with_measured_refuses_none_while_system_accepts_it():
    system, _, _ = _system()
    assert (
        System(parts=system.parts, lines=system.lines, wires=system.wires, measured=None).measured
        == {}
    )
    with pytest.raises(pulse.InvalidTypeError) as info:
        system.with_measured(None)  # type: ignore[arg-type]
    assert str(info.value) == (
        "System.measured maps a Wire or a readout Port to its measured latency in ns, "
        "got NoneType None"
    )


# ---- one controller, one count of tones and its own memory ---------------------


def test_banks_of_different_counts_on_one_sequencer_are_refused():
    class Mixed(Component):
        sequencer = Sequencer(0.5)
        drive_out = Output(sequencer, (DAC(2.0),), Tones(2), Memory(64))
        probe = Output(sequencer, (DAC(2.0),), Tones(8), Memory(64))
        read = Input(sequencer, ADC(2.0), Discriminator(10.0), Tones(8))

    unit = Mixed()
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"unit\.sequencer: its lines' tone banks hold different counts \(unit\.drive_out"
        r"\.tones 2, unit\.probe\.tones 8, unit\.read\.tones 8\)",
    ):
        System(
            parts={"unit": unit},
            lines=[
                Line(unit.drive_out, QuantumElement(0).drive),
                *[Line(unit.probe, QuantumElement(k).readout) for k in range(4)],
                *[Line(QuantumElement(k).readout, unit.read) for k in range(4)],
            ],
        )


def test_one_memory_on_two_sequencers_is_refused():
    memory = Memory(1000)

    class Two(Component):
        s1 = Sequencer(1.0)
        s2 = Sequencer(1.0)
        a = Output(s1, (DAC(1.0),), Tones(2), memory)
        b = Output(s2, (DAC(1.0),), Tones(2), memory)

    two = Two()
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"two\.a\.memory is read by two\.a, two\.b, on sequencers two\.s1, two\.s2",
    ):
        System(
            parts={"two": two},
            lines=[Line(two.a, QuantumElement(0).drive), Line(two.b, QuantumElement(1).drive)],
        )


def test_a_line_delay_does_not_depend_on_the_order_of_its_stages():
    out = Output(Sequencer(1.0), (DAC(1.0),), Tones(2), Memory(64))
    a = Line(out, Cable(0.1), Cable(0.2), Cable(0.3), QuantumElement(0).drive)
    b = Line(out, Cable(0.3), Cable(0.2), Cable(0.1), QuantumElement(1).drive)
    assert a.delay_ns == b.delay_ns == 0.6


# ---- a readout's probe and return ----------------------------------------------


def test_a_readout_line_takes_its_return_delay_and_its_feedback_from_the_round_trip():
    qa = ReadoutUnit()
    q0 = QuantumElement(0)
    system = System(
        parts={"qa": qa},
        lines=[Line(qa.probe, Cable(24.0), q0.readout), Line(q0.readout, Cable(40.0), qa.read)],
    )
    (unit,) = system.control_system.controllers
    # The round trip: what the qudit sends back reaches the input 24 + 40 ns
    # after the probe leaves its output. Its only line is the longest, so it
    # is not delayed.
    assert tuple(unit.readout_lines) == (ReadoutLine(0, return_delay_ns=64.0),)
    assert unit.feedback_latency_cycles == 132  # 64 + 60 + 140 ns at 0.5 GHz
    assert (
        "round trip of element 0: 64 ns = probe 24 ns derived + return 40 ns derived"
        in system.explain()
    )


def test_a_measured_round_trip_is_a_lower_bound_and_its_gap_goes_to_the_return():
    qa = ReadoutUnit()
    q0 = QuantumElement(0)
    lines = [Line(qa.probe, Cable(24.0), q0.readout), Line(q0.readout, Cable(40.0), qa.read)]
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"element 0: measured round trip 60 ns, below the 64 ns its halves take "
        r"\(probe 24 ns derived \+ return 40 ns derived\)",
    ):
        System(parts={"qa": qa}, lines=lines, measured={q0.readout: 60.0})
    system = System(parts={"qa": qa}, lines=lines, measured={q0.readout: 84.0})
    (unit,) = system.control_system.controllers
    assert tuple(unit.readout_lines) == (ReadoutLine(0, return_delay_ns=84.0),)
    assert unit.feedback_latency_cycles == 142  # an 84 ns round trip
    assert (
        "probe 24 ns derived + return 60 ns of the measured round trip 84 ns, 20 ns above "
        "the 40 ns derived" in system.explain()
    )


def test_a_measured_probe_half_sets_the_probe_and_the_round_trip_the_return():
    qa = ReadoutUnit()
    q0 = QuantumElement(0)
    lines = [Line(qa.probe, Cable(24.0), q0.readout), Line(q0.readout, Cable(40.0), qa.read)]
    assert repr(q0.readout.probe) == "QuantumElement(0).readout.probe"
    system = System(
        parts={"qa": qa}, lines=lines, measured={q0.readout.probe: 32.0, q0.readout: 84.0}
    )
    (unit,) = system.control_system.controllers
    assert tuple(unit.readout_lines) == (ReadoutLine(0, return_delay_ns=84.0),)
    assert unit.feedback_latency_cycles == 142  # an 84 ns round trip
    text = system.explain()
    assert (
        "probe line of element 0: 32 ns <- measured (its stages derive 24 ns); delay 0 ns = "
        "32 ns - 32 ns" in text
    )
    assert (
        "round trip of element 0: 84 ns = probe 32 ns measured, 8 ns above the 24 ns derived "
        "+ return 52 ns of the measured round trip 84 ns, 12 ns above the 40 ns derived"
    ) in text
    alone = System(parts={"qa": qa}, lines=lines, measured={q0.readout.probe: 32.0})
    assert "probe 32 ns measured, 8 ns above the 24 ns derived + return 40 ns derived" in (
        alone.explain()
    )
    with pytest.raises(
        pulse.InvalidValueError, match="element 0: measured probe 20 ns, below the 24 ns"
    ):
        System(parts={"qa": qa}, lines=lines, measured={q0.readout.probe: 20.0})
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"measured round trip 70 ns, below the 72 ns its halves take \(probe 32 ns "
        r"measured, .* \+ return 40 ns derived\)",
    ):
        System(parts={"qa": qa}, lines=lines, measured={q0.readout.probe: 32.0, q0.readout: 70.0})
    with pytest.raises(pulse.InvalidValueError, match="only an element's readout port has one"):
        q0.drive.probe  # noqa: B018
    with pytest.raises(pulse.InvalidValueError, match="ends on an element's drive or readout"):
        Line(qa.probe, q0.readout.probe)


def test_a_readout_needs_its_probe_and_its_return_on_one_sequencer():
    qa, other = ReadoutUnit(), ReadoutUnit()
    q0 = QuantumElement(0)
    with pytest.raises(
        pulse.InvalidValueError, match="element 0 has a return line to qa.read and no probe"
    ):
        System(parts={"qa": qa}, lines=[Line(q0.readout, qa.read)])
    with pytest.raises(
        pulse.InvalidValueError, match="element 0 has a probe line from qa.probe and no return"
    ):
        System(parts={"qa": qa}, lines=[Line(qa.probe, q0.readout)])
    with pytest.raises(
        pulse.InvalidValueError,
        match="the probe and the return of a readout are on one sequencer",
    ):
        System(
            parts={"qa": qa, "other": other},
            lines=[Line(qa.probe, q0.readout), Line(q0.readout, other.read)],
        )


def test_an_output_drives_or_probes_not_both():
    core = AWGCore()
    with pytest.raises(
        pulse.InvalidValueError,
        match="core.out drives element 0 and probes the readout of element 1",
    ):
        System(
            parts={"core": core},
            lines=[
                Line(core.out, QuantumElement(0).drive),
                Line(core.out, QuantumElement(1).readout),
            ],
        )


# ---- fine delay ----------------------------------------------------------------


def _fine(delay_ns, fine=None):
    """A line its controller delays *delay_ns*: one of no stages beside a
    line of *delay_ns* from an instrument of its own."""
    out = Output(Sequencer(0.3), (DAC(2.4, grid_samples=16),), Tones(2), Memory(1 << 20), fine)
    far = Output(Sequencer(1.0), (DAC(1.0),), Tones(2), Memory(64))
    return System(
        parts={"out": out, "far": far},
        lines=[
            Line(out, QuantumElement(0).drive),
            Line(far, Cable(delay_ns), QuantumElement(1).drive),
        ],
    )


def test_a_line_delay_goes_on_the_grid_and_the_rest_into_fine_delay():
    system = _fine(21.5, FineDelay(0.5, 4.0))
    made = system.control_system.controllers[0]
    assert (made.max_fine_delay_ns, made.fine_delay_step_ns) == (4.0, 0.5)
    assert (
        "  drive line of element 0: 0 ns <- no stages; delay 21.5 ns = 21.5 ns - 0 ns = 3 "
        "timesteps of 6.66667 ns + 1.5 ns fine delay (out.fine_delay)"
        in system.explain().splitlines()
    )


def test_a_fine_delay_takes_its_nearest_step_and_refuses_only_past_its_range():
    text = _fine(21.7, FineDelay(0.5, 4.0)).explain()
    assert (
        "delay 21.7 ns = 21.7 ns - 0 ns = 3 timesteps of 6.66667 ns + 1.5 ns fine delay "
        "(out.fine_delay), 0.2 ns from the delay at its nearest step of 0.5 ns" in text
    )
    # A step that is no round number of ns: 14.2 ns is 2 timesteps and 0.866667
    # ns, 2 steps of 1/2.4 ns.
    assert "+ 0.833333 ns fine delay" in _fine(14.2, FineDelay(1 / 2.4, 6.0)).explain()
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"1\.5 ns past 3 timesteps .* more than half a step from the fine delay its "
        r"controller adds, up to 1 ns in steps of 0\.5 ns \(the range of out\.fine_delay, the "
        r"shortest of its sequencer's\)",
    ):
        _fine(21.5, FineDelay(0.5, 1.0))


def test_the_shortest_fine_range_of_a_sequencer_is_its_controllers_and_named():
    sequencer = Sequencer(0.3)
    dac = (DAC(2.4, grid_samples=16),)
    wide = Output(sequencer, dac, Tones(2), Memory(64), FineDelay(0.5, 4.0))
    narrow = Output(sequencer, dac, Tones(2), Memory(64), FineDelay(0.5, 1.0))
    lines = [Line(narrow, QuantumElement(1).drive)]
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"more than half a step from the fine delay its controller adds, up to 1 ns in "
        r"steps of 0\.5 ns \(the range of narrow\.fine_delay, the shortest of its sequencer's\)",
    ):
        System(
            parts={"wide": wide, "narrow": narrow},
            lines=[Line(wide, Cable(21.5), QuantumElement(0).drive), *lines],
        )
    system = System(
        parts={"wide": wide, "narrow": narrow},
        lines=[Line(wide, Cable(20.5), QuantumElement(0).drive), *lines],
    )
    assert system.control_system.controllers[0].max_fine_delay_ns == 1.0


def test_a_controller_adds_fine_delay_to_all_its_lines_or_none():
    sequencer = Sequencer(0.3)
    dac = (DAC(2.4, grid_samples=16),)
    tuned = Output(sequencer, dac, Tones(2), Memory(64), FineDelay(0.5, 4.0))
    plain = Output(sequencer, dac, Tones(2), Memory(64))
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"plain has no FineDelay while tuned of its sequencer has one: a controller adds "
        "fine delay to all its lines or none",
    ):
        System(
            parts={"tuned": tuned, "plain": plain},
            lines=[
                Line(tuned, Cable(21.5), QuantumElement(0).drive),
                Line(plain, QuantumElement(1).drive),
            ],
        )
    # On the grid, an output without one is fine beside it.
    System(
        parts={"tuned": tuned, "plain": plain},
        lines=[
            Line(tuned, Cable(20.0), QuantumElement(0).drive),
            Line(plain, QuantumElement(1).drive),
        ],
    )


def test_a_probe_line_takes_fine_delay_too():
    sequencer = Sequencer(0.5)
    tones = Tones(2)
    probe = Output(sequencer, (DAC(2.0),), tones, Memory(64), FineDelay(0.25, 1.5))
    read = Input(sequencer, ADC(2.0), Discriminator(10.0), tones)
    q0 = QuantumElement(0)
    # Beside a drive line of 5.25 ns, the probe line is delayed 5.25 ns.
    far = Output(Sequencer(1.0), (DAC(1.0),), Tones(2), Memory(64))
    system = System(
        parts={"probe": probe, "read": read, "far": far},
        lines=[
            Line(probe, q0.readout),
            Line(q0.readout, read),
            Line(far, Cable(5.25), QuantumElement(1).drive),
        ],
    )
    made = system.control_system.controllers[0]
    assert (made.readout_lines[0].delay_ns, made.max_fine_delay_ns) == (5.25, 1.5)
    assert (
        "probe line of element 0: 0 ns <- no stages; delay 5.25 ns = 5.25 ns - 0 ns = 2 "
        "timesteps of 2 ns + " in system.explain()
    )


def test_delays_that_differ_by_rounding_alone_are_one_delay():
    out = Output(Sequencer(1.0), (DAC(1.0),), Tones(2), Memory(64))
    system = System(
        parts={"out": out},
        lines=[
            # 0.1 + 2.7 + 0.2 is 3.0000000000000004 in floats.
            Line(out, Cable(0.1), Cable(2.7), Cable(0.2), QuantumElement(0).drive),
            Line(out, Cable(3.0), QuantumElement(1).drive),
        ],
    )
    assert len(system.control_system.controllers[0].drive_lines) == 1


def test_return_lines_into_one_input_may_differ_and_feedback_takes_the_longest():
    qa = ReadoutUnit()
    q0, q1 = QuantumElement(0), QuantumElement(1)
    lines = [
        Line(qa.probe, Cable(16.0), q0.readout),
        Line(qa.probe, Cable(16.0), q1.readout),
        Line(q0.readout, Cable(16.0), qa.read),
        Line(q1.readout, Cable(40.0), qa.read),
    ]
    system = System(parts={"qa": qa}, lines=lines)
    # The longest round trip, 16 + 40 ns, the ADC and the discriminator: 256 ns.
    assert system.control_system.controllers[0].feedback_latency_cycles == 128
    # Measured round trips per element: the longest counts.
    measured = System(parts={"qa": qa}, lines=lines, measured={q0.readout: 80.0, q1.readout: 60.0})
    assert measured.control_system.controllers[0].feedback_latency_cycles == 140  # 280 ns
    assert "round trip 80 + ADC 60 + discriminator 140" in measured.explain()


def test_fine_delays_of_one_sequencer_come_in_one_step():
    sequencer = Sequencer(0.3)
    a = Output(sequencer, (DAC(2.4, grid_samples=16),), Tones(2), Memory(64), FineDelay(0.5, 4.0))
    b = Output(sequencer, (DAC(2.4, grid_samples=16),), Tones(2), Memory(64), FineDelay(0.25, 4.0))
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"its outputs' fine delays come in different steps \(a\.fine_delay 0\.5 ns, "
        r"b\.fine_delay 0\.25 ns\)",
    ):
        System(
            parts={"a": a, "b": b},
            lines=[Line(a, QuantumElement(0).drive), Line(b, QuantumElement(1).drive)],
        )


def test_without_fine_delay_an_off_grid_delay_is_refused_when_the_system_is_made():
    @pulse.kernel
    def pulse_once(q):
        drive(get_drive_line(q), gaussian(40 * pulse.ns, 0.5, 10.0))  # noqa: F821

    def lowered(system):
        qs = pulse.quantum_system(
            name="fine",
            qudits={
                k: PhysicalQudit(k, 5.0e9 + k * 1e8, 50.0, 30.0, anharmonicity_hz=-2.0e8)
                for k in range(2)
            },
            clock_ghz=3.0,
            control_system=system.control_system,
        )
        return pulse_once.lower(qs.qudits[0])

    with pytest.raises(
        pulse.InvalidValueError,
        match=r"delayed 21\.5 ns, 1\.5 ns past 3 timesteps of 6\.66667 ns, and out has no "
        r"FineDelay to add the rest; give it a FineDelay, or calibrate the delay to 20 or "
        r"26\.666666666667 ns",
    ):
        _fine(21.5)
    assert lowered(_fine(26.666666666667)).schedule
    assert lowered(_fine(21.5, FineDelay(0.5, 4.0))).schedule


# ---- a swapped-in part that uses the class's parts -----------------------------


def test_a_swap_built_from_the_class_parts_uses_each_copys_parts():
    def made():
        return AWGCore(
            out=Output(AWGCore.sequencer, (AWGCore.i, AWGCore.q), Tones(4), AWGCore.memory)
        )

    one, two = made(), made()
    assert one.out.sequencer is one.sequencer and one.out.memory is one.memory
    assert one.out.dacs == (one.i, one.q)
    assert one.sequencer is not two.sequencer and one.out is not two.out
    # Two instruments, two controllers, each memory its own.
    system = System(
        parts={"one": one, "two": two},
        lines=[Line(one.out, QuantumElement(0).drive), Line(two.out, QuantumElement(1).drive)],
    )
    assert len(system.control_system.controllers) == 2
    assert "one.sequencer: one.out" not in system.graph()
    base = AWGCore()
    swapped = replace(
        base, lambda c: c.out, Output(base.sequencer, (base.i, base.q), base.tones, base.memory)
    )
    assert swapped.out.sequencer is swapped.sequencer is not base.sequencer
    unit = ReadoutUnit(
        read=Input(ReadoutUnit.sequencer, ADC(2.0), ReadoutUnit.discriminator, ReadoutUnit.tones)
    )
    assert unit.read.sequencer is unit.sequencer and unit.read.discriminator is unit.discriminator
    # A swap that uses none of the class's parts is used as given.
    bank = Tones(16)
    assert AWGCore(tones=bank).tones is bank


def test_a_list_given_to_a_swap_is_a_tuple_of_the_instances_own():
    cores = [AWGCore(), AWGCore(), AWGCore()]
    awg = FourCoreAWG(cores=cores)
    assert awg.cores == tuple(cores)
    cores.append(AWGCore())
    assert len(awg.cores) == 3


def test_a_wire_one_level_up_follows_a_nested_swap():
    class Hall(Component):
        rack = Rack()
        link = Wire(rack.qa.read, rack.cores[1].sequencer)

    hall = Hall(rack=Rack(qa=ReadoutUnit()))
    assert hall.link.source is hall.rack.qa.read
    assert hall.link.target is hall.rack.cores[1].sequencer
    assert hall.rack.dio.source is hall.rack.qa.read
    deep = replace(Hall(), lambda h: h.rack.qa, ReadoutUnit())
    assert deep.link.source is deep.rack.qa.read is deep.rack.dio.source


def test_replace_refuses_a_part_picked_twice_or_with_a_part_inside_it():
    rack = Rack()
    with pytest.raises(pulse.InvalidValueError, match=r"picked qa twice"):
        replace(rack, lambda r: [r.qa, r.qa], [ReadoutUnit(), ReadoutUnit()])
    with pytest.raises(pulse.InvalidValueError, match=r"picked qa and qa\.read, a part inside it"):
        replace(rack, lambda r: [r.qa, r.qa.read], [ReadoutUnit(), ReadoutUnit.read])
    with pytest.raises(pulse.InvalidValueError, match=r"swapped where it is declared"):
        replace(rack, lambda r: r.cores, [AWGCore()])


# ---- wires, measured keys and stages -------------------------------------------


def test_a_measured_round_trip_does_not_raise_the_bound_of_a_measured_wire():
    core, qa = AWGCore(), ReadoutUnit()
    q0 = QuantumElement(0)
    dio = Wire(qa.read, core.sequencer, via=DigitalLink(100.0))
    system = System(
        parts={"core": core, "qa": qa},
        lines=[
            Line(core.out, Cable(16.0), q0.drive),
            Line(qa.probe, Cable(16.0), q0.readout),
            Line(q0.readout, Cable(18.5), qa.read),
        ],
        wires=[dio],
        # The round trip leaves the return 24 ns; the wire's bound counts
        # the lines' 16 + 18.5 ns: 334.5 ns.
        measured={q0.readout: 40.0, dio: 336.0},
    )
    assert "measured 336 ns, 1.5 ns above the 334.5 ns derived" in system.explain()


def test_a_wire_from_a_discriminator_no_input_uses_is_refused():
    core, spare = AWGCore(), Discriminator(5.0)
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"its source spare is the discriminator of no Input among the system's parts",
    ):
        System(
            parts={"core": core, "spare": spare},
            lines=[Line(core.out, QuantumElement(0).drive)],
            wires=[Wire(spare, core.sequencer)],
        )


@pytest.mark.parametrize("first", ["near", "far"])
@pytest.mark.parametrize("near_reads", [True, False])
def test_a_wire_from_a_shared_discriminator_waits_for_its_slowest_input(first, near_reads):
    core, qa = AWGCore(), ReadoutUnit()
    near = Input(qa.sequencer, ADC(2.0), qa.discriminator, qa.tones)
    far = Input(qa.sequencer, ADC(2.0), qa.discriminator, qa.tones)
    q = [QuantumElement(k) for k in range(2)]
    inputs = {"near": near, "far": far} if first == "near" else {"far": far, "near": near}
    lines = [
        Line(core.out, q[0].drive),
        Line(qa.probe, q[1].readout),
        Line(q[1].readout, Cable(200.0), far),
    ]
    if near_reads:
        probe = Output(qa.sequencer, (DAC(2.0),), qa.tones, qa.probe.memory)
        inputs["probe"] = probe
        lines += [Line(probe, q[0].readout), Line(q[0].readout, near)]
    wire = Wire(qa.discriminator, core.sequencer, via=DigitalLink(40.0))
    system = System(parts={"core": core, "qa": qa, **inputs}, lines=lines, wires=[wire])
    # The far return takes 200 ns, the discriminator 140 ns, the link 40 ns.
    (unit,) = (c for c in system.control_system.controllers if c.readout_lines)
    assert unit.feedback_latency_cycles == 170
    assert unit.peer_latency_cycles == {0: 20}
    with pytest.raises(pulse.InvalidValueError, match="below the 380 ns its parts take"):
        system.with_measured({wire: 300.0})


def test_measured_keys_that_refine_nothing_are_refused():
    system, _, _ = _system()
    with pytest.raises(pulse.InvalidTypeError, match="measured maps a Wire"):
        system.with_measured({Port(QuantumElement(0), "readout", 2): 40.0})


def test_stages_take_finite_numbers_and_a_well_formed_band():
    with pytest.raises(pulse.InvalidValueError, match="Amplifier.gain_db must be finite"):
        Amplifier(math.inf)
    with pytest.raises(pulse.InvalidValueError, match="Stage.gain_db must be finite"):
        Stage(0.0, math.nan)
    with pytest.raises(pulse.InvalidValueError, match=r"band_hz must be \(low, high\), finite"):
        Stage(band_hz=(0.0, math.inf))
    with pytest.raises(pulse.InvalidTypeError, match=r"band_hz must be \(low, high\), two numbers"):
        Stage(band_hz=(1.0,))  # type: ignore[arg-type]
    with pytest.raises(pulse.InvalidTypeError, match="Wire.source must be an Input or"):
        Wire(Tones(2), Sequencer(1.0))  # type: ignore[arg-type]


def test_a_fine_delay_reaches_its_range_in_whole_steps_and_no_further():
    # 3.8 ns past 3 timesteps: 3.75 ns of range in steps of 0.25 adds 3.75.
    assert (
        "+ 3.75 ns fine delay (out.fine_delay), 0.05 ns from the delay at its nearest step "
        "of 0.25 ns" in _fine(23.8, FineDelay(0.25, 3.75)).explain()
    )
    # 3.9 ns of range in steps of 0.5 reaches 3.5 ns, 0.3 ns from the rest.
    with pytest.raises(pulse.InvalidValueError, match=r"up to 3\.5 ns in steps of 0\.5 ns"):
        _fine(23.8, FineDelay(0.5, 3.9))
    with pytest.raises(pulse.InvalidValueError, match=r"step_ns \(0\.5\) must be at most range"):
        FineDelay(0.5, 0.3)
    with pytest.raises(pulse.InvalidValueError, match="range_ns must be positive"):
        FineDelay(0.5, 0.0)


def test_each_element_on_a_shared_feedline_keeps_its_own_return_delay():
    qa = ReadoutUnit()
    q0, q1 = QuantumElement(0), QuantumElement(1)
    system = System(
        parts={"qa": qa},
        lines=[
            Line(qa.probe, Cable(16.0), q0.readout),
            Line(qa.probe, Cable(16.0), q1.readout),
            Line(q0.readout, Cable(30.0), qa.read),
            Line(q1.readout, Cable(50.0), qa.read),
        ],
    )
    (unit,) = system.control_system.controllers
    assert tuple(unit.readout_lines) == (
        ReadoutLine([0, 1], max_concurrent_tones=2, return_delay_ns={0: 46.0, 1: 66.0}),
    )
    assert "round trip of element 1: 66 ns = probe 16 ns derived + return 50 ns derived; " in (
        system.explain()
    )


def test_replace_with_one_part_for_several_keeps_the_parts_of_the_object_it_uses():
    hd = FourCoreAWG()
    new = Output(hd.cores[0].sequencer, (DAC(2.4, grid_samples=16),), Tones(4), Memory(1 << 20))
    swapped = replace(hd, lambda h: [c.out for c in h.cores], new)
    sequencer = swapped.cores[0].sequencer
    assert all(core.out.sequencer is sequencer for core in swapped.cores)
    assert len({id(core.out) for core in swapped.cores}) == 4
    system = System(
        parts={"hd": swapped},
        lines=[Line(c.out, QuantumElement(k).drive) for k, c in enumerate(swapped.cores)],
    )
    assert len(system.control_system.controllers) == 1


@pulse.kernel
def _measure(qudit, threshold: float):
    readout_line = get_readout_line(qudit)  # noqa: F821
    p = probe(readout_line, square(200 * pulse.ns, 0.05))  # noqa: F821
    weights = (square(320 * pulse.ns, 1.0), square(320 * pulse.ns, 0.0))  # noqa: F821
    return acquire(p, 192, weights, ((0.0, 0.0, threshold), (1.0, 0.0, 0.0)))  # noqa: F821


def test_a_window_opens_its_elements_return_delay_later_in_the_controllers_cycles():
    import dataclasses

    system, _, _ = _system()
    control = system.control_system

    def measured(controllers):
        qs = pulse.quantum_system(
            name="composed",
            qudits={
                k: PhysicalQudit(k, 5.0e9 + k * 1e8, 50.0, 30.0, anharmonicity_hz=-2.0e8)
                for k in range(3)
            },
            clock_ghz=3.0,
            control_system=pulse.ControlSystem(
                controllers=controllers, reference_clock_ghz=control.reference_clock_ghz
            ),
        )
        return _measure.lower(qs.qudits[0], 0.002)

    readout = control.controllers[1]
    plain = dataclasses.replace(
        readout, readout_lines=[ReadoutLine([0, 1, 2], delay_ns=8.0, max_concurrent_tones=3)]
    )
    late = measured(list(control.controllers))
    early = measured([control.controllers[0], plain, control.controllers[2]])
    detail = late.detail(controller=1)
    (window,) = detail.acquisitions
    (before,) = early.detail(controller=1).acquisitions
    # The 28 ns round trip at the readout unit's 0.5 GHz clock: 14 of its
    # cycles.
    assert detail.clock_ghz == 0.5
    assert window.window_start_cycles - before.window_start_cycles == 14
    assert float(late.shot_duration()) - float(early.shot_duration()) == pytest.approx(28.0)


def test_the_shortest_pulse_is_whole_timesteps_of_the_dac_grid():
    """20 samples at 8 per cycle is 2.5 cycles, but a pulse lasts whole
    2-cycle timesteps (the 16-sample grid): 4 cycles, 32 samples."""
    core = Sequencer(0.3)
    out = Output(core, (DAC(2.4, grid_samples=16, min_samples=20),), Tones(1), Memory(64))
    system = System(parts={"out": out}, lines=[Line(out, QuantumElement(0).drive)])
    (controller,) = system.control_system.controllers
    assert (controller.cycles_per_timestep, controller.min_pulse_cycles) == (2, 4)
    assert (
        "  shortest pulse 4 cycles <- 20 samples of out.dacs[0] at 8 samples per cycle, "
        "rounded up to whole 2-cycle timesteps (32 samples)"
    ) in system.explain().splitlines()


def test_a_components_lists_of_parts_are_tuples():
    awg = FourCoreAWG()
    assert isinstance(awg.cores, tuple)
    with pytest.raises(AttributeError):
        awg.cores.append(AWGCore())  # type: ignore[attr-defined]
    bigger = replace(awg, lambda h: h.cores[0].tones, Tones(8))
    assert isinstance(bigger.cores, tuple)
    cores = [AWGCore()]
    system = System(
        parts={"cores": cores},
        lines=[Line(cores[0].out, Cable(20.0), QuantumElement(0).drive)],
    )
    assert isinstance(system.parts["cores"], tuple)


def test_one_dac_in_outputs_of_two_sequencers_is_refused():
    dac = DAC(2.4, grid_samples=16)

    class Two(Component):
        one = Sequencer(0.3)
        two = Sequencer(0.3)
        tones = Tones(4)
        a = Output(one, (dac,), tones, Memory(1 << 20))
        b = Output(two, (dac,), tones, Memory(1 << 20))

    two = Two()
    with pytest.raises(pulse.InvalidValueError, match="samples for one sequencer"):
        System(
            parts={"two": two},
            lines=[
                Line(two.a, Cable(1.0), QuantumElement(0).drive),
                Line(two.b, Cable(1.0), QuantumElement(1).drive),
            ],
        )


def test_replacing_inside_an_output_keeps_its_components_sequencer():
    core = AWGCore()
    out = replace(core.out, lambda o: o.tones, Tones(8))
    assert out is not core.out and out.tones.count == 8
    assert out.sequencer is core.sequencer and out.memory is core.memory
    assert out.dacs == core.out.dacs


def test_a_part_given_to_replace_is_copied_for_each_call():
    bank = Tones(8)
    one = replace(AWGCore(), lambda c: c.tones, bank)
    two = replace(AWGCore(), lambda c: c.tones, bank)
    assert one.tones is not bank and two.tones is not bank and one.tones is not two.tones
    assert one.out.tones is one.tones and one.tones.count == 8
    # What the given part only refers to stays the same object.
    clocked = replace(AWGCore(), lambda c: c.sequencer, Sequencer(0.3, reference=LAB_CLOCK))
    assert clocked.sequencer.reference is LAB_CLOCK


def test_a_system_without_lines_is_refused():
    with pytest.raises(pulse.InvalidValueError, match="a System needs lines"):
        System(parts={}, lines=[])
    with pytest.raises(pulse.InvalidValueError, match="a System needs lines"):
        System(parts={"core": AWGCore()}, lines=[])


def test_stages_take_dataclasses_replace_and_a_band():
    import dataclasses

    cable = Cable(14.0, loss_db=3.0, band_hz=(4e9, 8e9))
    longer = dataclasses.replace(cable, delay_ns=20.0)
    assert (longer.delay_ns, longer.gain_db, longer.band_hz) == (20.0, -3.0, (4e9, 8e9))
    attenuator = dataclasses.replace(Attenuator(20, band_hz=(0.0, 18e9)), db=10)
    assert (attenuator.gain_db, attenuator.delay_ns, attenuator.band_hz) == (-10, 0.0, (0.0, 18e9))
    amplifier = dataclasses.replace(Amplifier(40, delay_ns=1.5), gain_db=30)
    assert (amplifier.gain_db, amplifier.delay_ns) == (30, 1.5)
    assert repr(cable).startswith("Cable(")


def test_a_synced_drive_and_probe_meet_at_the_element_over_cables_of_different_delays():
    """A 20 ns drive line and a 12 ns probe line: the readout unit adds 8 ns
    to its line, so a drive and a probe synced to start together reach the
    element at once."""
    core, qa = AWGCore(), ReadoutUnit()
    q0 = QuantumElement(0)
    system = System(
        parts={"core": core, "qa": qa},
        lines=[
            Line(core.out, Cable(20.0), q0.drive),
            Line(qa.probe, Cable(12.0), q0.readout),
            Line(q0.readout, Cable(16.0), qa.read),
        ],
    )
    drives, reads = system.control_system.controllers
    assert drives.drive_lines[0].delay_ns == 0.0 and reads.readout_lines[0].delay_ns == 8.0
    qs = pulse.quantum_system(
        name="meet",
        qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8)},
        clock_ghz=3.0,
        control_system=system.control_system,
    )

    @pulse.kernel
    def together(q):
        d, r = get_drive_line(q), get_readout_line(q)  # noqa: F821
        sync(d, r)  # noqa: F821
        drive(d, gaussian(40 * pulse.ns, 0.5, 10.0))  # noqa: F821
        readout(r, square(40 * pulse.ns, 0.05))  # noqa: F821

    drive_event, probe_event = sorted(together.lower(qs.qudits[0]).schedule, key=lambda e: e.kind)
    assert (drive_event.kind, probe_event.kind) == ("drive", "readout")
    # Program cycles at 3 GHz: each leaves its output at its start and
    # takes its cable's delay to the element.
    assert probe_event.start - drive_event.start == 8 * 3
    assert drive_event.start + 20 * 3 == probe_event.start + 12 * 3


def test_an_adcs_pipeline_is_in_the_feedback_latency_and_not_the_window():
    q0 = QuantumElement(0)

    def unit(pipeline_ns):
        qa = ReadoutUnit(
            read=Input(
                ReadoutUnit.sequencer,
                ADC(2.0, pipeline_ns=pipeline_ns),
                ReadoutUnit.discriminator,
                ReadoutUnit.tones,
            )
        )
        lines = [Line(qa.probe, Cable(12.0), q0.readout), Line(q0.readout, Cable(16.0), qa.read)]
        (made,) = System(parts={"qa": qa}, lines=lines).control_system.controllers
        return made

    fast, slow = unit(20.0), unit(60.0)
    assert fast.readout_lines == slow.readout_lines == (ReadoutLine(0, return_delay_ns=28.0),)
    # 40 ns more of pipeline: 20 cycles at 0.5 GHz more to wait for the bit.
    assert slow.feedback_latency_cycles - fast.feedback_latency_cycles == 20


def test_line_delays_hold_at_program_clocks_that_keep_the_timestep():
    """Delays split on the sequencer's 6.67 ns timestep hold at program
    clocks of whole multiples of 0.15 GHz; at 1 GHz a timestep is 20
    program cycles and the program refuses the 14 ns delay, saying why."""
    system = _fine(14.0, FineDelay(0.5, 2.0))
    assert (
        "  line delays on timesteps of 6.66667 ns at a program clock that is a whole multiple "
        "of 0.15 GHz; at another, the program compiles them on the fewest whole program cycles "
        "that are whole timesteps"
    ) in system.explain().splitlines()

    @pulse.kernel
    def once(q):
        drive(get_drive_line(q), gaussian(40 * pulse.ns, 0.5, 10.0))  # noqa: F821

    def lowered(ghz):
        qs = pulse.quantum_system(
            name="clocks",
            qudits={
                k: PhysicalQudit(k, 5.0e9 + k * 1e8, 50.0, 30.0, anharmonicity_hz=-2.0e8)
                for k in range(2)
            },
            clock_ghz=ghz,
            control_system=system.control_system,
        )
        return once.lower(qs.qudits[0])

    assert lowered(3.0).schedule
    with pytest.raises(
        pulse.PulseError,
        match=r"its controller's timestep of 2 cycles at 0\.3 GHz, 6\.66667 ns, is 20 program "
        r"cycles at the 1 GHz program clock, 20 ns; a program clock that is a whole multiple of "
        r"0\.15 GHz keeps it its own",
    ):
        lowered(1.0)
