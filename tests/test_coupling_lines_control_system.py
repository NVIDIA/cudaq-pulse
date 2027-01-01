# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program that holds a coupling line, compiled for a control system: the
controller that declares the line schedules it, and its limits are checked
on it (decisions 343, 344; its slew, 1822). Exports still refuse it."""

from __future__ import annotations

import json

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import backends
from cudaq_pulse.controller import CouplingLine, DriveLine
from cudaq_pulse.ops import (
    custom,
    custom_samples,
    drive,
    expectation,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
    wf_scale,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
_EXCHANGE = ExchangeControl(
    unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
)


def _system(*controllers, clock_ghz=1.0):
    """Two tunable qudits with a controlled coupling, for *controllers*."""
    return pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=_TUNING
            )
            for i in range(2)
        },
        couplings=[Coupling((0, 1), 4.0e6, control=_EXCHANGE)],
        clock_ghz=clock_ghz,
        control_system=pulse.ControlSystem(controllers=list(controllers)),
    )


@pulse.kernel
def flux(a, b):
    drive(get_coupling_line(a), square(60, 0.31))
    drive(get_drive_line(b), gaussian(40, 0.1, 10.0))


@pulse.kernel
def net_zero(a, b):
    c = get_coupling_line(a)
    drive(c, square(40, 0.2))
    drive(c, square(40, -0.2))


def _lower(kernel, *controllers, **options):
    qs = _system(*controllers)
    return pulse.compile(kernel, quantum_system=qs, **options).lower(*qs.qudits)


def _refused(kernel, *controllers, **options):
    with pytest.raises(pulse.controller.ControllerLimitError) as raised:
        _lower(kernel, *controllers, **options)
    return list(raised.value.violations)


def _box(*lines, **limits):
    return pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], **limits).with_coupling_lines(
        list(lines)
    )


@pytest.mark.level0
def test_a_program_that_fits_compiles_and_shows_its_lines():
    line = CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0, delay_ns=2.0)
    lowered = _lower(flux, _box(line))
    coupling, drive_line = lowered.lines
    assert coupling.role == "coupling" and coupling.controller == 0
    assert (coupling.output_qudits, coupling.delay_ns) == ((0,), 2.0)
    assert (coupling.amplitude_per_volt, coupling.max_volts) == (0.52, 1.0)
    assert drive_line.role == "drive" and drive_line.controller == 0
    # Its pulse starts after its delay, as a drive line's would.
    assert [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule] == [
        ("drive", 0, 2, 60),
        ("drive", 1, 20, 40),
    ]
    assert pulse.controller.check(lowered) == []


def test_on_several_controllers_a_line_is_on_the_one_that_declares_it():
    first = pulse.Controller(drive_lines=[1])
    second = pulse.Controller(drive_lines=[0], min_pulse_cycles=80).with_coupling_lines(
        [CouplingLine(0, delay_ns=4.0)]
    )
    violations = _refused(flux, first, second)
    assert violations == [
        "controllers[1]: line 0 (coupling of qudit 0): the drive at 4 lasts 60 cycles; the "
        "controller plays none shorter than 80 (Controller.min_pulse_cycles)"
    ]
    second = pulse.Controller(drive_lines=[0]).with_coupling_lines([CouplingLine(0, delay_ns=4.0)])
    lowered = _lower(flux, first, second)
    assert [row.controller for row in lowered.lines] == [1, 0]


@pytest.mark.level0
def test_volts_at_the_output_are_checked_through_the_conversion():
    line = CouplingLine(0, amplitude_per_volt=0.52, max_volts=0.5)
    assert _refused(flux, _box(line)) == [
        "line 0 (coupling of qudit 0): the drive at 0 reaches 0.596154 V; the line plays at "
        "most 0.5 V (CouplingLine(0).max_volts; 0.31 at 0.52 per volt)"
    ]
    # A negative conversion: volts either way.
    _lower(flux, _box(CouplingLine(0, amplitude_per_volt=-0.62, max_volts=0.5)))
    # The controller's max_amplitude, in a drive's units, never binds a coupling line.
    _lower(flux, _box(CouplingLine(0), max_amplitude=0.2))


def test_how_fast_the_output_changes_is_checked_in_volts_per_ns():
    line = CouplingLine(0, amplitude_per_volt=0.5, max_volts_per_ns=0.5)
    assert _refused(flux, _box(line)) == [
        "line 0 (coupling of qudit 0): the drive at 0 changes by 0.62 V per ns from idle at "
        "its start; the line plays at most 0.5 V per ns (CouplingLine(0).max_volts_per_ns)",
        "line 0 (coupling of qudit 0): the drive at 0 changes by 0.62 V per ns into idle at "
        "its end; the line plays at most 0.5 V per ns (CouplingLine(0).max_volts_per_ns)",
    ]
    _lower(flux, _box(CouplingLine(0, amplitude_per_volt=0.5, max_volts_per_ns=0.7)))
    # Back to back, the step between two pulses is their difference.
    line = CouplingLine(0, amplitude_per_volt=1.0, max_volts_per_ns=0.3)
    assert _refused(net_zero, _box(line)) == [
        "line 0 (coupling of qudit 0): the drive at 40 changes by 0.4 V per ns from the drive "
        "at 0 it follows; the line plays at most 0.3 V per ns (CouplingLine(0).max_volts_per_ns)"
    ]
    # The controller's max_slew_per_ns, in a drive's units, never binds it.
    _lower(net_zero, _box(CouplingLine(0), max_slew_per_ns=0.01))


def test_how_fast_the_output_changes_is_checked_at_four_samples_in_three_cycles():
    line = CouplingLine(0, amplitude_per_volt=0.5, max_volts_per_ns=1.4, sample_rate_ghz=2.4)
    qs = _system(_box(line), clock_ghz=1.8)
    with pytest.raises(pulse.controller.ControllerLimitError) as raised:
        pulse.compile(flux, quantum_system=qs).lower(*qs.qudits)
    # 0.62 V from one sample to the next, 2.4 of them per ns.
    assert [e["value"] for e in raised.value.exceeded] == [pytest.approx(1.488)]


def _exceeded(kernel, *controllers):
    """The entries of the refusal of *kernel* on *controllers*: each limit,
    its line, count, value, bound, unit and first cycle."""
    with pytest.raises(pulse.controller.ControllerLimitError) as raised:
        _lower(kernel, *controllers)
    fields = ("where", "limit", "line", "count", "value", "bound", "unit", "cycle")
    return [tuple(entry[k] for k in fields) for entry in raised.value.exceeded]


def test_exceeded_reads_a_coupling_lines_volts_and_how_fast_they_change():
    line = CouplingLine(0, amplitude_per_volt=0.52, max_volts=0.5)
    assert _exceeded(flux, _box(line)) == [
        ("controllers[0]", "max_volts", 0, 1, 0.596154, 0.5, "V", 0)
    ]
    # From idle and into idle: one entry of two.
    line = CouplingLine(0, amplitude_per_volt=0.5, max_volts_per_ns=0.5)
    assert _exceeded(flux, _box(line)) == [
        ("controllers[0]", "max_volts_per_ns", 0, 2, 0.62, 0.5, "V per ns", 0)
    ]
    # From the pulse it follows.
    line = CouplingLine(0, amplitude_per_volt=1.0, max_volts_per_ns=0.3)
    assert _exceeded(net_zero, _box(line)) == [
        ("controllers[0]", "max_volts_per_ns", 0, 1, 0.4, 0.3, "V per ns", 40)
    ]


def test_exceeded_reads_a_coupling_lines_timing_and_memory():
    assert _exceeded(net_zero, _box(CouplingLine(0, min_pulse_cycles=50))) == [
        ("controllers[0]", "min_pulse_cycles", 0, 2, 40, 50, "cycles", 0)
    ]
    assert _exceeded(flux, _box(CouplingLine(0, max_pulse_cycles=50))) == [
        ("controllers[0]", "max_pulse_cycles", 0, 1, 60, 50, "cycles", 0)
    ]
    assert _exceeded(net_zero, _box(CouplingLine(0), min_idle_cycles=50)) == [
        ("controllers[0]", "min_idle_cycles", 0, 1, 40, 51, "cycles", 40)
    ]
    # The line's own idle and timestep, as the line states them.
    assert _exceeded(net_zero, _box(CouplingLine(0, min_idle_cycles=50))) == [
        ("controllers[0]", "min_idle_cycles", 0, 1, 40, 51, "cycles", 40)
    ]
    assert _exceeded(flux, _box(CouplingLine(0, cycles_per_timestep=7))) == [
        ("controllers[0]", "cycles_per_timestep", 0, 1, 60, 7, "cycles", 0)
    ]
    assert _exceeded(net_zero, _box(CouplingLine(0, cycles_per_timestep=16))) == [
        ("controllers[0]", "cycles_per_timestep", 0, 2, 40, 16, "cycles", 0)
    ]
    assert _exceeded(flux, _box(CouplingLine(0, waveform_memory_samples=50))) == [
        ("controllers[0]", "waveform_memory_samples", 0, 1, 60, 50, "samples", None)
    ]
    # On a control system of several controllers, the one that plays it.
    first = pulse.Controller(drive_lines=[1])
    second = pulse.Controller(drive_lines=[0]).with_coupling_lines(
        [CouplingLine(0, amplitude_per_volt=0.52, max_volts=0.5)]
    )
    assert _exceeded(flux, first, second) == [
        ("controllers[1]", "max_volts", 0, 1, 0.596154, 0.5, "V", 0)
    ]


def test_pulse_lengths_bind_as_on_a_drive_line_unless_the_line_states_its_own():
    assert _refused(flux, _box(CouplingLine(0), min_pulse_cycles=50)) == [
        "line 1 (drive of qudit 1): the drive at 20 lasts 40 cycles; the controller plays none "
        "shorter than 50 (Controller.min_pulse_cycles)"
    ]
    assert _refused(flux, _box(CouplingLine(0), min_pulse_cycles=64)) == [
        "line 1 (drive of qudit 1): the drive at 20 lasts 40 cycles; the controller plays none "
        "shorter than 64 (Controller.min_pulse_cycles)",
        "line 0 (coupling of qudit 0): the drive at 0 lasts 60 cycles; the controller plays none "
        "shorter than 64 (Controller.min_pulse_cycles)",
    ]
    assert _refused(net_zero, _box(CouplingLine(0, min_pulse_cycles=50))) == [
        "line 0 (coupling of qudit 0): the drive at 0 lasts 40 cycles; the line plays none "
        "shorter than 50 (CouplingLine(0).min_pulse_cycles)",
        "line 0 (coupling of qudit 0): the drive at 40 lasts 40 cycles; the line plays none "
        "shorter than 50 (CouplingLine(0).min_pulse_cycles)",
    ]
    assert _refused(flux, _box(CouplingLine(0, max_pulse_cycles=50))) == [
        "line 0 (coupling of qudit 0): the drive at 0 lasts 60 cycles; the line plays none "
        "longer than 50 (CouplingLine(0).max_pulse_cycles)"
    ]


def test_a_line_may_play_back_to_back_where_its_controller_idles():
    violations = _refused(net_zero, _box(CouplingLine(0), min_idle_cycles=50))
    assert violations == [
        "line 0 (coupling of qudit 0): drive at 40 starts 40 cycles after the drive at 0; the "
        "controller needs exactly 1 or at least 51"
    ], violations
    _lower(net_zero, _box(CouplingLine(0, min_idle_cycles=0), min_idle_cycles=50))


def test_a_line_of_its_own_timestep_is_scheduled_and_checked_on_it():
    # A pulse of a whole number of its timesteps is placed on them.
    @pulse.kernel
    def late(a, b):
        line = get_drive_line(b)
        c = get_coupling_line(a)
        wait(line, 3)
        drive(line, square(6, 0.1))
        sync(line, c)
        drive(c, square(64, 0.31))

    lowered = _lower(late, _box(CouplingLine(0, cycles_per_timestep=8)))
    (index,) = [row.index for row in lowered.lines if row.role == "coupling"]
    (pulse_on_line,) = [e for e in lowered.schedule if e.line == index and e.kind == "drive"]
    # After the drive that ends at 9, at its next timestep.
    assert pulse_on_line.start_cycles == 16
    assert _refused(flux, _box(CouplingLine(0, cycles_per_timestep=8))) == [
        "line 0 (coupling of qudit 0) moves in timesteps of 8 cycles; 60 cycles isn't a whole "
        "number of timesteps (the drive at cycle 0; pulse.round_duration(line, 60) gives 64, "
        "or 56 rounding down)"
    ]


def test_waveform_memory_of_the_line_or_of_the_controller():
    assert _refused(flux, _box(CouplingLine(0, waveform_memory_samples=50))) == [
        "line 0 (coupling of qudit 0): its waveforms take 60 samples; the line's waveform "
        "memory holds 50"
    ]
    # Its own memory at its own sample rate: 60 cycles at 0.5 GHz are 30 samples.
    _lower(flux, _box(CouplingLine(0, waveform_memory_samples=50, sample_rate_ghz=0.5)))
    # A memory per line of the controller's, where the line states none.
    assert _refused(flux, _box(CouplingLine(0), waveform_memory_samples=50)) == [
        "line 0 (coupling of qudit 0): its waveforms take 60 samples; the controller's "
        "waveform memory holds 50"
    ]
    # A shared memory holds the coupling line's waveforms too.
    violations = _refused(
        flux, _box(CouplingLine(0), waveform_memory_samples=90, waveform_memory="shared")
    )
    assert violations == [
        "its waveforms take 100 samples; the controller's shared waveform memory holds 90"
    ]


def test_a_pulse_on_a_coupling_line_counts_toward_the_controllers_pulses():
    assert _refused(flux, _box(CouplingLine(0), max_pulses=1)) == [
        "2 drives and readouts, a rolled loop's body counted once; the controller holds at most 1"
    ]
    _lower(flux, _box(CouplingLine(0), max_pulses=2))


def test_the_programs_duration_counts_its_coupling_pulses():
    @pulse.kernel
    def long(a, b):
        drive(get_coupling_line(a), square(400, 0.1))
        drive(get_drive_line(b), square(40, 0.1))

    with pytest.raises(pulse.CompilationError, match="max_program_duration"):
        _lower(long, _box(CouplingLine(0), max_program_duration=200.0))
    _lower(long, _box(CouplingLine(0), max_program_duration=400.0))


def test_a_pulse_that_a_measurement_decides_waits_its_feedback_latency():
    @pulse.kernel
    def decided(a, b):
        m = readout(get_readout_line(b), square(100, 0.05))
        if m:
            drive(get_coupling_line(a), square(40, 0.1))

    lowered = _lower(decided, _box(CouplingLine(0), feedback_latency_cycles=30), schedule="rcp")
    readout_end = lowered.schedule[0].start_cycles + lowered.schedule[0].duration_cycles
    (flux_pulse,) = [e for e in lowered.schedule if e.line == 1]
    assert flux_pulse.start_cycles >= readout_end
    assert pulse.controller.check(lowered) == []


def test_a_coupling_pulse_takes_no_drive_of_the_control_system():
    qs = _system(_box(CouplingLine(0)))
    qs = qs.replace(
        control_system=pulse.ControlSystem(
            controllers=list(qs.control_system.controllers), max_concurrent_drives=1
        )
    )
    lowered = pulse.compile(flux, quantum_system=qs).lower(*qs.qudits)
    starts = {e.line: e.start_cycles for e in lowered.schedule}
    # The drive and the coupling pulse play together.
    assert starts[1] < starts[0] + 60


def test_a_run_time_amplitude_is_checked_with_each_call():
    @pulse.kernel
    def bias(a, b, amplitude: float):
        drive(get_coupling_line(a), square(60, amplitude))
        drive(get_drive_line(b), gaussian(40, 0.1, 10.0))

    qs = _system(_box(CouplingLine(0, amplitude_per_volt=0.5, max_volts=1.0)))
    compiled = pulse.compile(bias, quantum_system=qs)
    assert compiled.lower(*qs.qudits, 0.4).lines[0].max_volts == 1.0
    with pytest.raises(pulse.controller.ControllerLimitError, match="reaches 1.2 V"):
        compiled.lower(*qs.qudits, 0.6)


def test_exports_still_refuse_it_and_a_plain_program_is_unchanged():
    lowered = _lower(flux, _box(CouplingLine(0)))
    for export in (
        lowered.export_to_controller,
        lambda: lowered.export_to_controller(version=2),
        lowered.export_to_emulator,
    ):
        with pytest.raises(pulse.UnsupportedError, match="which is not exported"):
            export()

    @pulse.kernel
    def plain(a, b):
        drive(get_drive_line(a), gaussian(40, 0.1, 10.0))
        drive(get_drive_line(b), gaussian(40, 0.1, 10.0))

    # The same program, for a controller with and without a coupling line.
    texts = []
    for box in (_box(min_pulse_cycles=8), _box(CouplingLine(0), min_pulse_cycles=8)):
        program = _lower(plain, box)
        texts.append(
            [
                json.dumps(program.export_to_controller(), sort_keys=True),
                json.dumps(program.export_to_controller(version=2), sort_keys=True),
                json.dumps(program.export_to_emulator(), sort_keys=True),
            ]
        )
    assert texts[0] == texts[1]


def test_a_qudit_a_call_binds_is_refused_by_name():
    @pulse.kernel
    def bound(a: pulse.Qudit, b: pulse.Qudit):
        drive(get_coupling_line(a), square(60, 0.31))

    qs = _system(_box(CouplingLine(0)))
    with pytest.raises(pulse.UnsupportedError, match="binds qudits when it is called"):
        pulse.compile(bound, quantum_system=qs).lower(*qs.qudits)


def test_a_program_compiled_again_with_other_line_delays_is_scheduled_again():
    starts = []
    for delay in (0.0, 4.0, 0.0):
        box = pulse.Controller(drive_lines=[0, DriveLine(1, delay_ns=delay)]).with_coupling_lines(
            [CouplingLine(0, delay_ns=2.0)]
        )
        qs = _system(box)
        lowered = flux.lower(*qs.qudits)
        starts.append([(e.line, e.start_cycles) for e in lowered.schedule])
    assert starts[0] == starts[2] == [(0, 2), (1, 20)]
    assert starts[1] == [(0, 2), (1, 24)]


@pulse.kernel
def bias(a, b, amplitude: float):
    drive(get_coupling_line(a), square(16, amplitude))
    drive(get_drive_line(b), square(16, 0.1))


def test_a_check_leaves_the_kernel_as_it_was():
    """The check reads a copy of the kernel: a call's check, a check for
    another controller and checks from several threads at once change
    nothing of the kernel, and each gives what it gives alone."""
    import threading

    from cudaq_pulse._coupling_limits import _PlainView

    qs = _system(_box(CouplingLine(0, amplitude_per_volt=1.0, max_volts=0.5)))
    low = pulse.compile(bias, quantum_system=qs).lower(*qs.qudits, 0.1)
    assert not isinstance(low._module, _PlainView)
    assert not isinstance(low._concrete_module, _PlainView)
    counted = pulse.Controller(drive_lines=[0, 1], max_pulses=1).with_coupling_lines(
        [CouplingLine(0)]
    )
    expected = [
        "2 drives and readouts, a rolled loop's body counted once; the controller holds at most 1"
    ]
    assert pulse.controller.check(low, counted) == expected
    strict = pulse.Controller(drive_lines=[0, 1]).with_coupling_lines(
        [CouplingLine(0, amplitude_per_volt=1.0, max_volts=0.05)]
    )
    alone = (pulse.controller.check(low), pulse.controller.check(low, strict))
    assert alone[0] == [] and len(alone[1]) == 1
    wrong: list[object] = []

    def run(k: int) -> None:
        for i in range(20):
            given = strict if (i + k) % 2 else None
            got = pulse.controller.check(low, given)
            if got != alone[1 if given is not None else 0]:
                wrong.append(got)

    threads = [threading.Thread(target=run, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []
    assert not isinstance(low._module, _PlainView)
    assert not isinstance(low._concrete_module, _PlainView)
    assert pulse.controller.check(low, counted) == expected


def test_what_a_controller_supports_is_asked_of_a_coupling_line():
    assert _refused(flux, _box(CouplingLine(0), supports=["readout"])) == [
        "controllers[0]: the drive on line 1 (qudit 1) at cycle 20 needs 'play', which the "
        "controller does not support; run that part of the program on a controller that "
        "supports it, or write it without 'play'",
        "controllers[0]: the drive on line 0 (coupling of qudit 0) at cycle 0 needs 'play', "
        "which the controller does not support; run that part of the program on a controller "
        "that supports it, or write it without 'play'",
    ]

    @pulse.kernel
    def decided(a, b):
        m = readout(get_readout_line(b), square(100, 0.05))
        if m:
            drive(get_coupling_line(a), square(40, 0.1))

    first = pulse.Controller(drive_lines=[1], readout_lines=[1], supports=["play", "readout"])
    second = pulse.Controller(drive_lines=[0], supports=["play"]).with_coupling_lines(
        [CouplingLine(0)]
    )
    violations = _refused(decided, first, second, schedule="rcp")
    assert any(
        "controllers[1]: the drive on line 1 (coupling of qudit 0)" in v and "'branch'" in v
        for v in violations
    ), violations
    assert any(
        "controllers[0]: the readout on line 0 (qudit 1)" in v and "'forward_outcome'" in v
        for v in violations
    ), violations


def test_a_measurement_forwarded_for_both_lines_is_named_once():
    @pulse.kernel
    def both(a, b):
        r = get_readout_line(b)
        c = get_coupling_line(a)
        d = get_drive_line(a)
        m = readout(r, square(40, 0.05))
        if m:
            drive(c, square(32, 0.1))
            drive(d, square(32, 0.1))

    first = pulse.Controller(
        drive_lines=[1], readout_lines=[1], supports=["play", "readout", "branch"]
    )
    second = pulse.Controller(drive_lines=[0], supports=["play", "branch"]).with_coupling_lines(
        [CouplingLine(0)]
    )
    violations = _refused(both, first, second, schedule="rcp")
    assert len(violations) == len(set(violations)) == 1, violations
    assert "'forward_outcome'" in violations[0]


def test_update_buses_of_a_controller_that_plays_none_of_it_do_not_refuse_it():
    from cudaq_pulse.controller import UpdateBus

    bus = [UpdateBus(drive_lines=[2], cycles_per_update=8)]
    playing = pulse.Controller(drive_lines=[0, 1]).with_coupling_lines([CouplingLine(0)])
    idle = pulse.Controller(drive_lines=[2], update_buses=bus)
    qs = pulse.quantum_system(
        name="three",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=_TUNING
            )
            for i in range(3)
        },
        clock_ghz=1.0,
        control_system=pulse.ControlSystem(controllers=[playing, idle]),
    )
    lowered = pulse.compile(flux, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])
    assert pulse.controller.check(lowered) == []


def test_a_controller_with_update_buses_is_refused_by_name():
    from cudaq_pulse.controller import UpdateBus

    bus = [UpdateBus(drive_lines=[0, 1], cycles_per_update=8)]
    for spaced in (False, True):
        box = _box(CouplingLine(0), update_buses=bus, space_updates=spaced)
        with pytest.raises(pulse.UnsupportedError) as raised:
            _lower(flux, box)
        assert str(raised.value).startswith(
            "a controller with update_buses does not compile a program that holds a coupling line"
        )


def _many(rounds, drives):
    @pulse.kernel
    def many(a, b):
        c = get_coupling_line(a)
        d = get_drive_line(b)
        for _ in range(rounds):
            if drives:
                drive(d, square(16, 0.1))
            drive(c, square(16, 0.1))
            wait(c, 16)

    return many


@pytest.mark.parametrize(("rounds", "drives"), [(1_000_001, False), (100_000_000, True)])
def test_a_long_kept_loop_is_checked_from_a_few_of_its_rounds(rounds, drives):
    """Its pulses on coupling lines are checked in every round, without a
    walk of every round: a loop of 1e8 rounds compiles at once."""
    import resource
    import time

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    line = CouplingLine(0, amplitude_per_volt=1.0, max_volts=1.0, max_volts_per_ns=1.0)
    lowered = _lower(_many(rounds, drives), _box(line, max_pulses=10**9), unroll_threshold=0)
    assert pulse.controller.check(lowered) == []
    # Each of its rounds is past a limit, each violation listed when read.
    short = _box(CouplingLine(0, min_pulse_cycles=20))
    with pytest.raises(pulse.controller.ControllerLimitError) as raised:
        _lower(_many(rounds, drives), short, unroll_threshold=0)
    violations = raised.value.violations
    assert len(violations) == rounds
    assert violations[-1] == (
        f"line 0 (coupling of qudit 0): the drive at {32 * (rounds - 1)} lasts 16 cycles; the "
        "line plays none shorter than 20 (CouplingLine(0).min_pulse_cycles)"
    )
    assert violations[0].startswith("line 0 (coupling of qudit 0): the drive at 0 lasts 16")
    assert time.perf_counter() - start < 30.0
    # Well under a GB more (a walk of every round takes ~2.5 KB a record).
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 1_000_000


def _arms(rounds):
    """A kept loop in one arm of a measured if and a pulse on its coupling
    line in the other, at once: its rounds are not read from a few of them."""

    @pulse.kernel
    def arms(a, b):
        c = get_coupling_line(a)
        m = readout(get_readout_line(b), square(32, 0.05))
        if m:
            for _ in range(rounds):
                drive(c, square(16, 0.1))
        else:
            drive(c, square(32, 0.1))

    return arms


def test_a_program_of_more_executions_than_the_check_walks_is_refused_by_name():
    """Where its loops' rounds are not read from a few of them, its pulses
    on coupling lines are counted before any is walked."""
    import resource

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with pytest.raises(pulse.UnsupportedError) as raised:
        _lower(_arms(3_000_000), _box(CouplingLine(0)), unroll_threshold=0)
    message = str(raised.value)
    assert "at most 2,000,000 of them yet, and this one has 3,000,002;" in message, message
    assert "where the check of its coupling lines cannot read a loop from a few" in message
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 1_000_000
    # Fewer rounds are walked one at a time, and checked as a summary would.
    lowered = _lower(_arms(100), _box(CouplingLine(0)), unroll_threshold=0)
    assert pulse.controller.check(lowered) == []


def test_a_refusal_names_the_check_of_other_limits_that_walks_every_execution():
    """A controller that blocks on calls is checked from a walk of every
    execution; the refusal says that this check walks it. A drive line's
    slew check reads a loop that turns a tone from a few of its rounds."""
    from cudaq_pulse.ops import shift_phase

    def turning(rounds):
        @pulse.kernel
        def turns(a, b):
            c = get_coupling_line(a)
            d = get_drive_line(b)
            for _ in range(rounds):
                drive(d, square(16, 0.3))
                shift_phase(d.tone, 0.7)
                drive(c, square(16, 0.2))

        return turns

    with pytest.raises(pulse.UnsupportedError) as raised:
        _lower(turning(1_000_000), _box(CouplingLine(0), blocks_on_calls=True), unroll_threshold=0)
    message = str(raised.value)
    assert "where the check of its other limits walks every execution" in message, message
    assert "this one has 3,000,000;" in message, message
    # With a slew limit, or none, the loop is read from a few of its rounds.
    for limits in ({"max_slew_per_ns": 1.0}, {}):
        lowered = _lower(turning(1_000_000), _box(CouplingLine(0), **limits), unroll_threshold=0)
        assert pulse.controller.check(lowered) == []


def test_a_readout_of_the_round_before_sends_the_check_to_every_execution():
    """No walk names a readout of a loop's round before (a readout carried
    to the next round names none); a summary that did would be walked in
    full rather than read from a few rounds."""
    from cudaq_pulse._coupling_limits import _NotSummarizedError, _Summary

    def event(index, kind, line, start, conditions=()):
        return {
            "index": index,
            "kind": kind,
            "line": line,
            "qudit": 0,
            "start_cycles": start,
            "duration_cycles": 16,
            "end_cycles": start + 16,
            "iteration": [index // 2],
            "conditions": list(conditions),
            "waveform": None,
        }

    lines = [
        {"line": 0, "role": "coupling", "qudit": 0},
        {"line": 1, "role": "readout", "qudit": 1},
    ]
    # Rounds 0 and 1 played out; round 2 stands for 98 copies, its drive
    # conditioned on the readout of the round before (index 2).
    events = [
        event(0, "readout", 1, 0),
        event(1, "drive", 0, 16),
        event(2, "readout", 1, 32),
        event(3, "drive", 0, 48),
        event(4, "readout", 1, 64),
        event(
            5,
            "drive",
            0,
            80,
            [{"branch": 0, "arm": True, "readouts": [2], "answers": [], "test": "is_set"}],
        ),
    ]
    repeats = [[4, 6, 98, 32, 0, 0, 0]]
    with pytest.raises(_NotSummarizedError):
        _Summary(lines, events, repeats, [])


@pytest.mark.level2
def test_one_round_under_the_limit_compiles():
    lowered = _lower(_arms(1_999_998), _box(CouplingLine(0)), unroll_threshold=0)
    assert lowered._module.coupled_executions() == 2_000_000


def test_a_refusal_of_the_check_shows_no_internal_error():
    from cudaq_pulse._coupling_limits import REFUSAL, refused

    with pytest.raises(pulse.controller.ControllerLimitError) as raised:
        _lower(flux, _box(CouplingLine(0, amplitude_per_volt=0.52, max_volts=0.5)))
    assert raised.value.__suppress_context__ and raised.value.__cause__ is None
    assert refused(pulse.UnsupportedError(REFUSAL))
    assert not refused(pulse.UnsupportedError(REFUSAL + "."))
    assert not refused(pulse.UnsupportedError("this program holds a coupling line"))


@pytest.mark.level2
def test_a_kept_loop_of_ten_thousand_rounds_is_checked_in_linear_time():
    import time

    @pulse.kernel
    def rounds(a, b):
        c = get_coupling_line(a)
        d = get_drive_line(b)
        for _ in range(10_000):
            drive(d, square(16, 0.1))
            drive(c, square(32, 0.31))

    line = CouplingLine(0, amplitude_per_volt=1.0, max_volts=1.0, max_volts_per_ns=1.0)
    start = time.perf_counter()
    lowered = _lower(rounds, _box(line, max_pulses=1000), unroll_threshold=0)
    assert pulse.controller.check(lowered) == []
    assert time.perf_counter() - start < 20.0


def test_a_drive_lines_slew_is_checked_beside_a_coupling_line():
    """The slew check of drive lines reads the phases of their drives; the
    coupling line beside them is held to its own limit only."""
    violations = _refused(flux, _box(CouplingLine(0), max_slew_per_ns=0.001))
    assert violations and all(v.startswith("line 1 (drive of qudit 1)") for v in violations)
    assert all("Controller.max_slew_per_ns" in v for v in violations), violations
    _lower(flux, _box(CouplingLine(0), max_slew_per_ns=1.0))


def _number(a):
    return a.conj().T @ a


@pulse.kernel
def measured(a, b):
    drive(get_coupling_line(a), square(16, 0.1))
    drive(get_drive_line(b), square(16, 0.1))
    return expectation(b, _number)


def test_an_expectation_beside_a_coupling_line_is_checked_as_without_one():
    assert _refused(measured, _box(CouplingLine(0), max_pulses=1)) == [
        "2 drives and readouts, a rolled loop's body counted once; the controller holds at most 1"
    ]
    assert pulse.controller.check(_lower(measured, _box(CouplingLine(0)))) == []


@pytest.mark.parametrize("threshold", [0, None])
@pytest.mark.parametrize("where", ["controller", "drive_line"])
def test_a_check_for_another_controller_holds_its_drive_lines_analog_limits(where, threshold):
    """``check(lowered, controller)`` of a program with a coupling line
    finds what compiling it for that controller finds, the drive lines'
    slew included, stated by the controller or by a line."""

    @pulse.kernel
    def rounds(a, b):
        c = get_coupling_line(a)
        d = get_drive_line(b)
        for _ in range(4):
            drive(d, square(16, 0.1))
            drive(c, square(16, 0.1))

    def box(slew):
        if where == "controller":
            made = pulse.Controller(drive_lines=[0, 1], max_slew_per_ns=slew)
        else:
            made = pulse.Controller(drive_lines=[0, DriveLine(1, max_slew_per_ns=slew)])
        return made.with_coupling_lines([CouplingLine(0)])

    options = {} if threshold is None else {"unroll_threshold": threshold}
    expected = _refused(rounds, box(0.05), **options)
    assert expected and all("max_slew_per_ns" in v for v in expected)
    lowered = _lower(rounds, box(None), **options)
    assert pulse.controller.check(lowered) == []
    assert list(pulse.controller.check(lowered, box(0.05))) == expected


# ── Samples at a coupling line's own rate ────────────────────────────────────


class _FluxBackend:
    name = "flux"
    coupling_lines = True


def _ramp(t):
    return -0.2 + 0.5 * t / 12


@pulse.kernel
def shaped(a, b):
    envelope = custom(12, _ramp)
    drive(get_drive_line(b), envelope)
    drive(get_coupling_line(a), envelope)


def _fast_box(line):
    """A controller whose lines output 4 samples per 1 GHz cycle, and
    *line*, a coupling line of qudit 0."""
    return _box(line, sample_rate_ghz=4.0)


def _coupling_samples(lowered):
    (pulse_on_line,) = backends._coupling_pulses(_FluxBackend(), lowered)[1]
    return pulse_on_line[2]


# The ramp sampled at the middle of each 2 ns sample of a 0.5 GHz line, each
# held for two program cycles.
_HELD = np.repeat([_ramp(2 * k + 1) for k in range(6)], 2)


def test_custom_on_a_coupling_line_is_sampled_at_the_lines_own_rate():
    lowered = _lower(shaped, _fast_box(CouplingLine(0, sample_rate_ghz=0.5)))
    text = lowered.mlir()
    # The drive line takes the controller's 4 per cycle; the coupling line its own 0.5 GHz.
    assert "rate = array<i64: 4, 1>" in text and "rate = array<i64: 1, 2>" in text
    assert sorted((e.line, e.duration_cycles) for e in lowered.schedule if e.kind == "drive") == [
        (0, 12),
        (1, 12),
    ]
    np.testing.assert_allclose(_coupling_samples(lowered), _HELD, atol=1e-12)
    assert pulse.controller.check(lowered) == []


def test_a_coupling_line_without_a_rate_of_its_own_takes_its_controllers():
    lowered = _lower(shaped, _fast_box(CouplingLine(0)))
    assert "rate = array<i64: 1, 2>" not in lowered.mlir()
    # One sample per program cycle, the first of the four the line outputs in it.
    at_four = [_ramp(k + 0.125) for k in range(12)]
    np.testing.assert_allclose(_coupling_samples(lowered), at_four, atol=1e-12)


@pulse.kernel
def given(a, b):
    drive(get_coupling_line(a), custom_samples([_ramp(2 * k + 1) for k in range(6)], 0.5))


@pulse.kernel
def given_scaled(a, b):
    drive(get_coupling_line(a), wf_scale(custom(12, _ramp), 1.0))


def test_samples_made_for_a_coupling_lines_rate_are_driven_on_it():
    box = _fast_box(CouplingLine(0, sample_rate_ghz=0.5))
    made = _lower(given, box)
    np.testing.assert_allclose(_coupling_samples(made), _HELD, atol=1e-12)
    # A waveform made of custom() is made again at the line's rate.
    scaled = _lower(given_scaled, box)
    np.testing.assert_allclose(_coupling_samples(scaled), _HELD, atol=1e-12)

    # Simulated as the same samples held for two cycles each on a line of one per cycle.
    @pulse.kernel
    def held(a, b):
        drive(get_coupling_line(a), custom_samples([float(v) for v in _HELD]))

    expected = pulse.simulate(_lower(held, _box(CouplingLine(0)))).density_matrix
    for program in (made, scaled):
        np.testing.assert_allclose(pulse.simulate(program).density_matrix, expected, atol=1e-12)


def test_samples_made_for_another_rate_are_refused_on_a_coupling_line():
    @pulse.kernel
    def at_four(a, b):
        drive(get_coupling_line(a), custom_samples([0.1] * 48, 4.0))

    with pytest.raises(pulse.CompilationError) as caught:
        _lower(at_four, _fast_box(CouplingLine(0, sample_rate_ghz=0.5)))
    assert str(caught.value).startswith(
        "drive(): the waveform on the coupling line of qudit 0 holds samples made for 4 GHz, "
        "and the line's sample rate is 0.5 GHz (one sample every 2 clock cycles)"
    )

    # The same samples on the drive line, at 4 GHz.
    @pulse.kernel
    def on_the_drive_line(a, b):
        drive(get_coupling_line(a), square(12, 0.1))
        drive(get_drive_line(b), custom_samples([0.1] * 48, 4.0))

    _lower(on_the_drive_line, _fast_box(CouplingLine(0, sample_rate_ghz=0.5)))


def test_a_coupling_lines_waveform_memory_counts_the_samples_it_outputs():
    @pulse.kernel
    def ramped(a, b):
        drive(get_coupling_line(a), custom(12, _ramp))

    _lower(ramped, _fast_box(CouplingLine(0, sample_rate_ghz=0.5, waveform_memory_samples=6)))
    assert _refused(
        ramped, _fast_box(CouplingLine(0, sample_rate_ghz=0.5, waveform_memory_samples=5))
    ) == [
        "line 0 (coupling of qudit 0): its waveforms take 6 samples; the line's waveform "
        "memory holds 5"
    ]


def test_a_coupling_line_takes_its_controllers_rate_among_controllers_of_several():
    fast = pulse.Controller(drive_lines=[1], sample_rate_ghz=4.0)
    slow = pulse.Controller(drive_lines=[0], sample_rate_ghz=0.5).with_coupling_lines(
        [CouplingLine(0)]
    )
    lowered = _lower(shaped, fast, slow)
    np.testing.assert_allclose(_coupling_samples(lowered), _HELD, atol=1e-12)
