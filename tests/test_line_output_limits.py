# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Limits of a drive line's analog output: how fast a drive's envelope may
change (``max_slew_per_ns``) and how far its tone may be from the line's
frequency (``max_frequency_offset_hz``), stated on the line or, for every
drive line that states none, on its controller."""

from __future__ import annotations

import json
import math
import pickle
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import (
    ControllerLimitError,
    DriveLine,
    ReadoutLine,
    sample_waveform,
)
from cudaq_pulse.ops import (
    custom_samples,
    drag,
    drive,
    gaussian,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
    wf_scale,
)
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests import _seeds
from tests._handles import ladder_target
from tests.property_settings import examples

# Qudit i at 5 GHz + i * 100 MHz, on a 1 GHz clock: a line that plays one
# sample per cycle plays one per ns.
CHIP = ladder_target(4, clock_ghz=1.0)
Q = CHIP.qudits


def _box(*drive_lines, **limits):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=list(drive_lines or (0, 1)), readout_lines=[0, 1], **limits
            )
        ]
    )


def _refused(kernel, box, *args, **options):
    with pytest.raises(ControllerLimitError) as error:
        pulse.compile(kernel, control_system=box, **options).lower(*args)
    return error.value


def _fits(kernel, box, *args, **options):
    return pulse.compile(kernel, control_system=box, **options).lower(*args)


def _slew(node, duration, per_cycle=1.0):
    """The slew of one drive alone, by NumPy from the samples the
    controller plays: an independent reading of the rule."""
    z = sample_waveform(node, duration, per_cycle)
    steps = np.abs(np.diff(np.concatenate(([0.0], z, [0.0]))))
    return float(steps.max()) * per_cycle


# ── Each kind of waveform, at, below and above the limit ────────────────────


_SHAPES = {
    "square": (
        lambda: square(40, 0.1),
        {"shape": "square", "params": {"duration": 40.0, "amplitude": 0.1, "amplitude_imag": 0.0}},
    ),
    "gaussian": (
        lambda: gaussian(40, 0.3, 10.0),
        {
            "shape": "gaussian",
            "params": {"duration": 40.0, "amplitude": 0.3, "amplitude_imag": 0.0, "sigma": 10.0},
        },
    ),
    "drag": (
        lambda: drag(40, 0.3, 10.0, 0.5),
        {
            "shape": "drag",
            "params": {
                "duration": 40.0,
                "amplitude": 0.3,
                "amplitude_imag": 0.0,
                "sigma": 10.0,
                "beta": 0.5,
            },
        },
    ),
    "samples": (
        lambda: custom_samples([0.0, 0.1, 0.3, 0.2, 0.05]),
        {"shape": "custom_samples", "samples": [0.0, 0.1, 0.3, 0.2, 0.05]},
    ),
}


def _one(make):
    @pulse.kernel
    def one(q):
        drive(get_drive_line(q), make())

    return one


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.level0) if n == "square" else n for n in _SHAPES]
)
def test_each_waveform_is_refused_just_above_its_slew_and_kept_at_it(name):
    make, node = _SHAPES[name]
    duration = 5 if name == "samples" else 40
    slew = _slew(node, duration)
    kernel = _one(make)
    _fits(kernel, _box(DriveLine(0, max_slew_per_ns=slew), 1), Q[0])
    _fits(kernel, _box(DriveLine(0, max_slew_per_ns=2 * slew), 1), Q[0])
    error = _refused(kernel, _box(DriveLine(0, max_slew_per_ns=slew * (1 - 1e-6)), 1), Q[0])
    assert "line 0 (drive of qudit 0): the drive at 0 changes by" in str(error)
    assert "(DriveLine.max_slew_per_ns)" in str(error)


def test_a_square_steps_by_its_amplitude_times_the_sample_rate():
    kernel = _one(lambda: square(40, 0.1))
    error = _refused(kernel, _box(DriveLine(0, max_slew_per_ns=0.05), 1), Q[0])
    messages = [str(v) for v in error.violations]
    assert messages == [
        "line 0 (drive of qudit 0): the drive at 0 changes by 0.1 per ns from idle at its "
        "start; the line drives at most 0.05 per ns (DriveLine.max_slew_per_ns)",
        "line 0 (drive of qudit 0): the drive at 0 changes by 0.1 per ns into idle at its "
        "end; the line drives at most 0.05 per ns (DriveLine.max_slew_per_ns)",
    ]
    # Two samples per ns: twice the step per ns.
    fast = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                sample_rate_ghz=2.0,
                drive_lines=[DriveLine(0, max_slew_per_ns=0.15), 1],
                readout_lines=[0, 1],
            )
        ]
    )
    error = _refused(kernel, fast, Q[0])
    assert "changes by 0.2 per ns from idle" in str(error)


def test_the_entry_of_a_refused_slew_says_its_line_limit_value_and_time():
    error = _refused(
        _one(lambda: square(40, 0.1)), _box(DriveLine(0, max_slew_per_ns=0.05), 1), Q[0]
    )
    (entry,) = error.exceeded
    assert entry == {
        "where": "controllers[0]",
        "limit": "max_slew_per_ns",
        "line": 0,
        "count": 2,
        "value": 0.1,
        "bound": 0.05,
        "unit": "per ns",
        "cycle": 0,
    }


# ── The controller's default and a line's own ───────────────────────────────


@pulse.kernel
def _two(a, b):
    drive(get_drive_line(a), square(40, 0.1))
    drive(get_drive_line(b), square(40, 0.1))


@pytest.mark.level0
def test_a_line_states_its_own_limit_over_its_controllers():
    box = _box(DriveLine(0, max_slew_per_ns=0.2), 1, max_slew_per_ns=0.05)
    error = _refused(_two, box, Q[0], Q[1])
    text = str(error)
    assert "line 1 (drive of qudit 1)" in text and "(Controller.max_slew_per_ns)" in text
    assert "line 0 " not in text
    _fits(_two, _box(DriveLine(0, max_slew_per_ns=0.2), 1, max_slew_per_ns=0.1), Q[0], Q[1])


def test_a_controller_that_lists_no_lines_states_them_for_all():
    box = pulse.ControlSystem(controllers=[pulse.Controller(max_slew_per_ns=0.05)])
    error = _refused(_two, box, Q[0], Q[1])
    assert len(error.violations) == 4
    _fits(
        _two, pulse.ControlSystem(controllers=[pulse.Controller(max_slew_per_ns=0.1)]), Q[0], Q[1]
    )


def test_one_controller_given_to_compile_states_them_too():
    box = pulse.Controller(max_slew_per_ns=0.05)
    with pytest.raises(ControllerLimitError, match="Controller.max_slew_per_ns"):
        pulse.compile(_two, control_system=box).lower(Q[0], Q[1])


def test_check_reads_the_limits_of_the_controller_it_is_given():
    lowered = pulse.compile(_two).lower(Q[0], Q[1])
    found = pulse.controller.check(lowered, pulse.Controller(max_slew_per_ns=0.05))
    assert sum("max_slew_per_ns" in str(v) for v in found) == 4
    assert not pulse.controller.check(lowered, pulse.Controller(max_slew_per_ns=0.1))


def test_controllers_of_a_system_state_their_own():
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0], readout_lines=[0], max_slew_per_ns=0.2),
            pulse.Controller(drive_lines=[1], readout_lines=[1], max_slew_per_ns=0.05),
        ],
        reference_clock_ghz=1.0,
    )
    error = _refused(_two, system, Q[0], Q[1])
    assert {e["where"] for e in error.exceeded} == {"controllers[1]"}


# ── Drives that touch, branches and loops ───────────────────────────────────


@pulse.kernel
def _flat_top(q):
    d = get_drive_line(q)
    drive(d, custom_samples([0.025, 0.05, 0.075]))
    drive(d, square(10, 0.1))
    drive(d, custom_samples([0.075, 0.05, 0.025]))


@pulse.kernel
def _flat_top_flipped(q):
    d = get_drive_line(q)
    drive(d, custom_samples([0.025, 0.05, 0.075]))
    shift_phase(d.tone, np.pi)
    drive(d, square(10, 0.1))
    drive(d, custom_samples([0.075, 0.05, 0.025]))


@pytest.mark.level0
def test_drives_that_touch_on_one_tone_are_read_as_one_envelope():
    box = _box(DriveLine(0, max_slew_per_ns=0.025), 1)
    lowered = _fits(_flat_top, box, Q[0])
    starts = [e.start for e in lowered.schedule if e.kind == "drive"]
    assert starts == [0, 3, 13]
    # The tone's phase turns between them: the step is up to both samples.
    error = _refused(_flat_top_flipped, box, Q[0])
    assert "changes by 0.175 per ns from the drive at 0 it follows" in str(error)


@pulse.kernel
def _either(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    sync(r, d)
    if m:
        drive(d, custom_samples([0.02, 0.04, 0.04]))
    else:
        drive(d, custom_samples([0.04, 0.08, 0.1]))
    drive(d, square(4, 0.04))


def test_each_arm_of_a_branch_meets_what_follows_it():
    box = _box(DriveLine(0, max_slew_per_ns=0.04), 1)
    error = _refused(_either, box, Q[0])
    # Only the arm that ends at 0.1 steps too far into the square after it.
    (text,) = [str(v) for v in error.violations]
    assert "changes by 0.06 per ns from the drive at" in text


def _rounds(count):
    @pulse.kernel
    def rounds(q):
        d = get_drive_line(q)
        for _ in range(count):
            drive(d, square(8, 0.1))

    return rounds


@pytest.mark.parametrize("threshold", [0, 10**6])
def test_rounds_of_a_loop_rolled_or_written_out_read_alike(threshold):
    box = _box(DriveLine(0, max_slew_per_ns=0.05), 1)
    error = _refused(_rounds(50), box, Q[0], unroll_threshold=threshold)
    # Only the first round's start and the last round's end step from idle
    # (written out, the rounds fuse into one drive of 400 cycles).
    last = 392 if threshold == 0 else 0
    assert [str(v).split(": ", 1)[1].split(";")[0] for v in error.violations] == [
        "the drive at 0 changes by 0.1 per ns from idle at its start",
        f"the drive at {last} changes by 0.1 per ns into idle at its end",
    ]

    # Rounds apart by a gap each step from idle and back.
    @pulse.kernel
    def apart(q):
        d = get_drive_line(q)
        for _ in range(50):
            drive(d, square(8, 0.1))
            wait(d, 4)

    rolled, written = (_refused(apart, box, Q[0], unroll_threshold=t) for t in (0, 10**6))
    assert len(rolled.violations) == len(written.violations) == 100


# ── Values known per call, and at run time ──────────────────────────────────


@pulse.kernel
def _amplitude(q, a: float):
    drive(get_drive_line(q), square(40, a))


@pulse.kernel
def _scaled(q, a: float):
    drive(get_drive_line(q), wf_scale(gaussian(40, 0.3, 10.0), a))


@pytest.mark.level0
def test_an_amplitude_a_call_gives_is_checked_with_the_call():
    compiled = pulse.compile(_amplitude, control_system=_box(DriveLine(0, max_slew_per_ns=0.05), 1))
    compiled.lower(Q[0], 0.05)
    with pytest.raises(ControllerLimitError, match="changes by 0.06 per ns from idle"):
        compiled.lower(Q[0], 0.06)


def test_a_scale_a_call_gives_is_checked_with_the_call():
    node = _SHAPES["gaussian"][1]
    slew = _slew(node, 40)
    compiled = pulse.compile(_scaled, control_system=_box(DriveLine(0, max_slew_per_ns=slew), 1))
    compiled.lower(Q[0], 1.0)
    compiled.lower(Q[0], -1.0)
    with pytest.raises(ControllerLimitError, match="max_slew_per_ns"):
        compiled.lower(Q[0], 1.01)


@pulse.classical(max_latency_ns=60, link="controller")
def _correction(bits: pulse.Bits) -> float:
    return 0.1 * bits[0]


@pulse.kernel
def _computed(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    drive(d, square(8, _correction.submit([m]).result()))


def test_an_envelope_computed_while_it_runs_is_refused_under_a_slew_limit():
    links = {"controller": pulse.Link(fixed_ns=10)}
    limited = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=0.5)], readout_lines=[0])
        ],
        links=links,
    )
    with pytest.raises(ControllerLimitError, match="not known before it runs"):
        pulse.compile(_computed, control_system=limited).lower(Q[0])
    free = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[0])], links=links
    )
    pulse.compile(_computed, control_system=free).lower(Q[0])


# ── The tone's offset ───────────────────────────────────────────────────────


def _shifted(hz):
    @pulse.kernel
    def shifted(q):
        d = get_drive_line(q)
        shift_frequency(d.tone, hz)
        drive(d, square(40, 0.01))

    return shifted


@pytest.mark.level0
def test_a_tone_shifted_past_the_offset_limit_is_refused():
    box = _box(DriveLine(0, max_frequency_offset_hz=4.0e8), 1)
    _fits(_shifted(4.0e8), box, Q[0])
    _fits(_shifted(-3.0e8), box, Q[0])
    error = _refused(_shifted(5.0e8), box, Q[0])
    assert str(error.violations[0]) == (
        "line 0 (drive of qudit 0): the drive at 0 plays its tone at 5500000000 Hz, 5e+08 Hz "
        "from the line's 5000000000 Hz; the line plays at most 4e+08 Hz from it "
        "(DriveLine.max_frequency_offset_hz)"
    )
    (entry,) = error.exceeded
    assert (entry["limit"], entry["value"], entry["bound"], entry["unit"]) == (
        "max_frequency_offset_hz",
        5.0e8,
        4.0e8,
        "Hz",
    )


def test_an_offset_limit_of_zero_keeps_every_tone_at_the_lines_frequency():
    box = _box(1, max_frequency_offset_hz=0.0)
    _fits(_shifted(0.0), box, Q[1])
    with pytest.raises(ControllerLimitError, match="Controller.max_frequency_offset_hz"):
        _fits(_shifted(1.0e6), box, Q[1])


# ── The lines and the controller as data ────────────────────────────────────


def test_a_line_that_states_a_limit_reads_and_compares_by_it():
    line = DriveLine(0, max_slew_per_ns=0.2)
    assert line.max_slew_per_ns == 0.2 and line.max_frequency_offset_hz is None
    assert DriveLine(0).max_slew_per_ns is None
    assert isinstance(line, DriveLine) and line.qudit == 0 and line.delay_ns == 0.0
    assert repr(line) == "DriveLine(0, max_slew_per_ns=0.2)"
    assert eval(repr(line)) == line
    assert line != DriveLine(0) and DriveLine(0) != line
    assert line != DriveLine(0, max_slew_per_ns=0.3)
    assert hash(line) == hash(DriveLine(0, max_slew_per_ns=0.2))
    shared = DriveLine([0, 1], 4.0, max_concurrent_tones=2, max_frequency_offset_hz=1e7)
    assert repr(shared) == (
        "DriveLine([0, 1], delay_ns=4.0, max_concurrent_tones=2, "
        "max_frequency_offset_hz=10000000.0)"
    )
    beam = DriveLine([0, 1, 2], broadcast=True, max_slew_per_ns=0.1)
    assert beam.broadcast and beam.max_slew_per_ns == 0.1
    for each in (line, shared, beam):
        assert pickle.loads(pickle.dumps(each)) == each
    assert DriveLine(0, max_slew_per_ns=None) == DriveLine(0)
    assert type(DriveLine(0, max_slew_per_ns=None)) is DriveLine


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda: DriveLine(0, max_slew_per_ns=0.0), pulse.InvalidValueError, "above 0"),
        (
            lambda: DriveLine([0, 1], broadcast=True, max_slew_per_ns=-1),
            pulse.InvalidValueError,
            "DriveLine.max_slew_per_ns must be",
        ),
        (lambda: DriveLine(0, max_slew_per_ns=-1.0), pulse.InvalidValueError, "above 0"),
        (
            lambda: DriveLine(0, max_slew_per_ns=float("nan")),
            pulse.InvalidValueError,
            "math.inf: no limit",
        ),
        (lambda: DriveLine(0, max_slew_per_ns=True), pulse.InvalidTypeError, "a number or None"),
        (
            lambda: DriveLine(0, max_frequency_offset_hz="2e7"),
            pulse.InvalidTypeError,
            "DriveLine.max_frequency_offset_hz is a number or None",
        ),
        (
            lambda: DriveLine(0, max_frequency_offset_hz=-1.0),
            pulse.InvalidValueError,
            "at least 0",
        ),
        (
            lambda: ReadoutLine(0, max_slew_per_ns=0.1),
            pulse.InvalidValueError,
            "ReadoutLine states no max_slew_per_ns",
        ),
        (
            lambda: pulse.Controller(max_slew_per_ns=0),
            pulse.InvalidValueError,
            "Controller.max_slew_per_ns must be a number above 0",
        ),
        (
            lambda: pulse.Controller(max_frequency_offset_hz=float("nan")),
            pulse.InvalidValueError,
            "Controller.max_frequency_offset_hz must be a number at least 0",
        ),
    ],
)
def test_a_limit_is_checked_when_it_is_stated(make, error, match):
    with pytest.raises(error, match=match):
        make()


def _system():
    controller = pulse.Controller(
        max_slew_per_ns=0.05,
        max_frequency_offset_hz=2.0e7,
        drive_lines=[DriveLine(0, max_slew_per_ns=0.2), DriveLine(1, 4.0), 2],
        readout_lines=[0, 1, 2],
    )
    return pulse.ControlSystem(controllers=[controller])


@pytest.mark.level0
def test_a_system_file_holds_the_limits_where_they_are_stated():
    qs = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=_system())
    data = qs.as_dict()
    (controller,) = data["control_system"]["controllers"]
    assert controller["max_slew_per_ns"] == 0.05
    assert controller["max_frequency_offset_hz"] == 2.0e7
    assert controller["drive_lines"] == [
        {"qudit": 0, "max_slew_per_ns": 0.2},
        {"qudit": 1, "delay_ns": 4.0},
        2,
    ]
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back == qs
    assert back.control_system.controllers[0] == qs.control_system.controllers[0]
    assert pickle.loads(pickle.dumps(qs.control_system)) == qs.control_system


def test_a_limit_changes_the_control_system_and_not_the_quantum_systems_fingerprint():
    plain = pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[0, 1, 2])])
    stated = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1, 2], max_slew_per_ns=0.05)]
    )
    a = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=plain)
    b = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=stated)
    assert a.fingerprint == b.fingerprint
    assert a != b and plain != stated


def test_a_system_file_refuses_a_misspelt_limit():
    qs = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=_system())
    data = qs.as_dict()
    data["control_system"]["controllers"][0]["drive_lines"][0] = {
        "qudit": 0,
        "max_slew_ns": 0.2,
    }
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="max_slew_ns"):
        pulse.QuantumSystem.from_dict(data)


# ── No export carries them ──────────────────────────────────────────────────


@pulse.kernel
def _gentle(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, gaussian(40, 0.05, 10.0))
    sync(d, r)
    readout(r, gaussian(40, 0.05, 10.0))


@pytest.mark.level0
@pytest.mark.parametrize("version", [1, 2])
def test_an_export_is_the_same_with_and_without_the_limits(version):
    # Format /2 is written for lines without delays.
    delay = 4.0 if version == 1 else 0.0
    plain = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[DriveLine(0, delay), 1], readout_lines=[0, 1])]
    )
    stated = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay, max_slew_per_ns=1.0), 1],
                readout_lines=[0, 1],
                max_slew_per_ns=1.0,
                max_frequency_offset_hz=1.0e9,
            )
        ]
    )
    exports = [
        json.dumps(
            pulse.compile(_gentle, control_system=box)
            .lower(Q[0])
            .export_to_controller(version=version),
            sort_keys=True,
        )
        for box in (plain, stated)
    ]
    assert exports[0] == exports[1]
    assert "slew" not in exports[1] and "offset_hz" not in exports[1]


# ── What a system without them runs ─────────────────────────────────────────


def test_a_program_on_a_system_without_them_never_loads_the_check():
    code = (
        "import sys\n"
        "import cudaq_pulse as pulse\n"
        "from cudaq_pulse.controller import DriveLine\n"
        "from cudaq_pulse.ops import drive, get_drive_line, square\n"
        "from tests._handles import Q\n"
        "@pulse.kernel\n"
        "def k(q):\n"
        "    drive(get_drive_line(q), square(40, 0.1))\n"
        "box = pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[DriveLine(0, 4.0)],"
        " readout_lines=[0])])\n"
        "pulse.compile(k, control_system=box).lower(Q[0]).export_to_controller()\n"
        "print('_line_limits' in str(sorted(sys.modules)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    assert out.stdout.strip() == "False"


def test_on_a_faster_clock_a_sample_per_cycle_steps_more_per_ns():
    fast = ladder_target(4, clock_ghz=2.0)
    with pytest.raises(ControllerLimitError, match="changes by 0.2 per ns from idle"):
        pulse.compile(
            _one(lambda: square(40, 0.1)),
            control_system=_box(DriveLine(0, max_slew_per_ns=0.15), 1),
        ).lower(fast.qudits[0])


def test_a_line_that_outputs_four_samples_in_three_cycles_has_a_slew_too():
    system = ladder_target(4, clock_ghz=1.8)
    _, node = _SHAPES["gaussian"]
    # Every third of four samples per cycle is one of 2.4 GHz at 1.8 GHz.
    z = sample_waveform({**node, "params": {**node["params"], "duration": 36.0}}, 36, 4)[::3]
    slew = float(np.abs(np.diff(np.concatenate(([0.0], z, [0.0])))).max()) * 2.4
    kernel = _one(lambda: gaussian(36, 0.3, 10.0))
    _fits(kernel, _box(max_slew_per_ns=slew, sample_rate_ghz=2.4), system.qudits[0])
    error = _refused(
        kernel, _box(max_slew_per_ns=slew * (1 - 1e-6), sample_rate_ghz=2.4), system.qudits[0]
    )
    assert f"changes by {slew:.6g} per ns" in str(error)


def test_the_export_lists_every_field_of_a_controller_but_these():
    import dataclasses

    names = [f.name for f in dataclasses.fields(pulse.Controller)]
    # The analog limits of its lines, its move lines, whose rules are code,
    # what a shot costs it beside its program (its shot, and the dead time
    # after each acquisition window), and the instructions a line holds and
    # the readouts a decision reads, the step of fine delay, and the cycles
    # a loop left at run time takes to the next operation: no export lists
    # them.
    limits = (
        "acquisition_stop_dead_cycles",
        "max_slew_per_ns",
        "max_frequency_offset_hz",
        "move_lines",
        "shot",
        "max_line_instructions",
        "max_condition_readouts",
        "fine_delay_step_ns",
        "loop_exit_cycles",
    )
    assert pulse.Controller._exported == tuple(n for n in names if n not in limits)


@pulse.kernel
def _one_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    sync(r, d)
    if m:
        drive(d, custom_samples([0.04, 0.04]))
    drive(d, square(4, 0.1))


def test_a_drive_after_an_arm_that_may_not_play_also_starts_from_idle():
    error = _refused(_one_arm, _box(DriveLine(0, max_slew_per_ns=0.08), 1), Q[0])
    texts = [str(v) for v in error.violations]
    assert any("changes by 0.1 per ns from idle at its start" in t for t in texts)
    assert not any("it follows" in t for t in texts)


def test_a_tone_shifted_down_past_the_offset_limit_is_refused():
    box = _box(DriveLine(0, max_frequency_offset_hz=4.0e8), 1)
    with pytest.raises(ControllerLimitError, match="5e\\+08 Hz from the line's"):
        _fits(_shifted(-5.0e8), box, Q[0])


@pulse.kernel
def _arms_in_turn(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    sync(r, d)
    if m:
        drive(d, custom_samples([0.05, 0.05]))
        wait(d, 4)
    else:
        wait(d, 2)
        drive(d, custom_samples([-0.05, -0.05]))
        wait(d, 2)


def test_drives_in_two_arms_of_a_branch_never_meet():
    # The second arm's drive starts where the first arm's ends, but no run
    # plays both: each steps from idle and back, by 0.05 only.
    lowered = _fits(_arms_in_turn, _box(DriveLine(0, max_slew_per_ns=0.06), 1), Q[0])
    drives = sorted(e.start for e in lowered.schedule if e.kind == "drive")
    assert drives[1] == drives[0] + 2


# ── A phase turned by whole turns, and a tone off the line's frequency ──────


@pulse.kernel
def _flat_top_turned(q):
    d = get_drive_line(q)
    drive(d, custom_samples([0.025, 0.05, 0.075]))
    shift_phase(d.tone, 2 * np.pi)
    drive(d, square(10, 0.1))
    drive(d, custom_samples([0.075, 0.05, 0.025]))


@pulse.kernel
def _flat_top_shifted(q):
    d = get_drive_line(q)
    shift_frequency(d.tone, 2.5e6)
    drive(d, custom_samples([0.025, 0.05, 0.075]))
    drive(d, square(10, 0.1))
    drive(d, custom_samples([0.075, 0.05, 0.025]))


def test_a_whole_turn_of_the_phase_or_a_tone_off_the_lines_frequency_is_no_change():
    box = _box(DriveLine(0, max_slew_per_ns=0.025), 1)
    # A turn by 2 pi plays the samples a turn of 0 plays.
    _fits(_flat_top_turned, box, Q[0])
    # The phases of an export are given against the line's frequency, so
    # they differ between drives on a tone off it; the tone does not jump.
    lowered = _fits(_flat_top_shifted, box, Q[0])
    phases = [
        e["phase_rad"] for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"
    ]
    assert len(set(phases)) == 3


# ── A line that several qudits share plays the sum of their tones ──────────


def _shared_box(limit, tones=2, **limits):
    line = DriveLine(list(range(tones)), max_concurrent_tones=tones, max_slew_per_ns=limit)
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[line], readout_lines=list(range(tones)), **limits)
        ]
    )


@pulse.kernel
def _together_on_one_line(a, b):
    x, y = get_drive_line(a), get_drive_line(b)
    sync(x, y)
    drive(x, square(40, 0.1))
    drive(y, square(40, 0.1))


@pulse.kernel
def _handed_over(a, b):
    x, y = get_drive_line(a), get_drive_line(b)
    drive(x, square(40, 0.1))
    sync(x, y)
    drive(y, square(40, 0.1))


@pulse.kernel
def _three_tones(a, b, c):
    x, y, z = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    sync(x, y, z)
    drive(x, square(40, 0.05))
    drive(y, square(40, 0.05))
    drive(z, square(20, 0.05))


@pulse.kernel
def _apart_in_time(a, b):
    x, y = get_drive_line(a), get_drive_line(b)
    drive(x, square(40, 0.1))
    sync(x, y)
    wait(y, 4)
    drive(y, square(40, 0.1))


@pytest.mark.level0
def test_two_squares_that_start_together_on_a_shared_line_step_its_output_by_their_sum():
    error = _refused(_together_on_one_line, _shared_box(0.15), Q[0], Q[1])
    texts = [str(v) for v in error.violations]
    # Each square steps by 0.1 alone; the output steps by up to 0.2 at each
    # end. The qudits' tones are at 5.0 and 5.1 GHz: their phases at a step
    # are not one, and 0.2 is the most the step can be.
    assert texts == [
        "line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns at its start together "
        "with the drives of qudit 1 on its output, the sum of its tones; the line drives at most "
        "0.15 per ns (DriveLine.max_slew_per_ns)",
        "line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns at its end together "
        "with the drives of qudit 1 on its output, the sum of its tones; the line drives at most "
        "0.15 per ns (DriveLine.max_slew_per_ns)",
    ]
    assert {e["limit"] for e in error.exceeded} == {"max_slew_per_ns"}
    _fits(_together_on_one_line, _shared_box(0.2), Q[0], Q[1])


def test_a_hand_over_at_one_instant_steps_by_both_drives():
    error = _refused(_handed_over, _shared_box(0.15), Q[0], Q[1])
    (text,) = [str(v) for v in error.violations]
    assert (
        "the drive at 0 changes by 0.2 per ns at its end together with the drives of qudit 1"
        in text
    )
    _fits(_handed_over, _shared_box(0.2), Q[0], Q[1])
    # A gap between them: each steps alone.
    _fits(_apart_in_time, _shared_box(0.1), Q[0], Q[1])


def test_three_tones_on_one_line_add_up_and_one_that_stops_alone_steps_alone():
    error = _refused(_three_tones, _shared_box(0.12, tones=3), Q[0], Q[1], Q[2])
    texts = [str(v) for v in error.violations]
    # Placed as late as it can be, the third starts alone (0.05 at cycle
    # 20); the first two start together (0.1); all three stop together.
    assert len(texts) == 1 and "changes by 0.15 per ns at its end" in texts[0]
    assert "drives of qudit 1, 2" in texts[0]
    lowered = _fits(_three_tones, _shared_box(0.15, tones=3), Q[0], Q[1], Q[2])
    assert sorted(e.start for e in lowered.schedule if e.kind == "drive") == [0, 0, 20]


def test_tones_at_other_frequencies_and_a_controller_limit_add_up_alike():
    @pulse.kernel
    def apart_in_frequency(a, b):
        x, y = get_drive_line(a), get_drive_line(b)
        shift_frequency(y.tone, 3.0e7)
        sync(x, y)
        drive(x, square(40, 0.1))
        drive(y, square(40, 0.1))

    line = DriveLine([0, 1], max_concurrent_tones=2)
    box = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[line], readout_lines=[0, 1], max_slew_per_ns=0.15)
        ]
    )
    error = _refused(apart_in_frequency, box, Q[0], Q[1])
    assert len(error.violations) == 2
    assert "(Controller.max_slew_per_ns)" in str(error.violations[0])


def test_a_step_past_the_limit_alone_also_names_the_larger_step_of_the_output():
    @pulse.kernel
    def big_and_small(a, b):
        x, y = get_drive_line(a), get_drive_line(b)
        sync(x, y)
        drive(x, square(40, 0.2))
        drive(y, square(40, 0.1))

    error = _refused(big_and_small, _shared_box(0.15), Q[0], Q[1])
    texts = [str(v) for v in error.violations]
    bound = "the line drives at most 0.15 per ns (DriveLine.max_slew_per_ns)"
    together = "together with the drives of qudit 1 on its output, the sum of its tones"
    assert texts == [
        f"line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns from idle at its "
        f"start; {bound}",
        f"line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns into idle at its "
        f"end; {bound}",
        f"line 0 (drive of qudit 0): the drive at 0 changes by 0.3 per ns at its start "
        f"{together}; {bound}",
        f"line 0 (drive of qudit 0): the drive at 0 changes by 0.3 per ns at its end "
        f"{together}; {bound}",
    ]


def test_dedicated_lines_are_read_one_by_one():
    box = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], max_slew_per_ns=0.15)
        ]
    )
    _fits(_together_on_one_line, box, Q[0], Q[1])


# ── A line with no limit under its controller's ─────────────────────────────


def test_a_line_states_no_limit_under_its_controllers_with_inf():
    import math

    box = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, max_slew_per_ns=math.inf), 1],
                readout_lines=[0, 1],
                max_slew_per_ns=0.05,
            )
        ]
    )
    _fits(_one(lambda: square(40, 0.5)), box, Q[0])
    _refused(_one(lambda: square(40, 0.5)), box, Q[1])
    line = DriveLine(0, max_slew_per_ns=math.inf, max_frequency_offset_hz=math.inf)
    assert repr(line) == "DriveLine(0, max_slew_per_ns=inf, max_frequency_offset_hz=inf)"
    assert pickle.loads(pickle.dumps(line)) == line


def test_a_system_file_writes_no_limit_as_the_string_inf_and_reads_it_back():
    import math

    controller = pulse.Controller(
        drive_lines=[
            DriveLine(0, max_slew_per_ns=math.inf, max_frequency_offset_hz=math.inf),
            DriveLine([1, 2], max_concurrent_tones=2, max_slew_per_ns=math.inf),
        ],
        readout_lines=[0, 1, 2],
        max_slew_per_ns=0.05,
        max_frequency_offset_hz=math.inf,
    )
    qs = pulse.quantum_system(
        "transmon_surface17",
        layout=[0, 1, 2],
        control_system=pulse.ControlSystem(controllers=[controller]),
    )
    data = qs.as_dict()
    (written,) = data["control_system"]["controllers"]
    assert written["max_frequency_offset_hz"] == "inf"
    assert written["drive_lines"][0] == {
        "qudit": 0,
        "max_slew_per_ns": "inf",
        "max_frequency_offset_hz": "inf",
    }
    assert written["drive_lines"][1]["max_slew_per_ns"] == "inf"
    text = json.dumps(data, allow_nan=False)
    back = pulse.QuantumSystem.from_dict(json.loads(text))
    assert back == qs
    assert back.control_system.controllers[0].drive_lines[0].max_slew_per_ns == math.inf
    assert back.control_system.controllers[0].max_frequency_offset_hz == math.inf
    written["drive_lines"][0]["max_slew_per_ns"] = "Infinity"
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="max_slew_per_ns"):
        pulse.QuantumSystem.from_dict(data)


def test_the_refusal_of_a_run_time_envelope_names_the_form_that_works():
    import math

    links = {"controller": pulse.Link(fixed_ns=10)}

    def system(line):
        return pulse.ControlSystem(
            controllers=[
                pulse.Controller(drive_lines=[line], readout_lines=[0], max_slew_per_ns=0.5)
            ],
            links=links,
        )

    with pytest.raises(ControllerLimitError, match=r"max_slew_per_ns=math\.inf \(no limit\)"):
        pulse.compile(_computed, control_system=system(DriveLine(0))).lower(Q[0])
    # What it names compiles.
    pulse.compile(_computed, control_system=system(DriveLine(0, max_slew_per_ns=math.inf))).lower(
        Q[0]
    )


# ── A system that states no limit is never checked against them ────────────


def test_a_system_without_limits_runs_no_check_after_another_stated_one(monkeypatch):
    from cudaq_pulse import _line_limits

    _box(DriveLine(0, max_slew_per_ns=0.5), 1)
    pulse.Controller(max_slew_per_ns=0.5)
    plain = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
    )
    assert not plain._machine._analog and not plain.controllers[0]._analog

    def refuse(*args, **kwargs):
        raise AssertionError("checked")

    monkeypatch.setattr(_line_limits, "violations", refuse)
    monkeypatch.setattr(_line_limits, "file_data", refuse)
    lowered = pulse.compile(_one(lambda: square(40, 0.5)), control_system=plain).lower(Q[0])
    pulse.controller.check(lowered)
    pulse.controller.check(lowered, pulse.Controller(drive_lines=[0, 1]))
    plain.controllers[0].as_dict()


# ── A kept loop is read from five of its rounds ─────────────────────────────


def _kept(rounds):
    @pulse.kernel(unroll_threshold=0)
    def kept(q):
        d = get_drive_line(q)
        drive(d, square(4, 0.02))
        for _ in range(rounds):
            drive(d, square(8, 0.1))
            wait(d, 4)
        drive(d, square(4, 0.02))

    return kept


@pytest.mark.parametrize("rounds", [10**6, 10**8])
def test_a_kept_loop_of_many_rounds_is_checked_in_the_work_of_a_few(rounds, monkeypatch):
    from cudaq_pulse import _line_limits

    made = []
    real = _line_limits._Played.__init__

    def counted(self, *args):
        made.append(1)
        real(self, *args)

    monkeypatch.setattr(_line_limits._Played, "__init__", counted)
    error = _refused(_kept(rounds), _box(DriveLine(0, max_slew_per_ns=0.05), 1), Q[0])
    # Every round steps from idle and back: two violations a round, built
    # when read; the work is that of nine drives, whatever the rounds (the
    # two outside the loop, the first two rounds the walk lists, and five
    # rounds read for the rest).
    assert len(error.violations) == 2 * rounds
    assert len(made) == 9
    first, last = error.violations[0], error.violations[-1]
    assert "the drive at 4 changes by 0.08 per ns from the drive at 0 it follows" in first
    assert (
        f"the drive at {4 + 12 * (rounds - 1)} changes by 0.1 per ns into idle at its end" in last
    )
    small = _refused(_kept(7), _box(DriveLine(0, max_slew_per_ns=0.05), 1), Q[0])
    assert list(error.violations[:12]) == list(small.violations[:12])


_STEP_SHAPES = [
    lambda: square(4, 0.05),
    lambda: square(8, 0.1),
    lambda: square(12, 0.05),
    lambda: gaussian(16, 0.1, 4.0),
    lambda: gaussian(24, 0.2, 4.0),
    lambda: custom_samples([0.02, 0.06, 0.06, 0.02]),
]


def _generated(seed):
    """Steps of a kernel on two drive lines, before, in and after a kept
    loop of 65 to 140 rounds (with a kept loop in it, of 1, 3 or 65 to 90):
    the walk lists the first two rounds of a loop of more than 64 and one
    for the rest."""
    import random

    rng = random.Random(seed)

    def steps(turns):
        made = []
        for _ in range(rng.randint(0, 4)):
            kind = rng.choice(
                ["drive", "drive", "drive", "wait", "phase" if turns else "wait", "sync"]
            )
            line = rng.randrange(2)
            value = {
                "drive": lambda: rng.randrange(len(_STEP_SHAPES)),
                "wait": lambda: rng.choice([2, 4, 8]),
                "phase": lambda: rng.choice([0.5, 2 * np.pi]),
                "sync": lambda: 0,
            }[kind]()
            made.append((kind, line, value))
        return made

    # A third of them turn a phase in a loop.
    plan = [steps(k in (0, 4) or seed % 3 == 0) for k in range(5)]
    return plan, rng.randint(65, 140), rng.choice([1, 3, rng.randint(65, 90)])


def _play(lines, steps):
    for kind, line, value in steps:
        if kind == "drive":
            drive(lines[line], _STEP_SHAPES[value]())
        elif kind == "wait":
            wait(lines[line], value)
        elif kind == "phase":
            shift_phase(lines[line].tone, value)
        else:
            sync(lines[0], lines[1])


def _generated_kernel(plan, outer, inner):
    before, first, middle, last, after = plan

    def body(a, b):
        lines = [get_drive_line(a), get_drive_line(b)]
        _play(lines, before)
        for _ in range(outer):
            _play(lines, first)
            for _ in range(inner):
                _play(lines, middle)
            _play(lines, last)
        _play(lines, after)

    return pulse.kernel(body, unroll_threshold=0)


_LIMITED_BOXES = [
    pulse.Controller(
        drive_lines=[DriveLine(0, max_slew_per_ns=0.03), DriveLine(1, max_slew_per_ns=0.06)],
        readout_lines=[0, 1],
    ),
    pulse.Controller(
        drive_lines=[DriveLine([0, 1], max_concurrent_tones=2, max_slew_per_ns=0.12)],
        readout_lines=[0, 1],
    ),
]


_FIVE_ROUNDS_SEEDS = [s if s < 4 else pytest.param(s, marks=pytest.mark.level2) for s in range(20)]


@pytest.mark.parametrize("seed", _FIVE_ROUNDS_SEEDS)
def test_kept_loops_read_from_five_rounds_give_the_violations_of_every_round(seed, monkeypatch):
    from cudaq_pulse import _line_limits

    plain = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
    )
    lowered = pulse.compile(_generated_kernel(*_generated(seed)), control_system=plain).lower(
        Q[0], Q[1]
    )
    for limits in _LIMITED_BOXES:
        summarized = _line_limits.violations(lowered, limits)
        monkeypatch.setattr(_line_limits, "_SUMMARIZE", False)
        every = _line_limits.violations(lowered, limits)
        monkeypatch.setattr(_line_limits, "_SUMMARIZE", True)
        assert summarized[1] == every[1]
        assert list(summarized[0]) == list(every[0])


@pytest.mark.level3
def test_kept_loops_read_from_five_rounds_give_the_violations_of_every_round_at_every_seed():
    _seeds.every_seed(
        test_kept_loops_read_from_five_rounds_give_the_violations_of_every_round,
        range(150),
        keep="_FIVE_ROUNDS_SEEDS",
        monkeypatch=True,
    )


_ROUNDS_TURNED = 70


def _turned_each_round(after, threshold, rounds=_ROUNDS_TURNED):
    """A kept loop whose rounds turn the tone's phase right before a drive
    (the turn folded into the drive), then a turn by *after* and a drive
    that touches the last round's."""

    @pulse.kernel(unroll_threshold=threshold)
    def turned(q):
        d = get_drive_line(q)
        for _ in range(rounds):
            wait(d, 4)
            shift_phase(d.tone, 0.5)
            drive(d, square(8, 0.1))
        shift_phase(d.tone, after)
        drive(d, square(8, 0.1))

    return turned


@pytest.mark.parametrize(
    ("turns", "refused"),
    [
        # The drive after the loop turns away from the last round's by 33.5
        # rad: a step of 0.1 * |e^(33.5i) - 1| = 0.172687 (the step the line
        # plays; before, any turn was counted as 0.2), which the third
        # round's phase took for none.
        pytest.param(_ROUNDS_TURNED - 3, True, marks=pytest.mark.level0),
        # No turn after the loop: one envelope, which the third round's
        # phase took for a turn.
        (0, False),
    ],
)
def test_drives_after_a_kept_loop_that_turns_a_phase_right_before_a_drive_have_its_turns(
    turns, refused
):
    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    for threshold in (0, 10**6):
        kernel = _turned_each_round(0.5 * turns, threshold)
        if refused:
            (text,) = [str(v) for v in _refused(kernel, box, Q[0]).violations]
            assert (
                "the drive at 840 changes by 0.172687 per ns from the drive at 832 it follows"
                in text
            )
        else:
            _fits(kernel, box, Q[0])


@pytest.mark.parametrize("rounds", [10**6, pytest.param(10**8, marks=pytest.mark.level1)])
def test_a_kept_loop_of_many_rounds_that_turns_phases_is_checked_in_the_work_of_a_few(
    rounds, monkeypatch
):
    import math

    from cudaq_pulse import _line_limits

    made = []
    real = _line_limits._Played.__init__

    def counted(self, *args):
        made.append(1)
        real(self, *args)

    monkeypatch.setattr(_line_limits._Played, "__init__", counted)
    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    # The drive after the loop plays on at the last round's phase (no turn,
    # or a whole one): one envelope.
    fitting = (0.0, 2 * math.pi)
    for after in fitting:
        _fits(_turned_each_round(after, 0, rounds), box, Q[0])
    # A turn by pi steps by 0.2, past the limit. (A turn by 0.5 rad, which
    # the check counted as 0.2, is a step of 0.0495 the line plays: it fits.)
    (text,) = [
        str(v) for v in _refused(_turned_each_round(math.pi, 0, rounds), box, Q[0]).violations
    ]
    end = 12 * rounds
    assert (
        f"the drive at {end} changes by 0.2 per ns from the drive at {end - 8} it follows" in text
    )
    # Each check: the first two rounds the walk lists, five rounds read for
    # the rest, and the drive after the loop.
    assert len(made) == 8 * (len(fitting) + 1)


def _turned_across_pi(start, after, rounds):
    """_turned_each_round with the tone first turned by *start*: the phases
    the walk lists for the first rounds pass pi and are listed past -pi."""

    @pulse.kernel(unroll_threshold=0)
    def turned(q):
        d = get_drive_line(q)
        shift_phase(d.tone, start)
        for _ in range(rounds):
            wait(d, 4)
            shift_phase(d.tone, 0.5)
            drive(d, square(8, 0.1))
        shift_phase(d.tone, after)
        drive(d, square(8, 0.1))

    return turned


@pytest.mark.parametrize(
    "rounds",
    [pytest.param(10**6, marks=pytest.mark.level0), pytest.param(10**8, marks=pytest.mark.level1)],
)
@pytest.mark.parametrize(
    "start",
    [
        # The second round's phase is past pi: 2.9, then 3.4 listed as -2.88.
        2.4,
        # Every listed phase is past pi, two of them below 2 in size: -2.28,
        # -1.78, -1.28.
        3.5,
    ],
)
def test_a_kept_loop_whose_listed_phases_pass_pi_is_checked_as_if_they_did_not(rounds, start):
    import math

    from cudaq_pulse.controller import _walk

    lowered = pulse.compile(_turned_across_pi(start, 0.0, rounds)).lower(Q[0])
    _, events, *_ = _walk(lowered, True, None, True, summary=([], []))
    listed = [e["phase_rad"] for e in events if e["kind"] == "drive"]
    assert all(-math.pi < phase <= math.pi for phase in listed)
    # The verdicts of phases that are not reduced: the drive after the loop
    # plays on at the last round's phase, or turns from it.
    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    for after in (0.0, 2 * math.pi):
        _fits(_turned_across_pi(start, after, rounds), box, Q[0])
    (text,) = [
        # A turn by pi steps by 0.2 (one by 0.5 rad, 0.0495, now fits).
        str(v)
        for v in _refused(_turned_across_pi(start, math.pi, rounds), box, Q[0]).violations
    ]
    end = 12 * rounds
    assert (
        f"the drive at {end} changes by 0.2 per ns from the drive at {end - 8} it follows" in text
    )


def _turned_at_run_time(rounds):
    """_turned_each_round with the turn after the loop computed while the
    program runs (0 or 0.1 rad): the walk counts no phase for the drive
    after it."""

    @pulse.kernel(unroll_threshold=0)
    def turned(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        turn = _correction.submit([m]).result()
        for _ in range(rounds):
            wait(d, 4)
            shift_phase(d.tone, 0.5)
            drive(d, square(8, 0.1))
        shift_phase(d.tone, turn)
        drive(d, square(8, 0.1))

    return turned


@pytest.mark.parametrize("rounds", [70, pytest.param(10**6, marks=pytest.mark.level1)])
def test_a_drive_after_a_kept_loop_turned_at_run_time_takes_the_largest_step(rounds):
    # Its phase is not known before it runs: the step from the last round's
    # drive is the most it can be, though the turn may be none.
    box = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=0.15)], readout_lines=[0])
        ],
        links={"controller": pulse.Link(fixed_ns=10)},
    )
    (text,) = [str(v) for v in _refused(_turned_at_run_time(rounds), box, Q[0]).violations]
    assert "changes by 0.2 per ns from the drive at" in text


# ── The step across a change of phase is the one the line plays ──────────


def _played_step(kernel):
    """The largest step of what the line of qudit 0 plays, from the export's
    own samples at one per ns: each sample times e^(-i phase), idle (0)
    before and after (the drives touch)."""
    exported = pulse.compile(kernel).lower(Q[0]).export_to_controller(sample_rate_ghz=1.0)
    played = [
        (np.array(e["samples"]["re"]) + 1j * np.array(e["samples"]["im"]))
        * np.exp(-1j * e["phase_rad"])
        for e in exported["events"]
        if e["kind"] == "drive"
    ]
    return float(np.abs(np.diff(np.concatenate([[0], *played, [0]]))).max())


@pytest.mark.parametrize(
    ("amplitude", "turn", "step"),
    [
        # The line plays 0.1, then -0.1j turned by pi/2: -0.1, a step of 0.2.
        (-0.1j, math.pi / 2, 0.2),
        # 0.1j turned by pi/2 plays 0.1: only the edges step, by 0.1.
        (0.1j, math.pi / 2, 0.1),
        (-0.1j, -math.pi / 2, 0.1),
        # 0.1 e^(2i) turned by 1 rad plays 0.1 e^(i): a step of 0.0959.
        (0.1 * complex(math.cos(2.0), math.sin(2.0)), 1.0, 0.1),
    ],
)
def test_a_complex_envelope_after_a_turn_steps_as_the_line_plays_it(amplitude, turn, step):
    @pulse.kernel
    def turned(q):
        d = get_drive_line(q)
        drive(d, square(5, 0.1))
        shift_phase(d.tone, turn)
        drive(d, square(5, amplitude))

    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    assert _played_step(turned) == pytest.approx(step, abs=1e-12)
    if step > 0.15:
        (text,) = [str(v) for v in _refused(turned, box, Q[0]).violations]
        assert f"changes by {step:g} per ns from the drive at 0 it follows" in text
    else:
        _fits(turned, box, Q[0])


def test_a_drag_after_turns_steps_as_the_line_plays_it():
    # Found by the comparison below: the line plays 0.171 per ns.
    @pulse.kernel
    def turned(q):
        d = get_drive_line(q)
        wait(d, 3)
        shift_phase(d.tone, math.pi / 2)
        drive(d, drag(4, -0.0647, 1.0, 1.348))
        shift_phase(d.tone, 3.14159265459)
        shift_phase(d.tone, 3.9909)
        drive(d, square(3, 0.1053))

    step = _played_step(turned)
    assert step == pytest.approx(0.171, abs=1e-3)
    (text,) = [
        str(v)
        for v in _refused(turned, _box(DriveLine(0, max_slew_per_ns=0.15), 1), Q[0]).violations
    ]
    assert f"changes by {step:.6g} per ns from the drive at 3 it follows" in text


@pytest.mark.parametrize("cycles", [5, 6, 10])
def test_a_tone_of_another_transition_steps_on_its_own_frequency(cycles):
    # The 1-2 tone plays at 4.7 GHz on the 5 GHz line of qudit 0, its phase
    # counted from its own frequency: two drives of it that touch play on at
    # one phase, whatever their length.
    def kernel(second):
        @pulse.kernel
        def other(q):
            d = get_drive_line(q)
            t = d.tones[(1, 2)]
            drive(d, square(cycles, 0.1), tone=t)
            drive(d, square(cycles, second), tone=t)

        return other

    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    _fits(kernel(0.1), box, Q[0])
    (text,) = [str(v) for v in _refused(kernel(-0.1), box, Q[0]).violations]
    assert f"the drive at {cycles} changes by 0.2 per ns from the drive at 0 it follows" in text


@pytest.mark.parametrize(("cycles", "second"), [(c, a) for c in (5, 6, 10) for a in (0.1, -0.1)])
def test_two_tones_at_one_frequency_step_as_the_line_plays_them(cycles, second):
    # The 0-1 tone moved to 4.7 GHz, the 1-2 tone's frequency, then a drive
    # of the 1-2 tone where its drive ends. Each tone's phase is counted
    # from its own frequency (5 and 4.7 GHz), so both listed phases are 0;
    # both reach the instant they meet at the phase of 4.7 GHz since the
    # start of the shot, so the line plays 0.1 and then *second*: a step of
    # 0.2 for -0.1 and none for 0.1, whatever the drives' length.
    @pulse.kernel
    def both(q):
        d = get_drive_line(q)
        shift_frequency(d.tone, -3e8)
        drive(d, square(cycles, 0.1))
        drive(d, square(cycles, second), tone=d.tones[(1, 2)])

    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    if second > 0:
        _fits(both, box, Q[0])
    else:
        (text,) = [str(v) for v in _refused(both, box, Q[0]).violations]
        assert f"the drive at {cycles} changes by 0.2 per ns from the drive at 0 it follows" in text


_FUZZ_TURNS = [0.0, 2 * math.pi, -2 * math.pi, 4 * math.pi, math.pi, -math.pi]
_FUZZ_TURNS += [math.pi + 1e-9, 1e-9, 1e-7, math.pi / 2, -math.pi / 2, 0.5, None]
# The tones of the fuzzed programs: the 0-1, 1-2 and 0-2 tones of qudit 0's line.
_FUZZ_TONES = ["T0", "T0", "T1", "T2"]


def _fuzz_waveform(r, rate):
    length = r.choice([1, 2, 3, 4, 5, 8])
    kind = r.randrange(7)
    a = r.uniform(0.02, 0.2) * r.choice([1, -1])
    if kind == 0:
        return f"square({length}, {a!r})"
    if kind in (1, 5):
        angle = r.choice([0.0, math.pi / 2, -math.pi / 2, math.pi, r.uniform(-3, 3)])
        z = a * complex(math.cos(angle), math.sin(angle))
        return f"square({length}, complex({z.real!r}, {z.imag!r}))"
    if kind in (2, 6):
        length = r.choice([4, 5, 6, 8, 12])
        return f"drag({length}, {a!r}, {length / 4!r}, {r.uniform(-3, 3)!r})"
    if kind == 3:
        length = r.choice([4, 8, 12])
        return f"gaussian({length}, {a!r}, {length / 4!r})"
    values = ", ".join(repr(r.uniform(-0.2, 0.2)) for _ in range(r.randrange(1, 5) * rate))
    at = "" if rate == 1 else f", sample_rate_ghz={rate}"
    return f"custom_samples([{values}]{at})"


def _fuzz_body(r, depth, budget, rate):
    lines = []
    for _ in range(r.randrange(1, 6)):
        k = r.random()
        turn = r.choice(_FUZZ_TURNS)
        turn = repr(r.uniform(-7, 7) if turn is None else turn)
        tone = r.choice(_FUZZ_TONES)
        if k < 0.42 or (k >= 0.8 and (depth >= 2 or budget[0] <= 0)):
            on = "" if tone == "T0" else f", tone={tone}"
            lines.append(f"drive(d, {_fuzz_waveform(r, rate)}{on})")
        elif k < 0.56:
            lines.append(f"shift_phase({tone}, {turn})")
        elif k < 0.66:
            lines.append(f"set_phase({tone}, {turn})")
        elif k < 0.72:
            lines.append(f"wait(d, {r.choice([1, 2, 3, 7])})")
        elif k < 0.80:
            hz = r.choice(
                [1e6, -2.5e6, 10e6, -12.5e6, 123456.789] if depth == 0 else [5e4, -2e4, 12345.6]
            )
            lines.append(f"shift_frequency({tone}, {hz!r})")
        else:
            budget[0] -= 1
            rounds = r.choice([2, 3, 6, 7, 11, 25] + ([70, 130] if depth == 0 else []))
            lines.append(f"for _ in range({rounds}):")
            lines.extend("    " + line for line in _fuzz_body(r, depth + 1, budget, rate))
    return lines


def _fuzz_program(r, i, rate):
    def body(budget, indent=1):
        return ["    " * indent + line for line in _fuzz_body(r, 0, [budget], rate)]

    lines = [f"@pulse.kernel(unroll_threshold={r.choice([0, 0, 1000000])})", f"def k{i}(q):"]
    lines += ["    d = get_drive_line(q)", "    T0 = d.tone", "    T1 = d.tones[(1, 2)]"]
    lines += ["    T2 = d.tones[(0, 2)]"]
    if r.random() < 0.35:
        lines += ["    r = get_readout_line(q)", "    m = readout(r, square(10, 0.05))"]
        lines += ["    sync(r, d)", *body(2), "    if m:", *body(1, 2)]
        if r.random() < 0.6:
            lines += ["    else:", *body(1, 2)]
    lines += [*body(2), *body(2)]
    return "\n".join(lines)


def _fuzz_reference(kernel, rate, bases, counted=None):
    """The largest step the line of qudit 0 plays in any arm, from the
    export's own samples at *rate* GHz, per ns: within a drive and between
    drives of one frequency, the change of each sample times e^(-i phase),
    each phase taken on the frame of its tone, whose phase the export counts
    from the tone's own frequency (*bases*, the nearest, or *counted*, by
    drive in order of time); at a change of frequency, or a phase known only
    at run time, the sum of the two samples' sizes."""
    import itertools

    plain = pulse.ControlSystem(
        controllers=[
            pulse.Controller(sample_rate_ghz=rate, drive_lines=[0, 1], readout_lines=[0, 1])
        ]
    )
    exported = (
        pulse.compile(kernel, control_system=plain)
        .lower(Q[0])
        .export_to_controller(sample_rate_ghz=rate)
    )
    drives = [e for e in exported["events"] if e["kind"] == "drive" and e["line"] == 0]
    branches = {}
    for e in drives:
        for c in e["conditions"]:
            branches.setdefault(c["branch"], set()).add(c["arm"])
    names = sorted(branches)
    choices = [[*sorted(branches[b], key=repr), None] for b in names]
    turning = {}
    for n, e in enumerate(drives):
        f = e["frequency_hz"]
        if f is not None:
            base = counted[n] if counted is not None else min(bases, key=lambda b: abs(f - b))
            turning[id(e)] = 2 * math.pi * (f - base) * e["start_cycles"] * 1e-9
    worst = 0.0
    for pick in itertools.product(*choices):
        arm = dict(zip(names, pick, strict=True))
        played = {}
        for e in drives:
            if all(arm[c["branch"]] == c["arm"] for c in e["conditions"]):
                samples = np.array(e["samples"]["re"]) + 1j * np.array(e["samples"]["im"])
                for k, v in enumerate(samples):
                    played[e["start_cycles"] * rate + k] = (v, e)
        previous = None
        for t in range(max(played, default=-2) + 2):
            current = played.get(t)
            if previous is None or current is None:
                step = abs((current or previous or (0.0,))[0])
            elif previous[1] is current[1]:
                step = abs(current[0] - previous[0])
            else:
                (vp, ep), (vc, ec) = previous, current
                f = ec["frequency_hz"]
                if None in (ep["phase_rad"], ec["phase_rad"], f) or ep["frequency_hz"] != f:
                    step = abs(vc) + abs(vp)
                else:
                    # Each phase on the frame of the line at f from the start
                    # of the shot: less the turning of the tone's own frame
                    # (its frequency less the one its phase counts from).
                    wp = vp * np.exp(-1j * (ep["phase_rad"] - turning[id(ep)]))
                    wc = vc * np.exp(-1j * (ec["phase_rad"] - turning[id(ec)]))
                    step = abs(wc - wp)
            worst = max(worst, step)
            previous = current
    return worst * rate


# Level 1, every seed: 400 programs take 11 s, which made seed 1 the slowest
# case of level 0; level 0 keeps the written-out cases of each rule above.
@pytest.mark.parametrize(
    "seed", [pytest.param(seed, marks=pytest.mark.level1) for seed in range(1, 6)]
)
def test_random_programs_are_checked_as_the_line_plays_them(seed, tmp_path):
    # Random programs on the 0-1, 1-2 and 0-2 tones of one line (envelopes
    # real and complex, turns of whole turns, of pi and near it, small and
    # random, tones moved off their frequencies onto each other's, measured
    # branches, loops kept or written out, 1 to 3 samples per cycle) against
    # the largest step of the export's own samples, under a limit near that
    # step: no false fit, no false refusal. 5 x 400 programs,
    # which catch a wrong sign of the turn and a phase counted from the wrong
    # frequency; more seeds found nothing more.
    import importlib.util
    import random

    @pulse.kernel
    def tones(q):
        d = get_drive_line(q)
        for t in (d.tone, d.tones[(1, 2)], d.tones[(0, 2)]):
            drive(d, square(1, 0.1), tone=t)

    exported = pulse.compile(tones).lower(Q[0]).export_to_controller()
    bases = [e["frequency_hz"] for e in exported["events"] if e["kind"] == "drive"]
    count = 400
    rates = [random.Random(seed * 7 + i).choice([1, 1, 2, 3]) for i in range(count)]
    sources = [_fuzz_program(random.Random(seed * 100003 + i), i, rates[i]) for i in range(count)]
    header = (
        "import math\nimport cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\n"
        "from cudaq_pulse.ops import set_phase, shift_frequency, custom_samples, drag, gaussian\n"
    )
    path = tmp_path / f"fuzz_{seed}.py"
    path.write_text(header + "\n\n".join(sources) + "\n")
    spec = importlib.util.spec_from_file_location(f"fuzz_{seed}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wrong = []
    for i in range(count):
        kernel = getattr(module, f"k{i}")
        worst = _fuzz_reference(kernel, rates[i], bases)
        if worst == 0.0:
            continue
        r = random.Random(seed * 11 + i)
        limit = worst * r.choice([r.uniform(0.6, 0.999), r.uniform(1.001, 1.5)])
        box = pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    sample_rate_ghz=rates[i],
                    drive_lines=[DriveLine(0, max_slew_per_ns=limit), 1],
                    readout_lines=[0, 1],
                )
            ]
        )
        try:
            pulse.compile(kernel, control_system=box).lower(Q[0])
            fits = True
        except ControllerLimitError:
            fits = False
        if fits != (worst <= limit):
            wrong.append((i, rates[i], limit, worst, fits, sources[i]))
    assert wrong == []


def _crossing_program(r, i, bases):
    """A program of one line, written out in order, that moves its 0-1,
    1-2 and 0-2 tones onto each other's frequencies and drives them where
    another tone's drive ends: its source, and the frequency each drive's
    tone counts its phase from, in order."""
    names = {"T0": bases[0], "T1": bases[1], "T2": bases[2]}
    at = dict(names)
    lines = ["@pulse.kernel", f"def k{i}(q):", "    d = get_drive_line(q)", "    T0 = d.tone"]
    lines += ["    T1 = d.tones[(1, 2)]", "    T2 = d.tones[(0, 2)]"]
    counted = []
    for _ in range(r.randrange(2, 9)):
        tone = r.choice(list(names))
        k = r.random()
        if k < 0.3:
            onto = r.choice([f for f in names.values() if f != at[tone]] + [at[tone] + 1e6])
            lines.append(f"    shift_frequency({tone}, {onto - at[tone]!r})")
            at[tone] = onto
        elif k < 0.45:
            lines.append(f"    shift_phase({tone}, {r.choice([0.0, math.pi, 0.5, 2.0])!r})")
        else:
            a = r.uniform(0.02, 0.2) * r.choice([1, -1])
            angle = r.choice([0.0, math.pi / 2, r.uniform(-3, 3)])
            z = a * complex(math.cos(angle), math.sin(angle))
            length = r.choice([1, 2, 3, 5, 6, 7, 10])
            lines.append(
                f"    drive(d, square({length}, complex({z.real!r}, {z.imag!r})), tone={tone})"
            )
            counted.append(names[tone])
    if not counted:
        lines.append("    drive(d, square(5, 0.1))")
        counted.append(names["T0"])
    return "\n".join(lines), counted


@pytest.mark.parametrize(
    "seed",
    [pytest.param(1, marks=pytest.mark.level0)]
    + [pytest.param(seed, marks=pytest.mark.level1) for seed in range(2, 6)],
)
def test_random_programs_whose_tones_cross_are_checked_as_the_line_plays_them(seed, tmp_path):
    # Tones moved onto each other's frequencies meet with phases counted
    # from frequencies of their own: no false fit, no false refusal, under
    # a limit near the largest step the line plays.
    import importlib.util
    import random

    @pulse.kernel
    def tones(q):
        d = get_drive_line(q)
        for t in (d.tone, d.tones[(1, 2)], d.tones[(0, 2)]):
            drive(d, square(1, 0.1), tone=t)

    exported = pulse.compile(tones).lower(Q[0]).export_to_controller()
    bases = [e["frequency_hz"] for e in exported["events"] if e["kind"] == "drive"]
    count = 400
    made = [_crossing_program(random.Random(seed * 100019 + i), i, bases) for i in range(count)]
    path = tmp_path / f"crossing_{seed}.py"
    path.write_text(
        "import cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\n\n"
        + "\n\n".join(source for source, _ in made)
        + "\n"
    )
    spec = importlib.util.spec_from_file_location(f"crossing_{seed}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wrong = []
    crossed = 0
    for i, (source, counted) in enumerate(made):
        kernel = getattr(module, f"k{i}")
        worst = _fuzz_reference(kernel, 1, bases, counted)
        crossed += len(set(counted)) > 1
        r = random.Random(seed * 13 + i)
        limit = max(worst, 1e-3) * r.choice([r.uniform(0.6, 0.999), r.uniform(1.001, 1.5)])
        try:
            pulse.compile(
                kernel, control_system=_box(DriveLine(0, max_slew_per_ns=limit), 1)
            ).lower(Q[0])
            fits = True
        except ControllerLimitError:
            fits = False
        if fits != (worst <= limit):
            wrong.append((i, limit, worst, fits, source))
    assert crossed > count // 2
    assert wrong == []


_NESTED_STEPS = [3e6, -7.5e6, 2e7, -4.5e7, 1.1e8]


def _nested_program(r, i):
    """A program of one line whose outer loop starts each round by changing
    the tones an inner loop drives (by 3 MHz to 110 MHz, or a phase), with
    changes and drives before and after: its source."""

    def drive(tone):
        on = "" if tone == "T0" else f", tone={tone}"
        return f"drive(d, square({r.choice([3, 5, 8])}, 0.1){on})"

    def changes(n, tones):
        out = []
        for _ in range(n):
            tone, k = r.choice(tones), r.random()
            if k < 0.6:
                out.append(f"shift_frequency({tone}, {r.choice(_NESTED_STEPS)!r})")
            elif k < 0.8:
                out.append(f"shift_phase({tone}, {r.choice([0.3, -1.1, math.pi / 2])!r})")
            else:
                out.append(f"set_phase({tone}, {r.choice([0.0, 0.7, -2.0])!r})")
        return out

    tones = ["T0", "T1", "T2"]
    inner = [r.choice(tones) for _ in range(r.randrange(1, 4))]
    changed = sorted(set(inner))
    lines = [f"def k{i}(q):", "    d = get_drive_line(q)", "    T0 = d.tone"]
    lines += ["    T1 = d.tones[(1, 2)]", "    T2 = d.tones[(0, 2)]"]
    lines += ["    " + drive(r.choice(tones)) for _ in range(r.randrange(0, 3))]
    if r.random() < 0.5:
        lines.append(f"    wait(d, {r.choice([7, 30, 101])})")
    lines += ["    " + x for x in changes(r.randrange(0, 3), changed)]
    lines.append(f"    for _ in range({r.choice([2, 3, 5])}):")
    body = changes(r.randrange(1, 3), changed)
    if r.random() < 0.4:
        body.append(f"wait(d, {r.choice([2, 6])})")
    body.append(f"for _ in range({r.choice([2, 3])}):")
    for tone in inner:
        body.append("    " + drive(tone))
        if r.random() < 0.4:
            body.append(f"    wait(d, {r.choice([1, 4, 9])})")
    others = [t for t in tones if t not in changed]
    if others and r.random() < 0.5:
        body.append(drive(r.choice(others)))
    lines += ["        " + x for x in body]
    if r.random() < 0.5:
        lines += ["    " + x for x in [*changes(1, changed), drive(r.choice(changed))]]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "seed",
    [pytest.param(1, marks=pytest.mark.level0)]
    + [pytest.param(seed, marks=pytest.mark.level1) for seed in range(2, 6)],
)
def test_random_nested_loops_drive_at_the_phases_written_out(seed):
    # A change at the start of an outer round is made where the line reaches
    # it, before the inner loop's first drive, kept as written out; with
    # steps of MHz the phase it gains in between is far above the tolerance.
    # Where the kept loop drives at other cycles than the loop written out,
    # the phases are not compared (about a third of the programs).
    import random

    plain = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
    )
    count, compared, wrong = 120, 0, []
    for i in range(count):
        source = _nested_program(random.Random(seed * 100043 + i), i)
        scope = {}
        exec("from cudaq_pulse.ops import *\n" + source, scope)  # noqa: S102
        drives = []
        for threshold in (0, 10**6):
            kernel = pulse.kernel(scope[f"k{i}"], unroll_threshold=threshold)
            lowered = pulse.compile(kernel, control_system=plain).lower(Q[0])
            drives.append(
                [
                    (e["start_cycles"], e["frequency_hz"], e["phase_rad"])
                    for e in lowered.export_to_controller(version=1)["events"]
                    if e["kind"] == "drive"
                ]
            )
        kept, written_out = drives
        if [row[:2] for row in kept] != [row[:2] for row in written_out]:
            continue
        compared += 1
        for (start, _, a), (_, _, b) in zip(kept, written_out, strict=True):
            if abs(math.remainder(a - b, 2 * math.pi)) > 1e-6:
                wrong.append((i, start, a, b, source))
                break
    assert compared > count // 2
    assert wrong == []


# A 60-digit pi, for the reference below.
_PI = Fraction("3.14159265358979323846264338327950288419716939937510582097494")


def _late_turn_fits(after):
    """The verdict on the drive after a loop that turns the tone by *after*
    from the last round's phase, worked out apart from the check: the turn
    reduced by whole turns in exact fractions, and the step the line plays
    (a sample times e^(-i phase)) from the last round's last sample to the
    next drive's first in NumPy. The line allows 0.15."""
    samples = np.full(8, 0.1, dtype=complex)
    turn = Fraction(after)
    left = float(turn - 2 * _PI * round(turn / (2 * _PI)))
    step = abs(samples[0] * np.exp(-1j * left) - samples[-1])
    return step <= 0.15


# (rounds, after): the walk counts every phase in whole numbers of 2**-128
# of a turn and of its clock's time, and the check reads a late round's
# phase from them exactly, so the verdict is the same at any count. The step
# is 0.1 * |e^(i after) - 1|: none for 2 pi (as a float, 2.4e-16 rad short
# of a turn), 2e-10 and 1e-8 per ns for 2e-9 and 1e-7 rad, 0.0495 for 0.5
# rad, which all fit, and 0.2 for pi.
_LATE_TURNS = [
    *(
        pytest.param(10**8, after, marks=pytest.mark.level1)
        for after in (0.0, 2 * math.pi, 2e-9, 1e-7, 0.5, math.pi)
    ),
    *(
        (rounds, after)
        for rounds in (3 * 10**9, 10**16)
        for after in (0.0, 2 * math.pi, 2e-9, 1e-7, 0.5, math.pi)
    ),
]


@pytest.mark.parametrize(("rounds", "after"), _LATE_TURNS)
def test_a_drive_after_a_kept_loop_is_read_at_the_exact_phase_of_its_last_round(rounds, after):
    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    end = 12 * rounds
    assert _late_turn_fits(after) == (after != math.pi)
    for kernel in (_turned_each_round(after, 0, rounds), _turned_across_pi(2.4, after, rounds)):
        if _late_turn_fits(after):
            _fits(kernel, box, Q[0])
        else:
            (text,) = [str(v) for v in _refused(kernel, box, Q[0]).violations]
            assert (
                f"the drive at {end} changes by 0.2 per ns from the drive at {end - 8} it follows"
                in text
            )


@pytest.mark.level0
def test_lines_of_their_own_periods_leave_a_summarized_loop_at_the_phases_of_every_round():
    import math

    from cudaq_pulse.controller import _walk

    @pulse.kernel(unroll_threshold=0)
    def apart(x, y):
        a, b = get_drive_line(x), get_drive_line(y)
        shift_frequency(b.tone, 3e6)
        for _ in range(_ROUNDS_TURNED):
            shift_phase(a.tone, 0.5)
            drive(a, square(8, 0.1))
            shift_phase(b.tone, 0.2)
            drive(b, square(12, 0.1))
        drive(a, square(8, 0.1))
        drive(b, square(12, 0.1))

    lowered = pulse.compile(apart).lower(Q[0], Q[1])
    repeats, periods = [], []
    _, summarized, *_ = _walk(lowered, True, None, True, summary=(repeats, periods))
    _, every, *_ = _walk(lowered, True, None, True)
    # One loop, whose lines repeat at periods of their own.
    assert len(repeats) == 1 and periods
    phase = {(e["line"], e["start_cycles"]): e["phase_rad"] for e in every if e["kind"] == "drive"}
    drives = [e for e in summarized if e["kind"] == "drive"]
    for e in drives:
        assert e["phase_rad"] == pytest.approx(phase[e["line"], e["start_cycles"]], abs=1e-9)
    after = [e for e in drives if e["line"] == 0][-1]
    # 70 turns by 0.5 rad, listed in (-pi, pi].
    assert after["phase_rad"] == pytest.approx(math.remainder(35.0, 2 * math.pi), abs=1e-12)


def test_a_set_phase_after_a_kept_loop_that_turns_phases_is_checked_in_the_work_of_a_few(
    monkeypatch,
):
    from cudaq_pulse import _line_limits
    from cudaq_pulse.ops import set_phase

    rounds = 10**6

    def kernel(phase):
        @pulse.kernel(unroll_threshold=0)
        def reset(q):
            d = get_drive_line(q)
            for _ in range(rounds):
                wait(d, 4)
                shift_phase(d.tone, 0.5)
                drive(d, square(8, 0.1))
            set_phase(d.tone, phase)
            drive(d, square(8, 0.1))

        return reset

    made = []
    real = _line_limits._Played.__init__

    def counted(self, *args):
        made.append(1)
        real(self, *args)

    monkeypatch.setattr(_line_limits._Played, "__init__", counted)
    box = _box(DriveLine(0, max_slew_per_ns=0.15), 1)
    # The last round plays at phase 0.5 x rounds: setting that phase plays on
    # as one envelope, setting 0 turns away from it, a step the line plays of
    # 0.1 * |e^(-0.5 rounds i) - 1| (before, any turn was counted as 0.2).
    _fits(kernel(0.5 * rounds), box, Q[0])
    (text,) = [str(v) for v in _refused(kernel(0.0), box, Q[0]).violations]
    end = 12 * rounds
    step = abs(0.1 * complex(math.cos(0.5 * rounds), -math.sin(0.5 * rounds)) - 0.1)
    assert (
        f"the drive at {end} changes by {step:.6g} per ns from the drive at {end - 8} it follows"
        in text
    )
    assert len(made) == 2 * 8


_TURN_SHAPES = [
    lambda: square(8, 0.1),
    lambda: square(4, 0.05),
    lambda: gaussian(16, 0.1, 4.0),
]


def _turning(seed):
    """Steps of a kernel on two drive lines, before, in and after a kept
    loop of 65 to 90 rounds (with a kept loop in it, of 1, 3 or 65 to 70),
    whose phase turns come right before a drive."""
    import random

    rng = random.Random(seed)
    outer, inner = rng.randint(65, 90), rng.choice([1, 3, rng.randint(65, 70)])

    def steps():
        made = []
        for _ in range(rng.randint(1, 4)):
            kind = rng.choice(["drive", "drive", "turn", "wait", "sync"])
            made.append((kind, rng.randrange(2), rng.randrange(3), rng.choice([0.5, 1.0, -0.7])))
        return made

    return [steps() for _ in range(5)], outer, inner


def _turning_kernel(plan, outer, inner, threshold=0):
    before, first, middle, last, after = plan

    def play(lines, steps):
        for kind, line, shape, turn in steps:
            if kind == "turn":
                shift_phase(lines[line].tone, turn)
            if kind in ("drive", "turn"):
                drive(lines[line], _TURN_SHAPES[shape]())
            elif kind == "wait":
                wait(lines[line], 4)
            elif kind == "sync":
                sync(lines[0], lines[1])

    def body(a, b):
        lines = [get_drive_line(a), get_drive_line(b)]
        play(lines, before)
        for _ in range(outer):
            play(lines, first)
            for _ in range(inner):
                play(lines, middle)
            play(lines, last)
        play(lines, after)

    return pulse.kernel(body, unroll_threshold=threshold)


def _alike_written_out(kept_violations, written_violations, kept, written):
    """The violations of a kept loop and of the loop written out: the same
    texts where both place the same drives, else as many (written out,
    drives that touch on one tone and phase may play as one, so a text
    names another drive)."""
    from cudaq_pulse.controller import _walk

    def drives(lowered):
        _, events, *_ = _walk(lowered, True, None, True)
        return [
            (e["line"], e["start_cycles"], e["end_cycles"]) for e in events if e["kind"] == "drive"
        ]

    kept_violations, written_violations = list(kept_violations), list(written_violations)
    if drives(kept) == drives(written):
        assert kept_violations == written_violations
    else:
        assert len(kept_violations) == len(written_violations)


_TURNING_BOXES = [
    pulse.Controller(
        drive_lines=[DriveLine(0, max_slew_per_ns=0.15), DriveLine(1, max_slew_per_ns=0.15)],
        readout_lines=[0, 1],
    ),
    pulse.Controller(
        drive_lines=[DriveLine([0, 1], max_concurrent_tones=2, max_slew_per_ns=0.25)],
        readout_lines=[0, 1],
    ),
]


#: 0 and 47: the seeds at level 1 since the test came with the fix of a kept
#: loop read with the phases of its third round.
_FOLDED_SEEDS = [
    s if s in (0, 47) else pytest.param(s, marks=pytest.mark.level2) for s in [*range(19), 47]
]


@pytest.mark.parametrize("seed", _FOLDED_SEEDS)
def test_kept_loops_whose_turns_are_folded_give_the_violations_of_every_round(seed, monkeypatch):
    from cudaq_pulse import _line_limits

    plain = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
    )
    plan = _turning(seed)
    kept = pulse.compile(_turning_kernel(*plan), control_system=plain).lower(Q[0], Q[1])
    written = pulse.compile(_turning_kernel(*plan, 10**6), control_system=plain).lower(Q[0], Q[1])
    for limits in _TURNING_BOXES:
        summarized = _line_limits.violations(kept, limits)
        monkeypatch.setattr(_line_limits, "_SUMMARIZE", False)
        every = _line_limits.violations(kept, limits)
        monkeypatch.setattr(_line_limits, "_SUMMARIZE", True)
        assert summarized[1] == every[1]
        assert list(summarized[0]) == list(every[0])
        _alike_written_out(
            summarized[0], _line_limits.violations(written, limits)[0], kept, written
        )


@pytest.mark.level3
def test_kept_loops_whose_turns_are_folded_give_the_violations_of_every_round_at_every_seed():
    _seeds.every_seed(
        test_kept_loops_whose_turns_are_folded_give_the_violations_of_every_round,
        range(60),
        keep="_FOLDED_SEEDS",
        monkeypatch=True,
    )


def _phase_turns(seed):
    """A kernel on two drive lines: each tone off its line's frequency or
    not, then a kept loop of 65 to 129 rounds (with a kept loop in it or
    not) whose rounds turn phases right before drives, by turns that may
    undo each other or be whole, or by an op the walk cannot fold; after
    the loops, drives that touch the last round's, with a turn, a
    ``set_phase`` or neither."""
    import math
    import random

    rng = random.Random(seed)
    offsets = [rng.choice([0.0, 0.0, 2.5e6, -37.7e6]) for _ in range(2)]
    outer = rng.choice([65, 66, 77, 100, 129])
    inner = rng.choice([None, 1, 2, 65, 70])
    sizes = [0.5, -0.7, math.pi, 2 * math.pi, 1e-3, 3.0]

    def steps(loose):
        made = []
        for _ in range(rng.randint(1, 4)):
            kinds = ["drive", "turn", "turn", "undone", "wait", "sync"]
            if loose:
                kinds.append("loose")
            made.append((rng.choice(kinds), rng.randrange(2), rng.randrange(3), rng.choice(sizes)))
        return made

    loose = rng.random() < 0.2
    after = [("drive", line, 0, 0.0) for line in (0, 1)]
    if rng.random() < 0.5:
        after.insert(0, (rng.choice(["turn", "set"]), rng.randrange(2), 0, rng.choice(sizes)))
    plan = (steps(False), steps(loose), steps(loose), steps(loose), after)
    return offsets, plan, outer, inner


_TURN_STEPS = [lambda: square(8, 0.1), lambda: square(4, 0.1), lambda: gaussian(16, 0.1, 4.0)]


def _phase_turns_kernel(offsets, plan, outer, inner, threshold):
    from cudaq_pulse.ops import set_phase

    before, first, middle, last, after = plan

    def run(lines, steps):
        for kind, line, shape, size in steps:
            tone = lines[line].tone
            if kind in ("turn", "undone"):
                shift_phase(tone, size)
            elif kind == "set":
                set_phase(tone, size)
            elif kind == "loose":
                shift_phase(tone, size)
                wait(lines[line], 4)
            if kind == "wait":
                wait(lines[line], 4)
            elif kind == "sync":
                sync(lines[0], lines[1])
            elif kind != "loose":
                drive(lines[line], _TURN_STEPS[shape]())
            if kind == "undone":
                shift_phase(tone, -size)
                drive(lines[line], _TURN_STEPS[shape]())

    def body(a, b):
        lines = [get_drive_line(a), get_drive_line(b)]
        for line, offset in zip(lines, offsets, strict=True):
            if offset:
                shift_frequency(line.tone, offset)
        run(lines, before)
        for _ in range(outer):
            run(lines, first)
            if inner is not None:
                for _ in range(inner):
                    run(lines, middle)
            run(lines, last)
        run(lines, after)

    return pulse.kernel(body, unroll_threshold=threshold)


_TURN_PHASES_SEEDS = [s if s < 2 else pytest.param(s, marks=pytest.mark.level2) for s in range(20)]


@pytest.mark.parametrize("seed", _TURN_PHASES_SEEDS)
def test_kept_loops_that_turn_phases_give_the_violations_of_the_loops_written_out(
    seed, monkeypatch
):
    from cudaq_pulse import _line_limits

    plain = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
    )
    plan = _phase_turns(seed)
    kept = pulse.compile(_phase_turns_kernel(*plan, 0), control_system=plain).lower(Q[0], Q[1])
    written = pulse.compile(_phase_turns_kernel(*plan, 10**6), control_system=plain).lower(
        Q[0], Q[1]
    )
    for limits in _TURNING_BOXES:
        summarized = _line_limits.violations(kept, limits)
        monkeypatch.setattr(_line_limits, "_SUMMARIZE", False)
        every = _line_limits.violations(kept, limits)
        monkeypatch.setattr(_line_limits, "_SUMMARIZE", True)
        out = _line_limits.violations(written, limits)
        assert summarized[1] == every[1] == out[1]
        assert list(summarized[0]) == list(every[0])
        _alike_written_out(summarized[0], out[0], kept, written)


@pytest.mark.level3
def test_kept_loops_that_turn_phases_give_the_violations_of_the_loops_written_out_at_every_seed():
    _seeds.every_seed(
        test_kept_loops_that_turn_phases_give_the_violations_of_the_loops_written_out,
        range(80),
        keep="_TURN_PHASES_SEEDS",
        monkeypatch=True,
    )


# A step of a kept loop: (kind, value, tone), the tone 0 for the line's own
# and 1 for its 1-2 transition's. A turn followed by a wait is an op of its
# own, not folded into the next drive; "param" sets a phase a call gives.
_TURNS = (0.5, -0.7, math.pi, 2 * math.pi, 1e-3, math.pi / 3, 2 * math.pi / 7)


def _tone_steps(tones, tunes=(5.0e9, 5.0e9 + 2.5e6, 4.7e9)):
    which = st.sampled_from(tones)
    kinds = [
        st.tuples(st.just("drive"), st.sampled_from(range(len(_TURN_STEPS))), which),
        st.tuples(st.just("wait"), st.sampled_from((2, 4, 8)), which),
        st.tuples(st.just("set"), st.sampled_from((0.0, 0.3, -1.2, math.pi, 2 * math.pi)), which),
        st.tuples(st.just("turn"), st.sampled_from(_TURNS), which),
        st.tuples(st.just("loose"), st.sampled_from(_TURNS), which),
        st.tuples(st.just("param"), st.just(0.0), which),
    ]
    if tunes:
        kinds.append(st.tuples(st.just("tune"), st.sampled_from(tunes), which))
    return st.one_of(*kinds)


def _apart_rounds(tones):
    """Rounds whose only change is a turn folded into the next drive, of one
    tone, with a drive of each tone after it (the round's own last drive,
    of the line's own tone, touching them): two tones that turn apart."""
    if len(tones) < 2:
        return st.nothing()
    drive_of = st.sampled_from(range(len(_TURN_STEPS)))
    return st.tuples(st.sampled_from(_TURNS), st.sampled_from(tones), drive_of, drive_of).map(
        lambda r: [("turn", r[0], r[1]), ("drive", r[2], 0), ("drive", r[3], 1)]
    )


def _tone_plan(tones, param, offsets=(0.0, 2.5e6, -37.7e6, -3.0e8), tunes=None):
    step = _tone_steps(tones) if tunes is None else _tone_steps(tones, tunes)
    changing = st.lists(step, min_size=1, max_size=5).filter(
        lambda steps: any(kind in ("set", "loose", "tune", "param") for kind, *_ in steps)
    )
    return st.tuples(
        # Before the loop, its rounds, a kept loop in it (or none), after it.
        st.lists(step, max_size=3),
        st.one_of(changing, _apart_rounds(tones)),
        st.one_of(st.none(), st.tuples(st.lists(step, max_size=3), st.sampled_from((3, 65)))),
        st.lists(step, max_size=3),
        # The line's own tone off its frequency before the loop, or not; -300
        # MHz puts it at the frequency of the 1-2 transition's tone, so half
        # the plans of two tones take it.
        st.one_of(st.just(-3.0e8), st.sampled_from(offsets))
        if -3.0e8 in offsets
        else st.sampled_from(offsets),
        # Whether a call gives the phase "param" sets, or it is 0.7.
        st.booleans() if param else st.just(False),
    )


_TONE_PLAN = _tone_plan((0, 1), True)
# One tone at a fixed frequency, each phase known: the five-round reading
# holds for every plan.
_ONE_TONE_PLAN = _tone_plan((0,), False, tunes=())
# Two tones never at one frequency (no -300 MHz offset, no set frequency),
# each phase known: the five-round reading holds for every plan too.
_TWO_TONE_PLAN = _tone_plan((0, 1), False, offsets=(0.0, 2.5e6, -37.7e6), tunes=())


def _tone_loop_kernel(plan, rounds):
    """One drive line: a kept loop of *rounds* rounds whose steps change the
    line's tones by ops of their own (``set_phase``, a turn the walk cannot
    fold, ``set_frequency``) and drive either, each round ending in a drive,
    with a kept loop of 3 or 65 rounds in it or none, and a drive before and
    after it that touch its first and last round. With a phase a call gives,
    the kernel takes it (``phi``) and plays on qudit 0, compiled for it."""
    from cudaq_pulse.ops import set_frequency, set_phase

    before, steps, nested, after, offset, param = plan

    def run(d, tones, items, phi):
        for kind, value, which in items:
            tone = tones[which]
            if kind == "drive":
                drive(d, _TURN_STEPS[value](), tone=tone)
            elif kind == "wait":
                wait(d, value)
            elif kind == "set":
                set_phase(tone, value)
            elif kind == "turn":
                shift_phase(tone, value)
            elif kind == "loose":
                shift_phase(tone, value)
                wait(d, 4)
            elif kind == "param":
                set_phase(tone, phi)
            else:
                set_frequency(tone, value)

    def shot(d, phi):
        # Both tones taken before the loops: a loop that first takes one
        # changes Python state, and is unrolled.
        tones = (d.tone, d.tones[(1, 2)])
        if offset:
            shift_frequency(d.tone, offset)
        run(d, tones, before, phi)
        drive(d, square(4, 0.1))
        for _ in range(rounds):
            run(d, tones, steps, phi)
            drive(d, square(8, 0.05))
            if nested is not None:
                for _ in range(nested[1]):
                    run(d, tones, nested[0], phi)
                    drive(d, square(4, 0.05))
        drive(d, square(4, 0.1))
        run(d, tones, after, phi)

    if param:

        def given(phi: float):
            shot(get_drive_line(Q[0]), phi)

        return pulse.kernel(given, unroll_threshold=0)

    def body(q):
        shot(get_drive_line(q), 0.7)

    return pulse.kernel(body, unroll_threshold=0)


def _tone_lowered(plan, rounds):
    if not plan[5]:
        return pulse.compile(_tone_loop_kernel(plan, rounds)).lower(Q[0])
    # With a phase a call gives, the module without the call's values.
    compiled = pulse.compile(_tone_loop_kernel(plan, rounds), quantum_system=CHIP)
    return compiled.lower(0.7).generic


_TONE_BOX = pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=0.08)], readout_lines=[0])


def _counted_check(lowered, box=None):
    """The violations of *lowered* on *box* (``_TONE_BOX``), and how many
    drives the check built (``_line_limits._Played``)."""
    from cudaq_pulse import _line_limits

    made = [0]
    real = _line_limits._Played

    class Counted(real):  # type: ignore[misc, valid-type]
        __slots__ = ()

        def __init__(self, *args):
            made[0] += 1
            super().__init__(*args)

    _line_limits._Played = Counted
    try:
        found = _line_limits.violations(lowered, box or _TONE_BOX)
    finally:
        _line_limits._Played = real
    return found, made[0]


def _walked(lowered, box=None):
    """The violations of *lowered* on *box* (``_TONE_BOX``), every round
    walked."""
    from cudaq_pulse import _line_limits

    _line_limits._SUMMARIZE = False
    try:
        return _line_limits.violations(lowered, box or _TONE_BOX)
    finally:
        _line_limits._SUMMARIZE = True


@settings(max_examples=examples(60), deadline=None)
@example(
    # A nested retune changes the frequency played after the first round.
    plan=(
        [],
        [("drive", 0, 0), ("param", 0.0, 0)],
        ([("tune", 5.0e9, 0)], 3),
        [],
        -3.0e8,
        False,
    ),
    rounds=70,
)
@example(
    # The nested loop's last drive, of the line's own tone, touches only the
    # next round's drive of the 1-2 tone, at its frequency, and a loose turn
    # turns the two apart each round.
    plan=(
        [],
        [("turn", math.pi, 0), ("drive", 2, 0), ("drive", 0, 1)],
        ([("drive", 0, 1), ("loose", 0.5, 0)], 65),
        [],
        -3.0e8,
        False,
    ),
    rounds=8,
)
@example(
    plan=(
        [],
        [("turn", 0.5, 0), ("drive", 1, 0), ("drive", 0, 1)],
        ([("drive", 0, 1), ("loose", 0.5, 0)], 65),
        [],
        -3.0e8,
        False,
    ),
    rounds=8,
)
@given(plan=_TONE_PLAN, rounds=st.one_of(st.sampled_from((8, 9, 70)), st.integers(65, 300)))
def test_a_kept_loop_that_changes_its_tone_is_checked_as_walking_every_round(plan, rounds):
    """A kept loop whose rounds set or turn the phase of either of a line's
    tones, or set its frequency, by ops of their own, and drive either: the
    slew check, which reads it from five rounds with each round's phase
    counted from the walk's exact turns (or walks every round where those do
    not give every round's steps), finds the violations, and as exactly,
    that a walk of every round finds; also where a call gives a phase."""
    lowered = _tone_lowered(plan, rounds)
    summarized = _counted_check(lowered)[0]
    every = _walked(lowered)
    assert summarized[1] == every[1]
    assert list(summarized[0]) == list(every[0])


@settings(max_examples=examples(15), deadline=None)
@example(plan=([], [("tune", 5.0e9, 0), ("param", 0.0, 0)], None, [], -3.0e8, False))
@given(plan=st.one_of(_ONE_TONE_PLAN, _TWO_TONE_PLAN))
def test_the_slew_check_of_a_kept_loop_that_changes_its_tone_builds_as_many_drives_at_any_count(
    plan,
):
    """With each drive at a stable frequency and a known phase across its
    kept loop, the number of drives the slew check builds stays constant
    from 1e3 to 1e8 rounds. At 1e3 it finds what a walk of every round finds."""

    def refuse_full_walk(_lowered, _phases):
        raise AssertionError("a constant-work slew plan requested a full loop walk")

    counts = []
    for rounds in (10**3, 10**4, 10**5, 10**8):
        lowered = _tone_lowered(plan, rounds)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr("cudaq_pulse.controller._check_walk", refuse_full_walk)
            found, made = _counted_check(lowered)
        counts.append(made)
        if rounds == 10**3:
            every = _walked(lowered)
            assert found[1] == every[1]
            assert list(found[0]) == list(every[0])
    assert len(set(counts)) == 1, counts


def test_the_slew_check_of_a_kept_loop_that_sets_its_phase_does_not_walk_its_rounds():
    """The loop the slew check walked round by round: a set_phase before
    each round's drive. As many drives at any count as without it."""
    from cudaq_pulse.ops import set_phase

    box = pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=10.0)], readout_lines=[0])

    def kernel(rounds, turn):
        def kept(q):
            d = get_drive_line(q)
            drive(d, square(4, 0.02))
            for _ in range(rounds):
                if turn:
                    set_phase(d.tone, 0.3)
                drive(d, square(8, 0.1))
                wait(d, 4)
            drive(d, square(4, 0.02))

        return pulse.kernel(kept, unroll_threshold=0)

    from cudaq_pulse import _line_limits

    made = [0]
    real = _line_limits._Played

    class Counted(real):  # type: ignore[misc, valid-type]
        __slots__ = ()

        def __init__(self, *args):
            made[0] += 1
            super().__init__(*args)

    counts = []
    for rounds in (10**3, 10**5, 10**8):
        for turn in (False, True):
            lowered = pulse.compile(kernel(rounds, turn)).lower(Q[0])
            made[0] = 0
            _line_limits._Played = Counted
            try:
                assert list(_line_limits.violations(lowered, box)[0]) == []
            finally:
                _line_limits._Played = real
            counts.append(made[0])
    assert counts == [counts[0]] * 6, counts


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("rounds", [8, 70])
def test_two_tones_of_a_line_that_turn_apart_each_round_are_checked_in_every_round(folded, rounds):
    """A kept loop turns the line's own tone by pi/3 a round (folded into
    the next drive or not), at the frequency of its 1-2 transition, and
    then drives that transition's tone, which does not turn, touching the
    first drive: the turn between the two drives grows by pi/3 a round, and
    the step where they touch passes the limit in some rounds and not in
    others. The check finds them all, as a walk of every round does."""

    def body(q):
        d = get_drive_line(q)
        # Taken before the loop, which would otherwise be unrolled.
        other = d.tones[(1, 2)]
        shift_frequency(d.tone, -3.0e8)
        for _ in range(rounds):
            shift_phase(d.tone, math.pi / 3)
            if not folded:
                wait(d, 4)
            drive(d, square(8, 0.05))
            drive(d, square(8, 0.05), tone=other)
            wait(d, 4)

    from cudaq_pulse import _line_limits

    box = pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=0.09)], readout_lines=[0])
    lowered = pulse.compile(pulse.kernel(body, unroll_threshold=0)).lower(Q[0])
    found = _line_limits.violations(lowered, box)
    _line_limits._SUMMARIZE = False
    try:
        every = _line_limits.violations(lowered, box)
    finally:
        _line_limits._SUMMARIZE = True
    assert list(every[0]), "some rounds pass the limit"
    assert len(list(every[0])) < rounds, "and some do not"
    assert found[1] == every[1]
    assert list(found[0]) == list(every[0])


@pytest.mark.parametrize("turn", [math.pi / 3, 2 * math.pi])
def test_two_tones_at_one_frequency_that_turn_apart_but_never_touch_are_not_walked(turn):
    """Two tones of one line at one frequency, one turning by *turn* a round
    (2 pi: its exact turns fall just short of a whole one, so the turn a
    round is not 0) and one not, whose drives never touch: each steps only
    from and into idle, where its phase does not matter. The check builds
    as many drives at 1e3 to 1e8 rounds, and at 70 finds the violations
    (each drive of the first tone passes the limit into and out of idle) a
    walk of every round finds."""

    def kernel(rounds):
        def body(q):
            d = get_drive_line(q)
            # Taken before the loop, which would otherwise be unrolled.
            other = d.tones[(1, 2)]
            shift_frequency(d.tone, -3.0e8)
            for _ in range(rounds):
                shift_phase(d.tone, turn)
                drive(d, square(8, 0.1))
                wait(d, 100)
                drive(d, square(8, 0.05), tone=other)
                # Apart from the next round's first drive too.
                wait(d, 4)

        return pulse.kernel(body, unroll_threshold=0)

    from cudaq_pulse import _line_limits

    box = pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=0.09)], readout_lines=[0])
    counts = [
        _counted_check(pulse.compile(kernel(n)).lower(Q[0]), box)[1] for n in (10**3, 10**5, 10**8)
    ]
    lowered = pulse.compile(kernel(70)).lower(Q[0])
    found = _line_limits.violations(lowered, box)
    every = _walked(lowered, box)
    assert len(set(counts)) == 1, counts
    assert counts[0] < 100
    assert list(every[0]), "the first tone's drives pass the limit"
    assert found[1] == every[1]
    assert list(found[0]) == list(every[0])


@pytest.mark.parametrize("rounds", [2, 3, 5])
def test_two_tones_that_turn_apart_in_a_loop_of_five_rounds_or_fewer_are_read_round_by_round(
    rounds,
):
    """The touching drives of two tones that turn apart, in a kept loop of
    at most five rounds, which the check reads round by round: what a walk
    of every round finds."""

    def body(q):
        d = get_drive_line(q)
        # Taken before the loop, which would otherwise be unrolled.
        other = d.tones[(1, 2)]
        shift_frequency(d.tone, -3.0e8)
        for _ in range(rounds):
            shift_phase(d.tone, math.pi / 3)
            drive(d, square(8, 0.05))
            drive(d, square(8, 0.05), tone=other)
            wait(d, 4)

    from cudaq_pulse import _line_limits

    box = pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=0.09)], readout_lines=[0])
    lowered = pulse.compile(pulse.kernel(body, unroll_threshold=0)).lower(Q[0])
    found = _line_limits.violations(lowered, box)
    _line_limits._SUMMARIZE = False
    try:
        every = _line_limits.violations(lowered, box)
    finally:
        _line_limits._SUMMARIZE = True
    assert found[1] == every[1]
    assert list(found[0]) == list(every[0])
