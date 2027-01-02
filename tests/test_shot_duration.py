# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How long one shot takes on the device (``ScheduledKernel.shot_duration``)
and what a controller states of it (``Controller(shot=Shot(...))``): each
part against the sum written out, the shot in the controller's file data and
in no export, a controller without one made as before, and a loop's rounds
counted without walking them."""

from __future__ import annotations

import dataclasses
import math
import time
from fractions import Fraction

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import Shot
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

PI_AMP = math.pi / 20


def _system(controllers=None, t1_us=30.0, thermal=0.0, count=1, readout=None, clock_ghz=None):
    qudits = {
        i: PhysicalQudit(
            index=i,
            frequency_hz=5e9 + 1e8 * i,
            anharmonicity_hz=-2e8,
            t1_us=t1_us,
            t2_star_us=0.0,
            thermal_population=thermal,
            readout=readout,
        )
        for i in range(count)
    }
    cs = None if controllers is None else ControlSystem(controllers=controllers)
    return pulse.quantum_system(name="shots", qudits=qudits, control_system=cs, clock_ghz=clock_ghz)


@pulse.kernel
def measured_reset(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, PI_AMP / 2))
    sync(d, r)
    first = readout(r, square(1000, 0.05))
    sync(d, r)
    if first:
        drive(d, square(40, PI_AMP))
    sync(d, r)
    readout(r, square(1000, 0.05))


@pulse.kernel
def rounds(q, n: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(n):
        drive(d, square(40, 0.1))
        sync(d, r)
        readout(r, square(1000, 0.05))
        sync(d, r)


@pulse.classical(max_latency_ns=60)
def wait_length(x: float) -> float:
    return x


@pulse.kernel
def answer_wait(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, 0.1))
    wait(d, wait_length.submit(1.0).result(), bounds=(8, 2000))
    sync(d, r)
    readout(r, square(1000, 0.05))


@pulse.kernel
def unbounded_wait(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, 0.1))
    wait(d, wait_length.submit(1.0).result(), bounds=(8, None))
    sync(d, r)
    readout(r, square(1000, 0.05))


DOCUMENTED = Controller(
    feedback_latency_cycles=200,
    shot=Shot(overhead=2 * pulse.us, result_transfer=50 * pulse.ns, period=1 * pulse.us),
)


def _ns(t):
    return float(t)


@pytest.mark.level0
def test_a_shot_is_the_program_the_reset_and_the_controllers_time_in_no_export():
    qs = _system([DOCUMENTED])
    low = pulse.compile(measured_reset, quantum_system=qs).lower(qs.qudits[0])
    assert _ns(low.duration) == 1140.0
    # 1140 + 0 + 2000 + 2 x 50 = 3240 ns, on a 1 us period: 4 us.
    assert low.shot_duration() == 4 * pulse.us
    # 1140 + 200 us + 2000 + 100 = 203.24 us: 204 us.
    assert low.shot_duration(reset=200 * pulse.us) == 204 * pulse.us
    assert low.shot_duration(reset=200_000.0) == 204 * pulse.us
    # Without a period, the sum as it is, exactly.
    exact = _system([Controller(feedback_latency_cycles=200, shot=Shot(overhead=2000.0))])
    low = pulse.compile(measured_reset, quantum_system=exact).lower(exact.qudits[0])
    assert low.shot_duration(reset=7 * pulse.ns) == (1140 + 7 + 2000) * pulse.ns
    # Without a control system: the program and the reset alone.
    bare = _system()
    low = pulse.compile(measured_reset, quantum_system=bare).lower(bare.qudits[0])
    assert low.shot_duration() == low.duration
    # The controller's times are in its file data and in no export.
    data = DOCUMENTED.as_dict()
    assert data["shot"] == {"overhead": 2000.0, "period": 1000.0, "result_transfer": 50.0}
    assert Controller(**data) == DOCUMENTED
    assert Controller(shot=Shot(overhead=5.0)).as_dict()["shot"] == {"overhead": 5.0}
    plain = Controller(feedback_latency_cycles=200)
    assert plain.shot is None and "shot" not in plain.as_dict()
    assert DOCUMENTED._as_limits() == plain._as_limits()
    qs = _system([DOCUMENTED])
    other = _system([plain])
    exported = [
        pulse.compile(measured_reset, quantum_system=s).lower(s.qudits[0]).export_to_controller()
        for s in (qs, other)
    ]
    assert exported[0] == exported[1]


def test_relax_waits_for_the_slowest_qudit_to_reach_the_residual():
    qs = _system([Controller()], t1_us=30.0, thermal=0.01)
    low = pulse.compile(measured_reset, quantum_system=qs).lower(qs.qudits[0])
    wait = 30e3 * math.log(0.99 / 1e-3)
    expected = Fraction(float(low.timing.latest_end_cycles)) / Fraction(2) + Fraction(repr(wait))
    assert low.shot_duration(reset="relax", residual=1e-3) == pulse.Time(expected)
    # A residual above the excited population left needs no wait.
    assert low.shot_duration(reset="relax", residual=0.995) == low.shot_duration()
    # T1 stated per transition: the slowest decay sets it.
    per = qs.physical_qudits[0].replace(
        t1_us={(1, 0): 20.0, (2, 1): 40.0}, t2_star_us={}, thermal_population=0.0
    )
    slow = pulse.quantum_system(name="per", qudits={0: per}, control_system=qs.control_system)
    low = pulse.compile(measured_reset, quantum_system=slow).lower(slow.qudits[0])
    assert float(low.shot_duration(reset="relax", residual=1e-3)) == pytest.approx(
        float(low.duration) + 40e3 * math.log(1 / 1e-3)
    )


@pytest.mark.parametrize(
    ("reset", "residual", "error", "match"),
    [
        ("relax", None, pulse.InvalidTypeError, r"give residual, a fraction"),
        ("relax", 0.0, pulse.InvalidValueError, r"residual=\) is a fraction between 0 and 1"),
        ("relax", 1.0, pulse.InvalidValueError, r"residual=\) is a fraction between 0 and 1"),
        ("relaxed", None, pulse.InvalidValueError, r"reset=\) is a time, a number of ns or"),
        (-1.0, None, pulse.InvalidValueError, r"reset=\) must be a finite time, 0 or more"),
        (math.inf, None, pulse.InvalidValueError, r"must be a finite time"),
        (10.0, 1e-3, pulse.InvalidValueError, r"residual=\) goes with reset='relax'"),
        (True, None, pulse.InvalidTypeError, r"reset=\) is a time"),
    ],
)
def test_a_reset_is_checked_by_name(reset, residual, error, match):
    qs = _system([Controller()])
    low = pulse.compile(measured_reset, quantum_system=qs).lower(qs.qudits[0])
    with pytest.raises(error, match=match):
        low.shot_duration(reset=reset, residual=residual)


def test_relax_refuses_a_qudit_that_states_no_t1_by_name():
    qs = _system([Controller()], t1_us=0.0)
    low = pulse.compile(measured_reset, quantum_system=qs).lower(qs.qudits[0])
    with pytest.raises(pulse.InvalidValueError, match=r"qudit 0 states none \(t1_us is 0.0\)"):
        low.shot_duration(reset="relax", residual=1e-3)
    # A reset given as a time needs no T1.
    assert low.shot_duration(reset=5 * pulse.us) == low.duration + 5 * pulse.us


def test_a_numpy_integer_reset_matches_an_int_reset():
    qs = _system([Controller()])
    low = pulse.compile(measured_reset, quantum_system=qs).lower(qs.qudits[0])
    assert low.shot_duration(reset=np.int64(1000)) == low.shot_duration(reset=1000)


def test_a_wait_known_only_when_it_runs_counts_at_its_highest():
    qs = _system([Controller(shot=Shot(overhead=100.0))])
    low = pulse.compile(answer_wait, quantum_system=qs).lower(qs.qudits[0])
    latest = low.timing.latest_end_cycles
    assert latest > round(float(low.duration) * 2)
    assert low.shot_duration() == pulse.Time(Fraction(latest, 2) + 100)
    unbounded = pulse.compile(unbounded_wait, quantum_system=qs).lower(qs.qudits[0])
    with pytest.raises(pulse.InvalidValueError, match="no latest end, so no longest shot"):
        unbounded.shot_duration()


def test_each_round_of_a_loop_hands_on_its_readout():
    qs = _system([Controller(shot=Shot(result_transfer=10.0))])
    for n in (1, 7, 1000):
        low = pulse.compile(rounds, quantum_system=qs).lower(qs.qudits[0], n)
        assert low.shot_duration() == low.duration + n * 10 * pulse.ns


def test_a_resonator_still_emptying_counts_where_it_outlasts_the_reset():
    ro = DispersiveReadout(depletion_ns=400.0)
    qs = _system([Controller()], readout=ro)
    low = pulse.compile(measured_reset, quantum_system=qs).lower(qs.qudits[0])
    # The last readout ends the program: 400 ns of emptying follow it.
    assert low.shot_duration() == low.duration + 400 * pulse.ns
    assert low.shot_duration(reset=300.0) == low.duration + 400 * pulse.ns
    assert low.shot_duration(reset=500.0) == low.duration + 500 * pulse.ns


def test_of_several_controllers_the_slowest_counts_and_the_periods_meet():
    first = Controller(
        drive_lines=[0], readout_lines=[0], shot=Shot(overhead=600.0, result_transfer=100.0)
    )
    second = Controller(drive_lines=[1], readout_lines=[1], shot=Shot(overhead=700.0, period=300.0))
    qs = _system([first, second], count=2)

    @pulse.kernel
    def both(a, b):
        readout(get_readout_line(a), square(1000, 0.05))
        readout(get_readout_line(a), square(1000, 0.05))
        readout(get_readout_line(b), square(1000, 0.05))

    low = pulse.compile(both, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])
    # The first takes 600 + 2 x 100, the second 700: the first counts, its
    # two readouts and not the second's.
    total = float(low.duration) + 800.0
    assert float(low.shot_duration()) == math.ceil(total / 300.0) * 300.0
    # Periods of 300 and 200 ns meet every 600 ns.
    paced = _system(
        [
            dataclasses.replace(first, shot=dataclasses.replace(first.shot, period=300.0)),
            dataclasses.replace(second, shot=dataclasses.replace(second.shot, period=200.0)),
        ],
        count=2,
    )
    low = pulse.compile(both, quantum_system=paced).lower(paced.qudits[0], paced.qudits[1])
    assert float(low.shot_duration()) == math.ceil(total / 600.0) * 600.0


@pytest.mark.parametrize(
    ("clock_ghz", "cycles", "stated", "expected"),
    [
        # 2400 cycles at 2.4 GHz, a clock no float holds, are 1 us.
        (2.4, 2400, Shot(period=1000.0), 1000),
        (2.4, 24_000, Shot(period=100.0), 10_000),
        (2.4, 2400, Shot(period=1000.0, overhead=400.0, result_transfer=600.0), 2000),
        # 250 periods of 4.8 ns, whose float is a little less.
        (2.0, 2400, Shot(period=4.8), 1200),
        # A cycle past them, a shot waits for the end of the next period.
        (2.4, 2401, Shot(period=1000.0), 2000),
        (2.4, 24_001, Shot(period=100.0), 10_100),
        (2.0, 2401, Shot(period=4.8), 1204.8),
    ],
)
def test_a_shot_of_whole_periods_ends_with_the_last_of_them(clock_ghz, cycles, stated, expected):
    @pulse.kernel
    def one_readout(q):
        readout(get_readout_line(q), square(cycles, 0.05))

    qs = _system([Controller(shot=stated)], clock_ghz=clock_ghz)
    low = pulse.compile(one_readout, quantum_system=qs).lower(qs.qudits[0])
    assert low.shot_duration() == pulse.Time(expected)


def test_the_timing_report_shows_a_shot_only_where_a_controller_states_one():
    qs = _system([DOCUMENTED])
    low = pulse.compile(measured_reset, quantum_system=qs).lower(qs.qudits[0])
    assert str(low.timing) == "\n".join(
        [
            "exact: no point where timing can move",
            "one shot, without a reset (shot_duration(reset=...) adds one): 4000 ns",
            "  program, to its latest end: 1140 ns",
            "  controller overhead: 2000 ns",
            "  result transfer, 2 readouts: 100 ns",
            "  on a shot period of 1000 ns: 4000 ns",
        ]
    )
    plain = _system([Controller(feedback_latency_cycles=200)])
    low = pulse.compile(measured_reset, quantum_system=plain).lower(plain.qudits[0])
    assert str(low.timing) == "exact: no point where timing can move"


@pytest.mark.parametrize(
    ("field", "value", "error", "match"),
    [
        ("overhead", -1.0, pulse.InvalidValueError, "must be a finite time, 0 or more"),
        ("result_transfer", math.nan, pulse.InvalidValueError, "must be a finite time"),
        ("period", 0.0, pulse.InvalidValueError, "must be a finite time, more than 0, or None"),
        ("period", "1 us", pulse.InvalidTypeError, "must be a time or a number of ns"),
        ("overhead", True, pulse.InvalidTypeError, "must be a time or a number of ns"),
    ],
)
def test_a_shots_times_are_checked_by_name(field, value, error, match):
    with pytest.raises(error, match=f"Shot.{field} {match}"):
        Shot(**{field: value})


def test_a_controller_takes_a_shot_or_its_fields_and_nothing_else():
    assert Controller(shot={"overhead": 3.0}).shot == Shot(overhead=3.0)
    assert Controller(shot=Shot(period=2 * pulse.ns)).shot.period == 2.0
    with pytest.raises(pulse.InvalidValueError, match="Controller.shot has no field 'overheads'"):
        Controller(shot={"overheads": 3.0})
    with pytest.raises(pulse.InvalidTypeError, match="Controller.shot is a"):
        Controller(shot=3.0)
    # A Shot that states nothing is none.
    assert Controller(shot=Shot()) == Controller() and Controller(shot={}).shot is None
    assert "shot" not in Controller(shot=Shot(period=None)).as_dict()
    # Its fields are named: no order to get wrong.
    with pytest.raises(TypeError):
        Shot(2000.0, 50.0, 1000.0)  # type: ignore[misc]


@pulse.kernel
def late_readout(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    drive(d, square(40, 0.1))
    wait(d, wait_length.submit(1.0).result(), bounds=(8, 2000))
    sync(d, r)
    readout(r, square(300, 0.05))
    drive(get_drive_line(b), square(3000, 0.01))


@pulse.kernel
def early_readout(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    readout(r, square(300, 0.05))
    sync(d, r)
    wait(d, wait_length.submit(1.0).result(), bounds=(8, 2000))
    drive(d, square(40, 0.1))
    sync(d, r)


def _readout_end_and_shift(low):
    [end] = [e.end for e in low.schedule if e.kind == "readout"]
    [point] = low.timing.breaks
    lowest, highest = point.bounds_cycles
    return end, highest - lowest


def test_a_resonator_empties_after_its_readouts_latest_end():
    ro = DispersiveReadout(depletion_ns=400.0)
    qs = _system([Controller()], count=2, readout=ro)
    clock = qs.clock_ghz
    # After a wait whose length is an answer, with another qudit ending the
    # program: the readout ends as late as the wait's highest length lets it.
    low = pulse.compile(late_readout, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])
    end, shift = _readout_end_and_shift(low)
    latest = low.timing.latest_end_cycles
    emptied = end + shift + 400 * clock
    assert emptied > latest
    assert low.shot_duration() == pulse.Time(Fraction(emptied) / Fraction(clock))
    # Before such a wait, nothing it does moves the readout: the resonator
    # is empty long before the latest end.
    low = pulse.compile(early_readout, quantum_system=qs).lower(qs.qudits[0])
    end, _ = _readout_end_and_shift(low)
    latest = low.timing.latest_end_cycles
    assert end + 400 * clock < latest
    assert low.shot_duration() == pulse.Time(Fraction(latest) / Fraction(clock))


def test_periods_meet_at_their_least_common_multiple_on_a_cycle_or_are_refused():
    def two(first, second):
        controllers = [
            Controller(drive_lines=[0], readout_lines=[0], shot=Shot(period=first)),
            Controller(drive_lines=[1], readout_lines=[1], shot=Shot(period=second)),
        ]
        qs = _system(controllers, count=2)
        return pulse.compile(measure_both, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])

    # 0.25 and 0.75 ns are 0.5 and 1.5 cycles at 2 GHz: they meet every
    # 1.5 cycles, never on a cycle.
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"shot periods 0.25 ns and 0.75 ns meet nowhere on the program clock "
        r"\(2 GHz\): their least common multiple is 1.5 of its cycles \(0.5 ns\)",
    ):
        two(0.25, 0.75).shot_duration()
    # Periods meet at their least common multiple, read as the decimals
    # written, where it is on a cycle; one period alone, or the same one
    # twice, is taken as it is.
    for first, second, common in ((1.5, 2.0, 6.0), (0.5, 0.75, 1.5), (100.1, 200.0, 200200.0)):
        low = two(first, second)
        assert float(low.shot_duration()) == math.ceil(float(low.duration) / common) * common
    low = two(100.1, 100.1)
    assert float(low.shot_duration()) == pytest.approx(
        math.ceil(float(low.duration) / 100.1) * 100.1
    )


@pulse.kernel
def readout_then_wait(q, n: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(n):
        readout(r, square(300, 0.05))
        sync(d, r)
        wait(d, wait_length.submit(1.0).result(), bounds=(8, 200))
        sync(d, r)


@pulse.kernel
def nested_readout_then_wait(q, n: int, m: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(n):
        for _ in range(m):
            readout(r, square(300, 0.05))
            sync(d, r)
            wait(d, wait_length.submit(1.0).result(), bounds=(8, 200))
            sync(d, r)


def _emptying_past_the_end(low):
    return Fraction(float(low.shot_duration())) - Fraction(low.timing.latest_end_cycles, 2)


def test_a_wait_after_the_last_readout_of_a_loop_does_not_hold_it_back():
    # In each round the readout comes first and a wait whose length is an
    # answer after it: the last readout follows every round's wait but its
    # own, so what is left of its emptying past the end is the same for any
    # number of rounds, flat or nested.
    qs = _system([Controller()], readout=DispersiveReadout(depletion_ns=400.0))
    q = qs.qudits[0]
    one = _emptying_past_the_end(pulse.compile(readout_then_wait, quantum_system=qs).lower(q, 1))
    # 300 ns of emptying left: 400 after the readout, less the wait's 200
    # cycles at its longest.
    assert one == 300
    for n in (2, 3, 50, 100_000):
        low = pulse.compile(readout_then_wait, quantum_system=qs).lower(q, n)
        assert _emptying_past_the_end(low) == one, n
    nested = pulse.compile(nested_readout_then_wait, quantum_system=qs)
    for n, m in ((1, 1), (2, 1), (1, 3), (3, 4), (20, 30)):
        assert _emptying_past_the_end(nested.lower(q, n, m)) == one, (n, m)


@pulse.kernel
def measure_both(a, b):
    readout(get_readout_line(a), square(1000, 0.05))
    readout(get_readout_line(b), square(1000, 0.05))


def test_a_controller_description_and_a_system_file_hold_the_shot_times(tmp_path):
    path = tmp_path / "paced.toml"
    path.write_text(
        'model = "paced"\nversion = "1"\n\n[shot]\noverhead = 1500.0\nperiod = 250.0\n'
        "result_transfer = 20\n"
    )
    loaded = pulse.controller(path)
    assert loaded.shot == Shot(overhead=1500.0, period=250.0, result_transfer=20.0)
    qs = _system([DOCUMENTED])
    again = pulse.QuantumSystem.from_dict(qs.as_dict())
    assert again.control_system.controllers[0] == DOCUMENTED


@pytest.mark.level2
def test_a_shot_of_a_billion_rounds_is_read_without_walking_them():
    qs = _system([Controller(shot=Shot(result_transfer=1.0, overhead=10.0))])
    low = pulse.compile(rounds, quantum_system=qs).lower(qs.qudits[0], 10**9)
    begun = time.perf_counter()
    found = low.shot_duration()
    assert time.perf_counter() - begun < 5.0
    assert found == low.duration + (10**9 + 10) * pulse.ns


@pytest.mark.level2
@pytest.mark.parametrize("seed", range(16))
def test_the_shot_is_the_sum_written_out_for_random_controllers(seed):
    import random

    rng = random.Random(seed)
    overhead = rng.choice([0.0, rng.uniform(0, 5000)])
    transfer = rng.choice([0.0, rng.uniform(0, 200)])
    period = rng.choice([None, float(rng.randrange(50, 5000))])
    reset = rng.choice([0.0, rng.uniform(0, 1e5)])
    n = rng.randrange(1, 50)
    controller = Controller(shot=Shot(overhead=overhead, result_transfer=transfer, period=period))
    qs = _system([controller])
    low = pulse.compile(rounds, quantum_system=qs).lower(qs.qudits[0], n)
    total = (
        Fraction(low.timing.latest_end_cycles, 2)
        + Fraction(repr(reset))
        + Fraction(overhead)
        + Fraction(transfer) * n
    )
    if period is not None:
        total = math.ceil(total / Fraction(period)) * Fraction(period)
    assert low.shot_duration(reset=reset) == pulse.Time(total)


def test_shot_duration_accepts_numpy_integers_and_refuses_bool():
    import numpy as np

    qs = _system([Controller()])
    low = pulse.compile(rounds, quantum_system=qs).lower(qs.qudits[0], 1)
    expected = low.shot_duration(reset=1000)
    assert low.shot_duration(reset=np.int64(1000)) == expected
    assert low.shot_duration(reset=np.int32(1000)) == expected
    with pytest.raises(pulse.InvalidTypeError):
        low.shot_duration(reset=np.bool_(True))
