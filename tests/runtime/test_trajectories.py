# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantum trajectories against the dense stepper.

The same program on the same system, once with the density matrix and once
with trajectories (one per shot): every level population of every qudit
agrees within its stated error (a bound at the confidence of four standard
errors, for any distribution of the trajectories' values), the error of a
spread value falls as one over the square root of the number of
trajectories, and a seed gives the same result every time. The model
chooses the stepper by the register's size.
"""

import math
import tracemalloc
from typing import Any

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import Coupling, MicrowaveDrive, PhysicalQudit, ResidualZZ
from cudaq_pulse.runtime import _trajectories
from cudaq_pulse.runtime._trajectories import _TrajectoryOscillatorModel, _TrajectoryResult

from tests.physics._sim import PASSES, cycles

# Every register of these tests is far below it: the dense stepper.
DENSE = 10**6


def _oscillator(dense_up_to, t1_us=0.4, t2_us=0.5):
    """A linear mode of 12 levels with loss and dephasing."""
    return pulse.quantum_system(
        name="oscillator",
        qudits={
            0: PhysicalQudit(
                0,
                5.0e9,
                t1_us,
                t2_us,
                anharmonicity_hz=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
        model=_TrajectoryOscillatorModel(levels={0: 12}, dense_up_to=dense_up_to),
    )


def _pair(dense_up_to, t1_us=1.0, t2_us=0.8, hot=(0.0, 0.0), levels=None):
    """Two transmons (of three levels unless *levels* says) with a residual
    ZZ, at thermal populations *hot*."""
    return pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(
                i,
                f,
                t1_us,
                t2_us,
                anharmonicity_hz=-2.5e8,
                thermal_population=p,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i, (f, p) in enumerate(zip((5.0e9, 5.3e9), hot, strict=True))
        },
        residual_zz=[ResidualZZ((0, 1), -3.0e6)],
        model=_TrajectoryOscillatorModel(levels=levels, dense_up_to=dense_up_to),
    )


@pulse.kernel
def displace_and_wait(q):
    d = get_drive_line(q)
    drive(d, square(cycles(200), 0.01))
    wait(d, cycles(100))


@pulse.kernel
def two_pulses_and_wait(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, gaussian(cycles(20), 0.2, cycles(5)))
    drive(d1, gaussian(cycles(20), 0.1, cycles(5)))
    wait(d0, cycles(150))
    wait(d1, cycles(150))


def _fock(n, levels=12):
    psi = np.zeros(levels, dtype=complex)
    psi[n] = 1.0
    return psi


def _run(qs, kernel, **options):
    lowered = pulse.compile(kernel, passes=PASSES).lower(*qs.qudits)
    return pulse.simulate(lowered, **options)


def _agree(dense, trajectories):
    """Every level population of every qudit of *trajectories* inside its
    stated error of *dense*, a bound at _CONFIDENCE for any distribution of
    the values. Returns the largest ratio to a quarter of the stated error
    and the levels checked where at least _EFFECTIVE trajectories carry the
    mean and where fewer do."""
    worst, by_error, by_bound = 0.0, 0, 0
    for q in dense.qudits:
        expected = dense.level_populations(q)
        means, errors, counts = trajectories._level_populations_with_errors(q)
        for level, (p, m, e, k) in enumerate(zip(expected, means, errors, counts, strict=True)):
            if k >= _trajectories._EFFECTIVE:
                by_error += 1
                assert abs(m - p) <= e, (q, level, p, m, e, k)
                worst = max(worst, 4.0 * abs(m - p) / e)
            else:
                by_bound += 1
                assert abs(m - p) <= e, (q, level, p, m, e, k)
    return worst, by_error, by_bound


def test_the_model_chooses_the_stepper_by_the_register_size():
    # Without decay no branch asks for a number of trajectories.
    dense = _run(_oscillator(DENSE, 0.0, 0.0), displace_and_wait, initial_state=_fock(2))
    assert type(dense) is pulse.SimulationResult
    traced = _run(
        _oscillator(11, 0.0, 0.0), displace_and_wait, initial_state=_fock(2), shots_count=4
    )
    assert type(traced) is _TrajectoryResult
    assert traced._trajectories == 4
    assert traced.records.shape == (4, 0)
    assert np.trace(traced.density_matrix).real == pytest.approx(1.0, abs=1e-12)
    # A register of 12 levels is dense up to a bound of 12.
    at_bound = _run(_oscillator(12), displace_and_wait, initial_state=_fock(2), shots_count=4)
    assert type(at_bound) is pulse.SimulationResult


@pytest.mark.parametrize("trajectories", [2000, 20000])
def test_a_decaying_driven_oscillator_equals_the_dense_stepper(trajectories):
    dense = _run(_oscillator(DENSE), displace_and_wait, initial_state=_fock(2))
    traced = _run(
        _oscillator(0),
        displace_and_wait,
        initial_state=_fock(2),
        shots_count=trajectories,
        seed=11,
    )
    assert _agree(dense, traced)[1] >= 6


@pytest.mark.parametrize("trajectories", [2000, 20000])
def test_two_transmons_equal_the_dense_stepper(trajectories):
    start = np.zeros(9, dtype=complex)
    start[0] = 1.0
    dense = _run(_pair(DENSE), two_pulses_and_wait, initial_state=start)
    traced = _run(
        _pair(0), two_pulses_and_wait, initial_state=start, shots_count=trajectories, seed=5
    )
    assert _agree(dense, traced)[1] >= 4


def test_the_error_falls_as_one_over_the_root_of_the_trajectories():
    errors = []
    for n in (2000, 20000):
        traced = _run(
            _oscillator(0), displace_and_wait, initial_state=_fock(2), shots_count=n, seed=3
        )
        errors.append(np.array(traced._level_populations_with_errors()[1][:6]))
    ratio = errors[0] / errors[1]
    # The spread levels' errors fall as one over the root of the count; a
    # level few trajectories reach falls faster, up to one over the count
    # (its error tends to 13.8 / n, a value none drew may be large).
    assert ratio[:5] == pytest.approx(np.full(5, math.sqrt(10.0)), rel=0.1)
    assert np.all((ratio > 0.9 * math.sqrt(10.0)) & (ratio < 11.0))


def test_a_program_without_decay_has_no_spread_and_equals_the_dense_stepper():
    start = np.zeros(9, dtype=complex)
    start[0] = 1.0
    dense = _run(_pair(DENSE, 0.0, 0.0), two_pulses_and_wait, initial_state=start)
    traced = _run(_pair(0, 0.0, 0.0), two_pulses_and_wait, initial_state=start, shots_count=3)
    for q in (0, 1):
        means, errors, _ = traced._level_populations_with_errors(q)
        assert np.ptp(traced._populations[traced._mode(q)], axis=0).max() <= 1e-15
        # Three trajectories carry too little for a standard error: a bound.
        assert all(e > 0.5 for e in errors)
        assert means == pytest.approx(dense.level_populations(q), abs=1e-9)


def test_a_seed_gives_the_same_trajectories_however_they_are_grouped(monkeypatch):
    def once():
        return _run(
            _oscillator(0), displace_and_wait, initial_state=_fock(2), shots_count=300, seed=7
        )

    first, second = once(), once()
    assert np.array_equal(first.density_matrix, second.density_matrix)
    # Groups of 7 trajectories: each trajectory's draws are its own, and each
    # of the program's two constant generators (the square, the wait) is
    # diagonalized once for the branches and all 43 groups.
    monkeypatch.setattr(_trajectories, "_GROUP_AMPLITUDES", 7 * 12)
    eig = np.linalg.eig
    diagonalized = []
    monkeypatch.setattr(np.linalg, "eig", lambda m: diagonalized.append(m.tobytes()) or eig(m))
    grouped = once()
    assert len(diagonalized) == len(set(diagonalized)) == 2
    for a, b in zip(first._populations, grouped._populations, strict=True):
        assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_a_trajectory_starts_and_runs_the_same_whatever_the_count():
    # A mixed start draws each trajectory's start from its own row of draws:
    # the first 300 of 600 trajectories are the 300 of a call of 300: the same
    # jumps, and values equal to 1e-12 (a group of another size may sum in
    # another order).
    mixed = np.diag(np.array([0.7, 0.2, 0.1] + [0.0] * 9, dtype=complex))
    few, more = (
        _run(_oscillator(0), displace_and_wait, initial_state=mixed, shots_count=n, seed=2)
        for n in (300, 600)
    )
    np.testing.assert_allclose(few._populations[0], more._populations[0][:300], rtol=0, atol=1e-12)
    later = more._jumps[:300]
    assert [[c for _, c in t] for t in few._jumps] == [[c for _, c in t] for t in later]
    np.testing.assert_allclose(
        [time for t in few._jumps for time, _ in t],
        [time for t in later for time, _ in t],
        rtol=1e-12,
    )


def test_a_group_holds_its_own_states_only(monkeypatch):
    # Groups of 50 trajectories on 100 levels, the density matrix formed:
    # memory grows by the trajectories' populations and jumps, not by their
    # states (100 amplitudes, 1,600 bytes, each).
    monkeypatch.setattr(_trajectories, "_GROUP_AMPLITUDES", 100 * 50)
    monkeypatch.setattr(_trajectories, "_unresolved", lambda n, q, names: 0.0)
    qs = _register((20, 5), False, 0)
    lowered = pulse.compile(fill_two, passes=PASSES).lower(*qs.qudits)
    peaks = []
    for n in (1000, 4000):
        tracemalloc.start()
        try:
            traced = pulse.simulate(lowered, initial_state=_fock(0, 100), shots_count=n, seed=1)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        assert traced._projectors.shape == (100, 100)
    assert (peaks[1] - peaks[0]) / 3000 < 800


def test_a_mixed_initial_state_is_drawn_per_trajectory():
    thermal = np.diag(np.array([0.7, 0.2, 0.1] + [0.0] * 9, dtype=complex))
    dense = _run(_oscillator(DENSE), displace_and_wait, initial_state=thermal)
    traced = _run(
        _oscillator(0), displace_and_wait, initial_state=thermal, shots_count=2000, seed=2
    )
    assert _agree(dense, traced)[1] >= 5


@pulse.kernel
def measured_after_an_expectation(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(cycles(20), 0.01))
    sync(d, r)
    n = expectation(q, _number)
    readout(r, square(cycles(40), 0.1))
    return n


def _number(a):
    return a.conj().T @ a


def test_what_trajectories_do_not_take_yet_is_refused_by_name():
    qs = _oscillator(0)
    with pytest.raises(pulse.UnsupportedError, match="do not take measurements in a program that"):
        _run(qs, measured_after_an_expectation, initial_state=_fock(0), shots_count=4)
    with pytest.raises(pulse.InvalidValueError, match="one per shot; pass shots_count"):
        _run(qs, displace_and_wait, initial_state=_fock(0))
    with pytest.raises(pulse.UnsupportedError, match="backend='cpu'"):
        _run(qs, displace_and_wait, initial_state=_fock(0), shots_count=4, backend="gpu")


def _hopping(a, b):
    return a.conj().T @ b


def test_a_coupling_that_states_its_own_operator_runs_on_trajectories():
    """Without decay every trajectory holds the dense stepper's state (to
    the integration error of the default step)."""
    qs = _pair(0, 0.0, 0.0).replace(couplings=[Coupling((0, 1), 2.0e6, operator=_hopping)])
    traced = _run(qs, two_pulses_and_wait, shots_count=4)
    assert type(traced) is _TrajectoryResult
    model = _TrajectoryOscillatorModel(dense_up_to=DENSE)
    dense = _run(qs.replace(model=model), two_pulses_and_wait)
    assert type(dense) is pulse.SimulationResult
    assert float(np.abs(traced.density_matrix - dense.density_matrix).max()) < 1e-5
    # The term acts: it moves the state from the uncoupled pair's.
    alone = _run(qs.replace(couplings=[]), two_pulses_and_wait, shots_count=4)
    assert float(np.abs(traced.density_matrix - alone.density_matrix).max()) > 1e-3
    with pytest.raises(pulse.UnsupportedError, match="backend='cpu'"):
        _run(qs, two_pulses_and_wait, shots_count=4, backend="gpu")


def _storage_and_buffer(dense_up_to):
    """A storage mode and a fast-decaying buffer, as a cat qubit has."""
    qudits = {
        0: PhysicalQudit(
            0,
            5.0e9,
            0.4,
            0.5,
            anharmonicity_hz=0.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
        1: PhysicalQudit(
            1,
            7.5e9,
            0.05,
            0.08,
            anharmonicity_hz=0.0,
            label="buffer",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
    }
    model = _TrajectoryOscillatorModel(levels={0: 8, 1: 4}, dense_up_to=dense_up_to)
    return pulse.quantum_system(name="storage_buffer", qudits=qudits, model=model)


@pulse.kernel
def fill_both(s, b):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    drive(ds, square(cycles(20), 0.01))
    drive(db, square(cycles(20), 0.02))
    wait(ds, cycles(20))
    wait(db, cycles(20))


def test_a_count_too_small_for_a_rare_branch_is_refused_and_the_named_count_agrees():
    start = _fock(0, 32)
    # The buffer's dephasing projects a trajectory onto its level 1: a branch
    # of probability 0.0036 that 200 trajectories would most likely all miss,
    # stating an error far below what that branch moves.
    with pytest.raises(pulse.InvalidValueError) as refused:
        _run(_storage_and_buffer(0), fill_both, initial_state=start, shots_count=200, seed=1)
    message = str(refused.value)
    assert message.startswith("200 trajectories cannot resolve a branch of probability 0.0036 ")
    assert "(dephasing on qudit 1 ('buffer')); use at least " in message
    need = int(message.split("use at least ")[1].split(",")[0])
    dense = _run(_storage_and_buffer(DENSE), fill_both, initial_state=start)
    traced = _run(_storage_and_buffer(0), fill_both, initial_state=start, shots_count=need, seed=1)
    assert traced._unresolved == 0.0
    assert _agree(dense, traced)[1] >= 6
    # One fewer is refused again.
    with pytest.raises(pulse.InvalidValueError, match="use at least "):
        _run(_storage_and_buffer(0), fill_both, initial_state=start, shots_count=need - 1)


def test_the_count_a_program_needs_resolves_every_branch_or_states_it():
    reach = _trajectories._reach()
    assert 55.6 < reach < 55.8
    names = ["decay", "dephasing", "rare"]
    # A branch far below what n trajectories state is added to every error.
    assert _trajectories._unresolved(200, [0.5, 0.4, 1e-9], names) == pytest.approx(1e-9)
    # One between is refused, with the count that resolves it.
    with pytest.raises(pulse.InvalidValueError, match=r"\(rare\); use at least 15467$"):
        _trajectories._unresolved(200, [0.5, 0.4, 0.0036], names)
    assert _trajectories._unresolved(15467, [0.5, 0.4, 0.0036], names) == 0.0
    # The negligible bound is 1 / (60 sqrt(n)): 0.00118 at 200, so 0.002 is
    # refused.
    assert _trajectories._negligible(200) == pytest.approx(1 / (60 * math.sqrt(200)))
    with pytest.raises(pulse.InvalidValueError, match=r"\(rare\); use at least 27840$"):
        _trajectories._unresolved(200, [0.5, 0.4, 0.002], names)
    # More trajectories never refuse a branch that fewer resolved.
    for n in (15467, 10**5, 10**7):
        _trajectories._unresolved(n, [0.5, 0.4, 0.0036], names)


def test_each_mean_states_its_error_and_the_trajectories_that_carry_it():
    rng = np.random.default_rng(4)
    n = 4000
    spread = rng.random(n)
    rare = np.zeros(n)
    rare[:3] = 1.0
    almost_one = 1.0 - rare
    per = np.stack([spread, rare, almost_one, np.zeros(n)], axis=1)
    means, errors, counts = _trajectories._estimate(per, 0.0, 1.0, 0.0)
    standard = per.std(axis=0, ddof=1) / math.sqrt(n)
    # Many trajectories carry a spread value: about 4.5 standard errors
    # (the betting interval's sqrt(2 log(2 / alpha)) = 4.55).
    assert counts[0] > 2500
    assert 4.0 * standard[0] < errors[0] < 5.0 * standard[0]
    # Three carry the rare value, and three its complement: the same error
    # either way, larger than four standard errors (a value none drew may be
    # large).
    assert counts[1] == pytest.approx(3.0)
    assert counts[2] == pytest.approx(3.0)
    assert errors[2] == pytest.approx(errors[1], rel=1e-3)
    assert errors[1] > 4 * standard[1]
    # A value no trajectory moves states about log(2 / alpha) / (c n).
    least = math.log(2.0 / (1.0 - _trajectories._CONFIDENCE)) / (_trajectories._BET_CAP * n)
    assert errors[3] == pytest.approx(least, rel=0.05)
    # The range scales the error; the probability of unresolved branches is
    # added to every error; the same values give the same errors.
    assert _trajectories._estimate(3.0 * per - 1.0, -1.0, 2.0, 0.0)[1] == pytest.approx(
        3.0 * errors, rel=1e-9
    )
    assert _trajectories._estimate(per, 0.0, 1.0, 1e-3)[1] == pytest.approx(errors + 1e-3)
    assert np.array_equal(_trajectories._estimate(per, 0.0, 1.0, 0.0)[1], errors)


def _lowest_by_definition(y):
    """The lower end of the betting interval of the values *y* in [0, 1],
    term by term from Waudby-Smith and Ramdas 2023 (hedged capital, fixed n,
    predictable plug-in bets, priors 1/2 and 1/4, bets capped at c / m), by
    bisection: (a, b) with the capital at least 2 / alpha at a and below it
    at b; (0, 0) where 0 is in the interval."""
    n, target = len(y), math.log(2.0 / (1.0 - _trajectories._CONFIDENCE))
    cap = _trajectories._BET_CAP

    def log_capital(m):
        total, sums, squares = 0.0, 0.0, 0.0
        for i, x in enumerate(y):
            spread = (0.25 + squares) / (i + 1)  # of the i values before this one
            bet = math.sqrt(2.0 * target / (n * spread))
            if m > 0.0:
                bet = min(bet, cap / m)
            total += math.log1p(bet * (x - m))
            sums += x
            squares += (x - (0.5 + sums) / (i + 2)) ** 2
        return total

    if log_capital(0.0) < target:
        return 0.0, 0.0
    a, b = 0.0, 1.0
    for _ in range(60):
        m = 0.5 * (a + b)
        a, b = (m, b) if log_capital(m) >= target else (a, m)
    return a, b


@pytest.mark.parametrize("n", [2, 5, 40, 300])
def test_the_interval_ends_are_those_of_its_definition(n):
    rng = np.random.default_rng(n)
    columns = [
        rng.random(n),
        rng.random(n) ** 6,
        (rng.random(n) < 0.05) * 1.0,
        np.full(n, 0.37),
        np.where(rng.random(n) < 0.02, rng.random(n), 1e-6),
    ]
    y = np.stack(columns, axis=1)
    ends = _trajectories._lowest_mean(y)
    for j, column in enumerate([*columns, *(1.0 - c for c in columns)]):
        a, b = _lowest_by_definition(column)
        # Never inside the interval, and short of its end by at most the
        # root's tolerance of the distance from the mean.
        assert ends[j] <= b
        assert ends[j] >= a - 2 * _trajectories._ROOT_TOLERANCE * abs(column.mean() - a)


def _bulk_and_spikes(seed, n, columns):
    """A rare level's values per trajectory: a bulk of tiny values (mean
    1e-5) and, with probability 0.005, a spike of 5e-3 u**4 (u uniform), as
    a level that only rare jumps reach gives them; and their mean."""
    rng = np.random.default_rng(seed)
    bulk = rng.exponential(1e-5, (n, columns))
    spikes = 5e-3 * rng.random((n, columns)) ** 4
    per = np.where(rng.random((n, columns)) < 0.005, spikes, bulk)
    return per, 0.995 * 1e-5 + 0.005 * 5e-3 / 5


def test_the_stated_error_holds_at_its_confidence_for_skewed_values():
    # 20,000 means of 2,000 trajectories each, where about 34 trajectories
    # carry each mean and four standard errors miss 6 % of them. At
    # _CONFIDENCE about 1.3 misses are expected; 6 or more has probability
    # 1e-3 (Poisson).
    n, columns, misses, standard_misses = 2000, 1000, 0, 0
    for seed in range(20):
        per, mean = _bulk_and_spikes(seed, n, columns)
        means, errors, counts = _trajectories._estimate(per, 0.0, 1.0, 0.0)
        standard = per.std(axis=0, ddof=1) / math.sqrt(n)
        misses += int(np.sum(np.abs(means - mean) > errors))
        standard_misses += int(np.sum(np.abs(means - mean) > 4.0 * standard))
        assert np.median(counts) >= _trajectories._EFFECTIVE
    assert standard_misses > 500
    assert misses <= 5


# Trajectories 0 to 7 of 400 of the decaying oscillator, seed 7: their jumps
# (time in ns, 0 decay / 1 dephasing), the mean populations and trajectory
# 3's, as an x86_64 build gives them. Every platform takes the same jumps
# and gives the same values to 1e-12.
JUMPS = [
    [(42.14679773065831, 1)],
    [(9.849566724373382, 1)],
    [
        (22.97522547178943, 1),
        (80.47496387822822, 0),
        (127.31304327657571, 1),
        (260.7094081826469, 0),
    ],
    [(139.60045088036324, 1)],
    [
        (108.079040678032, 1),
        (135.38166906443087, 1),
        (141.73200004150743, 1),
        (213.75279419552214, 1),
        (229.4793628529624, 1),
        (236.35947731854185, 0),
        (250.34765485347233, 1),
    ],
    [
        (12.269763110882348, 1),
        (37.53158007256752, 1),
        (114.77348758953167, 0),
        (123.80533468111861, 0),
        (173.63146985757604, 1),
        (268.45069005663106, 1),
        (277.9794655428702, 1),
        (293.81808230196134, 0),
    ],
    [],
    [(17.847207662128994, 1), (289.711804140317, 0)],
]
MEANS = [
    0.33954532780795615,
    0.22227280854203993,
    0.18306933004868844,
    0.13024974419581636,
    0.0825011738722697,
    0.03185967374743726,
    0.007142590851604545,
    0.0018510187688249105,
    0.0011458077387135614,
    0.0003298083090839931,
    3.1454846822106545e-05,
    1.2612707426223327e-06,
]
THIRD = [
    0.13263018973274274,
    0.6914460243062333,
    0.1320351499001091,
    0.02591567192276603,
    0.01665733113976254,
    0.0012832473864555491,
    3.204591936886776e-05,
    3.379812604013783e-07,
    1.7068483187303788e-09,
    4.447113771606418e-12,
    6.276544849452434e-15,
    5.208529532030054e-18,
]


def test_a_seed_gives_the_same_jumps_and_values_on_every_platform():
    traced = _run(
        _oscillator(0), displace_and_wait, initial_state=_fock(2), shots_count=400, seed=7
    )
    for k, recorded in enumerate(JUMPS):
        taken = traced._jumps[k]
        assert [c for _, c in taken] == [c for _, c in recorded], k
        assert [t for t, _ in taken] == pytest.approx([t for t, _ in recorded], rel=1e-12)
    means = traced._level_populations_with_errors()[0]
    assert means == pytest.approx(MEANS, rel=0, abs=1e-12)
    assert traced._populations[0][3].tolist() == pytest.approx(THIRD, rel=0, abs=1e-12)


@pulse.kernel
def two_long_gaussians(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, gaussian(cycles(60), 0.08, cycles(15)))
    drive(d1, gaussian(cycles(60), 0.05, cycles(15)))


GROUND = np.eye(9, dtype=complex)[0]
MIXED = np.diag(np.array([0.5, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.2, 0.0], dtype=complex))


@pytest.mark.parametrize(
    ("kernel", "start", "hot"),
    [
        (two_long_gaussians, GROUND, (0.0, 0.0)),
        (two_pulses_and_wait, GROUND, (0.0, 0.0)),
        # Mixed starts: the branches weigh each start by its probability.
        (two_pulses_and_wait, MIXED, (0.0, 0.0)),
        (two_pulses_and_wait, None, (0.15, 0.03)),
    ],
    ids=["gaussians", "pulses_and_wait", "mixed", "thermal"],
)
def test_the_first_jump_probabilities_equal_the_share_of_trajectories_that_take_them(
    kernel, start, hot
):
    n = 8000
    traced = _run(_pair(0, 0.2, 0.15, hot), kernel, initial_state=start, shots_count=n, seed=9)
    firsts = [taken[0][1] for taken in traced._jumps if taken]
    for c, q in enumerate(traced._branches):
        share = firsts.count(c) / n
        assert abs(q - share) <= 4 * math.sqrt(share * (1 - share) / n), (c, q, share)


def _factor(mode, matrix):
    """A single-mode factor as the native operator program lists it."""
    data = np.column_stack([matrix.real.ravel(order="F"), matrix.imag.ravel(order="F")])
    return (mode, matrix.shape[0], data.ravel().tolist())


def test_the_operators_apply_mode_by_mode_as_the_dense_matrices_do():
    from cudaq_pulse.runtime.simulate import _full_operator

    rng = np.random.default_rng(12)
    dims = (4, 3, 2)

    def matrix(d):
        return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

    def diagonal(d):
        return np.diag(rng.normal(size=d)).astype(complex)

    lowering = np.diag(np.sqrt(np.arange(1, 3)), 1).astype(complex)
    static = [
        [_factor(0, matrix(4))],
        [_factor(1, matrix(3)), _factor(1, matrix(3))],
        [_factor(0, diagonal(4)), _factor(2, diagonal(2))],
        [_factor(0, matrix(4)), _factor(2, matrix(2))],
        [],
    ]
    hamiltonian = [(0.3 * i - 0.2, 0.1 * i, 0, None, f) for i, f in enumerate(static)]
    collapse = [
        (0.7, 0.0, 0, None, [_factor(1, lowering)]),
        (0.2, 0.1, 0, None, [_factor(0, diagonal(4))]),
        (0.1, 0.0, 0, None, [_factor(1, lowering), _factor(2, matrix(2))]),
    ]
    operators = _trajectories._Operators(dims, hamiltonian, collapse, 0.0, 1.0)
    dense = sum((re + 1j * im) * _full_operator(f, dims) for re, im, _, _, f in hamiltonian)
    jumps = [(re + 1j * im) * _full_operator(f, dims) for re, im, _, _, f in collapse]
    dense = dense - 0.5j * sum(c.conj().T @ c for c in jumps)
    psi = rng.normal(size=(24, 5)) + 1j * rng.normal(size=(24, 5))
    # Fewer multiplications per column than one dense product: mode by mode.
    assert operators.static is None
    assert np.allclose(operators.apply(psi, np.zeros(0)), dense @ psi, rtol=0, atol=1e-12)
    assert np.allclose(operators.matrix(np.zeros(0)), dense, rtol=0, atol=1e-12)
    for c, jump in enumerate(jumps):
        assert np.allclose(operators.jump(c, psi), jump @ psi, rtol=0, atol=1e-12)
    # The ZZ-like product of diagonal factors is one diagonal; the other
    # product of two modes, and the jump on two, stay products.
    assert operators.has_diagonal
    assert len(operators.products) == 2


def _ladder(d):
    return np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)


def _exchange_register(dims):
    """Modes 0 and 1 with a static ZZ, a static product a b^+ (not
    diagonal), a jump on each mode and one on both, and driven rows: an
    exchange a^2 b^+ and its conjugate, and a drive on mode 0."""
    a, b = _ladder(dims[0]), _ladder(dims[1])
    na, nb = a.conj().T @ a, b.conj().T @ b
    static = [
        (0.3, 0.0, 0, None, [_factor(0, na)]),
        (0.2, 0.0, 0, None, [_factor(0, na), _factor(1, nb)]),
        (0.1, 0.05, 0, None, [_factor(0, a), _factor(1, b.conj().T)]),
    ]
    driven = [
        [_factor(0, a @ a), _factor(1, b.conj().T)],
        [_factor(0, a.conj().T @ a.conj().T), _factor(1, b)],
        [_factor(0, a + a.conj().T)],
    ]
    collapse = [
        (0.4, 0.0, 0, None, [_factor(1, b)]),
        (0.2, 0.0, 0, None, [_factor(0, a)]),
        (0.1, 0.0, 0, None, [_factor(0, a), _factor(1, b)]),
    ]
    hamiltonian = static + [(0.0, 0.0, 1, [0.0, 1.0], f) for f in driven]
    operators = _trajectories._Operators(dims, hamiltonian, collapse, 0.0, 1.0)
    return operators, static, driven, collapse


@pytest.mark.parametrize(
    ("dims", "dense"), [((8, 3), True), ((4, 4, 4), False), ((3, 1000), False)]
)
def test_h_eff_is_one_dense_matrix_on_a_small_coupled_register_only(dims, dense):
    """On 8 x 3 levels the products mode by mode take more multiplications
    per column than one dense product, and H_eff is held dense as well; on 4
    x 4 x 4, fewer; on 3 x 1000, more, but the register is over
    _DENSE_UP_TO. Every way gives the dense reference, a coefficient at
    zero (its row left out) included; a product on one column, or on few
    with the matrix to form, stays mode by mode."""
    from cudaq_pulse.runtime.simulate import _full_operator

    operators, static, driven, collapse = _exchange_register(dims)
    assert (operators.static is not None) is dense
    if dims == (3, 1000):
        assert operators.dim * operators.dim <= operators.multiplications
        return
    rng = np.random.default_rng(5)
    dim = operators.dim
    jumps = [(re + 1j * im) * _full_operator(f, dims) for re, im, _, _, f in collapse]
    reference = sum((re + 1j * im) * _full_operator(f, dims) for re, im, _, _, f in static)
    reference = reference - 0.5j * sum(c.conj().T @ c for c in jumps)
    for coefficients in (np.array([0.2, -0.7, 1.3]), np.array([0.2, -0.7, 0.0]), np.zeros(3)):
        rows = zip(coefficients, driven, strict=True)
        expected = reference + sum(v * _full_operator(f, dims) for v, f in rows)
        assert np.allclose(operators.matrix(coefficients), expected, rtol=0, atol=1e-12)
        formed = 4 * np.count_nonzero(coefficients) * dim * dim
        for columns in (1, 2, 64):
            psi = rng.normal(size=(dim, columns)) + 1j * rng.normal(size=(dim, columns))
            out = operators.apply(psi, coefficients)
            assert np.allclose(out, expected @ psi, rtol=0, atol=1e-12)
            product = operators.at(coefficients, columns, uses=2)
            assert np.allclose(product(psi), expected @ psi, rtol=0, atol=1e-12)
            # Held dense: one product unless the matrix to form outweighs it.
            pays = formed + columns * dim * dim <= columns * operators.multiplications
            assert _one_product(operators.at(coefficients, columns)) is bool(dense and pays)
    if dense:
        # Without driven coefficients the static matrix needs no forming;
        # on one column a matrix to form costs more than the products.
        assert _one_product(operators.at(np.zeros(3), 1))
        assert not _one_product(operators.at(np.array([0.2, -0.7, 1.3]), 1))


def _one_product(product):
    """Whether *product* is one dense matrix's product."""
    return isinstance(getattr(product, "__self__", None), np.ndarray)


def _driven_decay(steps, window=12.0):
    """One decaying mode of 4 levels under a drive that varies on every step
    (0.4 sin(pi t / window)**2 on a + a^+): every step an RK4 step."""
    lowering = np.diag(np.sqrt(np.arange(1, 4)), 1).astype(complex)
    number = lowering.conj().T @ lowering
    operators = _trajectories._Operators(
        (4,),
        [
            (0.05, 0.0, 0, None, [_factor(0, number)]),
            (0.0, 0.0, 1, [0.0, window], [_factor(0, lowering + lowering.conj().T)]),
        ],
        [(0.5, 0.0, 0, None, [_factor(0, lowering)])],
        0.0,
        window,
    )
    # The drive's values are set below, not evaluated from a callback.
    operators.driven.clear()
    unravel = _trajectories._Unravelling(operators, 0.0, window, steps, np.random.SeedSequence(3))
    h = window / steps
    times = np.arange(steps)[:, None] * h + np.array([0.0, 0.5, 1.0]) * h
    unravel.values = (0.4 * np.sin(math.pi * times / window) ** 2)[None, :, :]
    unravel.runs = unravel._runs(unravel.values)
    start = np.eye(4, dtype=complex)[:, 2:3]
    totals = np.zeros(1)
    unravel.first_jumps(start, totals)
    unravel.streams, unravel.log, unravel.thresholds = {}, [[]], np.array([0.7])
    final = unravel._group(start, np.array([0]))[:, 0]
    return unravel.log[0], final / np.linalg.norm(final), totals[0]


def test_jumps_inside_varying_steps_agree_with_steps_64_times_finer():
    # 48 steps of 0.25 ns: six jumps, each inside a step. The crossing on the
    # step's cubic interpolant, the rest of the step after a jump (its
    # coefficients interpolated) and the branch integral by the trapezoid
    # rule converge as the finer steps do.
    jumps, final, branch = _driven_decay(48)
    fine_jumps, fine_final, fine_branch = _driven_decay(48 * 64)
    assert len(jumps) == len(fine_jumps) == 6
    assert [t for t, _ in jumps] == pytest.approx([t for t, _ in fine_jumps], rel=0, abs=5e-4)
    assert np.abs(final - fine_final).max() < 1e-4
    assert abs(branch - fine_branch) < 3e-3


def test_a_register_too_large_to_diagonalize_steps_its_constant_runs(monkeypatch):
    monkeypatch.setattr(_trajectories, "_EXACT_RUNS_UP_TO", 0)
    dense = _run(_oscillator(DENSE), displace_and_wait, initial_state=_fock(2))
    traced = _run(
        _oscillator(0), displace_and_wait, initial_state=_fock(2), shots_count=2000, seed=11
    )
    assert _agree(dense, traced)[1] >= 6


def test_the_density_matrix_is_formed_when_read_and_only_below_its_bound(monkeypatch):
    traced = _run(
        _oscillator(0), displace_and_wait, initial_state=_fock(2), shots_count=300, seed=7
    )
    assert "_density" not in traced.__dict__ or traced.__dict__["_density"] is None
    rho = traced.density_matrix
    assert np.real(np.diagonal(rho)) == pytest.approx(traced.level_populations(), abs=1e-12)
    assert traced.density_matrix is rho
    monkeypatch.setattr(_trajectories, "_DENSITY_UP_TO", 11)
    above = _run(_oscillator(0), displace_and_wait, initial_state=_fock(2), shots_count=300, seed=7)
    assert above._projectors is None
    with pytest.raises(pulse.UnsupportedError, match="holds no density matrix"):
        above.density_matrix  # noqa: B018
    assert above.level_populations() == pytest.approx(traced.level_populations(), abs=1e-15)


def _register(levels, exchange, dense_up_to):
    """A storage mode, a fast-decaying buffer and (with three entries in
    *levels*) a transmon ancilla, with a ZZ term and, if *exchange*, an
    exchange coupling of storage and buffer."""
    spec = [
        (5.0e9, 0.4, 0.5, 0.0, "storage"),
        (7.5e9, 0.05, 0.08, 0.0, "buffer"),
        (6.0e9, 1.0, 0.8, -2.5e8, "ancilla"),
    ]
    qudits = {
        i: PhysicalQudit(
            i,
            f,
            t1,
            t2,
            anharmonicity_hz=a,
            label=label,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
        for i, (f, t1, t2, a, label) in enumerate(spec[: len(levels)])
    }
    zz = ResidualZZ((0, len(levels) - 1), -1.0e6)
    return pulse.quantum_system(
        name="register",
        qudits=qudits,
        residual_zz=[zz],
        couplings=[Coupling((0, 1), strength_hz=2.0e6)] if exchange else [],
        model=_TrajectoryOscillatorModel(levels=dict(enumerate(levels)), dense_up_to=dense_up_to),
    )


@pulse.kernel
def fill_two(s, b):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    drive(ds, square(cycles(20), 0.05))
    drive(db, square(cycles(20), 0.05))
    wait(ds, cycles(20))
    wait(db, cycles(20))


@pulse.kernel
def fill_three(s, b, a):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    da = get_drive_line(a)
    drive(ds, square(cycles(20), 0.05))
    drive(db, square(cycles(20), 0.05))
    drive(da, gaussian(cycles(20), 0.1, cycles(5)))
    wait(ds, cycles(20))
    wait(db, cycles(20))
    wait(da, cycles(20))


def _needed(levels, exchange, kernel, start):
    """The number of trajectories the program asks for, from its refusal of 200."""
    with pytest.raises(pulse.InvalidValueError) as refused:
        _run(_register(levels, exchange, 0), kernel, initial_state=start, shots_count=200)
    return int(str(refused.value).split("use at least ")[1].split(",")[0])


# Without an exchange coupling every run of these programs is constant and
# exact; a coupling that turns all the time makes every step an RK4 step,
# which the mode-by-mode products' own test covers.
@pytest.mark.parametrize("levels", [(20, 5), (30, 5)])
def test_registers_of_100_and_150_levels_equal_the_dense_stepper(levels):
    start = _fock(0, levels[0] * levels[1])
    n = _needed(levels, False, fill_two, start)
    dense = _run(_register(levels, False, DENSE), fill_two, initial_state=start)
    traced = _run(_register(levels, False, 0), fill_two, initial_state=start, shots_count=n, seed=1)
    assert _agree(dense, traced)[1] >= 10


def test_a_thermal_register_starts_level_by_level():
    def hot(dense_up_to):
        qudit = PhysicalQudit(
            0,
            5.0e9,
            0.4,
            0.5,
            anharmonicity_hz=0.0,
            thermal_population=0.02,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
        model = _TrajectoryOscillatorModel(levels={0: 12}, dense_up_to=dense_up_to)
        return pulse.quantum_system(name="hot", qudits={0: qudit}, model=model)

    dense = _run(hot(DENSE), displace_and_wait)
    traced = _run(hot(0), displace_and_wait, shots_count=4000, seed=6)
    assert _agree(dense, traced)[1] >= 5
    # Two qudits of 4 and 3 levels, each at its own population: drawn qudit
    # by qudit in the dense stepper's order.
    pair = {"hot": (0.15, 0.08), "levels": {0: 4, 1: 3}}
    two = _run(_pair(0, **pair), two_pulses_and_wait, shots_count=5000, seed=6)
    assert _agree(_run(_pair(DENSE, **pair), two_pulses_and_wait), two)[1] >= 5
    # Every level is started in; the branches are found from the levels above
    # the negligible bound, and the others' probability counts in every
    # stated error.
    ratio = 0.02 / 0.98
    levels = ratio ** np.arange(12) / np.sum(ratio ** np.arange(12))
    below = levels[levels <= _trajectories._negligible(4000)]
    assert len(below) == 9
    assert traced._unresolved == pytest.approx(below.sum(), rel=1e-9)


@pulse.kernel
def fill_three_squares(s, b, a):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    da = get_drive_line(a)
    drive(ds, square(cycles(20), 0.05))
    drive(db, square(cycles(20), 0.05))
    drive(da, square(cycles(20), 0.1))
    wait(ds, cycles(20))
    wait(db, cycles(20))
    wait(da, cycles(20))


# The density-matrix stepper's level populations of fill_three_squares on the
# 24 x 5 x 3 register from its ground state, recorded (a slow simulation):
# storage, buffer, ancilla.
REGISTER_360 = (
    [
        0.7939583102372965,
        0.1831850005104381,
        0.021133055711022235,
        0.0016253748873657605,
        9.375968118108735e-05,
        4.326918324513953e-06,
        1.6640638453941978e-07,
        5.485603140123477e-09,
        1.5823286187761397e-10,
        4.0571983788985224e-12,
        9.362849331279855e-14,
        1.9642953838524062e-15,
        3.777692300210652e-17,
        6.7064666447159985e-19,
        1.1055686181405153e-20,
        1.701076153609244e-22,
        2.4538179483765922e-24,
        3.331510117368091e-26,
        4.271942516167631e-28,
        5.189643268569973e-30,
        5.989382302809427e-32,
        6.583337885895306e-34,
        6.907364799955248e-36,
        6.978173306001295e-38,
    ],
    [
        0.8733700699303597,
        0.11824909452857146,
        0.008007066886360357,
        0.00036168094542744756,
        1.2087709282736451e-05,
    ],
    [0.3165785637304563, 0.682063733542489, 0.0013577027270561795],
)


class _Recorded:
    """The recorded populations in the shape ``_agree`` reads."""

    qudits = (0, 1, 2)

    def level_populations(self, q):
        return REGISTER_360[q]


def test_a_register_of_360_levels_equals_the_dense_stepper(monkeypatch):
    held = []

    class Recorded(_trajectories._Operators):
        def __init__(self, *args):
            super().__init__(*args)
            held.append(self.static)

    monkeypatch.setattr(_trajectories, "_Operators", Recorded)
    start = _fock(0, 360)
    assert _needed((24, 5, 3), False, fill_three_squares, start) == 5530
    traced = _run(
        _register((24, 5, 3), False, 0),
        fill_three_squares,
        initial_state=start,
        shots_count=5530,
        seed=1,
    )
    assert _agree(_Recorded(), traced)[1] >= 15
    # Mode by mode: its products take fewer multiplications than a dense one.
    assert held and all(static is None for static in held)


@pulse.kernel
def excite_then_read(q0, q1):
    """One drive, a readout inside the program, and one of each qudit at
    its end."""
    d0, d1 = get_drive_line(q0), get_drive_line(q1)
    r0, r1 = get_readout_line(q0), get_readout_line(q1)
    drive(d0, square(cycles(40), 0.04))
    drive(d1, square(cycles(40), 0.02))
    sync(d0, d1, r0, r1)
    first = readout(r0, square(cycles(100), 0.1))
    sync(d0, d1, r0, r1)
    drive(d0, square(cycles(40), 0.03))
    sync(d0, d1, r0, r1)
    second = readout(r0, square(cycles(100), 0.1))
    other = readout(r1, square(cycles(100), 0.1))
    return first, second, other


@pulse.kernel
def read_then_choose(q0, q1):
    """The arm a readout of one qudit chooses drives the other."""
    d0, d1 = get_drive_line(q0), get_drive_line(q1)
    r0, r1 = get_readout_line(q0), get_readout_line(q1)
    drive(d0, square(cycles(40), 0.04))
    sync(d0, d1, r0, r1)
    m = readout(r0, square(cycles(100), 0.1))
    sync(d0, d1, r0, r1)
    if m:
        drive(d1, square(cycles(40), 0.078))
    else:
        wait(d1, cycles(40))
    sync(d0, d1, r0, r1)
    return m, readout(r1, square(cycles(100), 0.1))


@pulse.kernel
def read_in_rounds(q0, q1):
    """Six rounds of a drive and a readout, each round's outcome choosing
    the next drive."""
    d0, d1 = get_drive_line(q0), get_drive_line(q1)
    r0, r1 = get_readout_line(q0), get_readout_line(q1)
    for _ in range(6):
        drive(d0, square(cycles(40), 0.02))
        sync(d0, d1, r0, r1)
        m = readout(r0, square(cycles(60), 0.1))
        sync(d0, d1, r0, r1)
        if m:
            drive(d0, square(cycles(40), 0.078))
            drive(d1, square(cycles(40), 0.04))
        sync(d0, d1, r0, r1)


def _records_agree(dense, traced):
    """The share of the trajectories that drew each branch, inside the
    betting interval of the probability the dense stepper gives it."""
    assert [m.readout for m in traced.measurements] == [m.readout for m in dense.measurements]
    assert [m.end_ns for m in traced.measurements] == [m.end_ns for m in dense.measurements]
    expected = {b.levels: b.probability for b in dense.branches}
    drawn = {b.levels: b.probability for b in traced.branches}
    assert set(drawn) <= set(expected)
    assert sum(drawn.values()) == pytest.approx(1.0)
    rows = [tuple(row) for row in traced.records.tolist()]
    checked = 0
    for levels, p in expected.items():
        per = np.array([[float(row == levels)] for row in rows])
        assert drawn.get(levels, 0.0) == pytest.approx(per.mean())
        (mean,), (error,), (count,) = traced._values(per)
        assert abs(mean - p) <= error, (levels, p, mean, error)
        checked += count >= _trajectories._EFFECTIVE
    return checked


@pytest.mark.parametrize(
    ("kernel", "hot"),
    [(excite_then_read, 0.0), (excite_then_read, 0.2), (read_then_choose, 0.0)],
)
def test_measured_outcomes_equal_the_dense_stepper(kernel, hot):
    # Decay within the program: about a third of the trajectories jump.
    dense = _run(_pair(DENSE, 0.8, 0.8, (hot, 0.0)), kernel)
    traced = _run(_pair(8, 0.8, 0.8, (hot, 0.0)), kernel, shots_count=6000, seed=5)
    assert type(traced) is _TrajectoryResult
    assert any(traced._jumps)
    assert _records_agree(dense, traced) >= 3
    _agree(dense, traced)
    assert np.array_equal(traced.true_records, traced.records)
    returned = traced.returned
    assert all(np.array_equal(r, traced.records[:, i]) for i, r in enumerate(returned))
    # A program that ends with a readout leaves each trajectory on the level it drew.
    last = traced.records[:, -1]
    assert np.allclose(traced._populations[1][np.arange(6000), last], 1.0)


def test_a_measured_if_takes_its_arm_per_shot():
    # Without decay a trajectory's second outcome tells which arm it took.
    traced = _run(_pair(8, 0.0, 0.0), read_then_choose, shots_count=2000, seed=1)
    first, second = traced.returned
    assert 200 < np.count_nonzero(first == 1) < 1800
    assert not second[first == 0].any()
    assert second[first == 1].mean() > 0.9


def test_a_seed_gives_the_same_records_however_trajectories_are_grouped(monkeypatch):
    options = {"shots_count": 2000, "seed": 7}
    qs = _pair(8, 0.8, 0.8)
    whole = _run(qs, excite_then_read, **options)
    monkeypatch.setattr(_trajectories, "_GROUP_AMPLITUDES", 9 * 100)
    monkeypatch.setattr(_trajectories, "_unresolved", lambda n, q, names: 0.0)
    apart = _run(qs, excite_then_read, **options)
    assert np.array_equal(whole.records, apart.records)
    assert np.allclose(whole.density_matrix, apart.density_matrix, atol=1e-10)
    fewer = _run(qs, excite_then_read, shots_count=300, seed=7)
    assert np.array_equal(whole.records[:300], fewer.records)


def test_rounds_of_readouts_that_choose_the_next_drive_equal_the_dense_stepper():
    dense = _run(_pair(DENSE, 0.8, 0.8), read_in_rounds)
    traced = _run(_pair(8, 0.8, 0.8), read_in_rounds, shots_count=4000, seed=3)
    assert traced.records.shape == (4000, 6)
    _agree(dense, traced)
    # Per round, the share that read level 1.
    for i in range(6):
        p = sum(b.probability for b in dense.branches if b.levels[i] == 1)
        (mean,), (error,), _ = traced._values((traced.records[:, i : i + 1] == 1).astype(float))
        assert abs(mean - p) <= error, (i, p, mean, error)


def test_the_first_jumps_through_measurements_equal_the_share_that_takes_them():
    traced = _run(_pair(8, 0.8, 0.8), read_in_rounds, shots_count=4000, seed=3)
    firsts = [taken[0][1] for taken in traced._jumps if taken]
    assert sum(q * 4000 >= 100 for q in traced._branches) >= 2
    for c, q in enumerate(traced._branches):
        spread = math.sqrt(q * (1.0 - q) / 4000)
        assert abs(firsts.count(c) / 4000 - q) <= 5.0 * spread + 1e-3, (c, q)


def test_outcomes_too_rare_to_follow_go_on_by_draw_and_keep_the_probabilities(monkeypatch):
    # The states that look for rare branches multiply with the outcomes; most
    # of these six rounds' are below a bound of 0.02.
    monkeypatch.setattr(_trajectories, "_unresolved", lambda n, q, names: 0.0)
    qs = _pair(8, 0.8, 0.8)
    exact = _run(qs, read_in_rounds, shots_count=4000, seed=3)._branches
    monkeypatch.setattr(_trajectories, "_negligible", lambda n: 0.02)
    drawn = [_run(qs, read_in_rounds, shots_count=1, seed=k)._branches for k in range(40)]
    spread = np.std(drawn, axis=0, ddof=1) / math.sqrt(40)
    assert np.any(spread > 0.0)
    assert np.all(np.abs(np.mean(drawn, axis=0) - exact) <= 5.0 * spread + 1e-6)


def test_a_count_too_small_for_a_jump_after_a_measurement_is_refused():
    with pytest.raises(pulse.InvalidValueError, match="30 trajectories cannot resolve a branch"):
        _run(_pair(8, 0.8, 0.8), read_then_choose, shots_count=30, seed=1)


def test_post_selected_trajectories_equal_the_dense_post_selection(monkeypatch):
    def excited(branch):
        return branch.levels[0] == 1

    dense = _run(_pair(DENSE, 0.8, 0.8), excite_then_read).postselect(excited)
    traced = _run(_pair(8, 0.8, 0.8), excite_then_read, shots_count=6000, seed=5)
    kept = traced.postselect(excited)
    assert type(kept) is _TrajectoryResult
    assert kept.acceptance == pytest.approx(np.mean(traced.records[:, 0] == 1))
    assert kept.acceptance == pytest.approx(dense.acceptance, abs=0.04)
    assert np.array_equal(kept.records, traced.records[traced.records[:, 0] == 1])
    assert sum(b.probability for b in kept.branches) == pytest.approx(1.0)
    _agree(dense, kept)
    assert np.allclose(
        np.diagonal(kept.density_matrix).real.reshape(3, 3).sum(axis=0), kept.level_populations(0)
    )
    again = kept.postselect(lambda b: b.levels[1] == 1)
    assert again.acceptance == pytest.approx(
        np.mean((traced.records[:, 0] == 1) & (traced.records[:, 1] == 1))
    )
    everything = traced.postselect(lambda b: True)
    assert everything.acceptance == 1.0
    assert np.array_equal(everything.records, traced.records)
    with pytest.raises(pulse.InvalidValueError, match="keeps none of the"):
        traced.postselect(lambda b: False)
    with pytest.raises(pulse.InvalidTypeError, match="takes a function of a branch"):
        traced.postselect(1)
    # Trajectories in more than one group: their states are not kept.
    monkeypatch.setattr(_trajectories, "_GROUP_AMPLITUDES", 9 * 1000)
    kept = _run(_pair(8, 0.8, 0.8), excite_then_read, shots_count=6000, seed=5).postselect(excited)
    _agree(dense, kept)
    with pytest.raises(pulse.UnsupportedError, match="take at most 1000 shots"):
        _ = kept.density_matrix


@pulse.kernel
def read_after_the_window(q0, q1):
    d0, r0 = get_drive_line(q0), get_readout_line(q0)
    drive(d0, square(cycles(40), 0.04))
    sync(d0, r0)
    readout(r0, square(cycles(100), 0.1))


def test_a_measurement_after_the_window_takes_nothing():
    qs = _pair(8, 0.0, 0.0)
    traced = _run(qs, read_after_the_window, shots_count=50, seed=1, t_end=20.0)
    assert traced.measurements == [] and traced.records.shape == (50, 0)


def test_a_cat_with_its_buffer_reads_the_buffer_as_the_dense_stepper_does():
    """Two photons of a storage, pumped into its buffer, which is read at the
    end: the counts of a register above ``dense_up_to`` and of the same one
    below it."""
    from cudaq_pulse.quantum_systems.cat import CatModel

    @pulse.kernel
    def held_then_read(s, b):
        p = get_coupling_line(s, b)
        sync(get_drive_line(s), get_drive_line(b), p)
        drive(p, square(cycles(200), 1.0), tone=p.tone)
        return readout(get_readout_line(b), square(cycles(200), 0.1))

    counts = {0: 10, 1: 4, 2: 10, 3: 4, 4: 2}
    found = []
    for dense_up_to in (512, 39):
        model = CatModel(cats={0: 1, 2: 3}, photons=4.0, levels=counts, dense_up_to=dense_up_to)
        qs = pulse.quantum_system("cat_chain:2").replace(model=model)
        options = {"initial_state": _fock(2, 40), "shots_count": 23000, "seed": 2}
        found.append(pulse.simulate(held_then_read, qs.qudit("C0"), qs.qudit("B0"), **options))
    dense, traced = found
    assert type(traced) is _TrajectoryResult and type(dense) is not _TrajectoryResult
    assert _records_agree(dense, traced) >= 2
    _agree(dense, traced)


def test_trajectory_paths_are_plain_tuples_retired_on_the_explicit_route(monkeypatch):
    """Trajectory simulations keep plain tuple paths, which
    ``simulate._retired`` retires entry by entry, as it does without the
    dense encoding, and never as dense paths."""
    from cudaq_pulse.runtime import simulate as simulate_module

    retired = _trajectories._retired
    seen: list[tuple[Any, Any]] = []

    def spy(module, path, t, joinable):
        joined = retired(module, path, t, joinable)
        seen.append((path, joined))
        return joined

    monkeypatch.setattr(_trajectories, "_retired", spy)
    qs = _pair(8, 0.8, 0.8)
    traced = _run(qs, read_in_rounds, shots_count=2000, seed=3)
    assert type(traced) is _TrajectoryResult
    assert seen, "the trajectory walk did not retire any path"
    for path, joined in seen:
        assert type(path) is tuple and type(joined) is tuple
        assert simulate_module._dense_of(path) is None
        assert simulate_module._dense_of(joined) is None
    assert any(joined != path for path, joined in seen), "no outcome was retired"

    # The same plain tuple paths, retired directly: the explicit result,
    # entry by entry, and the dense route of the same entries agrees.
    captured = []
    original = simulate_module._retired

    def grab(module_, path, t, joinable):
        captured.append(module_)
        return original(module_, path, t, joinable)

    monkeypatch.setattr(_trajectories, "_retired", grab)
    _run(qs, read_in_rounds, shots_count=2000, seed=3)
    module = captured[0]
    rounds = 6
    plain = tuple((0, i, 1 if i == rounds - 1 else 0) for i in range(rounds))
    dense = simulate_module._DensePath(plain, (rounds, rounds - 1, 1))
    for t in (0.0, 1e9):
        for joinable in (True, False):
            explicit = simulate_module._retired(module, plain, t, joinable)
            compact = simulate_module._retired(module, dense, t, joinable)
            assert type(explicit) is tuple
            assert tuple(explicit) == tuple(compact)
    # The dense path is retired in constant space and stays dense.
    compact = simulate_module._retired(module, dense, 1e9, True)
    assert isinstance(compact, simulate_module._DensePath)
