# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Staggered idle replacement: ``IdleReplacement(fill, stagger=...)`` colours
coupled qudits (or groups) apart, weighted by their ZZ, and traces each
window's fill with its qudit's colour."""

from __future__ import annotations

import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._stagger import colours, weights, zz_rates
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit, ResidualZZ

F = 40  # cycles of the flip below

# Walsh functions with an even number of sign changes, fewest first, as the
# sixteenths of the window where they change: any two are orthogonal.
WALSH = ((4, 12), (2, 6, 10, 14), (2, 4, 6, 10, 12, 14))


def _system(n=4, edges=((0, 1), (1, 2), (2, 3)), strength=None, residual=()):
    """n qudits 100 MHz apart, coupled along *edges*."""
    return pulse.quantum_system(
        name=f"stagger:{n}:{edges}:{strength}:{residual}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for i in range(n)
        },
        couplings=[Coupling(e, strength_hz=strength) for e in edges],
        residual_zz=list(residual),
    )


def _held(n):
    @pulse.kernel
    def held(qs, cycles: int):
        lines = [get_drive_line(qs[i]) for i in range(n)]
        r = get_readout_line(qs[0])
        sync(*lines, r)
        wait(r, cycles)
        sync(*lines, r)

    return held


@pulse.kernel
def walsh(qudit, window, colour):
    line = get_drive_line(qudit)
    at = 0
    for k in WALSH[colour]:
        start = window * k // 16 - F // 2
        wait(line, start - at)
        drive(line, square(F, 0.1))
        at = start + F
    wait(line, window - at)


@pulse.kernel
def plain(qudit, window):
    drive(get_drive_line(qudit), square(F, 0.1))


def _flips(program):
    """Each qudit's pulse centres, in cycles."""
    out = {}
    for e in program.schedule:
        if e.kind == "drive":
            out.setdefault(e.qudit, []).append(e.start + e.duration_cycles / 2)
    return out


def _kept(a, b, window):
    """(1/window) times the integral of the two toggling signs: the ZZ kept."""
    total = 0
    for t in range(0, window, 4):
        total += (-1) ** (sum(x < t + 2 for x in a) + sum(x < t + 2 for x in b))
    return total / len(range(0, window, 4))


def _filled(qs, n, rule, window=3200):
    compiled = pulse.compile(_held(n), quantum_system=qs)
    return compiled.replace_idle(rule).lower(qs.qudits[0:n], window)


def _rule(**settings):
    return pulse.IdleReplacement(
        walsh, **({"threshold": 8 * F, "leading": True, "trailing": True} | settings)
    )


# -- Colours -------------------------------------------------------------------


def test_coupled_qudits_get_different_colours_and_fills_that_keep_no_zz():
    qs = _system()
    program = _filled(qs, 4, _rule(stagger=True))
    results = [w.result for w in program.idle_windows]
    assert results == [
        "filled by walsh(), colour 1 of 2",
        "filled by walsh(), colour 0 of 2",
        "filled by walsh(), colour 1 of 2",
        "filled by walsh(), colour 0 of 2",
    ]
    flips = _flips(program)
    assert [len(flips[q]) for q in range(4)] == [4, 2, 4, 2]
    for a, b in ((0, 1), (1, 2), (2, 3)):
        assert abs(_kept(flips[a], flips[b], 3200)) < 0.03
    # Aligned (one colour each, no stagger) they keep it all.
    assert _kept(flips[0], flips[2], 3200) == 1.0


def test_a_square_grid_takes_two_colours_and_an_odd_cycle_three():
    grid = _system(4, ((0, 1), (1, 3), (3, 2), (2, 0)))
    assert colours(grid, _rule(stagger=True)) == ({0: 0, 1: 1, 2: 1, 3: 0}, 2)
    triangle = _system(3, ((0, 1), (1, 2), (2, 0)))
    found, count = colours(triangle, _rule(stagger=True))
    assert count == 3 and len(set(found.values())) == 3


def test_a_group_takes_one_colour_and_differs_from_groups_coupled_to_it():
    qs = _system()
    q = qs.qudits
    rule = _rule(stagger=[(q[0], q[1]), (q[2], q[3])])
    assert colours(qs, rule) == ({0: 0, 1: 0, 2: 1, 3: 1}, 2)
    program = _filled(qs, 4, rule)
    flips = _flips(program)
    assert flips[0] == flips[1] and flips[2] == flips[3] and flips[1] != flips[2]
    # A qudit in no group is a node of its own.
    assert colours(qs, _rule(stagger=[(q[1], q[2])])) == ({1: 0, 2: 0, 0: 1, 3: 1}, 2)


def test_only_the_qudits_the_rule_may_fill_are_coloured():
    qs = _system()
    rule = _rule(stagger=True, qudits=qs.qudits[0:2])
    assert colours(qs, rule) == ({0: 0, 1: 1}, 2)
    program = _filled(qs, 4, rule)
    assert [w.qudit for w in program.idle_windows] == [0, 1]


def test_ties_go_to_the_most_coupled_then_the_first():
    # A star: the centre first (most couplings), colour 0; the leaves 1.
    star = _system(4, ((0, 3), (1, 3), (2, 3)))
    assert colours(star, _rule(stagger=True)) == ({0: 1, 1: 1, 2: 1, 3: 0}, 2)


# -- ZZ weights ------------------------------------------------------------------


def test_the_zz_rate_is_that_of_the_pairs_own_hamiltonian():
    qs = pulse.quantum_system(
        name="stagger:pair",
        qudits={
            0: PhysicalQudit(0, 4.8e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
            1: PhysicalQudit(1, 4.9e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
        },
        couplings=[Coupling((0, 1), strength_hz=5.0e6)],
    )
    g, d, a = 5.0e6, -1.0e8, -2.0e8
    second_order = 2 * g * g * (2 * a) / ((d + a) * (d - a))
    rate = zz_rates(qs)[0, 1]
    assert rate == pytest.approx(663.0e3, rel=1e-3)
    assert rate == pytest.approx(second_order, rel=0.01)


def test_residual_zz_adds_to_the_rate_and_alone_couples_a_pair():
    base = _system(2, ((0, 1),), strength=2.0e6)
    added = _system(2, ((0, 1),), strength=2.0e6, residual=[ResidualZZ((0, 1), 10.0e3)])
    assert zz_rates(added)[0, 1] - zz_rates(base)[0, 1] == pytest.approx(10.0e3, rel=1e-3)
    alone = _system(3, (), residual=[ResidualZZ((1, 2), 5.0e3)])
    assert zz_rates(alone) == {(1, 2): pytest.approx(5.0e3)}
    assert colours(alone, _rule(stagger=True))[0] == {0: 0, 1: 0, 2: 1}


def test_a_pair_without_zz_is_not_coloured_apart():
    qs = _system(2, ((0, 1),), strength=0.0)
    assert weights(qs) == {(0, 1): 0.0}
    assert colours(qs, _rule(stagger=True)) == ({0: 0, 1: 0}, 1)


def test_an_unknown_rate_weighs_as_the_largest_known_and_none_known_weighs_alike():
    mixed = pulse.quantum_system(
        name="stagger:mixed",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for i in range(3)
        },
        couplings=[Coupling((0, 1), strength_hz=3.0e6), Coupling((1, 2), strength_hz=None)],
    )
    rates = zz_rates(mixed)
    assert rates[1, 2] is None
    assert weights(mixed) == {(0, 1): abs(rates[0, 1]), (1, 2): abs(rates[0, 1])}
    assert weights(_system()) == dict.fromkeys(((0, 1), (1, 2), (2, 3)), 1.0)


def test_the_weights_order_the_colouring():
    # By couplings qudit 0 would be first (two of them); by ZZ, qudit 2 (55 kHz).
    qs = _system(
        4,
        (),
        residual=[ResidualZZ((0, 2), 5.0e3), ResidualZZ((0, 3), 5.0e3), ResidualZZ((1, 2), 50.0e3)],
    )
    assert colours(qs, _rule(stagger=True)) == ({0: 1, 1: 1, 2: 0, 3: 0}, 2)


# -- The rule ----------------------------------------------------------------------


def test_a_staggered_fill_takes_a_colour_and_a_plain_one_does_not():
    with pytest.raises(pulse.InvalidTypeError, match=r"does not take \(qudit, window, colour\)"):
        pulse.IdleReplacement(plain, threshold=100, stagger=True)
    third = r"does not take \(qudit, window\); a third parameter, the qudit's colour"
    with pytest.raises(pulse.InvalidTypeError, match=third):
        pulse.IdleReplacement(walsh, threshold=100)


def test_a_staggered_rule_is_centred_and_has_a_fill():
    with pytest.raises(pulse.InvalidValueError, match=r"align='start' with stagger="):
        pulse.IdleReplacement(walsh, threshold=100, stagger=True, align="start")
    with pytest.raises(pulse.InvalidValueError, match=r"fill is None"):
        pulse.IdleReplacement(None, threshold=100, stagger=True)


def test_stagger_is_true_false_or_groups_of_qudits():
    qs = _system()
    q = qs.qudits
    with pytest.raises(pulse.InvalidTypeError, match=r"stagger is True, False, or groups"):
        pulse.IdleReplacement(walsh, threshold=100, stagger=[q[0], q[1]])
    with pytest.raises(pulse.InvalidTypeError, match=r"stagger is True, False, or groups"):
        pulse.IdleReplacement(walsh, threshold=100, stagger=1)
    with pytest.raises(pulse.InvalidValueError, match=r"in two groups"):
        pulse.IdleReplacement(walsh, threshold=100, stagger=[(q[0], q[1]), (q[1],)])
    assert pulse.IdleReplacement(plain, threshold=100, stagger=False).stagger is False


def test_a_group_of_another_system_is_refused():
    qs, other = _system(), _system(5)
    rule = _rule(stagger=[(other.qudits[0], other.qudits[1])])
    with pytest.raises(pulse.InvalidValueError, match=r"stagger= names .* another quantum system"):
        _filled(qs, 4, rule)


def test_the_stagger_is_part_of_the_rule():
    qs = _system()
    q = qs.qudits
    grouped = _rule(stagger=[(q[0], q[1])])
    assert _rule(stagger=True) == _rule(stagger=True)
    assert _rule(stagger=True) != grouped
    assert hash(_rule(stagger=True)) == hash(_rule(stagger=True))
    assert "stagger=True" in repr(_rule(stagger=True))
    assert "stagger=[(0, 1)]" in repr(grouped)
    assert pickle.loads(pickle.dumps(grouped)) == grouped


def test_an_unknown_rate_beside_only_zero_rates_is_still_coloured_apart():
    qs = pulse.quantum_system(
        name="stagger:zero-and-unknown",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for i in range(3)
        },
        couplings=[Coupling((0, 1), strength_hz=0.0), Coupling((1, 2), strength_hz=None)],
    )
    assert weights(qs) == {(0, 1): 0.0, (1, 2): 1.0}
    assert colours(qs, _rule(stagger=True)) == ({0: 0, 1: 0, 2: 1}, 2)


def test_a_large_grid_is_coloured_in_two_colours():
    side = 40
    edges = [(r * side + c, r * side + c + 1) for r in range(side) for c in range(side - 1)]
    edges += [(r * side + c, (r + 1) * side + c) for r in range(side - 1) for c in range(side)]
    qs = pulse.quantum_system(
        name="stagger:grid",
        qudits={i: PhysicalQudit(i, 5.0e9, 50.0, 30.0) for i in range(side * side)},
        couplings=[Coupling(e, strength_hz=None) for e in edges],
    )
    found, count = colours(qs, _rule(stagger=True))
    assert count == 2
    assert all(found[a] != found[b] for a, b in edges)


def test_only_the_qudits_the_program_drives_are_coloured():
    # A triangle: the kernel drives qudits 0 and 2, which take two colours.
    qs = _system(3, ((0, 1), (1, 2), (2, 0)))
    assert colours(qs, _rule(stagger=True), used=(0, 2)) == ({0: 0, 2: 1}, 2)

    @pulse.kernel
    def two(a, b, cycles: int):
        da, db = get_drive_line(a), get_drive_line(b)
        r = get_readout_line(a)
        sync(da, db, r)
        wait(r, cycles)
        sync(da, db, r)

    compiled = pulse.compile(two, quantum_system=qs)
    program = compiled.replace_idle(_rule(stagger=True)).lower(qs.qudits[0], qs.qudits[2], 3200)
    assert [w.result for w in program.idle_windows] == [
        "filled by walsh(), colour 0 of 2",
        "filled by walsh(), colour 1 of 2",
    ]


def test_two_qudits_mixed_at_resonance_have_no_rate():
    qs = pulse.quantum_system(
        name="stagger:resonant",
        qudits={i: PhysicalQudit(i, 5.0e9, 50.0, 30.0, anharmonicity_hz=0.0) for i in range(2)},
        couplings=[Coupling((0, 1), strength_hz=10.0e6)],
    )
    assert zz_rates(qs) == {(0, 1): None}
    assert weights(qs) == {(0, 1): 1.0}


def test_residual_zz_alone_needs_no_model():
    qs = pulse.quantum_system(
        name="stagger:no-model",
        qudits={i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0) for i in range(2)},
        residual_zz=[ResidualZZ((0, 1), 7.0e3)],
        model=None,
    )
    assert zz_rates(qs) == {(0, 1): 7.0e3}


def test_a_group_of_one_shows_as_a_tuple():
    q = _system().qudits
    assert "stagger=[(3,), (0, 1)]" in repr(_rule(stagger=[(q[3],), (q[0], q[1])]))


# -- READ1: scale, operator couplings, precision, resonance, messages ---------------


def _grid(side, name):
    edges = [(r * side + c, r * side + c + 1) for r in range(side) for c in range(side - 1)]
    edges += [(r * side + c, (r + 1) * side + c) for r in range(side - 1) for c in range(side)]
    return pulse.quantum_system(
        name=name,
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e7 * (i % 7), 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for i in range(side * side)
        },
        couplings=[Coupling(e, strength_hz=5.0e6) for e in edges],
    )


def test_colouring_a_few_qudits_reads_only_their_pairs(monkeypatch):
    # The ZZ of a pair is worked out once per system, and only for pairs
    # among the qudits coloured: a new set of four qudits of a 40 x 40 grid
    # costs four pairs, not the grid's 3,120.
    import cudaq_pulse._stagger as stagger

    qs = _grid(40, "stagger:grid-scale")
    computed = []
    real = stagger._pair_rate

    def counted(*args, **kwargs):
        computed.append(args[1:3])
        return real(*args, **kwargs)

    monkeypatch.setattr(stagger, "_pair_rate", counted)
    first = colours(qs, _rule(stagger=True), used=(0, 1, 40, 41))
    assert first == ({0: 0, 1: 1, 40: 1, 41: 0}, 2)
    assert len(computed) == 4
    colours(qs, _rule(stagger=True), used=(0, 1, 40, 41, 2))
    assert len(computed) == 5  # only (1, 2) is new
    colours(qs, _rule(stagger=True, qudits=qs.qudits[0:3]), used=(0, 1, 2))
    assert len(computed) == 5


def _pair_with(operator, name):
    return pulse.quantum_system(
        name=name,
        qudits={
            0: PhysicalQudit(0, 4.9e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
            1: PhysicalQudit(1, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
        },
        couplings=[Coupling((0, 1), strength_hz=5.0e6, operator=operator)],
    )


def _two_photon(a, b):
    return a @ a @ b.conj().T


def _three_photon(a, b):
    return a @ a @ a @ b.conj().T


def test_an_operator_coupling_reads_its_zz_with_the_levels_it_needs():
    # At three levels the two-photon exchange read +10.9 kHz and the
    # three-photon one 0, which left the pair the same colour.
    two = zz_rates(_pair_with(_two_photon, "stagger:two-photon"))[0, 1]
    assert two == pytest.approx(-24.84e3, rel=0.02)
    three = _pair_with(_three_photon, "stagger:three-photon")
    assert zz_rates(three)[0, 1] == pytest.approx(-54.1e3, rel=0.02)
    assert colours(three, _rule(stagger=True)) == ({0: 0, 1: 1}, 2)


def test_the_rate_does_not_depend_on_where_the_frequencies_sit():
    def pair(f, name):
        return pulse.quantum_system(
            name=name,
            qudits={
                0: PhysicalQudit(0, f, 50.0, 30.0, anharmonicity_hz=-2.0e8),
                1: PhysicalQudit(1, f + 1.0e8, 50.0, 30.0, anharmonicity_hz=-2.0e8),
            },
            couplings=[Coupling((0, 1), strength_hz=1.0e4)],
        )

    # 2.7 Hz; at 4e14 Hz without the common frequency taken off it read 0.
    low = zz_rates(pair(5.0e9, "stagger:low"))[0, 1]
    high = zz_rates(pair(4.0e14, "stagger:high"))[0, 1]
    assert low == pytest.approx(2.667, rel=0.01)
    assert high == pytest.approx(low, rel=1e-6)


def test_a_pair_at_exact_resonance_has_its_rate():
    def pair(d, name):
        return pulse.quantum_system(
            name=name,
            qudits={
                0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
                1: PhysicalQudit(1, 5.0e9 + d, 50.0, 30.0, anharmonicity_hz=-2.0e8),
            },
            couplings=[Coupling((0, 1), strength_hz=5.0e6)],
        )

    near = zz_rates(pair(1.0e5, "stagger:near"))[0, 1]
    at = zz_rates(pair(0.0, "stagger:at"))[0, 1]
    assert at == pytest.approx(near, rel=1e-3)


def test_more_colours_than_the_fill_has_patterns_names_the_colour_and_the_count():
    k4 = _system(4, ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
    with pytest.raises(pulse.CompilationError, match=r"colour 3\).*take 4 colours"):
        _filled(k4, 4, _rule(stagger=True))


def test_a_qudit_twice_in_one_group_is_named_so():
    q = _system().qudits
    with pytest.raises(pulse.InvalidValueError, match=r"twice in one group"):
        pulse.IdleReplacement(walsh, threshold=100, stagger=[(q[0], q[0])])


# -- READ2: operator couplings that read a value, and that reach far -------------------

_SCALE = [0.0]


def _scaled_cross_kerr(a, b):
    # Reads a value at each call, as Coupling(operator=...) allows.
    return _SCALE[0] * (a.conj().T @ a @ b.conj().T @ b)


def _scaled_chain():
    return pulse.quantum_system(
        name="stagger:scaled",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for i in range(3)
        },
        couplings=[
            Coupling(e, strength_hz=20.0e3, operator=_scaled_cross_kerr) for e in ((0, 1), (1, 2))
        ],
    )


def test_an_operator_systems_rates_are_kept_while_the_operator_gives_the_same_matrix(monkeypatch):
    import cudaq_pulse._stagger as stagger

    qs = _scaled_chain()
    worked = []
    real = stagger._rate_at

    def counted(*args, **kwargs):
        worked.append(args[6])
        return real(*args, **kwargs)

    monkeypatch.setattr(stagger, "_rate_at", counted)
    _SCALE[0] = 1.0
    try:
        first = zz_rates(qs)
        done = len(worked)
        assert done > 0 and first[0, 1] == pytest.approx(40.0e3, rel=1e-3)
        assert zz_rates(qs) == first
        assert len(worked) == done  # kept: nothing worked out again
        _SCALE[0] = 0.0
        assert zz_rates(qs) == {(0, 1): 0.0, (1, 2): 0.0}  # the value changed: read again
    finally:
        _SCALE[0] = 0.0


def test_a_compiled_kernel_recolours_when_an_operators_value_changes():
    qs = _scaled_chain()
    filled = pulse.compile(_held(3), quantum_system=qs).replace_idle(_rule(stagger=True))
    _SCALE[0] = 0.0
    try:
        before = [w.result for w in filled.lower(qs.qudits[0:3], 3200).idle_windows]
        assert before == ["filled by walsh(), colour 0 of 1"] * 3
        _SCALE[0] = 1.0
        after = [w.result for w in filled.lower(qs.qudits[0:3], 3200).idle_windows]
        assert after == [
            "filled by walsh(), colour 1 of 2",
            "filled by walsh(), colour 0 of 2",
            "filled by walsh(), colour 1 of 2",
        ]
    finally:
        _SCALE[0] = 0.0


def _seven_photon(a, b):
    return a @ a @ a @ a @ a @ a @ a @ b.conj().T


def test_an_operator_that_is_zero_at_the_first_levels_is_not_read_as_settled():
    # a^7 b^ is zero below eight levels: two zero rates there agreed, and
    # the pair read 0 (its rate is near -37 MHz).
    qs = _pair_with(_seven_photon, "stagger:seven-photon")
    assert zz_rates(qs)[0, 1] == pytest.approx(-3.74e7, rel=0.02)
    assert colours(qs, _rule(stagger=True)) == ({0: 0, 1: 1}, 2)


# -- READ3: settling at the most levels, keys there, the guard's cost, races ----------


def _power(k, scale=1.0):
    def operator(a, b):
        out = a
        for _ in range(k - 1):
            out = out @ a
        return scale * (out @ b.conj().T)

    return operator


def _sum(*operators):
    def operator(a, b):
        return sum(op(a, b) for op in operators)

    return operator


@pytest.mark.parametrize(
    ("operator", "rate"),
    [
        (_sum(_power(1), _power(7)), -3.651e7),
        (_sum(_power(7), _power(1, 1e-9)), -3.744e7),
        (_sum(_power(2), _power(8)), -2.967e8),
    ],
    ids=["a+a7", "a7+tiny-a", "a2+a8"],
)
def test_a_rate_settles_only_where_the_most_levels_agree(operator, rate):
    # A low term made the rates at six and seven levels agree, before the
    # high term reached anything.
    qs = _pair_with(operator, f"stagger:settle:{rate}")
    assert zz_rates(qs)[0, 1] == pytest.approx(rate, rel=0.02)
    assert colours(qs, _rule(stagger=True)) == ({0: 0, 1: 1}, 2)


_HIGH = [0.0]


def _low_and_scaled_high(a, b):
    sixth = a @ a @ a @ a @ a @ a
    return a @ b.conj().T + _HIGH[0] * (sixth @ b.conj().T)


def test_a_value_that_scales_a_term_zero_at_few_levels_is_read_again():
    qs = _pair_with(_low_and_scaled_high, "stagger:scaled-high")
    try:
        for scale, rate in ((0.0, 663.0e3), (1.0, -4.7046e6), (0.0, 663.0e3), (1.0, -4.7046e6)):
            _HIGH[0] = scale
            assert zz_rates(qs)[0, 1] == pytest.approx(rate, rel=1e-3)
    finally:
        _HIGH[0] = 0.0


def test_an_operator_beyond_the_most_levels_is_unknown_and_one_that_is_zero_is_absent():
    far = _pair_with(_power(12), "stagger:a12")
    assert zz_rates(far) == {(0, 1): None}
    assert colours(far, _rule(stagger=True)) == ({0: 0, 1: 1}, 2)
    nothing = _pair_with(_sum(_power(1), _power(1, -1.0)), "stagger:zero")
    assert zz_rates(nothing) == {(0, 1): 0.0}
    assert colours(nothing, _rule(stagger=True)) == ({0: 0, 1: 0}, 1)


def test_a_rate_is_kept_in_hand_not_read_back_from_the_shared_table(monkeypatch):
    # Another thread may clear the system's table between the write and a
    # read back (it did under free threading).
    import cudaq_pulse._stagger as stagger

    class Forgetful(dict):
        def __setitem__(self, key, value):
            pass

    qs = _pair_with(_two_photon, "stagger:forgetful")
    monkeypatch.setitem(stagger._RATES, qs.fingerprint, Forgetful())
    assert zz_rates(qs)[0, 1] == pytest.approx(-24.84e3, rel=0.02)


def test_a_warm_lower_on_an_operator_system_calls_each_operator_a_few_times():
    calls = [0]

    def counted(a, b):
        calls[0] += 1
        return a @ a @ b.conj().T

    side = 10
    edges = [(r * side + c, r * side + c + 1) for r in range(side) for c in range(side - 1)]
    edges += [(r * side + c, (r + 1) * side + c) for r in range(side - 1) for c in range(side)]
    qs = pulse.quantum_system(
        name="stagger:warm",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e7 * (i % 7), 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for i in range(side * side)
        },
        couplings=[Coupling(e, strength_hz=5.0e6, operator=counted) for e in edges],
    )
    filled = pulse.compile(_held(side * side), quantum_system=qs).replace_idle(_rule(stagger=True))
    first = filled.lower(qs.qudits[0 : side * side], 3200)
    calls[0] = 0
    assert filled.lower(qs.qudits[0 : side * side], 3200) is first
    # One operator, two orientations: a couple of calls, not one per pair.
    assert calls[0] <= 2
