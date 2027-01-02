# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qudit by label, a coupling by its qudits, a program's duration and IR levels."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import IRLevel
from cudaq_pulse.quantum_systems import PhysicalQudit

TRANSMON_SURFACE17 = "transmon_surface17"


def test_a_qudit_by_its_label():
    dev = pulse.quantum_system(TRANSMON_SURFACE17)
    assert dev.qudit("D1") is dev.qudits[0]
    assert dev.qudit("Z4").index == 16
    with pytest.raises(pulse.NotFoundError, match=r"no qudit labelled 'D10'; did you mean 'D1'\?"):
        dev.qudit("D10")
    chip = pulse.quantum_system(TRANSMON_SURFACE17, layout=[4, 5])
    assert chip.qudit("D6") is chip.qudits[1]
    with pytest.raises(pulse.NotFoundError, match="'D1' is carrier 0 of .* layout .* leaves out"):
        chip.qudit("D1")
    generic = pulse.quantum_system("transmon_lattice:2")
    assert generic.qudit("Q1") is generic.qudits[1]
    with pytest.raises(pulse.NotFoundError, match="its labels are Q0, Q1$"):
        generic.qudit("D1")


def test_a_label_in_the_wrong_case_is_suggested():
    dev = pulse.quantum_system(TRANSMON_SURFACE17)
    for typed, label in (("d1", "D1"), ("x2", "X2")):
        hint = rf"no qudit labelled '{typed}'; did you mean '{label}'\?"
        with pytest.raises(pulse.NotFoundError, match=hint):
            dev.qudit(typed)


def test_an_empty_label_matches_no_qudit():
    mine = pulse.quantum_system(
        name="mine",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 50.0, 30.0),
            1: PhysicalQudit(1, 5.1e9, 50.0, 30.0, label="B"),
        },
    )
    assert mine.qudit("B") is mine.qudits[1]
    with pytest.raises(pulse.NotFoundError, match="has no qudit labelled ''; its labels are B$"):
        mine.qudit("")
    plain = pulse.quantum_system(
        name="plain",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 50.0, 30.0),
            1: PhysicalQudit(1, 5.1e9, 50.0, 30.0),
        },
    )
    with pytest.raises(
        pulse.NotFoundError, match="has no qudit labelled ''; its qudits have no labels$"
    ):
        plain.qudit("")


@pytest.mark.parametrize(
    ("bad_arg", "expected"),
    [
        (0, r"qs\.qudits\[0\]"),
        ("handle", r"already a qudit handle"),
        (1.5, r"float"),
        (True, r"bool"),
    ],
)
def test_qudit_rejects_non_string_labels(bad_arg, expected):
    dev = pulse.quantum_system(TRANSMON_SURFACE17)
    arg = dev.qudits[0] if bad_arg == "handle" else bad_arg
    with pytest.raises(pulse.InvalidTypeError, match=expected):
        dev.qudit(arg)
    assert dev.qudit("D1") is dev.qudits[0]


def test_the_close_name_suggested_is_the_one_difflib_picks():
    import difflib
    import random

    from cudaq_pulse._errors import _closest

    rng = random.Random(7)
    letters = "abcdeo_xyzé\0"

    def word():
        return "".join(rng.choices(letters, k=rng.randint(0, 9)))

    for _ in range(3000):
        candidates = [word() for _ in range(rng.randint(0, 12))]
        name = word()
        if candidates and rng.random() < 0.4:
            name = "".join(ch for ch in rng.choice(candidates) if rng.random() > 0.2) + name[:1]
        close = difflib.get_close_matches(name, candidates, n=1)
        assert _closest(name, iter(candidates)) == (close[0] if close else None), (name, candidates)


def test_the_repr_of_a_systems_qudits_names_the_system_and_the_count():
    big = pulse.quantum_system("transmon_lattice:1000").qudits
    assert "object at" not in repr(big)
    assert len(repr(big)) < 60
    assert repr(big[0:3]) == "Register([0, 1, 2])"


@pytest.mark.level3
def test_the_exact_repr_of_a_systems_qudits():
    from cudaq_pulse._device import _Handles

    assert (
        repr(pulse.quantum_system(TRANSMON_SURFACE17).qudits) == "<17 qudits of transmon_surface17>"
    )
    one = pulse.quantum_system(name="one", qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0)})
    assert repr(one.qudits) == "<1 qudit of one>"
    assert repr(_Handles(())) == "<0 qudits>"


def test_a_coupling_by_its_qudits():
    target = pulse.quantum_system(TRANSMON_SURFACE17)._description
    first = target.couplings[0]
    a, b = first.qudits
    assert target.coupling(a, b) is first
    assert target.coupling(b, a) is first
    with pytest.raises(pulse.NotFoundError, match=r"qudits 0 and 1 of .* are not coupled; qudit 0"):
        target.coupling(0, 1)
    generic = pulse.quantum_system("transmon_lattice:3")._description
    assert generic.coupling(2, 1).strength_hz > 0
    with pytest.raises(pulse.NotFoundError, match="qudit 0 couples to 1$"):
        generic.coupling(0, 2)


@pulse.kernel
def _rabi_then_wait(q, tau: float):
    d = get_drive_line(q)
    drive(d, gaussian(64, 0.1, 16.0))
    wait(d, tau)


def test_the_duration_of_a_program_is_a_time():
    q = pulse.quantum_system(TRANSMON_SURFACE17).qudits[0]
    duration = _rabi_then_wait.lower(q, 6.0).duration
    assert duration.__class__ is pulse.Time
    assert duration == 35 * pulse.ns and float(duration) == 35.0
    compiled = pulse.compile(_rabi_then_wait)
    assert compiled.lower(q, 40.0).duration == 52 * pulse.ns


@pytest.mark.parametrize(
    ("clock_ghz", "expected_ns"),
    [(1 / 3, 7200), (1.2, 2000), (2.0, 1200), (1 / 0.45, 1080), (2.4, 1000)],
)
def test_a_duration_is_exact_at_any_clock(clock_ghz, expected_ns):
    @pulse.kernel
    def one(q):
        drive(get_drive_line(q), square(2400, 0.1))

    qs = pulse.quantum_system("transmon_surface17", clock_ghz=clock_ghz)
    duration = one.lower(qs.qudits[0]).duration
    assert duration == expected_ns * pulse.ns
    assert str(duration) == str(expected_ns * pulse.ns)


def test_the_ir_dump_takes_a_level():
    lowered = _rabi_then_wait.lower(pulse.quantum_system(TRANSMON_SURFACE17).qudits[0], 6.0)
    assert lowered.mlir() == lowered.mlir("pulse")
    assert "cudm." in lowered.mlir(IRLevel.CUDM)
    assert [str(level) for level in IRLevel] == ["pulse", "qop", "cudm", "llvm"]
    with pytest.raises(pulse.InvalidValueError, match="unknown IR level 'hir'; choose from pulse"):
        lowered.mlir("hir")
