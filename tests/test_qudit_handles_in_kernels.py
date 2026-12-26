# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kernel names a qudit by a handle it reads from a global or a closure,
and reads a dict keyed by qudit handles with one of its own qudits."""

from __future__ import annotations

import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import expectation

from tests._handles import Q, ladder_target

OTHER = Q[2]
NEXT = {Q[0]: Q[2], Q[1]: Q[2]}
LEVELS = {Q[0]: 3}
ELSEWHERE = ladder_target(4).qudits[1]


def _program(kernel, *args):
    """The kernel's module, its name left out."""
    text = pulse.compile(kernel).lower(*args).mlir()
    return re.sub(r"^module @\w+", "module", text, count=1)


@pulse.kernel
def given(q, o):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(o), square(80, 0.2))


@pulse.kernel
def from_a_global(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(OTHER), square(80, 0.2))


@pulse.kernel
def from_a_dict(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(NEXT[q]), square(80, 0.2))


@pytest.mark.level0
def test_register_and_global_handles_identify_qudits_by_system_and_index():
    register = pulse.Register([Q[0], Q[2]])
    assert _program(from_a_global, Q[0]) == _program(given, *register)

    # Both handles have index 1, but on different systems.
    with pytest.raises(pulse.InvalidValueError) as info:
        pulse.Register([Q[1], ELSEWHERE])
    assert Q[1].quantum_system.name in str(info.value)
    assert ELSEWHERE.quantum_system.name in str(info.value)


def test_a_register_of_two_equal_systems_says_they_are_separate():
    a = pulse.quantum_system("transmon_surface17")
    b = pulse.quantum_system("transmon_surface17")
    with pytest.raises(pulse.InvalidValueError) as info:
        pulse.Register([a.qudits[0], b.qudits[1]])
    assert str(info.value) == (
        "a Register holds qudits of one quantum system; got qudits of two separate "
        "quantum systems, both named 'transmon_surface17', with the same definition, "
        "as two pulse.quantum_system() calls make; pass handles of one quantum system"
    )


def test_a_handle_read_from_a_closure_is_that_qudit():
    other = Q[2]

    @pulse.kernel
    def from_a_closure(q):
        drive(get_drive_line(q), square(40, 0.1))
        drive(get_drive_line(other), square(80, 0.2))

    assert _program(from_a_closure, Q[0]) == _program(given, Q[0], Q[2])


@pytest.mark.level0
def test_a_dict_keyed_by_handles_is_read_with_the_kernels_qudit():
    assert _program(from_a_dict, Q[0]) == _program(given, Q[0], Q[2])
    assert _program(from_a_dict, Q[1]) == _program(given, Q[1], Q[2])


@pulse.kernel
def own_qudit(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(Q[0]), square(80, 0.2))


@pulse.kernel
def one_line(q):
    line = get_drive_line(q)
    drive(line, square(40, 0.1))
    drive(line, square(80, 0.2))


def test_a_handle_of_the_kernels_own_qudit_gives_its_line():
    assert _program(own_qudit, Q[0]) == _program(one_line, Q[0])


@pulse.kernel
def pulse_on(q):
    drive(get_drive_line(q), square(40, 0.1))


@pulse.kernel
def calls_with_a_handle(q):
    pulse_on(q)
    pulse_on(OTHER)


@pulse.kernel
def calls_with_both(q, o):
    pulse_on(q)
    pulse_on(o)


def test_a_handle_passed_to_a_called_kernel_is_that_qudit():
    assert _program(calls_with_a_handle, Q[0]) == _program(calls_with_both, Q[0], Q[2])


@pulse.kernel
def global_in_a_loop(q, n: int):
    for _ in range(n):
        drive(get_drive_line(OTHER), square(40, 0.1))
        drive(get_drive_line(q), square(40, 0.1))


@pulse.kernel
def given_in_a_loop(q, o, n: int):
    for _ in range(n):
        drive(get_drive_line(o), square(40, 0.1))
        drive(get_drive_line(q), square(40, 0.1))


@pytest.mark.parametrize("unroll", [0, 64])
def test_a_handle_in_a_loop_is_that_qudit_in_every_round(unroll):
    def program(kernel, *args):
        text = pulse.compile(kernel, unroll_threshold=unroll).lower(*args).mlir()
        return re.sub(r"^module @\w+", "module", text, count=1)

    assert program(global_in_a_loop, Q[0], 8) == program(given_in_a_loop, Q[0], Q[2], 8)


@pulse.kernel
def reads_out_a_global(q):
    readout(get_readout_line(OTHER), square(40, 0.1))


@pulse.kernel
def reads_out_given(q, o):
    readout(get_readout_line(o), square(40, 0.1))


def test_a_handle_gives_its_readout_line_too():
    assert _program(reads_out_a_global, Q[0]) == _program(reads_out_given, Q[0], Q[2])


# -- What stays refused ---------------------------------------------------------


@pulse.kernel
def from_another_system(q):
    drive(get_drive_line(ELSEWHERE), square(40, 0.1))


def test_a_handle_of_another_quantum_system_is_refused():
    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"qudit 1 of ladder:4, and the kernel compiles for ladder:\d+: take the handle "
        r"from ladder:\d+, or pass handles of ladder:4",
    ):
        pulse.compile(from_another_system).lower(Q[0])


@pulse.kernel
def bound_with_a_global(q: pulse.Qudit):
    drive(get_drive_line(OTHER), square(40, 0.1))


@pulse.kernel
def bound_with_a_dict(q: pulse.Qudit):
    drive(get_drive_line(NEXT[q]), square(40, 0.1))


@pytest.mark.parametrize("kernel", [bound_with_a_global, bound_with_a_dict])
def test_a_kernel_that_binds_its_qudits_at_each_call_names_them_by_parameters(kernel):
    with pytest.raises(pulse.CompilationError, match="binds its qudits at each call"):
        pulse.compile(kernel).lower(Q[0])


def test_a_dict_without_the_qudits_key_is_refused():
    with pytest.raises(pulse.CompilationError, match=r"read with qudit 2 of ladder:\d+ has no key"):
        pulse.compile(from_a_dict).lower(Q[2])


@pulse.kernel
def a_number_as_a_qudit(q):
    drive(get_drive_line(LEVELS[q]), square(40, 0.1))


def test_a_value_that_is_not_a_qudit_is_refused_as_before():
    with pytest.raises(pulse.CompilationError, match=r"argument 1 must be a qudit, got int 3"):
        pulse.compile(a_number_as_a_qudit).lower(Q[0])


@pulse.kernel
def a_list_read_with_a_qudit(q):
    drive(get_drive_line([OTHER][q]), square(40, 0.1))


def test_only_a_dict_is_read_with_a_qudit():
    with pytest.raises(pulse.CompilationError, match=r"list\[qudit\]: a qudit is not an index"):
        pulse.compile(a_list_read_with_a_qudit).lower(Q[0])


def _coupled(name="handles-coupled", base_hz=5.0e9):
    """Two tunable qudits joined by a coupling line."""
    from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
    from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    return pulse.quantum_system(
        name=name,
        qudits={
            i: PhysicalQudit(
                i, base_hz + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=tuning
            )
            for i in range(2)
        },
        couplings=[Coupling((0, 1), 4.0e6, control=exchange)],
    )


CS = _coupled()
PAIR = {CS.qudits[0]: CS.qudits[1]}


@pulse.kernel
def coupled_given(s, b):
    drive(get_coupling_line(s, b), square(40, 0.1))
    drive(get_coupling_line(b), square(40, 0.1))


@pulse.kernel
def coupled_from_a_dict(s):
    drive(get_coupling_line(s, PAIR[s]), square(40, 0.1))
    drive(get_coupling_line(PAIR[s]), square(40, 0.1))


@pulse.kernel
def coupled_from_a_name(s):
    b = PAIR[s]
    drive(get_coupling_line(b, s), square(40, 0.1))
    drive(get_coupling_line(b), square(40, 0.1))


@pytest.mark.parametrize("kernel", [coupled_from_a_dict, coupled_from_a_name])
def test_a_handle_names_a_qudit_of_a_coupling_line(kernel):
    assert _program(kernel, CS.qudits[0]) == _program(coupled_given, *CS.qudits)


def test_a_handle_of_another_system_in_a_coupling_line_is_refused_by_place():
    elsewhere = _coupled("handles-coupled-elsewhere", 5.5e9).qudits[1]

    @pulse.kernel
    def from_elsewhere(s):
        drive(get_coupling_line(s, elsewhere), square(40, 0.1))

    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"get_coupling_line\(\): argument 2 is qudit 1 of handles-coupled-elsewhere, "
        r"and the kernel compiles for handles-coupled",
    ):
        pulse.compile(from_elsewhere).lower(CS.qudits[0])


def _number(a):
    return a.conj().T @ a


def _both(a, b):
    return _number(a) @ _number(b)


@pulse.kernel
def expected_given(s, b):
    drive(get_drive_line(s), square(40, 0.1))
    drive(get_drive_line(b), square(40, 0.1))
    return expectation(b, _number)


@pulse.kernel
def expected_from_a_dict(s):
    drive(get_drive_line(s), square(40, 0.1))
    drive(get_drive_line(PAIR[s]), square(40, 0.1))
    return expectation(PAIR[s], _number)


@pulse.kernel
def expected_of_both(s):
    drive(get_drive_line(s), square(40, 0.1))
    drive(get_drive_line(PAIR[s]), square(40, 0.1))
    return expectation((s, PAIR[s]), _both)


@pulse.kernel
def expected_of_both_given(s, b):
    drive(get_drive_line(s), square(40, 0.1))
    drive(get_drive_line(b), square(40, 0.1))
    return expectation((s, b), _both)


def test_a_handle_names_the_qudit_of_an_expectation():
    assert _program(expected_from_a_dict, CS.qudits[0]) == _program(expected_given, *CS.qudits)
    assert _program(expected_of_both, CS.qudits[0]) == _program(expected_of_both_given, *CS.qudits)


def test_a_fill_that_drives_a_coupling_line_by_a_handle_at_baseband_is_refused():
    @pulse.kernel
    def pairs(s, window):
        drive(get_coupling_line(s, PAIR[s]), square(window, 0.1))

    @pulse.kernel
    def plain(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        drive(da, square(40, 0.1))
        drive(db, square(400, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))

    rule = pulse.IdleReplacement(pairs, threshold=100 * pulse.ns, qudits=[CS.qudits[0]])
    with pytest.raises(
        pulse.CompilationError, match=r"fill pairs\(\) drives a coupling line at baseband"
    ):
        pulse.compile(plain, schedule="asap").replace_idle(rule).lower(*CS.qudits)
