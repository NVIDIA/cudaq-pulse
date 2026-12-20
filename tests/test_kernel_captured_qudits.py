# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kernel that reads qudit handles, or a quantum system, from its globals
or closure cells takes its quantum system from them, as if the handles had
been passed."""

from __future__ import annotations

import pickle
import sys
import threading

import cudaq_pulse as pulse
import pytest

SYSTEM = pulse.systems.transmon_lattice(4)
OTHER = pulse.systems.transmon_lattice(3)


@pulse.kernel
def excite_first():
    qudit = SYSTEM.qudits[0]
    drive(get_drive_line(qudit), square(40, 0.1))


@pulse.kernel
def excite_given_and_second(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(SYSTEM.qudits[1]), square(40, 0.1))


@pulse.kernel
def excite_both_systems():
    drive(get_drive_line(SYSTEM.qudits[0]), square(40, 0.1))
    drive(get_drive_line(OTHER.qudits[0]), square(40, 0.1))


@pulse.kernel
def calls_excite_first():
    excite_first()


@pytest.mark.level0
def test_a_kernel_without_arguments_runs_on_the_system_its_global_holds():
    assert excite_first() is None
    program = excite_first.lower()
    assert program.quantum_system is SYSTEM
    assert [(e.kind, e.qudit, e.duration_cycles) for e in program.schedule] == [("drive", 0, 40)]
    assert excite_first.lower() is program


@pytest.mark.level0
def test_rebinding_the_global_moves_the_next_call_to_the_new_system(monkeypatch):
    first = excite_first.lower()
    compiled = excite_first.cache_info().compiled
    monkeypatch.setattr(sys.modules[__name__], "SYSTEM", OTHER)
    moved = excite_first.lower()
    assert moved.quantum_system is OTHER
    assert excite_first.cache_info().compiled == compiled + 1
    monkeypatch.undo()
    # Back on the first system, its specialization is found again.
    assert excite_first.lower() is first
    assert excite_first.cache_info().compiled == compiled + 1


def test_a_closure_cell_holds_the_system_too():
    def make(system):
        @pulse.kernel
        def excite():
            drive(get_drive_line(system.qudits[2]), square(40, 0.1))

        return excite

    program = make(OTHER).lower()
    assert program.quantum_system is OTHER
    assert [e.qudit for e in program.schedule] == [2]


def test_a_global_list_of_handles_is_read_at_each_call():
    held = [SYSTEM.qudits[0]]

    @pulse.kernel
    def excite():
        drive(get_drive_line(held[0]), square(40, 0.1))

    assert [e.qudit for e in excite.lower().schedule] == [0]
    held[0] = SYSTEM.qudits[3]
    assert [e.qudit for e in excite.lower().schedule] == [3]
    held[0] = OTHER.qudits[1]
    program = excite.lower()
    assert program.quantum_system is OTHER
    assert [e.qudit for e in program.schedule] == [1]


def test_print_in_a_kernel_runs_while_it_is_traced(capsys):
    system = pulse.systems.transmon_lattice(2)

    @pulse.kernel
    def shows():
        qudit = system.qudits[0]
        print(qudit)
        drive(get_drive_line(qudit), square(40, 0.1))

    shows()
    shows()
    # Traced once, so printed once: later calls reuse the compiled program.
    assert capsys.readouterr().out == f"{system.qudits[0]}\n"


@pytest.mark.level0
def test_captured_and_passed_handles_of_one_system_mix():
    program = excite_given_and_second.lower(SYSTEM.qudits[0])
    assert program.quantum_system is SYSTEM
    assert sorted(e.qudit for e in program.schedule) == [0, 1]


def test_captured_and_passed_handles_of_two_systems_are_refused():
    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"qudit 1 of transmon_lattice:4, and the kernel compiles for transmon_lattice:3",
    ):
        excite_given_and_second(OTHER.qudits[0])


def test_handles_of_two_captured_systems_are_refused():
    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"excite_both_systems\(\) reads qudits of two different quantum systems, "
        r"'transmon_lattice:4' and 'transmon_lattice:3': global 'SYSTEM.qudits' holds handles "
        r"of quantum system 'transmon_lattice:4', global 'OTHER.qudits' of quantum system "
        r"'transmon_lattice:3'",
    ):
        excite_both_systems.lower()


def test_two_equal_systems_read_by_one_kernel_are_one():
    one, two = pulse.systems.transmon_lattice(2), pulse.systems.transmon_lattice(2)

    @pulse.kernel
    def both():
        drive(get_drive_line(one.qudits[0]), square(40, 0.1))
        drive(get_drive_line(two.qudits[1]), square(40, 0.1))

    assert sorted(e.qudit for e in both.lower().schedule) == [0, 1]
    assert both.lower() is both.lower()


def test_a_handle_read_but_not_used_as_a_qudit_needs_no_match():
    # Only the handles the kernel names qudits by are checked against the
    # quantum system it compiles for.
    @pulse.kernel
    def counts(q):
        drive(get_drive_line(q), square(20 * len(OTHER.qudits), 0.1))

    assert [e.duration_cycles for e in counts.lower(SYSTEM.qudits[0]).schedule] == [60]


def test_compile_for_another_system_than_the_captured_one_is_refused():
    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"qudit 0 of transmon_lattice:4, and the kernel compiles for transmon_lattice:3",
    ):
        pulse.compile(excite_first, quantum_system=OTHER)


def test_compile_for_the_captured_system_or_for_none():
    pinned = pulse.compile(excite_first, quantum_system=SYSTEM)
    assert [e.qudit for e in pinned.schedule] == [0]
    unpinned = pulse.compile(excite_first)
    assert unpinned() is None
    assert unpinned.lower().quantum_system is SYSTEM


@pytest.mark.level0
def test_a_kernel_called_from_another_brings_its_system():
    program = calls_excite_first.lower()
    assert program.quantum_system is SYSTEM
    assert [e.qudit for e in program.schedule] == [0]


def test_a_value_read_off_a_system_that_is_not_a_handle_gives_no_system():
    @pulse.kernel
    def named():
        print(SYSTEM.name)

    with pytest.raises(pulse.NoQuantumSystemError, match="reads none from its globals"):
        named.lower()


def test_a_kernel_reading_handles_pickles_by_name_and_runs_where_it_is_loaded():
    loaded = pickle.loads(pickle.dumps(excite_first))
    assert loaded is excite_first
    program = pickle.loads(pickle.dumps(excite_first.lower()))
    assert program.quantum_system == SYSTEM
    assert [e.qudit for e in program.schedule] == [0]


def test_cloudpickle_sends_a_kernel_with_the_system_it_reads():
    cloudpickle = pytest.importorskip("cloudpickle")
    system = pulse.systems.transmon_lattice(2)

    @pulse.kernel
    def excite():
        drive(get_drive_line(system.qudits[1]), square(40, 0.1))

    program = cloudpickle.loads(cloudpickle.dumps(excite)).lower()
    assert program.quantum_system == system
    assert [e.qudit for e in program.schedule] == [1]


def test_threads_that_call_first_at_once_compile_once():
    system = pulse.systems.transmon_lattice(5)

    @pulse.kernel
    def excite():
        drive(get_drive_line(system.qudits[2]), square(40, 0.1))

    barrier = threading.Barrier(8)
    programs, errors = [], []

    def call():
        barrier.wait()
        try:
            programs.append(excite.lower())
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len({id(p) for p in programs}) == 1
    assert excite.cache_info().compiled == 1


def test_a_rebound_drift_age_is_the_one_the_call_plays():
    from cudaq_pulse.quantum_systems.drift import Drift, OrnsteinUhlenbeck

    drift = Drift({0: {"frequency_hz": OrnsteinUhlenbeck(200e3, 10 * pulse.s)}}, seed=5)
    qpu = drift(SYSTEM, 0 * pulse.s)

    @pulse.kernel
    def excite():
        drive(get_drive_line(qpu.qudits[0]), square(40, 0.1))

    for batch in range(3):
        qpu = drift(SYSTEM, batch * pulse.s)  # the chip at this batch
        program = excite.lower()
        assert program.quantum_system is qpu
        assert program.quantum_system.true_qudits[0].frequency_hz == (
            qpu.true_qudits[0].frequency_hz
        )


def test_two_drift_ages_read_by_one_kernel_are_refused():
    from cudaq_pulse.quantum_systems.drift import Drift, OrnsteinUhlenbeck

    drift = Drift({0: {"frequency_hz": OrnsteinUhlenbeck(200e3, 10 * pulse.s)}}, seed=5)
    young, old = drift(SYSTEM, 0 * pulse.s), drift(SYSTEM, 1 * pulse.s)

    @pulse.kernel
    def both():
        drive(get_drive_line(young.qudits[0]), square(40, 0.1))
        drive(get_drive_line(old.qudits[1]), square(40, 0.1))

    with pytest.raises(pulse.QuantumSystemMismatchError, match="two drift ages"):
        both.lower()


def _on_system():
    return SYSTEM.qudits[0]


def _on_other():
    return OTHER.qudits[0]


HELPER = _on_system
HELPERS = [_on_system]


@pulse.kernel
def through_a_helper():
    drive(get_drive_line(HELPER()), square(40, 0.1))


@pulse.kernel
def through_a_table():
    drive(get_drive_line(HELPERS[0]()), square(40, 0.1))


def test_rebinding_a_helper_moves_the_call_to_its_system(monkeypatch):
    assert through_a_helper.lower().quantum_system is SYSTEM
    monkeypatch.setattr(sys.modules[__name__], "HELPER", _on_other)
    assert through_a_helper.lower().quantum_system is OTHER


def test_a_table_of_helpers_is_searched_and_read_at_each_call():
    assert through_a_table.lower().quantum_system is SYSTEM
    HELPERS[0] = _on_other
    try:
        assert through_a_table.lower().quantum_system is OTHER
    finally:
        HELPERS[0] = _on_system
    assert through_a_table.lower().quantum_system is SYSTEM


def test_closures_of_one_code_each_bring_their_own_system():
    def make(system):
        def helper():
            return system.qudits[0]

        return helper

    first, second = make(SYSTEM), make(OTHER)

    @pulse.kernel
    def both():
        drive(get_drive_line(first()), square(40, 0.1))
        drive(get_drive_line(second()), square(40, 0.1))

    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"closure variable 'system.qudits' in .*helper\(\) holds handles of quantum "
        r"system 'transmon_lattice:4', closure variable 'system.qudits' in .*helper\(\) of",
    ):
        both.lower()


def test_one_global_of_two_systems_is_named_once():
    mixed = [SYSTEM.qudits[0], OTHER.qudits[0]]

    @pulse.kernel
    def reads_mixed():
        for qudit in mixed:
            drive(get_drive_line(qudit), square(40, 0.1))

    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"closure variable 'mixed' holds handles of both; read handles",
    ):
        reads_mixed.lower()


def test_a_read_with_constant_keys_takes_the_handle_it_gets():
    mixed = [SYSTEM.qudits[0], OTHER.qudits[0]]
    nested = ({"a": [OTHER.qudits[1]]}, SYSTEM.qudits[0])

    @pulse.kernel
    def first():
        drive(get_drive_line(mixed[0]), square(40, 0.1))

    @pulse.kernel
    def deep():
        drive(get_drive_line(nested[0]["a"][0]), square(40, 0.1))

    assert first.lower().quantum_system is SYSTEM
    assert deep.lower().quantum_system is OTHER


def test_subclasses_of_lists_and_dicts_hold_handles_too():
    from collections import OrderedDict

    class Handles(list):
        pass

    table = OrderedDict(a=OTHER.qudits[2])
    held = Handles([OTHER.qudits[1]])

    @pulse.kernel
    def from_an_ordered_dict():
        drive(get_drive_line(table["a"]), square(40, 0.1))

    @pulse.kernel
    def from_a_list_subclass():
        drive(get_drive_line(held[0]), square(40, 0.1))

    assert from_an_ordered_dict.lower().quantum_system is OTHER
    assert from_a_list_subclass.lower().quantum_system is OTHER


@pytest.fixture
def searches(monkeypatch):
    """The functions searched for the quantum system they read, in order."""
    from cudaq_pulse.kernel import _kernel

    found = []
    find = _kernel._find_captured

    def counted(fn):
        found.append(fn)
        return find(fn)

    monkeypatch.setattr(_kernel, "_find_captured", counted)
    return found


def test_a_call_with_the_global_unchanged_does_not_search_again(searches):
    many = list(SYSTEM.qudits)

    @pulse.kernel
    def first_of_many():
        drive(get_drive_line(many[0]), square(40, 0.1))

    first_of_many.lower()
    assert len(searches) == 1
    for _ in range(5):
        first_of_many.lower()
    assert len(searches) == 1


def test_a_handle_named_by_label_is_searched_for_once(searches):
    system = pulse.systems.transmon_surface17()

    @pulse.kernel
    def by_label():
        drive(get_drive_line(system.qudit("D1")), square(40, 0.1))

    for _ in range(4):
        assert by_label.lower().quantum_system is system
    assert len(searches) == 1


def test_a_compiled_kernel_shares_what_its_kernel_found(searches):
    excite_first.cache_clear()
    excite_first.lower()
    assert len(searches) == 1
    assert pulse.compile(excite_first).lower().quantum_system is SYSTEM
    assert pulse.compile(excite_first)() is None
    assert len(searches) == 1


def test_a_drift_age_changed_in_a_list_in_place_is_the_one_played():
    from cudaq_pulse.quantum_systems.drift import Drift, OrnsteinUhlenbeck

    drift = Drift({0: {"frequency_hz": OrnsteinUhlenbeck(200e3, 10 * pulse.s)}}, seed=5)
    young, old = drift(SYSTEM, 0 * pulse.s), drift(SYSTEM, 1 * pulse.s)
    current = [young.qudits[0]]

    @pulse.kernel
    def excite():
        drive(get_drive_line(current[0]), square(40, 0.1))

    assert excite.lower().quantum_system is young
    current[0] = old.qudits[0]
    assert excite.lower().quantum_system is old
    current[0] = young.qudits[0]
    assert excite.lower().quantum_system is young


def _drift_ages():
    from cudaq_pulse.quantum_systems.drift import Drift, OrnsteinUhlenbeck

    drift = Drift({0: {"frequency_hz": OrnsteinUhlenbeck(200e3, 10 * pulse.s)}}, seed=5)
    return drift(SYSTEM, 0 * pulse.s), drift(SYSTEM, 1 * pulse.s)


def test_a_drift_age_changed_in_a_list_inside_a_tuple_is_the_one_played():
    young, old = _drift_ages()
    held = ([young.qudits[0]],)

    @pulse.kernel
    def excite():
        drive(get_drive_line(held[0][0]), square(40, 0.1))

    assert excite.lower().quantum_system is young
    held[0][0] = old.qudits[0]
    assert excite.lower().quantum_system is old


def test_a_drift_age_changed_past_the_first_handle_of_a_nested_list_is_the_one_played():
    young, old = _drift_ages()
    rows = [[young.qudits[0], young.qudits[1]]]

    @pulse.kernel
    def excite_second():
        drive(get_drive_line(rows[0][1]), square(40, 0.1))

    assert excite_second.lower().quantum_system is young
    rows[0][1] = old.qudits[1]
    assert excite_second.lower().quantum_system is old


def test_a_drift_kernel_checks_only_the_handle_it_reads(monkeypatch):
    from cudaq_pulse.kernel import _captured

    young, _ = _drift_ages()
    many = [list(young.qudits) * 8]
    seen = []
    leaves = _captured._leaves

    def counted(value, out, depth=0):
        seen.append(value)
        return leaves(value, out, depth)

    @pulse.kernel
    def excite():
        drive(get_drive_line(many[0][3]), square(40, 0.1))

    assert excite.lower().quantum_system is young
    monkeypatch.setattr(_captured, "_leaves", counted)
    excite.lower()
    assert len(seen) == 1


def test_a_miss_with_the_same_quantum_system_searches_once(searches):
    held = [SYSTEM.qudits[0]]

    @pulse.kernel
    def excite():
        drive(get_drive_line(held[0]), square(40, 0.1))

    excite.lower()
    assert len(searches) == 1
    held[0] = SYSTEM.qudits[1]
    excite.lower()
    assert len(searches) == 1


def test_a_dict_of_helpers_changed_in_place_is_searched_again(searches):
    helpers = {"one": _on_system}

    @pulse.kernel
    def by_key():
        drive(get_drive_line(helpers["one"]()), square(40, 0.1))

    assert by_key.lower().quantum_system is SYSTEM
    assert len(searches) == 1
    helpers["one"] = _on_other
    assert by_key.lower().quantum_system is OTHER
    assert len(searches) == 2


def test_quantum_systems_held_in_a_dict_or_list_are_read():
    systems = {"a": OTHER}
    listed = [OTHER]

    @pulse.kernel
    def from_a_dict():
        drive(get_drive_line(systems["a"].qudits[1]), square(40, 0.1))

    @pulse.kernel
    def from_a_list():
        drive(get_drive_line(listed[0].qudits[1]), square(40, 0.1))

    assert from_a_dict.lower().quantum_system is OTHER
    assert from_a_list.lower().quantum_system is OTHER


def test_a_dict_of_helpers_called_by_key_is_searched():
    helpers = {"other": _on_other}

    @pulse.kernel
    def by_key():
        drive(get_drive_line(helpers["other"]()), square(40, 0.1))

    assert by_key.lower().quantum_system is OTHER
