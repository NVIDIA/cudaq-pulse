# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The memory experiment of examples/transmon/transmon_surface17_memory_gadgets.py:
how many rounds it takes."""

from __future__ import annotations

import contextlib
import importlib.util
import io

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

from tests._sources import source_file


@pytest.fixture(scope="module")
def gadgets():
    spec = importlib.util.spec_from_file_location(
        "memory_gadgets_example",
        source_file("examples/transmon/transmon_surface17_memory_gadgets.py"),
    )
    example = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(example)
    return example


def _readouts(example, rounds):
    compiled = pulse.compile(example.memory, quantum_system=example.qs)
    program = compiled.lower(example.qs.qudits[:17], example.calibration(example.qs), rounds)
    return sum(event.kind == "readout" for event in program.schedule)


def test_a_memory_experiment_has_a_first_and_a_last_round_and_extractions_between(gadgets):
    # prepare_zero: 17 resets and 8 syndrome readouts; the last round: 8
    # resets, 8 syndrome readouts and the 9 data qudits; a round between:
    # 8 resets and 8 syndrome readouts.
    assert _readouts(gadgets, 2) == 25 + 25
    assert _readouts(gadgets, 3) == 25 + 16 + 25
    assert _readouts(gadgets, 5) == 25 + 3 * 16 + 25


@pytest.mark.parametrize("rounds", [1, 0, -5])
def test_fewer_than_two_rounds_is_not_a_memory_experiment(gadgets, rounds):
    said = (
        f"memory(): rounds is {rounds}; a memory experiment has two rounds or more "
        "(prepare_zero is the first, measure_z_with_syndrome the last)"
    )
    # Raised while the kernel is traced: the compiler says which call failed.
    with pytest.raises(pulse.CompilationError) as raised:
        _readouts(gadgets, rounds)
    assert said in str(raised.value)
    with pytest.raises(pulse.InvalidValueError) as refused:
        gadgets.extractions_between(rounds)
    assert str(refused.value).startswith(said)


@pytest.mark.parametrize("rounds", [True, 2.0, "3", None])
def test_the_number_of_rounds_is_a_whole_number(gadgets, rounds):
    with pytest.raises(pulse.InvalidValueError, match="a memory experiment has two rounds"):
        gadgets.extractions_between(rounds)
    assert gadgets.extractions_between(2) == 0 and gadgets.extractions_between(7) == 5


@pulse.kernel
def dd(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, 100)
    drive(line, square(40, 0.1))


@pulse.kernel
def check(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    readout(readout_line, square(100, 0.05))
    sync(line, readout_line)


def _lower(example, schedule, *rules, rounds=2):
    compiled = pulse.compile(example.memory, quantum_system=example.qs, schedule=schedule)
    qudits = example.qs.qudits
    return compiled.replace_idle(*rules).lower(qudits[:17], example.calibration(example.qs), rounds)


AMP = 0.1


@pulse.kernel
def dd_named(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, AMP))
    wait(line, 100)
    drive(line, square(40, AMP))


@pulse.kernel
def dd_calibrated(qudit, window):
    line = get_drive_line(qudit)
    flip = line.get_calibration(pulse.gates.X)
    drive(line, flip)
    wait(line, 100)
    drive(line, flip)


@pytest.mark.parametrize("fill", [dd, dd_named, dd_calibrated])
def test_a_drive_only_fill_of_the_auxiliaries_is_compiled_as_it_always_was(
    gadgets, monkeypatch, fill
):
    # Every active reset ends an auxiliary's idle where a branch on it
    # begins: those windows are left alone, and the program is never
    # compiled the other way (one compilation per window tried under rcp).
    from cudaq_pulse import _idle_fills

    def never(*args):
        raise AssertionError("a fill that only drives is not compiled by _idle_fills")

    monkeypatch.setattr(_idle_fills, "_specialize_fills", never)
    auxiliaries = [gadgets.qs.qudits[i] for i in gadgets.AUXILIARIES]
    program = _lower(gadgets, "rcp", pulse.IdleReplacement(fill, threshold=200, qudits=auxiliaries))
    windows = program.idle_windows
    assert len(windows) == 59
    if fill is not dd_calibrated:
        assert sum(w.filled for w in windows) == 6
    assert sum(w.result == "left alone: in or next to an arm of a branch" for w in windows) > 0


def test_each_window_of_several_rules_names_its_own_qudits_fill(gadgets):
    data = [gadgets.qs.qudits[i] for i in gadgets.DATA]
    auxiliaries = [gadgets.qs.qudits[i] for i in gadgets.AUXILIARIES]
    program = _lower(
        gadgets,
        "rcp",
        pulse.IdleReplacement(check, threshold=200, qudits=data),
        pulse.IdleReplacement(dd, threshold=600, qudits=auxiliaries),
    )
    own = {q.index: "check()" for q in data} | {q.index: "dd()" for q in auxiliaries}
    for w in program.idle_windows:
        other = "dd()" if own[w.qudit] == "check()" else "check()"
        assert " and " not in w.result and other not in w.result, w
    assert any(own[w.qudit] in w.result and not w.filled for w in program.idle_windows)


@pulse.kernel
def reset(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    outcome = readout(readout_line, square(200, 0.05))
    sync(line, readout_line)
    if outcome:
        drive(line, square(40, 0.2))
    sync(line, readout_line)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_reading_fill_with_no_window_at_a_branch_is_not_handed_over(
    gadgets, monkeypatch, schedule
):
    # The auxiliaries' gaps that end at a reset's flip are no window of the
    # rule (too short, or before the qudit's first op): compiled as any
    # fill, once.
    from cudaq_pulse import _idle_fills

    handed = []
    real = _idle_fills._handed_over

    def counted(*args, **kwargs):
        handed.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_idle_fills, "_handed_over", counted)
    auxiliaries = [gadgets.qs.qudits[i] for i in gadgets.AUXILIARIES]
    _lower(gadgets, schedule, pulse.IdleReplacement(reset, threshold=200, qudits=auxiliaries))
    assert handed == []
