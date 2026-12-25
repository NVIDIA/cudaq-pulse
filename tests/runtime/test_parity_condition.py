# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A branch on the parity of two measurement results, `if m0 ^ m1:`.

The parity of two results is the most common condition in error correction,
and today it is refused: the two results are combined while the kernel traces
and nothing there combines them. Written as nested ifs the same program
compiles, but the drive is placed twice, once under each arm, instead of once
under one condition.

The issue's tests: Level 0, that the kernel compiles to one drive at cycle
400 whose condition reads both readouts and that the drive runs on exactly
the shots whose two bits differ; Level 1, that a kept loop of 100 rounds
exports as the same rounds written out.
"""

from __future__ import annotations

import itertools

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
)

from tests._exports import written_out_differs

_ROUNDS = 100


def parity(a, b):
    """The issue's kernel: one drive when exactly one of the two results is set."""
    ra, rb, da = get_readout_line(a), get_readout_line(b), get_drive_line(a)
    m0 = readout(ra, square(200 * pulse.ns, 0.05))
    m1 = readout(rb, square(200 * pulse.ns, 0.05))
    if m0 ^ m1:
        drive(da, square(20 * pulse.ns, 0.1))


def parity_in_shots(a, b):
    """The same condition, prepared so the shots say which arm each took:
    both qudits are put in an equal superposition, and the arm flips the
    first one. A shot whose two bits differ leaves the first qudit set where
    it was read, and a shot whose bits agree leaves it as it was read."""
    ra, rb = get_readout_line(a), get_readout_line(b)
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, da.get_calibration(pulse.gates.X90))
    drive(db, db.get_calibration(pulse.gates.X90))
    sync(da, db, ra, rb)
    m0 = readout(ra, square(200 * pulse.ns, 0.05))
    m1 = readout(rb, square(200 * pulse.ns, 0.05))
    if m0 ^ m1:
        drive(da, da.get_calibration(pulse.gates.X))


def parity_rounds(a, b):
    """The issue's kernel, once per round, in a loop the compile keeps."""
    ra, rb, da = get_readout_line(a), get_readout_line(b), get_drive_line(a)
    for _ in range(_ROUNDS):
        m0 = readout(ra, square(200 * pulse.ns, 0.05))
        m1 = readout(rb, square(200 * pulse.ns, 0.05))
        if m0 ^ m1:
            drive(da, square(20 * pulse.ns, 0.1))
        sync(da, ra, rb)


def test_parity_is_one_drive_after_the_later_readout():
    qs = pulse.quantum_system("transmon_surface17")
    a, b = qs.qudit("X1"), qs.qudit("X2")

    program = pulse.kernel(parity).lower(a, b)
    events = program.export_to_controller()["events"]

    drives = [event for event in events if event["kind"] == "drive"]
    assert len(drives) == 1, f"one drive, not one per arm: {drives}"
    assert drives[0]["start_cycles"] == 400, "after the later readout"

    conditions = drives[0]["conditions"]
    assert len(conditions) == 1, "one condition, not one per measurement"
    assert sorted(conditions[0]["readouts"]) == [0, 1], "it reads both readouts"
    assert conditions[0]["test"] == "expression", "a parity is not one readout's is_set"


def test_the_drive_runs_on_the_shots_whose_two_bits_differ():
    qs = pulse.quantum_system("transmon_surface17")
    a, b = qs.qudit("X1"), qs.qudit("X2")

    program = pulse.kernel(parity_in_shots).lower(a, b)
    result = pulse.simulate(program, levels=2, dt_ns=0.5, branches="all")

    for read0, read1 in itertools.product((0, 1), repeat=2):
        kept = result.postselect(
            lambda branch, read0=read0, read1=read1: branch.levels == (read0, read1)
        )
        # The flip under the arm turns the first qudit over where the two bits
        # differ, and the arm does not run where they agree.
        # The arm's X is good to about a percent, not exact: on the published
        # device X1 has T1 12.4 us and T2* 5.6 us, which costs about 0.5% over
        # the arm's 20 ns pulse.
        expected = float(not read0) if read0 ^ read1 else float(read0)
        assert kept.level_population(1, qudit=a) == pytest.approx(expected, abs=0.02), (
            read0,
            read1,
        )


def test_a_kept_loop_of_parity_rounds_exports_as_written_out():
    from cudaq_pulse import controller

    qs = pulse.quantum_system("transmon_surface17")
    a, b = qs.qudit("X1"), qs.qudit("X2")

    lowered = pulse.kernel(parity_rounds, unroll_threshold=0).lower(a, b)
    rolled = lowered.export_to_controller(version=2)
    assert any(event["kind"] == "loop" for event in rolled["events"]), "the loop is kept"

    flat = lowered.export_to_controller(version=1)
    assert not written_out_differs(flat, controller.unroll(rolled))
