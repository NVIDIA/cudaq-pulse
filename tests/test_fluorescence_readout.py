# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qudit read by fluorescence imaging: ``FluorescenceReadout``."""

from __future__ import annotations

import copy
import math
import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import PhysicalQudit, ReadoutCrosstalk, ReadoutPulse
from cudaq_pulse.quantum_systems.neutral_atom import FluorescenceReadout
from cudaq_pulse.runtime._calls import IQModel


def _system(readout=None, t1_us=0.0, calibrations=None, n=1):
    qudits = {
        i: PhysicalQudit(
            i,
            5e9 + 1e8 * i,
            t1_us,
            0.0,
            anharmonicity_hz=-2e8,
            readout=readout,
            calibrations=calibrations or {},
        )
        for i in range(n)
    }
    return pulse.quantum_system(name="imaged", qudits=qudits)


@pulse.kernel
def measure(q):
    r = get_readout_line(q)  # noqa: F821
    readout(r, square(2, 0.05))  # noqa: F821


def _by_outcome(result):
    total: dict = {}
    for branch in result.branches:
        total[branch.levels] = total.get(branch.levels, 0.0) + branch.probability
    return total


def _reports(readout, initial_state, mode="model", **kwargs):
    qs = _system(readout, **kwargs)
    low = pulse.compile(measure, quantum_system=qs).lower(qs.qudits[0])
    return _by_outcome(pulse.simulate(low, initial_state=initial_state, readout=mode, levels=2))


def test_a_fluorescence_readout_is_a_read_only_value():
    a = FluorescenceReadout(error_1to0=0.02, error_0to1=0.01)
    assert a == FluorescenceReadout(error_0to1=0.01, error_1to0=0.02)
    assert hash(a) == hash(FluorescenceReadout(error_0to1=0.01, error_1to0=0.02))
    assert a != FluorescenceReadout(error_1to0=0.02)
    assert repr(a) == "FluorescenceReadout(error_1to0=0.02, error_0to1=0.01)"
    assert repr(FluorescenceReadout()) == "FluorescenceReadout()"
    assert pickle.loads(pickle.dumps(a)) == a and copy.deepcopy(a) == a
    assert a.replace(error_0to1=0.0) == FluorescenceReadout(error_1to0=0.02)
    assert isinstance(a, pulse.quantum_systems.Readout) and a.frequency_hz is None
    with pytest.raises(AttributeError):
        a.error_1to0 = 0.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        FluorescenceReadout(0.02)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("initial_state", "expected"),
    [([0, 1], {(0,): 0.1, (1,): 0.9}), ([1, 0], {(0,): 0.95, (1,): 0.05})],
)
def test_a_modelled_readout_reports_through_its_assignment_errors(initial_state, expected):
    reports = _reports(FluorescenceReadout(error_1to0=0.1, error_0to1=0.05), initial_state)
    assert reports == pytest.approx(expected)


def test_an_ideal_readout_reports_the_measured_level():
    reports = _reports(FluorescenceReadout(error_1to0=0.1), [0, 1], mode="ideal")
    assert reports == pytest.approx({(1,): 1.0})


def test_decay_during_the_window_adds_to_the_one_to_zero_error():
    window = {pulse.gates.READOUT: ReadoutPulse(duration_ns=500.0)}
    imaged = FluorescenceReadout(error_1to0=0.1)
    plain = _reports(imaged, [0, 1], t1_us=10.0, calibrations=window)
    decayed = _reports(imaged, [0, 1], mode="model_with_decay", t1_us=10.0, calibrations=window)
    extra = 1 - math.exp(-500 / (2 * 10e3))
    assert decayed[(0,)] - plain[(0,)] == pytest.approx(plain[(1,)] * extra, rel=1e-6)


def test_decay_over_an_atom_scale_image_adds_to_the_one_to_zero_error():
    # A 10 ms image of an atom whose bright level lives 1 s: 1 - exp(-t / 2 T1).
    window = {pulse.gates.READOUT: ReadoutPulse(duration_ns=10e6)}
    imaged = FluorescenceReadout(error_1to0=0.02)
    plain = _reports(imaged, [0, 1], t1_us=1e6, calibrations=window)
    decayed = _reports(imaged, [0, 1], mode="model_with_decay", t1_us=1e6, calibrations=window)
    extra = 1 - math.exp(-10e6 / (2 * 1e9))
    assert decayed[(0,)] - plain[(0,)] == pytest.approx(plain[(1,)] * extra, rel=1e-6)


@pulse.kernel
def _reset_if_read_1(q):
    d = get_drive_line(q)  # noqa: F821
    r = get_readout_line(q)  # noqa: F821
    result = readout(r, square(2, 0.05))  # noqa: F821
    sync(d, r)  # noqa: F821
    if result:
        drive(d, square(40, math.pi / 20))  # noqa: F821


def test_a_measured_if_acts_on_the_reported_level():
    # From |1>, 1 is reported with probability 0.9 and the pi pulse runs:
    # the atom ends in |1> only when 0 was reported, 0.1.
    qs = _system(FluorescenceReadout(error_1to0=0.1))
    low = pulse.compile(_reset_if_read_1, quantum_system=qs).lower(qs.qudits[0])
    result = pulse.simulate(low, initial_state=[0, 1], readout="model", levels=2)
    assert _by_outcome(result) == pytest.approx({(0,): 0.1, (1,): 0.9})
    assert result.level_populations(qs.qudits[0])[1] == pytest.approx(0.1, abs=1e-6)


def test_seeded_shots_repeat_and_follow_the_assignment_errors():
    qs = _system(FluorescenceReadout(error_1to0=0.1, error_0to1=0.05))
    low = pulse.compile(measure, quantum_system=qs).lower(qs.qudits[0])

    def shots(seed):
        result = pulse.simulate(
            low, initial_state=[0, 1], readout="model", levels=2, shots_count=2000, seed=seed
        )
        return [row[0] for row in result.records]

    first = shots(5)
    assert shots(5) == first
    assert shots(6) != first
    mean = sum(first) / len(first)
    assert mean == pytest.approx(0.9, abs=4 * math.sqrt(0.9 * 0.1 / len(first)))


def test_a_call_that_takes_iq_points_is_refused_through_simulate():
    qs = _system(FluorescenceReadout())

    @pulse.classical(max_latency_ns=0)
    def discriminate(points: list[complex]) -> pulse.Bits:
        return [int(points[0].real > 0)]

    @pulse.kernel
    def iq_reset(q):
        d = get_drive_line(q)  # noqa: F821
        r = get_readout_line(q)  # noqa: F821
        result = readout(r, square(2, 0.05))  # noqa: F821
        sync(d, r)  # noqa: F821
        if discriminate.submit([result]).result()[0]:
            drive(d, square(40, math.pi / 20))  # noqa: F821

    low = pulse.compile(iq_reset, quantum_system=qs).lower(qs.qudits[0])
    with pytest.raises(pulse.UnsupportedError, match="no readout model for FluorescenceReadout"):
        pulse.simulate(low, shots_count=10, seed=1, levels=2)


@pytest.mark.parametrize(
    ("field", "value", "accepted"),
    [
        ("error_1to0", 0.0, True),
        ("error_0to1", 1, True),
        ("error_1to0", 1.5, False),
        ("error_0to1", -0.1, False),
        ("error_1to0", math.nan, False),
    ],
)
def test_the_assignment_errors_are_fractions_from_0_to_1(field, value, accepted):
    readout = FluorescenceReadout(**{field: value})
    if accepted:
        _system(readout)
        return
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _system(readout)
    [problem] = map(str, raised.value.problems)
    assert problem.startswith(f"qudits[0].readout.{field}: {value!r} is not a finite number")


def test_what_needs_a_resonator_is_refused_by_name():
    qs = _system(FluorescenceReadout())
    with pytest.raises(pulse.UnsupportedError, match="no readout model for FluorescenceReadout"):
        IQModel(qs._description, (0,), decay=False)
    crossed = _system(FluorescenceReadout(), n=2)
    crossed = crossed.replace(readout_crosstalk=[ReadoutCrosstalk(0, 1, 1e5)])

    @pulse.kernel
    def measure_beside(q, p):
        drive(get_drive_line(p), square(4, 0.01))  # noqa: F821
        readout(get_readout_line(q), square(2, 0.05))  # noqa: F821

    low = pulse.compile(measure_beside, quantum_system=crossed).lower(*crossed.qudits[0:2])
    with pytest.raises(pulse.UnsupportedError, match="qudit 0 has a FluorescenceReadout"):
        pulse.simulate(low, levels=2)
    with pytest.raises(pulse.UnsupportedError, match="got a FluorescenceReadout"):
        qs.as_dict()
