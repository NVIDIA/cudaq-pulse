# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A simulation's IQ points and traces, read from its result: drawn when
read, as a call's are (at the level each shot's window started at), from a
stream of their own; a shot that fed a classical call keeps that call's
points; a trace integrates to its point."""

from __future__ import annotations

import dataclasses
import math
import pickle

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, ReadoutPulse
from cudaq_pulse.runtime._calls import IQModel

PI_AMP = math.pi / 20
SHOTS = 4000


def _device(t1_us=0.0):
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=t1_us,
        t2_star_us=0.0,
        readout=DispersiveReadout(dispersive_shift_hz=1e6, linewidth_hz=2e6, efficiency=0.5),
        calibrations={pulse.gates.READOUT: ReadoutPulse(amplitude=0.05, duration_ns=300.0)},
    )
    return pulse.quantum_system(name="sim", qudits={0: qudit})


@pulse.kernel
def plus_then_conditional(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(20, PI_AMP))
    sync(d, r)
    m = readout(r, square(600, 0.05))
    sync(d, r)
    if m:
        readout(r, square(600, 0.05))


def _simulate(dev, kernel=plus_then_conditional, **options):
    lowered = pulse.compile(kernel, quantum_system=dev).lower(dev.qudits[0])
    options = {"shots_count": SHOTS, "seed": 5, "levels": 2, "iq": True, **options}
    return pulse.simulate(lowered, **options)


def _center(dev, level):
    return IQModel(dev._description, (0,), decay=False).center(0, level, math.nan, 0.05, 300.0)


def test_points_have_the_shape_of_the_records_and_sit_at_the_true_levels():
    dev = _device()
    result = _simulate(dev, readout="model")
    iq = result.iq
    assert iq.shape == result.records.shape and iq.dtype == np.complex128
    np.testing.assert_array_equal(np.isnan(iq), result.records == -1)
    assert result.iq is iq
    for level in (0, 1):
        at = iq[result.true_records[:, 0] == level, 0]
        assert len(at) > SHOTS / 4
        assert abs(np.mean(at) - _center(dev, level)) < 3 * math.sqrt(1.0 / len(at))
        assert np.std(at.real) == pytest.approx(math.sqrt(0.5), rel=0.06)


def test_reading_the_points_changes_nothing_else():
    dev = _device()
    read = _simulate(dev)
    points = read.iq
    unread = _simulate(dev)
    np.testing.assert_array_equal(read.records, unread.records)
    np.testing.assert_array_equal(read.density_matrix, unread.density_matrix)
    # The seed gives the points too.
    np.testing.assert_array_equal(unread.iq, points)
    assert not np.array_equal(_simulate(dev, seed=6).iq[:, 0], points[:, 0])


def test_a_shot_that_fed_an_iq_call_keeps_its_points():
    dev = _device()
    seen: list[complex] = []

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        seen.append(point)
        return point.real > 0

    @pulse.kernel
    def fed(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        drive(d, square(20, PI_AMP))
        sync(d, r)
        m = readout(r, square(600, 0.05))
        record.submit(m).result()

    result = _simulate(dev, fed)
    handed = np.sort_complex(np.array(seen[-SHOTS:]))
    np.testing.assert_array_equal(np.sort_complex(result.iq[:, 0]), handed)


def test_a_trace_integrates_to_its_point_in_either_order_of_reading():
    dev = _device()
    for trace_first in (False, True):
        result = _simulate(dev, readout="model")
        if trace_first:
            trace = result.iq_trace(1)
            iq = result.iq
        else:
            iq = result.iq
            trace = result.iq_trace(result.measurements[1])
        assert trace.dtype == np.complex64
        window = trace.shape[1]
        measured = result.records[:, 1] != -1
        np.testing.assert_array_equal(np.isnan(trace[:, 0]), ~measured)
        dt = 1 / dev.clock_ghz
        integral = trace[measured].astype(np.complex128).sum(axis=1) * dt / math.sqrt(window * dt)
        np.testing.assert_allclose(integral, iq[measured, 1], atol=1e-6)
    # Each sample's noise is white, of the spread that integrates to the
    # point's: sqrt(1 / (2 dt)) per quadrature, about the noiseless signal.
    rows = trace[measured & (result.true_records[:, 1] == 1)].astype(np.complex128)
    spread = np.std((rows - rows.mean(axis=0)).real)
    assert spread == pytest.approx(math.sqrt(0.5 / dt), rel=0.05)


def test_a_trace_of_a_relaxing_qudit_integrates_to_its_point():
    dev = _device(t1_us=0.2)
    result = _simulate(dev, readout="model_with_decay", initial_state=[0, 1])
    trace = result.iq_trace(0).astype(np.complex128)
    dt = 1 / dev.clock_ghz
    integral = trace.sum(axis=1) * dt / math.sqrt(trace.shape[1] * dt)
    np.testing.assert_allclose(integral, result.iq[:, 0], atol=1e-6)


def test_postselect_and_pickle_keep_the_points_and_traces():
    dev = _device()
    result = _simulate(dev, readout="model")
    kept = result.postselect(lambda b: b.levels[0] == 1)
    assert kept.records is not None
    chosen = result.records[:, 0] == 1
    np.testing.assert_array_equal(kept.iq, result.iq[chosen])
    np.testing.assert_array_equal(kept.iq_trace(0), result.iq_trace(0)[chosen])
    back = pickle.loads(pickle.dumps(_simulate(dev, readout="model")))
    np.testing.assert_array_equal(back.iq, result.iq)
    np.testing.assert_array_equal(back.iq_trace(1), result.iq_trace(1))
    drawn = pickle.loads(pickle.dumps(result))
    np.testing.assert_array_equal(drawn.iq, result.iq)


def test_points_need_shots_and_a_trace_a_measurement():
    dev = _device()
    lowered = pulse.compile(plus_then_conditional, quantum_system=dev).lower(dev.qudits[0])
    without = pulse.simulate(lowered, levels=2)
    with pytest.raises(pulse.InvalidValueError, match="simulate with shots_count and iq=True"):
        without.iq  # noqa: B018
    with pytest.raises(pulse.InvalidValueError, match="iq=True keeps the IQ points of the shots"):
        pulse.simulate(lowered, levels=2, iq=True)
    with pytest.raises(pulse.InvalidTypeError, match="iq must be a bool"):
        pulse.simulate(lowered, levels=2, shots_count=10, iq=1)
    result = _simulate(dev)
    with pytest.raises(pulse.InvalidValueError, match="measurements 0 to 1"):
        result.iq_trace(2)
    with pytest.raises(pulse.InvalidValueError, match="an index into result.measurements"):
        result.iq_trace("0")


def test_a_fed_point_that_relaxed_rings_through_its_trace():
    dev = _device(t1_us=0.2)

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        return False

    @pulse.kernel
    def fed(q):
        r = get_readout_line(q)
        record.submit(readout(r, square(600, 0.05))).result()

    result = _simulate(dev, fed, readout="model_with_decay", initial_state=[0, 1])
    trace = result.iq_trace(0).astype(np.complex128)
    _, changes = result.__dict__["_iq_source"].drawn
    # Every shot started the window at |1>; the call's points keep the times
    # those that ended it at |0> relaxed at, and the others did not relax.
    in_zero = result.true_records[:, 0] == 0
    assert in_zero.mean() > 0.5
    assert (changes[:, 0, 0] == 1).all()
    relaxed = changes[:, 0, 1]
    assert np.isfinite(relaxed[in_zero]).all() and np.isnan(relaxed[~in_zero]).all()
    assert (relaxed[in_zero] < 300.0).all() and (changes[in_zero, 0, 2] == 0).all()
    dt = 1 / dev.clock_ghz
    integral = trace.sum(axis=1) * dt / math.sqrt(trace.shape[1] * dt)
    np.testing.assert_allclose(integral, result.iq[:, 0], atol=1e-6)


@pytest.mark.parametrize("mode", ["ideal", "model"])
def test_points_are_drawn_at_the_level_the_window_started_at(mode):
    # T1 0.2 us against a 300 ns window: most shots from |1> end it at |0>,
    # relaxation included, and every point is |1>'s, as a call's would be.
    dev = _device(t1_us=0.2)

    @pulse.kernel
    def once(q):
        readout(get_readout_line(q), square(600, 0.05))

    result = _simulate(dev, once, readout=mode, initial_state=[0, 1])
    lost = 1 - math.exp(-300.0 / 200.0)
    assert (result.true_records[:, 0] == 0).mean() == pytest.approx(lost, abs=0.03)
    iq = result.iq[:, 0]
    assert abs(np.mean(iq) - _center(dev, 1)) < 4 * math.sqrt(1.0 / len(iq))
    # The same points, by level, as a classical call is given.
    trace = result.iq_trace(0).astype(np.complex128)
    dt = 1 / dev.clock_ghz
    integral = trace.sum(axis=1) * dt / math.sqrt(trace.shape[1] * dt)
    np.testing.assert_allclose(integral, iq, atol=1e-6)


def test_a_simulation_keeps_nothing_for_iq_points_unless_asked():
    dev = _device()
    lowered = pulse.compile(plus_then_conditional, quantum_system=dev).lower(dev.qudits[0])
    plain = pulse.simulate(lowered, shots_count=200, seed=5, levels=2, readout="model")
    # Nothing beside the fields main keeps: no program, paths or populations.
    assert "_iq_source" not in vars(plain)
    assert set(vars(plain)) == set(vars(pickle.loads(pickle.dumps(plain))))
    assert "records" in dataclasses.asdict(plain)
    # No pickling hook of the result's own: the points' source pickles itself.
    assert "__getstate__" not in vars(type(plain))
    with pytest.raises(pulse.UnsupportedError, match="pass iq=True to pulse.simulate"):
        plain.iq  # noqa: B018
    with pytest.raises(pulse.UnsupportedError, match="pass iq=True to pulse.simulate"):
        plain.iq_trace(0)
    # The records and state do not depend on asking for the points.
    asked = pulse.simulate(lowered, shots_count=200, seed=5, levels=2, readout="model", iq=True)
    np.testing.assert_array_equal(asked.records, plain.records)
    np.testing.assert_array_equal(asked.density_matrix, plain.density_matrix)
    assert asked.iq.shape == plain.records.shape


def test_a_call_record_keeps_no_window_of_the_program():
    dev = _device()

    @pulse.classical(max_latency_ns=0, name="record")
    def record(point: complex) -> bool:
        return point.real > 0

    @pulse.kernel
    def fed(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        drive(d, square(20, PI_AMP))
        sync(d, r)
        m = readout(r, square(600, 0.05))
        record.submit(m).result()

    from cudaq_pulse.runtime._calls import CallRecord

    # A call record holds its six fields, with or without iq=True, and
    # pickles as one of them.
    names = ("function", "compiled_name", "start_ns", "inputs", "answer", "in_time")
    assert tuple(f.name for f in dataclasses.fields(CallRecord)) == names
    for iq in (False, True):
        result = _simulate(dev, fed, iq=iq)
        calls = [call for branch in result.branches for call in branch.calls]
        assert calls and all(set(vars(call)) == set(names) for call in calls)
        back = pickle.loads(pickle.dumps(result))
        assert [b.calls for b in back.branches] == [b.calls for b in result.branches]
        assert set(vars(back)) == set(vars(result))
    np.testing.assert_array_equal(back.iq, result.iq)


def test_iq_is_refused_up_front_where_no_points_are_kept():
    from cudaq_pulse.quantum_systems.cat import CatModel
    from cudaq_pulse.quantum_systems.neutral_atom import NeutralAtomModel
    from cudaq_pulse.runtime._trajectories import _TrajectoryOscillatorModel

    assert not CatModel(cats={0: 1}, photons=4.0, buffer="eliminated")._keeps_iq(None, None, {})
    # Simulated by the dense stepper: not refused.
    assert NeutralAtomModel(c6_hz_um6=5.42e12)._keeps_iq(None, None, {})
    dev = _device()
    sampled = pulse.quantum_system(
        name="sampled",
        qudits={0: dev.physical_qudits[0]},
        model=_TrajectoryOscillatorModel(levels={0: 3}, dense_up_to=1),
    )
    lowered = pulse.compile(plus_then_conditional, quantum_system=sampled).lower(sampled.qudits[0])
    with pytest.raises(pulse.UnsupportedError, match="without the dense stepper"):
        pulse.simulate(lowered, shots_count=10, iq=True)

    from cudaq_pulse.ops import expectation

    def z(a):
        return np.eye(len(a)) - 2 * a.conj().T @ a

    @pulse.kernel
    def taken(q):
        drive(get_drive_line(q), square(20, PI_AMP))
        return expectation(q, z)

    lowered = pulse.compile(taken, quantum_system=dev).lower(dev.qudits[0])
    with pytest.raises(pulse.UnsupportedError, match="takes expectations keeps no IQ points"):
        pulse.simulate(lowered, shots_count=10, levels=2, iq=True)


def test_points_drawn_without_a_seed_are_fixed_at_the_simulation():
    import copy

    result = _simulate(_device(), seed=None, readout="model")
    first = result.iq.copy()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(result)).iq, first)
    np.testing.assert_array_equal(copy.deepcopy(result).iq_trace(0), result.iq_trace(0))


def test_a_copy_reads_and_pickles_its_points_once_the_original_is_gone():
    import copy
    import gc

    result = _simulate(_device(), readout="model")
    points = result.iq.copy()
    result = _simulate(_device(), readout="model")
    kept = copy.copy(result)
    selected = result.postselect(lambda b: b.levels[0] == 1)
    del result
    gc.collect()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(kept)).iq, points)
    np.testing.assert_array_equal(kept.iq, points)
    back = pickle.loads(pickle.dumps(selected))
    np.testing.assert_array_equal(back.iq, points[kept.records[:, 0] == 1])
