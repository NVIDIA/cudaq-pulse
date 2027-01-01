# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed loops between shots: no recompiling, a parameter store, an
estimate log, and tracking a drifting quantum system against its truth."""

from __future__ import annotations

import math
import time

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import calibration as cal
from cudaq_pulse.classical.loop import Estimate, EstimateLog, ParameterStore
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems.drift import Drift, Telegraph

from tests import _tools

PI_AMP = math.pi / 20


def _target(t1_us=20.0):
    qudit = PhysicalQudit(
        index=0, frequency_hz=5e9, anharmonicity_hz=-2e8, t1_us=t1_us, t2_star_us=0.0
    )
    return pulse.quantum_system(name="sim", qudits={0: qudit})


def test_the_store_versions_every_change_and_the_log_round_trips():
    store = ParameterStore({"wait_ns": 1000.0}, amplitude=0.1)
    assert store.values("amplitude", "wait_ns") == (0.1, 1000.0)
    assert store.version == 2
    store.set("amplitude", 0.12, iteration=7)
    assert store["amplitude"] == 0.12 and store.version == 3
    assert store.history[-1].iteration == 7
    with pytest.raises(KeyError, match="no parameter 'phase'"):
        store["phase"]
    with pytest.raises(ValueError, match="finite"):
        store.set("amplitude", math.nan)
    log = EstimateLog()
    log.record(0, "t1_us", 18.0, uncertainty=2.0, truth=20.0)
    log.record(1, "t1_us", 21.0, truth=20.0)
    log.record(1, "amplitude", 0.12)
    assert log.tracking_error("t1_us") == pytest.approx(math.sqrt((4 + 1) / 2))
    assert EstimateLog.from_json(log.to_json()).entries == log.entries
    with pytest.raises(ValueError, match="no estimates"):
        log.tracking_error("amplitude")


@pytest.mark.parametrize("values", [0, "", "amp", [], [("amp", 0.5)]])
def test_parameter_store_requires_a_mapping(values):
    with pytest.raises(pulse.InvalidTypeError, match="mapping"):
        ParameterStore(values)
    store = ParameterStore(amp=0.5)
    with pytest.raises(pulse.InvalidTypeError, match="mapping"):
        store.update(values)
    assert store.snapshot() == {"amp": 0.5}
    assert store.version == 1


def test_parameter_store_only_accepts_none_at_construction():
    store = ParameterStore(None, amp=0.5)
    with pytest.raises(pulse.InvalidTypeError, match="mapping"):
        store.update(None)
    with pytest.raises(pulse.InvalidTypeError, match="parameter name"):
        store[[]]
    assert store["amp"] == 0.5


def test_parameter_store_keywords_override_the_initial_mapping():
    store = ParameterStore({"amp": 0.1, "wait": 10}, amp=0.5)
    assert store.snapshot() == {"amp": 0.5, "wait": 10}
    assert store.version == 2


@pytest.mark.parametrize(
    "store_it",
    [
        lambda store: store[3],
        lambda store: store.set(3, 1.0),
        lambda store: store.update({3: 1.0}),
        lambda store: ParameterStore({3: 1.0}),
    ],
    ids=["lookup", "set", "update", "constructor"],
)
def test_parameter_store_refuses_a_name_that_is_not_a_str(store_it):
    store = ParameterStore(amplitude=0.5)
    with pytest.raises(pulse.InvalidTypeError, match=r"^a parameter name is a str, got 3$"):
        store_it(store)
    assert store.snapshot() == {"amplitude": 0.5}
    assert store.version == 1 and len(store.history) == 1
    with pytest.raises(
        pulse.NotFoundError, match=r"no parameter 'sigma' \(the store has amplitude\)"
    ):
        store["sigma"]


@pytest.mark.parametrize(
    ("value", "shown"),
    [("half", "'half'"), (None, "None")],
)
def test_parameter_store_names_the_parameter_of_a_value_that_is_not_a_number(value, shown):
    store = ParameterStore(amplitude=0.5)
    with pytest.raises(pulse.InvalidTypeError, match=rf"^amplitude must be a number, got {shown}$"):
        store.set("amplitude", value)
    assert store["amplitude"] == 0.5 and store.version == 1
    store.set("amplitude", "0.25")  # float() still converts what it did
    assert store["amplitude"] == 0.25


@pytest.mark.parametrize(
    ("args", "keywords", "message"),
    [
        (("first", "t1_us", 18.0), {}, r"^t1_us: iteration must be an int, got 'first'$"),
        ((True, "t1_us", 18.0), {}, r"^t1_us: iteration must be an int, got True$"),
        ((0, 7, 18.0), {}, r"^an estimate name is a str, got 7$"),
        ((0, "t1_us", "fast"), {}, r"^t1_us must be a number, got 'fast'$"),
        ((0, "t1_us", None), {}, r"^t1_us must be a number, got None$"),
        ((0, "t1_us", 18.0), {"uncertainty": "wide"}, r"^t1_us: uncertainty must be a number"),
        ((0, "t1_us", 18.0), {"truth": [20.0]}, r"^t1_us: truth must be a number"),
        ((0, "t1_us", 18.0), {"time_s": "now"}, r"^t1_us: time_s must be a number"),
    ],
    ids=["str-iteration", "bool-iteration", "int-name", "str-value", "none-value"]
    + ["uncertainty", "truth", "time_s"],
)
def test_estimate_log_names_the_estimate_of_an_argument_of_the_wrong_type(args, keywords, message):
    log = EstimateLog()
    with pytest.raises(pulse.InvalidTypeError, match=message):
        log.record(*args, **keywords)
    assert len(log) == 0


def test_estimate_log_stores_the_numbers_float_takes_as_floats():
    log = EstimateLog()
    log.record(np.int64(3), "t1_us", 18, uncertainty=np.float32(2.0), truth=20, time_s=None)
    (estimate,) = log.entries
    assert (estimate.value, estimate.uncertainty, estimate.truth) == (18.0, 2.0, 20.0)
    assert {type(v) for v in (estimate.value, estimate.uncertainty, estimate.truth)} == {float}
    assert estimate.time_s is None and estimate.iteration == 3 and type(estimate.iteration) is int
    assert EstimateLog.from_json(log.to_json()).entries == log.entries


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            '{"iteration": 0, "name": "t1_us", "value": 1.0}',
            r"^an estimate log is a JSON array of estimates, got dict",
        ),
        ("[1]", r"^estimate 0 is a JSON object, got int 1$"),
        ('[{"iteration": 0, "name": "t1_us"}]', r'^estimate 0 has no "value"$'),
        (
            '[{"iteration": 0, "name": "a", "value": 1.0}, {"name": "a", "value": 2.0}]',
            r'^estimate 1 has no "iteration"$',
        ),
        (
            '[{"iteration": 0, "name": "t1_us", "value": 1.0, "unit": "us"}]',
            r'^estimate 0 has fields an Estimate does not have: "unit"$',
        ),
    ],
    ids=["one-object", "not-an-object", "no-value", "second-without-iteration", "extra-field"],
)
def test_estimate_log_from_json_says_which_estimate_is_malformed(text, message):
    with pytest.raises(pulse.InvalidValueError, match=message):
        EstimateLog.from_json(text)


def test_estimate_log_from_json_converts_numbers_as_record_does():
    log = EstimateLog.from_json(
        '[{"iteration": 0, "name": "t1_us", "value": "18", "truth": "20", "time_s": null}]'
    )
    assert log.tracking_error("t1_us") == 2.0


def test_estimate_log_from_json_names_the_entry_with_a_bad_value():
    text = (
        '[{"iteration": 0, "name": "t1_us", "value": 18},'
        ' {"iteration": 1, "name": "t1_us", "value": 19, "truth": "unknown"}]'
    )
    with pytest.raises(pulse.InvalidValueError, match=r"estimate 1.*t1_us.*truth"):
        EstimateLog.from_json(text)


def test_parameter_store_reader_is_named_live_and_clamped():
    store = ParameterStore(x=2.0)
    reader = store.reader("x", bounds=(0.0, 3.0))

    assert reader.name == "read_x"
    assert reader() == 2.0

    store.set("x", 4.0)
    assert reader() == 3.0
    store.set("x", -1.0)
    assert reader() == 0.0

    with pytest.raises(KeyError, match="no parameter 'missing'"):
        store.reader("missing")


def test_parameter_store_reader_keeps_the_bounds_it_checked():
    store = ParameterStore(wait=40.0)
    bounds = [0.0, 30.0]
    read = store.reader("wait", bounds=bounds)
    bounds.clear()
    assert read() == 30.0
    store.set("wait", 20.0)
    assert read() == 20.0


@pytest.mark.parametrize(
    ("bounds", "error", "message"),
    [
        (
            (50.0,),
            pulse.InvalidTypeError,
            "read_wait: bounds is a pair (low, high) of numbers, got (50.0,)",
        ),
        (
            100.0,
            pulse.InvalidTypeError,
            "read_wait: bounds is a pair (low, high) of numbers, got 100.0",
        ),
        (
            ("0", "100"),
            pulse.InvalidTypeError,
            "read_wait: bounds is a pair (low, high) of numbers, got ('0', '100')",
        ),
        (
            (100.0, 0.0),
            pulse.InvalidValueError,
            "read_wait: bounds must be (low, high) with low <= high, got (100.0, 0.0)",
        ),
        (
            (math.nan, 1.0),
            pulse.InvalidValueError,
            "read_wait: bounds must be (low, high) with low <= high, got (nan, 1.0)",
        ),
    ],
    ids=["one-item", "not-a-pair", "strings", "reversed", "nan"],
)
def test_parameter_store_reader_checks_its_bounds_when_made(bounds, error, message):
    store = ParameterStore(wait=40.0)
    with pytest.raises(error) as caught:
        store.reader("wait", bounds=bounds)
    assert str(caught.value) == message


@pytest.mark.parametrize("bounds", [None, (0.0, 100.0), [0, 30], (40.0, 40.0)])
def test_parameter_store_reader_takes_bounds_in_order_as_before(bounds):
    store = ParameterStore(wait=40.0)
    expected = 40.0 if bounds is None else min(max(40.0, bounds[0]), bounds[1])
    assert store.reader("wait", bounds=bounds)() == expected


def test_parameter_store_snapshot_is_an_independent_copy():
    store = ParameterStore(amplitude=0.1)
    snapshot = store.snapshot()

    snapshot["amplitude"] = 0.2
    snapshot["wait_ns"] = 1000.0
    assert store.snapshot() == {"amplitude": 0.1}

    store.set("amplitude", 0.3)
    assert snapshot == {"amplitude": 0.2, "wait_ns": 1000.0}


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (1, "estimate 0 must be an Estimate, got int"),
        (Estimate(0, "t1_us", "x"), "t1_us must be a number"),
    ],
)
def test_estimate_log_extend_refuses_invalid_entries(entry, message):
    log = EstimateLog()
    with pytest.raises(pulse.InvalidTypeError, match=message):
        log.extend([entry])
    assert not log.entries


def test_estimate_log_extend_checks_the_whole_batch_before_adding_anything():
    log = EstimateLog()
    log.record(0, "t1_us", 18.0)
    before = log.entries.copy()
    with pytest.raises(pulse.InvalidTypeError, match="estimate 1 must be an Estimate, got int"):
        log.extend(iter([Estimate(1, "t1_us", 20), 1]))
    assert log.entries == before


def test_estimate_log_extend_converts_numbers_as_record_does():
    log = EstimateLog()
    log.extend([Estimate(0, "t1_us", 21, uncertainty=1, truth=20, time_s=2)])
    expected = EstimateLog()
    expected.record(0, "t1_us", 21, uncertainty=1, truth=20, time_s=2)
    assert log.to_json() == expected.to_json()


def test_estimate_log_extend_preserves_order_series_and_length():
    log = EstimateLog()
    log.record(0, "t1_us", 18.0)
    log.record(1, "amplitude", 0.1)

    additional = EstimateLog()
    additional.record(2, "t1_us", 21.0)
    additional.record(3, "amplitude", 0.12)
    log.extend(additional.entries)

    assert len(log) == 4
    assert EstimateLog.from_json(log.to_json()).entries == log.entries
    assert [entry.iteration for entry in log.entries] == [0, 1, 2, 3]
    assert [entry.iteration for entry in log.series("t1_us")] == [0, 2]
    assert [entry.iteration for entry in log.series("amplitude")] == [1, 3]


STORE = ParameterStore(wait_cycles=4000.0, amplitude=PI_AMP)
READ_WAIT = STORE.reader("wait_cycles", bounds=(0.0, 80000.0))


@pulse.kernel
def t1_shot(q, amplitude: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, amplitude))
    wait(d, READ_WAIT.submit().result(), bounds=(0, 80000))
    sync(d, r)
    readout(r, square(400, 0.05))


def test_ten_thousand_iterations_run_without_compiling_again():
    dev = _target()
    q = dev.qudits[0]
    compiled = pulse.compile(t1_shot, quantum_system=dev)
    start = time.perf_counter()
    for i in range(10_000):
        compiled.lower(q, STORE["amplitude"])
        STORE.set("amplitude", PI_AMP * (1 + 0.001 * (i % 7)), iteration=i)
    per_iteration_us = (time.perf_counter() - start) / 10_000 * 1e6
    assert compiled.cache_info().compiled == 1
    # A cache hit and a bind, no compiling; the time is the uninstrumented build's.
    assert _tools.under_sanitizers() or per_iteration_us < 200
    # The wait is read when the program runs: simulating after changing the
    # store gives the new wait's decay, from the same compiled kernel.
    STORE.set("amplitude", PI_AMP)
    for wait_cycles in (4000.0, 20000.0):
        STORE.set("wait_cycles", wait_cycles)
        result = pulse.simulate(compiled.lower(q, STORE["amplitude"]), dt_ns=1.0, levels=2)
        elapsed_ns = wait_cycles / dev.clock_ghz + 20 + 200
        assert {b.levels: b.probability for b in result.branches}[(1,)] == pytest.approx(
            math.exp(-elapsed_ns / 20e3), abs=5e-3
        )
    assert compiled.cache_info().compiled == 1


def test_tracking_a_switching_t1_against_its_truth():
    # The between-shot loop of adaptive T1 tracking on the surrogate: one
    # shot per iteration, the wait from the posterior, the posterior reset
    # to a weak prior every 200 shots so it follows a switching T1.
    # T1 switches between 30 us and 5 us, staying about 2 s in each.
    drift = Drift({0: {"t1_us": Telegraph(low_fraction=1 / 6, dwell_time=2 * pulse.s)}}, seed=7)
    calm = _target(t1_us=30.0)
    shots = np.random.default_rng(7)
    store = ParameterStore(alpha=1.0, beta=10_000.0)
    log = EstimateLog()
    for i in range(10_000):
        qs = drift(calm, i * pulse.ms)
        alpha, beta = store.values("alpha", "beta")
        wait_ns = cal.t1_wait(alpha, beta)
        survived = shots.random() < cal.survival_probability(wait_ns, qs.true_qudits[0].t1_us)
        alpha, beta = cal.t1_update(alpha, beta, bool(survived), wait_ns)
        if (i + 1) % 200 == 0:
            log.record(i, "t1_us", beta / alpha / 1e3, truth=qs.true_qudits[0].t1_us)
            alpha, beta = 2.0, 2.0 * beta / alpha
        store.update({"alpha": alpha, "beta": beta}, iteration=i)
    estimates = log.series("t1_us")
    assert len(estimates) == 50
    # Classify each block as the short or the long T1; mostly right, except
    # in blocks where T1 switched.
    right = sum((e.value > 12.0) == (e.truth > 12.0) for e in estimates)
    assert right >= 40
    assert log.tracking_error("t1_us") < 10.0
