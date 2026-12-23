# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulating programs that call classical functions."""

from __future__ import annotations

import dataclasses
import math
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import emulation
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, ReadoutPulse

PI_AMP = math.pi / 20  # square(40, PI_AMP) is a pi pulse at 2 GHz


def _device(t1_us=0.0, n=1, readout=None, calibrations=None):
    qudits = {
        i: PhysicalQudit(
            index=i,
            frequency_hz=5e9 + 1e8 * i,
            anharmonicity_hz=-2e8,
            t1_us=t1_us,
            t2_star_us=0.0,
            readout=readout,
            calibrations=calibrations or {},
        )
        for i in range(n)
    }
    return pulse.quantum_system(name="sim", qudits=qudits)


@pulse.classical(max_latency_ns=0)
def decoder(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def active_reset(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    result = readout(r, square(1000, 0.05))
    sync(d, r)
    if result:
        drive(d, square(40, PI_AMP))


@pulse.kernel
def decoded_reset(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    result = readout(r, square(1000, 0.05))
    sync(d, r)
    if decoder.submit([result]).result()[0]:
        drive(d, square(40, PI_AMP))


PLUS = [2**-0.5, 2**-0.5]


def _by_outcome(result):
    """Branch probabilities summed per reported outcome (paths with one
    report but different true levels are separate branches)."""
    total: dict = {}
    for branch in result.branches:
        total[branch.levels] = total.get(branch.levels, 0.0) + branch.probability
    return total


@pytest.mark.parametrize("shots_count", [None, 500])
def test_a_decoder_reproduces_active_reset_exactly(shots_count):
    dev = _device()
    q = dev.qudits[0]
    a = pulse.simulate(
        pulse.compile(active_reset, quantum_system=dev).lower(q),
        initial_state=PLUS,
        shots_count=shots_count,
        seed=3,
        levels=2,
    )
    b = pulse.simulate(
        pulse.compile(decoded_reset, quantum_system=dev).lower(q),
        initial_state=PLUS,
        shots_count=shots_count,
        seed=3,
        levels=2,
    )
    np.testing.assert_allclose(b.density_matrix, a.density_matrix, atol=1e-12)
    assert [(x.levels, x.probability) for x in b.branches] == [
        (x.levels, x.probability) for x in a.branches
    ]
    if shots_count:
        assert (b.records == a.records).all()
    assert [branch.answers("decoder") for branch in b.branches] == [[[0]], [[1]]]


def test_an_answer_amplitude_is_bound_per_path():
    @pulse.classical(max_latency_ns=0)
    def amplitude(bits: pulse.Bits) -> float:
        return PI_AMP * bits[0]

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(1000, 0.05))
        a = amplitude.submit([m]).result()
        sync(d, r)
        drive(d, square(40, a))

    dev = _device()
    q = dev.qudits[0]
    result = pulse.simulate(
        pulse.compile(k, quantum_system=dev).lower(q), initial_state=PLUS, levels=2
    )
    reset = pulse.simulate(
        pulse.compile(active_reset, quantum_system=dev).lower(q), initial_state=PLUS, levels=2
    )
    np.testing.assert_allclose(result.density_matrix, reset.density_matrix, atol=1e-9)


@pulse.classical(max_latency_ns=0)
def constant(x: float) -> float:
    return x


@pulse.kernel
def variable_t1(q, tau: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    w = constant.submit(tau).result()
    drive(d, square(40, PI_AMP))
    wait(d, w)
    sync(d, r)
    readout(r, square(200, 0.05))


@pulse.kernel
def fixed_t1(q, tau: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, PI_AMP))
    sync(d, r)
    wait(d, tau)
    sync(d, r)
    readout(r, square(200, 0.05))


@pytest.mark.parametrize("tau", [0, 400, 4000, 20000])
def test_a_variable_wait_matches_the_fixed_wait_and_t1_decay(tau):
    t1_us = 5.0
    dev = _device(t1_us=t1_us)
    q = dev.qudits[0]
    variable = pulse.simulate(
        pulse.compile(variable_t1, quantum_system=dev).lower(q, float(tau)), levels=2
    )
    fixed = pulse.simulate(pulse.compile(fixed_t1, quantum_system=dev).lower(q, tau), levels=2)
    p_variable = _by_outcome(variable)[(1,)]
    p_fixed = _by_outcome(fixed)[(1,)]
    assert p_variable == pytest.approx(p_fixed, abs=1e-9)
    # The pi pulse (40 cycles) plus the wait, then decay until the readout
    # ends: P(1) at the projection is exp(-(wait + readout) / T1).
    clock = dev.clock_ghz
    elapsed_ns = (tau + 200) / clock
    assert p_variable == pytest.approx(math.exp(-elapsed_ns / (t1_us * 1e3)), rel=2e-3)


def test_variable_waits_differ_per_path():
    @pulse.classical(max_latency_ns=0)
    def adaptive(bits: pulse.Bits) -> float:
        return 4000.0 * bits[0]

    @pulse.kernel
    def k(q, p):
        _d = get_drive_line(q)
        r = get_readout_line(q)
        e = get_drive_line(p)
        f = get_readout_line(p)
        m = readout(r, square(200, 0.05))
        w = adaptive.submit([m]).result()
        drive(e, square(40, PI_AMP))
        wait(e, w)
        sync(e, f)
        readout(f, square(200, 0.05))

    dev = _device(t1_us=5.0, n=2)
    qs = dev.qudits
    result = pulse.simulate(
        pulse.compile(k, quantum_system=dev).lower(qs[0], qs[1]),
        initial_state=np.kron([1, 0], PLUS),
        levels=2,
    )
    branches = _by_outcome(result)
    clock = dev.clock_ghz
    t1 = 5e3
    for first, waited in ((0, 0), (1, 4000)):
        p1 = branches[(first, 1)] / (branches[(first, 0)] + branches[(first, 1)])
        assert p1 == pytest.approx(math.exp(-(waited + 200) / clock / t1), rel=3e-3)
    assert result.times_ns[1] > 0


def test_a_d2_repetition_round_flags_double_flips_with_probability_p_squared():
    p = 0.2

    @pulse.classical(name="both_flipped", max_latency_ns=0)
    def both(bits: pulse.Bits) -> pulse.Bits:
        return [bits[0] & bits[1]]

    @pulse.kernel
    def k(a, b, flag):
        ra = get_readout_line(a)
        rb = get_readout_line(b)
        f = get_drive_line(flag)
        ma = readout(ra, square(200, 0.05))
        mb = readout(rb, square(200, 0.05))
        sync(f, ra, rb)
        if both.submit([ma, mb]).result()[0]:
            drive(f, square(40, PI_AMP))

    dev = _device(n=3)
    noisy = np.diag([1 - p, p])
    rho = np.kron(np.diag([1.0, 0.0]), np.kron(noisy, noisy))  # qudit 0 least significant
    result = pulse.simulate(
        pulse.compile(k, quantum_system=dev).lower(*dev.qudits[:3]), initial_state=rho, levels=2
    )
    dims = result.dims
    flag_excited = sum(
        result.density_matrix[i, i].real for i in range(math.prod(dims)) if (i // 4) % 2 == 1
    )
    assert flag_excited == pytest.approx(p**2, abs=1e-6)


def test_timeouts_take_the_fallback_at_the_modelled_rate():
    @pulse.classical(min_latency_ns=0, nominal_latency_ns=500, max_latency_ns=1000)
    def slow(bits: pulse.Bits) -> pulse.Bits:
        return [1]

    @pulse.kernel
    def k(q, p):
        r = get_readout_line(q)
        e = get_drive_line(p)
        m = readout(r, square(100, 0.05))
        ok, fix = slow.submit([m]).result(timeout=500 * pulse.ns)
        if ok:
            drive(e, square(40, PI_AMP))

    dev = _device(n=2)
    qs = dev.qudits[:2]
    low = pulse.compile(k, quantum_system=dev).lower(*qs)
    # Triangular latency on [0, 1000] with mode 500: P(L <= 500) = 1/2.
    exact = pulse.simulate(low, latency_branching=True, levels=2)
    assert np.trace(exact.density_matrix).real == pytest.approx(1.0)
    p1 = sum(exact.density_matrix[i, i].real for i in (2, 3))
    assert p1 == pytest.approx(0.5, abs=1e-9)
    shots_count = pulse.simulate(low, shots_count=4000, seed=11, levels=2)
    ok_weight = sum(b.probability for b in shots_count.branches if b.calls[0].in_time)
    assert ok_weight == pytest.approx(0.5, abs=1e-9)
    # The sampled shots split between in time and late within 4 sigma.
    excited = shots_count.density_matrix[2, 2].real + shots_count.density_matrix[3, 3].real
    assert excited == pytest.approx(0.5, abs=1e-9)
    # Without shots or branching the nominal latency decides.
    nominal = pulse.simulate(low, levels=2)
    assert all(branch.calls[0].in_time for branch in nominal.branches)


def test_readout_errors_are_reported_and_seen_by_calls():
    seen = []

    def record(bits):
        seen.append(bits[0])
        return [bits[0]]

    dev = _device(readout=DispersiveReadout(confusion=[[0.95, 0.05], [0.1, 0.9]]))
    q = dev.qudits[0]
    low = pulse.compile(decoded_reset, quantum_system=dev).lower(q)
    result = pulse.simulate(
        low, initial_state=[0, 1], readout="model", handlers={"decoder": record}, levels=2
    )
    branches = _by_outcome(result)
    assert branches[(0,)] == pytest.approx(0.1)
    assert branches[(1,)] == pytest.approx(0.9)
    assert sorted(seen) == [0, 1]
    # Reported 0 means no reset pulse: the qubit stays in |1>.
    assert result.density_matrix[1, 1].real == pytest.approx(0.1)


def test_decay_during_readout_is_counted_once_by_the_true_level():
    window = {pulse.gates.READOUT: ReadoutPulse(duration_ns=500.0)}
    dev = _device(t1_us=10.0, readout=DispersiveReadout(), calibrations=window)
    q = dev.qudits[0]

    @pulse.kernel
    def measure(q):
        r = get_readout_line(q)
        readout(r, square(2, 0.05))

    low = pulse.compile(measure, quantum_system=dev).lower(q)
    plain = _by_outcome(pulse.simulate(low, initial_state=[0, 1], readout="model", levels=2))
    decayed = _by_outcome(
        pulse.simulate(low, initial_state=[0, 1], readout="model_with_decay", levels=2)
    )
    # The state is taken at the readout's end, relaxation in it included:
    # "model_with_decay" reports as "model" does.
    assert decayed == pytest.approx(plain, abs=1e-12)


def test_handlers_override_and_are_required_for_external_functions():
    from cudaq_pulse import classical

    @classical.external(max_latency_ns=0)
    def remote(bits: pulse.Length[pulse.Bits, 1]) -> int:
        return int()

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        n = remote.submit([readout(r, square(100, 0.05))]).result()
        if n == 3:
            drive(d, square(40, PI_AMP))

    dev = _device()
    low = pulse.compile(k, quantum_system=dev).lower(dev.qudits[0])
    with pytest.raises(
        KeyError, match="classical function 'remote' is external and has no handler"
    ):
        pulse.simulate(low, levels=2)
    result = pulse.simulate(low, handlers={"remote": lambda bits: 3}, levels=2)
    assert result.density_matrix[1, 1].real == pytest.approx(1.0, abs=1e-6)


def test_a_handler_naming_no_function_of_the_program_is_an_error():
    from cudaq_pulse import classical

    @pulse.classical(max_latency_ns=0)
    def flip(bits: pulse.Length[pulse.Bits, 1]) -> int:
        return 1 - bits[0]

    @classical.external(max_latency_ns=0)
    def remote(bits: pulse.Length[pulse.Bits, 1]) -> int:
        return int()

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        n = flip.submit([m]).result() + remote.submit([m]).result()
        if n == 3:
            drive(d, square(40, PI_AMP))

    dev = _device()
    low = pulse.compile(k, quantum_system=dev).lower(dev.qudits[0])
    good = {"flip": lambda bits: 1, "remote": lambda bits: 3}
    with pytest.raises(
        pulse.NotFoundError,
        match=r"handlers names 'flp', which this program does not call; it calls "
        r"'flip', 'remote' \(did you mean 'flip'\?\)",
    ):
        pulse.simulate(low, handlers={**good, "flp": good["flip"]}, levels=2)
    with pytest.raises(pulse.NotFoundError, match=r"handlers names 'remote_typo'"):
        pulse.simulate(low, handlers={**good, "remote_typo": good["remote"]}, levels=2)


def test_an_answer_of_the_wrong_length_is_an_error_every_run():
    from cudaq_pulse import classical

    @classical.external(max_latency_ns=0)
    def decode_surface(syndrome: pulse.Length[pulse.Bits, 3]) -> pulse.Length[pulse.Bits, 2]:
        return pulse.Bits()

    @pulse.classical(max_latency_ns=0)
    def flip(outcomes: pulse.Bits) -> pulse.Bits:
        return [1 - b for b in outcomes]

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        fix = decode_surface.submit([m, m, m]).result()
        again = flip.submit([m]).result()
        if fix[0] or again[0]:
            drive(d, square(40, PI_AMP))

    dev = _device()
    low = pulse.compile(k, quantum_system=dev).lower(dev.qudits[0])
    result = pulse.simulate(low, handlers={"decode_surface": lambda s: [1, 0]})
    assert [(c.function, c.compiled_name) for c in result.branches[0].calls] == [
        ("decode_surface", "decode_surface"),
        ("flip", "flip__1"),
    ]
    message = "decode_surface returned 3 bits; its result is pulse.Length[pulse.Bits, 2]"
    with pytest.raises(TypeError, match=re.escape(message)):
        pulse.simulate(low, handlers={"decode_surface": lambda s: [1, 0, 1]})
    message = "flip__1 returned 2 bits; its result is pulse.Length[pulse.Bits, 1]"
    with pytest.raises(TypeError, match=re.escape(message)):
        pulse.simulate(low, handlers={"decode_surface": lambda s: [1, 0], "flip": lambda o: [0, 1]})


def _picks(value, answered=True):
    """A program whose ``-> int`` function returns *value*, taken where *answered*."""

    @pulse.classical(max_latency_ns=0)
    def pick(outcomes: pulse.Bits) -> int:
        return value

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        call = pick.submit([m])
        if answered and call.result() == 1:
            drive(d, square(40, PI_AMP))

    dev = _device()
    return pulse.compile(k, quantum_system=dev).lower(dev.qudits[0])


@pytest.mark.parametrize("value", [1, 1.0, True, np.int64(1), np.float32(1.0), np.bool_(True)])
def test_a_whole_number_answers_an_int_in_simulation_and_emulation(value):
    low = _picks(value)
    result = pulse.simulate(low, levels=2)
    assert result.branches[0].calls[0].answer == 1
    assert result.level_population(1) == pytest.approx(1.0, abs=1e-3)
    answer = emulation.emulate(low, shots_count=1, seed=1).calls[0][0].answer
    assert (type(answer), answer) == (int, 1)


@pytest.mark.parametrize("answered", [True, False])
@pytest.mark.parametrize("value", [0.7, math.nan, math.inf, None, "1"])
def test_an_int_answer_that_is_no_whole_number_is_the_same_error_in_both(value, answered):
    low = _picks(value, answered)
    message = "^" + re.escape(f"pick__1 returned {value!r}; its result is an int") + "$"
    with pytest.raises(pulse.InvalidTypeError, match=message):
        pulse.simulate(low, levels=2)
    with pytest.raises(pulse.InvalidTypeError, match=message):
        emulation.emulate(low, shots_count=1, seed=1)


def test_calls_in_a_rolled_loop_are_bound_per_iteration():
    @pulse.classical(max_latency_ns=0)
    def counter(x: float) -> float:
        return x + 1.0

    @pulse.kernel(unroll_threshold=0)
    def k(q):
        d = get_drive_line(q)
        x = 0.0
        for _ in range(4):
            x = counter.submit(x).result()
        drive(d, square(40, PI_AMP * x / 4))

    dev = _device()
    result = pulse.simulate(pulse.compile(k, quantum_system=dev).lower(dev.qudits[0]), levels=2)
    assert result.branches[0].answers("counter") == [1.0, 2.0, 3.0, 4.0]
    assert result.density_matrix[1, 1].real == pytest.approx(1.0, abs=1e-6)


@pulse.kernel
def _handed_on(q0, q1, rounds: int):
    p = get_readout_line(q0)
    s = get_readout_line(q1)
    ma = readout(p, square(64, 0.05))
    mb = readout(s, square(24, 0.05))
    for _ in range(rounds):
        decoder.submit([mb]).result()
        mb = ma
        ma = readout(s, square(28, 0.05))
    decoder.submit([mb]).result()


@pulse.kernel
def _handed_back(q0, q1, rounds: int):
    p = get_readout_line(q0)
    s = get_readout_line(q1)
    mb = readout(p, square(64, 0.05))
    ma = readout(s, square(24, 0.05))
    for _ in range(rounds):
        decoder.submit([ma]).result()
        ma = mb
        mb = readout(s, square(28, 0.05))
    decoder.submit([ma]).result()


@pytest.mark.pairwise
@pytest.mark.parametrize("trips", (1, 2, 3, 4))
@pytest.mark.parametrize("kernel", (_handed_on, _handed_back), ids=("on", "back"))
@pytest.mark.parametrize("schedule", ("asap", "alap"))
def test_a_value_a_loop_hands_from_name_to_name_is_its_rounds(schedule, kernel, trips):
    # Each round the name the call reads takes the other's measurement, and
    # the other is read again; a kept loop carries its names in their
    # order, whichever of the two comes first. With q0 in |1> and q1 in
    # |0>, Python's calls read 0, then 1 (the one of q0), then 0 each
    # round, and after the loop the last of them once more.
    seen, held, other = [], 0, 1
    for _ in range(trips):
        seen.append(held)
        held, other = other, 0
    seen.append(held)
    dev = _device(n=2)
    state = np.zeros(4)
    state[0b01] = 1.0
    for unroll in (0, 10**6):
        low = pulse.compile(
            kernel, quantum_system=dev, schedule=schedule, unroll_threshold=unroll
        ).lower(dev.qudits[0], dev.qudits[1], trips)
        result = pulse.simulate(low, levels=2, shots_count=1, seed=1, initial_state=state)
        (branch,) = [b for b in result.branches if b.probability > 0.99]
        given = [int(c.inputs[0][0]) for c in branch.calls if c.function == "decoder"]
        assert sorted(given) == sorted(seen)


@pulse.classical(max_latency_ns=150)
def _held(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def _handed_read_after(q0, q1, q2, rounds: int):
    c = get_drive_line(q2)
    p = get_readout_line(q0)
    s = get_readout_line(q1)
    m0 = readout(p, square(64, 0.05))
    m1 = readout(s, square(21, 0.05))
    for _ in range(rounds):
        drive(c, square(197, 0.00001))
        m1 = m0
        m0 = readout(s, square(27, 0.05))
    _held.submit([m1]).result()


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["alap-3"])
@pytest.mark.parametrize("trips", (1, 2, 3, 4))
@pytest.mark.parametrize("schedule", ("asap", "alap"))
def test_a_handed_value_read_after_its_loop_is_the_last_rounds(schedule, trips):
    # Nothing in the loop reads the handed name: what the call after it gets
    # is what the last round handed on, the measurement of q0 (in |1>) after
    # one round and one of q1 (in |0>) after more. The loop is scheduled
    # once and kept, so the walk over the module binds the loop's result.
    dev = _device(n=3)
    state = np.zeros(8)
    state[0b001] = 1.0
    for unroll in (0, 10**6):
        low = pulse.compile(
            _handed_read_after,
            quantum_system=dev,
            schedule=schedule,
            unroll_threshold=unroll,
            passes=(),
        ).lower(dev.qudits[0], dev.qudits[1], dev.qudits[2], trips)
        result = pulse.simulate(low, levels=2, shots_count=1, seed=1, initial_state=state)
        (branch,) = [b for b in result.branches if b.probability > 0.99]
        given = [int(c.inputs[0][0]) for c in branch.calls if c.function == "_held"]
        assert given == [1 if trips == 1 else 0]


@pulse.classical(max_latency_ns=80, submit="lazy")
def _fraction(bits: pulse.Bits) -> float:
    return 0.1 * bits[0]


@pulse.kernel
def _exchanged(q0, q1, q2, rounds: int):
    a = get_drive_line(q0)
    s = get_readout_line(q1)
    w = get_readout_line(q2)
    m0 = readout(s, square(80, 0.05))
    m1 = readout(w, square(70, 0.05))
    t0 = _fraction.submit([m0]).result()
    for _ in range(rounds):
        decoder.submit([m0]).result()
        wait(a, (t0 * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
        drive(a, square(16, 0.00001))
        m0, m1 = m1, m0
    decoder.submit([m0]).result()
    decoder.submit([m1]).result()


@pytest.mark.parametrize("trips", (2, 5, 7))
@pytest.mark.parametrize("schedule", ("asap", "alap"))
def test_measurements_a_loop_exchanges_are_two_after_it(schedule, trips):
    # A schedule may run the loop's last round after it: what follows the
    # loop then reads that round's values, the two names exchanged, not one
    # of them twice. With q1 in |1> and q2 in |0> the calls of the rounds
    # read 1, 0, 1, ... and the two after the loop one of each.
    dev = _device(n=3)
    state = np.zeros(8)
    state[0b010] = 1.0
    seen = sorted([(k + 1) % 2 for k in range(trips)] + [0, 1])
    for unroll in (0, 10**6):
        low = pulse.compile(
            _exchanged, quantum_system=dev, schedule=schedule, unroll_threshold=unroll
        ).lower(dev.qudits[0], dev.qudits[1], dev.qudits[2], trips)
        result = pulse.simulate(low, levels=2, shots_count=1, seed=1, initial_state=state)
        (branch,) = [b for b in result.branches if b.probability > 0.99]
        given = [int(c.inputs[0][0]) for c in branch.calls if c.function == "decoder"]
        assert sorted(given) == seen


@pulse.classical(max_latency_ns=40, submit="lazy")
def _last(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def _exchanged_and_read_again(q0, q1, rounds: int):
    c = get_drive_line(q1)
    p = get_readout_line(q0)
    w = get_readout_line(q1)
    m0 = readout(w, square(83, 0.05))
    m1 = readout(p, square(58, 0.05))
    _fraction.submit([m1]).result()
    for _ in range(rounds):
        if m0:
            drive(c, square(2, 0.00001))
            m0 = readout(w, square(52, 0.05))
        m1, m0 = m0, m1
    _last.submit([m0]).result()


@pytest.mark.parametrize("trips", (2, 3, 5))
def test_a_round_run_behind_its_loop_hands_on_what_the_loop_exchanged(trips):
    # Under alap the last round is executed after the loop and reads the
    # loop's results in place of its carried names. The round exchanges the
    # two, so each result is read where the other was: the call after the
    # loop gets a measurement, the one Python gives it. With q0 in |0> and
    # q1 in |1>, a round reads q1 again where the name holds 1.
    m0, m1 = 1, 0
    for _ in range(trips):
        m1, m0 = m0, m1
    dev = _device(n=2)
    state = np.zeros(4)
    state[0b10] = 1.0
    low = pulse.compile(
        _exchanged_and_read_again, quantum_system=dev, schedule="alap", unroll_threshold=0
    ).lower(dev.qudits[0], dev.qudits[1], trips)
    result = pulse.simulate(low, levels=2, shots_count=1, seed=1, initial_state=state)
    (branch,) = [b for b in result.branches if b.probability > 0.99]
    assert [int(c.inputs[0][0]) for c in branch.calls if c.function == "_last"] == [m0]


def test_nan_in_classical_data_passes_through_as_it_is():
    @pulse.classical(max_latency_ns=0)
    def shift(
        state: pulse.Length[list[float], 2], x: float
    ) -> tuple[pulse.Length[list[float], 2], float]:
        return [state[1], math.nan], x

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        state = [math.nan, 1.0]
        x = math.nan
        for _ in range(2):
            state, x = shift.submit(state, x).result()
        drive(d, square(40, PI_AMP))

    def marked(values):
        return [["nan" if math.isnan(v) else v for v in (*s, x)] for s, x in values]

    dev = _device()
    lowered = pulse.compile(k, quantum_system=dev).lower(dev.qudits[0])
    inputs = [["nan", 1.0, "nan"], [1.0, "nan", "nan"]]
    answers = [[1.0, "nan", "nan"], ["nan", "nan", "nan"]]
    (branch,) = pulse.simulate(lowered, levels=2).branches
    assert marked(c.inputs for c in branch.calls) == inputs
    assert marked(c.answer for c in branch.calls) == answers
    (calls,) = emulation.emulate(lowered, seed=1).calls
    assert marked(c.inputs for c in calls) == inputs
    assert marked(c.answer for c in calls) == answers


@pulse.kernel
def answered_wait(q, tau: float):
    d = get_drive_line(q)
    w = constant.submit(tau).result()
    drive(d, square(40, PI_AMP))
    wait(d, w)


def test_whole_program_lowering_rejects_unanswered_calls():
    dev = _device()
    lowered = pulse.compile(answered_wait, quantum_system=dev).lower(dev.qudits[0], 400.0)
    message = (
        "a program with classical calls evolves in intervals between their answers; "
        r"lower it with each answer bound, as pulse\.simulate\(\) does"
    )
    with pytest.raises(RuntimeError, match=message):
        lowered.mlir("llvm")


@pulse.classical(max_latency_ns=200)
def count(bits: pulse.Bits) -> int:
    return 5 + bits[0]


@pulse.kernel
def counted_waits(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    m = readout(ro, square(100, 0.05))
    n = count.submit([m]).result()
    wait(d, n // 2 + 1)
    wait(d, n % 3 + 4)


def test_a_bound_answer_waits_as_its_integer_arithmetic_gives():
    dev = _device()
    lowered = pulse.compile(counted_waits, quantum_system=dev).lower(dev.qudits[0])
    args = lowered.options.schedule_args()
    module = lowered._concrete().simulation_module(*args)
    readout_index, iteration = module.next_measurement([])[:2]
    call = module.next_call([[readout_index, *iteration, 0]])[0]
    for n in (5, 6, 7):
        bound = module.bind_call(call, [float(n)], *args)
        waits = [e[4] for e in bound.events() if e[0] == "wait"]
        assert waits == [n // 2 + 1, n % 3 + 4], n


def test_an_interval_with_bound_answers_lowers_to_llvm_without_classical_ops():
    from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline

    dev = _device()
    lowered = pulse.compile(decoded_reset, quantum_system=dev).lower(dev.qudits[0])
    module = lowered._concrete().simulation_module(*lowered.options.schedule_args())
    interval = module.placeholders()
    interval.set_attributes(
        "{pulse.path = [array<i64: 0, 1>], qop.t_start = 0.0 : f64, "
        "qop.t_end = 600.0 : f64, qop.step_count = 10 : i64}"
    )
    qop = MLIRPipeline().run_pulse_to_qop(interval.print())
    assert "classical" not in qop
    assert MLIRPipeline().jit_pulse(interval.print(), []) is not None


@pytest.mark.gpu
@pytest.mark.parametrize("case", ["decoded_reset", "variable_wait"])
def test_gpu_simulation_of_calls_matches_the_cpu(case):
    dev = _device(t1_us=5.0)
    q = dev.qudits[0]
    if case == "decoded_reset":
        lowered = pulse.compile(decoded_reset, quantum_system=dev).lower(q)
        kwargs = {"initial_state": PLUS, "levels": 2}
    else:
        lowered = pulse.compile(variable_t1, quantum_system=dev).lower(q, 4000.0)
        kwargs = {}
    cpu = pulse.simulate(lowered, backend="cpu", **kwargs)
    gpu = pulse.simulate(lowered, backend="gpu", **kwargs)
    assert _by_outcome(gpu) == pytest.approx(_by_outcome(cpu), abs=1e-6)
    assert np.allclose(gpu.density_matrix, cpu.density_matrix, atol=1e-6)


def test_calls_on_a_high_index_qudit_use_its_mode():
    dev = _device(n=3, readout=DispersiveReadout(confusion=[[1.0, 0.0], [0.1, 0.9]]))
    q = dev.qudits[2]
    a = pulse.simulate(
        pulse.compile(active_reset, quantum_system=dev).lower(q), initial_state=PLUS, levels=2
    )
    b = pulse.simulate(
        pulse.compile(decoded_reset, quantum_system=dev).lower(q), initial_state=PLUS, levels=2
    )
    assert b.qudits == (2,)
    assert b.measurements[0].qudit == 2
    assert _by_outcome(b) == pytest.approx(_by_outcome(a), abs=1e-9)
    assert np.allclose(b.density_matrix, a.density_matrix, atol=1e-9)
    modelled = pulse.simulate(
        pulse.compile(decoded_reset, quantum_system=dev).lower(q),
        initial_state=PLUS,
        readout="model",
        levels=2,
    )
    assert _by_outcome(modelled)[(0,)] == pytest.approx(0.5 + 0.5 * 0.1, abs=1e-6)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("where", ["future_in", "future_out"])
def test_an_answer_crossing_a_block_is_bound_in_simulation(schedule, where):
    @pulse.kernel(schedule=schedule)
    def correct(future, d):
        if future.result()[0]:
            drive(d, square(40, PI_AMP))

    @pulse.kernel(schedule=schedule)
    def measure(d, r, rt):
        result = readout(r, square(1000, 0.05), tone=rt)
        sync(d, r)
        return decoder.submit([result])

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        if where == "future_in":
            result = readout(r, square(1000, 0.05))
            sync(d, r)
            correct(decoder.submit([result]), d)
        else:
            if measure(d, r, r.tone).result()[0]:
                drive(d, square(40, PI_AMP))

    dev = _device()
    q = dev.qudits[0]
    result = pulse.simulate(
        pulse.compile(k, quantum_system=dev).lower(q), initial_state=PLUS, levels=2
    )
    reset = pulse.simulate(
        pulse.compile(active_reset, quantum_system=dev).lower(q), initial_state=PLUS, levels=2
    )
    np.testing.assert_allclose(result.density_matrix, reset.density_matrix, atol=1e-9)
    assert [[c.answer for c in branch.calls] for branch in result.branches] == [[[0]], [[1]]]


def test_simulation_keeps_a_blocks_own_schedule():
    @pulse.kernel(schedule="asap")
    def early(d, e):
        drive(d, square(40, PI_AMP))
        drive(e, square(100, 0.0))

    @pulse.kernel
    def k(q, p):
        d = get_drive_line(q)
        e = get_drive_line(p)
        drive(e, square(4000, constant.submit(0.0).result()))
        early(d, e)

    dev = _device(t1_us=1.0, n=2)
    low = pulse.compile(k, quantum_system=dev).lower(*dev.qudits)
    pi = next(e for e in low.schedule if e.kind == "drive" and e.qudit == 0)
    # The ASAP block ends with the program: its pi pulse ends 60 cycles
    # before the end, where a flattened ALAP schedule would end it at the end.
    end = max(e.end for e in low.schedule)
    assert end - pi.end == 60
    excited = 1.0 - pulse.simulate(low, levels=2).density_matrix[0, 0].real

    @pulse.kernel
    def pi_alone(q):
        d = get_drive_line(q)
        drive(d, square(40, PI_AMP))

    alone = pulse.simulate(
        pulse.compile(pi_alone, quantum_system=dev).lower(dev.qudits[0]), levels=2
    )
    at_end = 1.0 - alone.density_matrix[0, 0].real
    assert excited == pytest.approx(at_end * math.exp(-60 / 2.0 / 1000.0), abs=1e-4)


def test_a_branch_gives_the_answers_of_one_function_and_names_those_it_called():
    dev = _device()
    q = dev.qudits[0]
    result = pulse.simulate(
        pulse.compile(decoded_reset, quantum_system=dev).lower(q), initial_state=PLUS, levels=2
    )
    branch = result.branches[1]
    assert branch.levels == (1,) and branch.answers("decoder") == [[1]]
    with pytest.raises(KeyError, match="made no call to 'decode'; it called 'decoder'"):
        branch.answers("decode")
    with pytest.raises(dataclasses.FrozenInstanceError):
        branch.probability = 1.0  # type: ignore[misc]
    reset = pulse.simulate(pulse.compile(active_reset, quantum_system=dev).lower(q), levels=2)
    with pytest.raises(KeyError, match="it called no classical function"):
        reset.branches[0].answers("decoder")
