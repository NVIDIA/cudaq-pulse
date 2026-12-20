# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Requests in a kernel with its own ``schedule=`` on several controllers.

A kernel with its own schedule that is given an outcome makes its requests
on the link, not on a line: the outcome reaches the controllers its
operations are on, and each request starts once its outcome is usable
there."""

from __future__ import annotations

import importlib.util
import random
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, ReadoutPulse

from tests import _seeds

QS = pulse.quantum_system("transmon_surface17")
A, B = QS.qudit("X1"), QS.qudit("X2")
NAMES = ["X1", "X2", "X3", "X4"]


@pulse.classical(max_latency_ns=50, link="service")
def parity(outcomes: pulse.Bits) -> bool:
    return bool(sum(outcomes) % 2)


@pulse.classical(max_latency_ns=50, link="service")
def scale(x: float) -> float:
    return 0.5 * x


@pulse.classical(max_latency_ns=50, link="own")
def own_parity(outcomes: pulse.Bits) -> bool:
    return bool(sum(outcomes) % 2)


def _system(*, own=False):
    """A and B on two controllers at the program clock."""

    def controller(q):
        return pulse.Controller(
            drive_lines=[q.index],
            readout_lines=[q.index],
            feedback_latency_cycles=16,
            peer_latency_cycles=30,
        )

    links = {"service": Link(fixed_ns=3)}
    if own:
        links["own"] = Link(fixed_ns=3, per_controller=True)
    return pulse.ControlSystem(controllers=[controller(A), controller(B)], links=links)


def _lower(kernel, policy, *, own=False, flatten=False):
    system = _system(own=own)
    compiled = pulse.compile(
        kernel,
        quantum_system=QS,
        control_system=system,
        schedule=policy,
        flatten_schedules=flatten,
    )
    return compiled.lower(A, B), system


def _submits(lowered):
    return [(call.submit_cycles, call.due_cycles) for call in lowered.classical_report()]


def _exported(lowered, system):
    """Per controller, the cycles its export starts each request at."""
    return [
        [
            e["start_cycles"]
            for e in lowered.export_to_controller(controller=i)["events"]
            if e["kind"] == "submit"
        ]
        for i in range(len(system.controllers))
    ]


def _drives(lowered):
    return [(e.qudit, e.start_cycles) for e in lowered.schedule if e.kind == "drive"]


# ── The program of a kernel given a measurement it sends to a call ──────


@pulse.classical(max_latency_ns=0)
def magnitude(p: complex) -> float:
    return abs(p)


@pulse.kernel(schedule="alap")
def sent_by_a_kernel(q, p):
    d = get_drive_line(q)
    drive(d, square(40, 0.001 * magnitude.submit(p).result()))


@pulse.kernel
def passes_to_a_kernel(q):
    r = get_readout_line(q)
    sent_by_a_kernel(q, readout(r, square(400, 0.05)))


def _apart():
    """One qudit: its readout line on one controller, its drive line on another."""
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(readout_lines=[0], feedback_latency_cycles=12, peer_latency_cycles=16),
            pulse.Controller(drive_lines=[0], feedback_latency_cycles=4),
        ]
    )
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=0.0,
        t2_star_us=0.0,
        readout=DispersiveReadout(dispersive_shift_hz=1e6, linewidth_hz=2e6, efficiency=0.5),
        calibrations={pulse.gates.READOUT: ReadoutPulse()},
    )
    return pulse.quantum_system(name="apart", qudits={0: qudit}, control_system=system)


@pytest.mark.level0
@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_kernel_given_a_measurement_it_sends_to_a_call_compiles_on_two_controllers(policy):
    device = _apart()
    lowered = pulse.compile(passes_to_a_kernel, quantum_system=device, schedule=policy).lower(
        device.qudits[0]
    )
    # The measurement is read on controllers[0], which sends it; the drive
    # on controllers[1] waits for the answer.
    assert _submits(lowered) == [(430, 433)]
    assert _drives(lowered) == [(0, 433)]
    assert _exported(lowered, device.control_system) == [[430], []]


# ── Kernels with their own schedule given an outcome ────────────────────


@pulse.kernel(schedule="asap")
def branch_and_number(q, m):
    d = get_drive_line(q)
    if m:
        drive(d, square(40, 0.2))
    drive(d, square(40, scale.submit(0.3).result()))


@pulse.kernel
def gives_and_asks_a_number(a, b):
    rb = get_readout_line(b)
    m = readout(rb, square(200, 0.05))
    branch_and_number(a, m)


@pulse.kernel(schedule="asap")
def sends_and_drives(q, m):
    d = get_drive_line(q)
    if parity.submit([m]).result():
        drive(d, square(40, 0.2))


@pulse.kernel
def gives_its_own_outcome(a, b):
    ra = get_readout_line(a)
    m = readout(ra, square(200, 0.05))
    sends_and_drives(b, m)


@pulse.kernel
def gives_the_other_outcome(a, b):
    rb = get_readout_line(b)
    m = readout(rb, square(200, 0.05))
    sends_and_drives(a, m)


@pulse.kernel(schedule="asap")
def two_inputs(q, m, x):
    d = get_drive_line(q)
    drive(d, square(40, x))
    if parity.submit([m]).result():
        drive(d, square(40, 0.2))


@pulse.kernel
def gives_an_outcome_and_an_answer(a, b):
    ra, rb = get_readout_line(a), get_readout_line(b)
    m = readout(rb, square(200, 0.05))
    readout(ra, square(100, 0.05))
    x = scale.submit(0.4).result()
    two_inputs(a, m, x)


@pulse.kernel(schedule="asap")
def own_in_block(q, m):
    d = get_drive_line(q)
    if own_parity.submit([m]).result():
        drive(d, square(40, 0.2))


@pulse.kernel
def gives_to_its_own_link(a, b):
    rb, db = get_readout_line(b), get_drive_line(b)
    drive(db, square(44, 0.1))
    m = readout(rb, square(200, 0.05))
    own_in_block(b, m)


@pulse.kernel(schedule="asap")
def chain(q, m):
    d = get_drive_line(q)
    first = parity.submit([m]).result()
    y = scale.submit(0.3).result()
    if first:
        drive(d, square(40, y))


@pulse.kernel
def gives_to_two_requests(a, b):
    rb = get_readout_line(b)
    m = readout(rb, square(200, 0.05))
    chain(a, m)


@pulse.kernel(schedule="asap")
def returns_future(q, m):
    d = get_drive_line(q)
    if m:
        drive(d, square(40, 0.1))
    return parity.submit([m])


@pulse.kernel
def takes_a_returned_future(a, b):
    rb, da = get_readout_line(b), get_drive_line(a)
    m = readout(rb, square(200, 0.05))
    f = returns_future(a, m)
    if f.result():
        drive(da, square(40, 0.2))


@pulse.kernel
def takes_a_future_from_the_reader(a, b):
    rb, db = get_readout_line(b), get_drive_line(b)
    m = readout(rb, square(200, 0.05))
    f = returns_future(b, m)
    if f.result():
        drive(db, square(40, 0.2))


# Each: (requests, each controller's exported starts, drives). B's readout
# ends at 200; its outcome is usable on B 16 cycles later and on A 30 cycles
# after that.
GIVEN = {
    "gives_and_asks_a_number": (
        gives_and_asks_a_number,
        [(216, 324)],
        [[216], [216]],
        [(9, 248), (9, 324)],
    ),
    "gives_its_own_outcome": (
        gives_its_own_outcome,
        [(248, 356)],
        [[248], []],
        [(10, 356)],
    ),
    "gives_the_other_outcome": (
        gives_the_other_outcome,
        [(248, 356)],
        [[], [248]],
        [(9, 356)],
    ),
    "gives_an_outcome_and_an_answer": (
        gives_an_outcome_and_an_answer,
        [(0, 108), (248, 356)],
        [[0], [0, 248]],
        [(9, 248), (9, 356)],
    ),
    "gives_to_its_own_link": (
        gives_to_its_own_link,
        [(248, 354)],
        [[], [248]],
        None,
    ),
    "gives_to_two_requests": (
        gives_to_two_requests,
        [(248, 356), (254, 362)],
        [[254], [248, 254]],
        [(9, 362)],
    ),
    # Its operations are all on B, which read the outcome: its request
    # leaves once the outcome is usable on B.
    "takes_a_future_from_the_reader": (
        takes_a_future_from_the_reader,
        [(216, 322)],
        [[], [216]],
        [(10, 248), (10, 324)],
    ),
    "takes_a_returned_future": (
        takes_a_returned_future,
        [(248, 356)],
        [[], [248]],
        [(9, 280), (9, 356)],
    ),
}


@pytest.mark.each_value
@pytest.mark.parametrize("policy", ["asap", "alap"])
@pytest.mark.parametrize("case", sorted(GIVEN))
def test_a_kernel_with_its_own_schedule_given_an_outcome_makes_its_requests(case, policy):
    kernel, submits, exported, drives = GIVEN[case]
    lowered, system = _lower(kernel, policy, own=case == "gives_to_its_own_link")
    assert _submits(lowered) == submits
    assert _exported(lowered, system) == exported
    if drives is not None:
        assert _drives(lowered) == drives
    else:
        # The drive before the readout is placed by the policy.
        assert _drives(lowered)[-1] == (10, 354)


# ── A future given to a kernel with its own schedule: as before ─────────


@pulse.kernel(schedule="asap")
def reader_waits(q, m, f):
    d = get_drive_line(q)
    if m:
        drive(d, square(40, 0.1))
    if f.result():
        drive(d, square(40, 0.2))


@pulse.kernel
def gives_a_future_to_the_reader(a, b):
    rb = get_readout_line(b)
    m = readout(rb, square(200, 0.05))
    f = scale.submit(0.3)
    reader_waits(b, m, f)


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_wait_in_a_kernel_with_its_own_schedule_counts_for_every_controller(policy):
    # The kernel's operations are all on B, which read the outcome; its wait
    # for the answer is counted as on any controller, so the kernel starts
    # once the outcome could reach A too, not when it is usable on B (216).
    lowered, _ = _lower(gives_a_future_to_the_reader, policy)
    assert _submits(lowered) == [(0, 108)]
    assert _drives(lowered) == [(10, 248), (10, 288)]


# ── Generated kernels with their own schedule ───────────────────────────


def _generated(seed, tmp_path):
    """A program whose kernel with its own schedule is given an outcome (or
    two, or also a future) on 2 or 3 controllers at the program clock, makes
    requests with and without it, and may return an outcome or a future."""
    rng = random.Random(seed)
    n_ctl = rng.randint(2, 3)
    nq = rng.randint(n_ctl, 4)
    owners = list(range(n_ctl)) + [rng.randrange(n_ctl) for _ in range(nq - n_ctl)]
    rng.shuffle(owners)
    latencies = [(rng.choice([0, 4, 16]), rng.choice([0, 7, 30])) for _ in range(n_ctl)]
    policy = rng.choice(["asap", "alap"])
    held = sorted(rng.sample(range(nq), rng.randint(1, min(2, nq))))
    two = rng.random() < 0.3
    future = rng.random() < 0.35
    returns = rng.choice([None, None, "m", "future"])
    params = [f"b{i}" for i in range(len(held))] + ["m"] + ["n"] * two + ["f"] * future
    body = [f"    e{i} = get_drive_line(b{i})" for i in range(len(held))]
    for _ in range(rng.randint(1, 4)):
        r, i, n = rng.random(), rng.randrange(len(held)), 2 * rng.randrange(10, 40)
        if r < 0.2:
            body.append(f"    drive(e{i}, square({n}, 0.1))")
        elif r < 0.35:
            body.append(f"    if m:\n        drive(e{i}, square({n}, 0.2))")
        elif r < 0.6:
            outcomes = "m, n" if two and rng.random() < 0.5 else "m"
            body.append(f"    if parity.submit([{outcomes}]).result():")
            body.append(f"        drive(e{i}, square({n}, 0.2))")
        elif r < 0.8:
            body.append(f"    drive(e{i}, square({n}, scale.submit(0.3).result()))")
        else:
            body.append("    if f.result():" if future else "    if m:")
            body.append(f"        drive(e{i}, square({n}, 0.2))")
    if not any(".submit(" in line for line in body):
        body.append("    if parity.submit([m]).result():\n        drive(e0, square(40, 0.2))")
    if future and not any("f.result()" in line for line in body):
        body.append("    if f.result():\n        drive(e0, square(40, 0.2))")
    if returns == "m":
        body.append("    return m")
    elif returns == "future":
        body.append("    return parity.submit([m])")
    caller = [f"    d{q}, r{q} = get_drive_line(q{q}), get_readout_line(q{q})" for q in range(nq)]
    for _ in range(rng.randint(0, 2)):
        caller.append(f"    drive(d{rng.randrange(nq)}, square({2 * rng.randrange(10, 40)}, 0.1))")
    length = 4 * rng.randrange(30, 80)
    caller.append(f"    m = readout(r{rng.randrange(nq)}, square({length}, 0.05))")
    if two:
        length = 4 * rng.randrange(30, 80)
        caller.append(f"    n = readout(r{rng.randrange(nq)}, square({length}, 0.05))")
    if future:
        caller.append(rng.choice(["    f = parity.submit([m])", "    f = scale.submit(0.3)"]))
    args = ", ".join([f"q{q}" for q in held] + ["m"] + ["n"] * two + ["f"] * future)
    t = rng.randrange(nq)
    if returns == "m":
        caller.append(f"    k = blk({args})\n    if k:\n        drive(d{t}, square(40, 0.3))")
    elif returns == "future":
        caller.append(f"    k = blk({args})\n    if k.result():")
        caller.append(f"        drive(d{t}, square(40, 0.3))")
    else:
        caller.append(f"    blk({args})")
    source = "\n".join(
        [
            "import cudaq_pulse as pulse",
            '@pulse.classical(max_latency_ns=50, link="service")',
            "def parity(outcomes: pulse.Bits) -> bool:",
            "    return bool(sum(outcomes) % 2)",
            '@pulse.classical(max_latency_ns=50, link="service")',
            "def scale(x: float) -> float:",
            "    return 0.5 * x",
            f'@pulse.kernel(schedule="{policy}")',
            f"def blk({', '.join(params)}):",
            *body,
            "@pulse.kernel",
            f"def main({', '.join(f'q{q}' for q in range(nq))}):",
            *caller,
            "",
        ]
    )
    path = tmp_path / f"blocks_{seed}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(f"blocks_{seed}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    controllers = [
        pulse.Controller(
            drive_lines=[QS.qudit(NAMES[q]).index for q in range(nq) if owners[q] == c],
            readout_lines=[QS.qudit(NAMES[q]).index for q in range(nq) if owners[q] == c],
            feedback_latency_cycles=latencies[c][0],
            peer_latency_cycles=latencies[c][1],
        )
        for c in range(n_ctl)
    ]
    system = pulse.ControlSystem(controllers=controllers, links={"service": Link(fixed_ns=3)})
    return module.main, system, [QS.qudit(NAMES[q]) for q in range(nq)]


_KERNEL_SEEDS = list(range(20))


@pytest.mark.level2
@pytest.mark.parametrize("seed", _KERNEL_SEEDS)
def test_generated_kernels_with_their_own_schedule_make_their_requests(seed, tmp_path):
    main, system, qudits = _generated(seed, tmp_path)
    for policy in ("asap", "alap"):
        kept = pulse.compile(main, quantum_system=QS, control_system=system, schedule=policy)
        lowered = kept.lower(*qudits)
        submits = _submits(lowered)
        # Every controller that issues a request starts it where the schedule does.
        for starts in _exported(lowered, system):
            assert set(starts) <= {s for s, _ in submits}
        if policy == "asap":
            # The flattened schedule places each request as early as its
            # outcomes allow; holding a kernel's shape places none earlier.
            flat = pulse.compile(
                main,
                quantum_system=QS,
                control_system=system,
                schedule=policy,
                flatten_schedules=True,
            ).lower(*qudits)
            assert len(_submits(flat)) == len(submits)
            for (s, _), (f, _) in zip(sorted(submits), sorted(_submits(flat)), strict=True):
                assert s >= f


@pytest.mark.level3
def test_generated_kernels_with_their_own_schedule_make_their_requests_at_every_seed(tmp_path):
    _seeds.every_seed(
        test_generated_kernels_with_their_own_schedule_make_their_requests,
        range(64),
        keep="_KERNEL_SEEDS",
        tmp_path=tmp_path,
    )
