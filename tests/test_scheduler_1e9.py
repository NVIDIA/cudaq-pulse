# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loops of 10**9 rounds schedule in bounded time and memory under every
policy, to a program whose size does not depend on the rounds.

Each shape below was walked round by round under some policy:

- `around_stated`: a loop that states no period around one that does, on
  two controllers whose grids differ. Under rcp and alap_rcp its lines move
  by periods of their own, and one of them, on a grid of 3 cycles, by 519,
  519 and 522 cycles a round: it repeats every three rounds. Loops whose
  lines move by periods of their own were not grouped under resources on
  several controllers, and the regroup that looks for such a repeat
  compared the rounds that did not repeat the one before only, so two of
  them stood for a run of three rounds. The loop was walked and written
  out, a quarter of a second per thousand rounds.
- `measured_if_in_stated`: a measured if in a loop that states its period,
  in a loop that states none. Under alap the drive line of the if falls
  behind the readout line every round; the branch joined the two lines in
  one group, which then moved by no one period.
- `held_drive`: a loop that states its period while a drive held before it
  takes a lane for its first 17 rounds. Under rcp its lanes were compared
  over 10 rounds only; past them, a loop of calls was walked to its end.

Scheduled skipping rounds, each gives the schedule walking every round
gives (CUDAQ_PULSE_TEST_WALK_LOOPS). The nests of tests/test_skip_walk_agree
that a loop around a loop that states its period makes are held to the
same bound under every policy.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests import _child

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
_RCP = {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2}
ROOT = Path(__file__).parent.parent

_HEADER = """!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {{pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
    lines = [{lines}]{controllers}>}} {{
{definitions}  func.func @kernel() {{
    %q0 = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %q1 = pulse.qudit_alloc {{qudit = 1 : i64}} : !pulse.qudit
    %q2 = pulse.qudit_alloc {{qudit = 2 : i64}} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %r1, %s1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %cn = arith.constant {rounds} : index
    %zero = arith.constant 0.0 : f64
    %amp = arith.constant 0.125 : f64
    %n12 = arith.constant 12 : i64
    %n16 = arith.constant 16 : i64
    %n24 = arith.constant 24 : i64
    %n40 = arith.constant 40 : i64
    %n100 = arith.constant 100 : i64
    %w12 = pulse.square %n12, %amp, %zero : i64, f64, f64 -> !w
    %w16 = pulse.square %n16, %amp, %zero : i64, f64, f64 -> !w
    %w24 = pulse.square %n24, %amp, %zero : i64, f64, f64 -> !w
    %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
    %w100 = pulse.square %n100, %amp, %zero : i64, f64, f64 -> !w
{body}
    return
  }}
}}
"""


# A call target: a drive of 40 cycles between two phase shifts.
_DEFINITIONS = """  func.func private @h(%amplitude: f64, %l0: !d, %t0: !t) -> (!d, !t)
      attributes {pulse.length_cycles = 40 : i64,
                  pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c = arith.constant 1.5707963267948966 : f64
    %t1 = pulse.shift_phase %t0, %c <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !t, f64 -> !t
    %n = arith.constant 40 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amplitude, %z : i64, f64, f64 -> !w
    %l1, %t2 = pulse.drive %l0, %w, %t1 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !w, !t -> !d, !t
    %t3 = pulse.shift_phase %t2, %c <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        : !t, f64 -> !t
    return %l1, %t3 : !d, !t
  }
"""


def _lines(controllers: tuple[int, int, int]) -> str:
    drives = [
        f"#pulse.line<drive, qudits = [{q}], controller = {c}>" for q, c in enumerate(controllers)
    ]
    readout = f"#pulse.line<readout, qudits = [1], controller = {controllers[1]}>"
    return ", ".join([*drives, readout])


# A round of three rounds of a call on d1 and a drive on d2, a period of 240
# cycles apart, then a readout on r1; d1 and r1 on a controller of its own.
_AROUND_STATED = """\
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a = %d1, %ta = %t1,
        %b = %d2, %tb = %t2, %r = %r1, %s = %s1) -> (!d, !t, !d, !t, !r, !t) {
      %p:4 = scf.for %j = %c0 to %c3 step %c1
          iter_args(%a1 = %a, %ta1 = %ta, %b1 = %b, %tb1 = %tb) -> (!d, !t, !d, !t) {
        %x:2 = pulse.call @h(%amp, %a1, %ta1) : (f64, !d, !t) -> (!d, !t)
        %b2, %tb2 = pulse.drive %b1, %w16, %tb1 : !d, !w, !t -> !d, !t
        scf.yield %x#0, %x#1, %b2, %tb2 : !d, !t, !d, !t
      } {pulse.period_cycles = 240 : i64}
      %r2, %s2, %m = pulse.readout %r, %w100, %s, iq : !r, !w, !t -> !r, !t, !pulse.measurement
      scf.yield %p#0, %p#1, %p#2, %p#3, %r2, %s2 : !d, !t, !d, !t, !r, !t
    }"""

# Three rounds, 120 cycles apart, of a drive on d0, a drive on d1, a readout
# on r1 and, if it reads 1, a drive on d1.
_MEASURED_IF_IN_STATED = """\
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a = %d0, %ta = %t0,
        %b = %d1, %tb = %t1, %r = %r1, %s = %s1) -> (!d, !t, !d, !t, !r, !t) {
      %p:6 = scf.for %j = %c0 to %c3 step %c1 iter_args(%a1 = %a, %ta1 = %ta,
          %b1 = %b, %tb1 = %tb, %r2 = %r, %s2 = %s) -> (!d, !t, !d, !t, !r, !t) {
        %a2, %ta2 = pulse.drive %a1, %w40, %ta1 : !d, !w, !t -> !d, !t
        %b2, %tb2 = pulse.drive %b1, %w24, %tb1 : !d, !w, !t -> !d, !t
        %r3, %s3, %m = pulse.readout %r2, %w40, %s2, iq : !r, !w, !t -> !r, !t, !pulse.measurement
        %one = pulse.is_set %m : !pulse.measurement -> i1
        %e:2 = scf.if %one -> (!d, !t) {
          %b3, %tb3 = pulse.drive %b2, %w12, %tb2 : !d, !w, !t -> !d, !t
          scf.yield %b3, %tb3 : !d, !t
        } else {
          scf.yield %b2, %tb2 : !d, !t
        }
        scf.yield %a2, %ta2, %e#0, %e#1, %r3, %s3 : !d, !t, !d, !t, !r, !t
      } {pulse.period_cycles = 120 : i64}
      scf.yield %p#0, %p#1, %p#2, %p#3, %p#4, %p#5 : !d, !t, !d, !t, !r, !t
    }"""

# A drive on d0 held 2001 cycles, and a loop of a call on d2 and a drive on
# d1 every 120 cycles while it is held.
_HELD_DRIVE = """\
    %late = arith.constant 2001 : i64
    %length = pulse.duration_from_int %late : (i64) -> !pulse.duration
    %held = pulse.wait %d0, %length : (!d, !pulse.duration) -> !d
    %d0b, %t0b = pulse.drive %held, %w24, %t0 : !d, !w, !t -> !d, !t
    %o:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a = %d2, %ta = %t2, %b = %d1, %tb = %t1) -> (!d, !t, !d, !t) {
      %x:2 = pulse.call @h(%amp, %a, %ta) : (f64, !d, !t) -> (!d, !t)
      %b2, %tb2 = pulse.drive %b, %w16, %tb : !d, !w, !t -> !d, !t
      scf.yield %x#0, %x#1, %b2, %tb2 : !d, !t, !d, !t
    } {pulse.period_cycles = 120 : i64}"""

# Rounds of a drive of 100 cycles on d0, one of 12 on d2 and one of 40 on
# d1, d0 and d2 on one controller, d1 on another, neither start uncertain: no
# two of their starts differ, so under rcp the lanes are compared in order of
# time while rounds are left to skip, and lane by lane in the last ones; the
# drive lanes are not in order of time by index.
_LANES_OUT_OF_ORDER = """\
    %o:6 = scf.for %i = %c0 to %cn step %c1 iter_args(%a = %d0, %ta = %t0,
        %b = %d1, %tb = %t1, %c = %d2, %tc = %t2) -> (!d, !t, !d, !t, !d, !t) {
      %a2, %ta2 = pulse.drive %a, %w100, %ta : !d, !w, !t -> !d, !t
      %c2, %tc2 = pulse.drive %c, %w12, %tc : !d, !w, !t -> !d, !t
      %b2, %tb2 = pulse.drive %b, %w40, %tb : !d, !w, !t -> !d, !t
      scf.yield %a2, %ta2, %b2, %tb2, %c2, %tc2 : !d, !t, !d, !t, !d, !t
    }"""

_SHAPES = {
    "around_stated": (
        _AROUND_STATED,
        (0, 1, 0),
        ", controllers = [#pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 3>, "
        "#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 2>]",
    ),
    "measured_if_in_stated": (_MEASURED_IF_IN_STATED, (0, 0, 0), ""),
    "lanes_out_of_order": (
        _LANES_OUT_OF_ORDER,
        (0, 1, 0),
        ", controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 0>, "
        "#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 0>]",
    ),
    "held_drive": (
        _HELD_DRIVE,
        (0, 0, 0),
        ", controllers = [#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 2>]",
    ),
}


def shape(name: str, rounds: int) -> str:
    body, controllers, facts = _SHAPES[name]
    definitions = _DEFINITIONS if "pulse.call @h" in body else ""
    return _HEADER.format(
        lines=_lines(controllers),
        controllers=facts,
        definitions=definitions,
        rounds=rounds,
        body=body,
    )


def _limits(policy: str) -> dict:
    return _RCP if "rcp" in policy else {}


def schedule(text: str, policy: str) -> str:
    """`text` scheduled under `policy` and checked by pulse-verify, printed."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **_limits(policy))
    module.run_passes(["pulse-verify"])
    return module.print()


def events(text: str, policy: str) -> list:
    """The sorted events of `text` scheduled under `policy`."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    written = native.MLIRPipeline().parse_to_module(schedule(text, policy))
    written.run_passes(["pulse-expand-calls"])
    return sorted(list(event) for event in written.events())


def _run(code: str, env: dict | None = None, timeout: int = 600) -> str:
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=path, **(env or {})),
        timeout=timeout,
    )
    assert run.returncode == 0, f"the child exited {run.returncode}: {run.stderr[-2000:]}"
    return run.stdout.splitlines()[-1]


def _walked(cases: list[tuple[str, int, str]]) -> list:
    """events() of each (shape, rounds, policy), in a process whose passes walk
    every round."""
    code = "import json\nfrom tests.test_scheduler_1e9 import events, shape\n"
    code += f"print(json.dumps([events(shape(n, k), p) for n, k, p in {cases!r}]))\n"
    return json.loads(_run(code, {"CUDAQ_PULSE_TEST_WALK_LOOPS": "1"}))


@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_each_shape_schedules_alike_skipped_and_walked(name):
    cases = [(name, rounds, policy) for rounds in (4, 40) for policy in POLICIES]
    skipped = [events(shape(*case[:2]), case[2]) for case in cases]
    differ = [case for case, a, b in zip(cases, skipped, _walked(cases), strict=True) if a != b]
    assert not differ


@pytest.mark.parametrize("name", sorted(_SHAPES))
def test_each_shape_lowers_to_the_same_program_at_more_rounds(name):
    sizes = {
        policy: [
            schedule(shape(name, rounds), policy).count("start_cycles") for rounds in (97, 250)
        ]
        for policy in POLICIES
    }
    assert all(a == b for a, b in sizes.values()), sizes


def _bounded(
    spec: list, cpu_s: int = 60, rss_mb: int = 600, rounds: int = 10**9, walk: bool = False
) -> list[str]:
    """For each case of `spec` ("shape", name) or ("seed", n), under each policy:
    pulse-verify's verdict at `rounds` rounds, in a child stopped past `cpu_s`
    seconds of CPU or `rss_mb` MB, whose passes walk every round if `walk`."""
    code = _child.limits(cpu_s, rss_mb)
    if walk:
        # The library reads it once, as it loads; tests/test_skip_walk_agree
        # is then imported without it.
        code += "import os\nfrom cudaq_pulse._native import _cudaq_pulse_native\n"
        code += "del os.environ['CUDAQ_PULSE_TEST_WALK_LOOPS']\n"
    code += "import json\nfrom tests.test_scheduler_1e9 import verdicts\n"
    code += f"print(json.dumps(verdicts({spec!r}, {rounds!r})))\n"
    env = {"CUDAQ_PULSE_TEST_WALK_LOOPS": "1"} if walk else None
    return json.loads(_run(code, env, timeout=4 * cpu_s))


def verdicts(spec: list, rounds: int | None = 10**9) -> list[str]:
    """pulse-verify's verdict on each case of `spec` (see _bounded) at
    `rounds` rounds, or a seed's at its own (None)."""
    from tests.test_skip_walk_agree import CASES, case_list, program, verdict

    found = []
    for kind, arg, *only in spec:
        if kind == "shape":
            cases = [(shape(arg, rounds or 4), policy, _limits(policy)) for policy in POLICIES]
        elif kind in ("kept", "kept-long"):
            text = kept(arg, rounds)
            if kind == "kept-long":
                # Its first readout, in the kept loop, of 10**15 cycles.
                text = text.replace(
                    "%c16_i64 = arith.constant 16 : i64",
                    "%c16_i64 = arith.constant 1000000000000000 : i64",
                    1,
                )
            cases = [(text, policy, lim) for policy, lim in case_list(_kept_case(arg))]
        elif kind == "case":
            # A case of tests/skip_walk_cases whose one loop runs %cn rounds,
            # under each policy with the limits tests/test_skip_walk_agree
            # gives it.
            text = re.sub(
                r"%cn = arith.constant \d+ : index",
                f"%cn = arith.constant {rounds} : index",
                (CASES / f"{arg}.mlir").read_text(),
            )
            cases = [(text, policy, lim) for policy, lim in case_list(arg)]
        else:
            # At scale, as tests/test_skip_walk_agree writes them: a measured
            # branch only in a loop not in a loop.
            # A named waveform changes only the drive in the measured branch.
            waveform = "square" if kind == "seed" else kind
            text, limits = program(arg, rounds, at_scale=True, conditional_waveform=waveform)
            cases = [(text, policy, lim) for policy, lim in limits]
        found += [
            f"{kind} {arg} {policy}: {verdict(text, policy, lim)}"
            for text, policy, lim in cases
            if not only or policy in only
        ]
    return found


# Kept loops of requests of tests/skip_walk_cases, each with its slots and
# its outer loop at `rounds`: a loop around a kept loop of 7 rounds, which
# leave out rounds whose requests fill the link's 64 slots, and a loop over
# 100_000 slots. A request in the other arm that the slots delayed forward
# had the backward pass walk every round, at a cost that grew with the
# rounds and with the square of the slots. In kept_requests_in_a_loop_7 the
# kept loop is in an arm of a branch in each round of the outer loop.
#
# After a run-time wait on two controllers (after_wait_*), a kept loop of
# kept loops whose lines move by periods of their own on timelines of
# their own (their own slots: None), which were walked.
#
# kept_requests_in_a_loop_7 on 64 and on 1000 slots: under alap_rcp its two
# drive lanes, picked best fit, take turns every round of the outer loop, so
# no round moves its lanes as the one before did; runs of two rounds do.
#
# kept_requests_nested_rounds_7: a loop around a kept loop whose requests
# the link's 3 slots delay: walked round by round while any slot had
# delayed a request.
_KEPT = {
    "after_wait_answer": (None, "%c4 = arith.constant {} : index"),
    "after_wait_length": (None, "%c5 = arith.constant {} : index"),
    "kept_requests_in_a_loop_7": ("64", "%c3 = arith.constant {} : index"),
    "kept_requests_in_a_loop_7_on_1000": ("1000", "%c3 = arith.constant {} : index"),
    "kept_requests_nested_7": ("64", "%c2 = arith.constant {} : index"),
    "kept_requests_then_7": ("100000", "%c7 = arith.constant {} : index"),
    "kept_requests_nested_rounds_7": ("3", "%c40 = arith.constant {} : index"),
}


def _kept_case(name: str) -> str:
    """The case of tests/skip_walk_cases that `name` of _KEPT is."""
    return name.split("_on_")[0]


def kept(name: str, rounds: int | None) -> str:
    """The case `name` of _KEPT, its outer loop of `rounds` (its own: None)."""
    slots, trip = _KEPT[name]
    text = (ROOT / "tests" / "skip_walk_cases" / f"{_kept_case(name)}.mlir").read_text()
    own = trip.format(trip.split()[0][2:])
    assert own in text, name
    if slots is not None:
        assert "slots = 3 : i64" in text, name
        text = text.replace("slots = 3 : i64", f"slots = {slots} : i64")
    return text if rounds is None else text.replace(own, trip.format(rounds))


def test_kept_loops_of_requests_schedule_10_9_rounds_in_bounded_time_and_memory():
    spec = [["kept", name] for name in sorted(_KEPT)]
    found = _bounded(spec, cpu_s=20)
    few = verdicts(spec, None)
    assert found == few, (found, few)


# The loops of _KEPT whose first readout is in their kept loop of requests.
_REQUESTS = sorted(name for name in _KEPT if name.startswith("kept_requests"))


def test_kept_loops_of_requests_past_2_61_cycles_are_refused():
    # 10**18 rounds of tens of cycles each: past any time of a schedule. Each
    # policy refuses the loop, in bounded time and memory, rather than walk
    # its rounds or wrap their times.
    found = _bounded([["kept", name] for name in _REQUESTS], cpu_s=20, rounds=10**18)
    assert all("runs past" in v for v in found), found


def test_kept_loops_of_requests_walked_past_2_61_cycles_are_refused():
    # 10**4 rounds that each hold a readout of 10**15 cycles (7 in the nested
    # ones): their times would wrap past 2**63 before the last round. Each
    # policy refuses the loop as its rounds pass 2**61 cycles, skipped or walked.
    spec = [["kept-long", name] for name in _REQUESTS]
    for walk in (False, True):
        found = _bounded(spec, cpu_s=20, rounds=10**4, walk=walk)
        assert all("runs past" in v for v in found), (walk, found)


def test_each_shape_schedules_10_9_rounds_in_bounded_time_and_memory():
    found = _bounded([["shape", name] for name in sorted(_SHAPES)])
    assert all(line.endswith(": accepted") for line in found), found


# Keep the existing seed 357 exclusions from this test.
_STILL_WALKED = {
    (357, "rcp"),
    (357, "alap_rcp"),
}


_LANE_CASES = [
    (name, policy)
    for name in (
        "lane_order_in_a_round",
        "margin_crosses_zero",
        "forward_pass_that_stands",
        "lane_taken_over_by_another_group",
        "group_shifts_change_within_a_run",
    )
    for policy in ("rcp", "alap_rcp")
]


@pytest.mark.parametrize(("name", "policy"), _LANE_CASES)
def test_lane_cases_schedule_10_9_rounds_in_bounded_time_and_memory(name, policy):
    """The loops of tests/skip_walk_cases built on lanes that move apart,
    take turns or are taken over, at 10**9 rounds under rcp and alap_rcp."""
    found = _bounded([["case", name, policy]])
    assert all(line.endswith(": accepted") for line in found), found


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_in_an_arm_schedules_10_9_rounds_in_bounded_time_and_memory(policy):
    """tests/skip_walk_cases/kept_requests_in_an_arm at 10**9 rounds: a kept
    loop of requests in one arm of a branch whose other arm takes lanes too.
    Under alap_rcp its rounds were walked, as if the branch around the loop
    merged the lanes of each round, at a cost growing with the rounds."""
    found = _bounded([["case", "kept_requests_in_an_arm", policy]], cpu_s=20)
    assert all(line.endswith(": accepted") for line in found), found


@pytest.mark.parametrize("policy", POLICIES)
def test_requests_on_two_grids_schedule_10_9_rounds_in_bounded_time_and_memory(policy):
    """tests/skip_walk_cases/request_on_two_grids at 10**9 rounds: each
    request on a timestep of both controllers, in rounds that move by a
    pace off them."""
    found = _bounded([["case", "request_on_two_grids", policy]])
    assert all(line.endswith(": accepted") for line in found), found


_CONDITIONAL_WAVEFORMS = ("square", "gaussian", "drag")


@pytest.mark.parametrize("waveform", _CONDITIONAL_WAVEFORMS)
@pytest.mark.parametrize("seed", [29, 40])
@pytest.mark.parametrize("policy", ["rcp", "alap_rcp"])
def test_readout_controlled_drives_schedule_10_9_rounds_in_bounded_time_and_memory(
    seed, policy, waveform
):
    # The readout gains on the optional drive. In the preliminary ALAP
    # schedule for seed 40 it catches the drive before the loop ends.
    spec = [[waveform, seed, policy]]
    assert _bounded(spec) == verdicts(spec, None) == [f"{waveform} {seed} {policy}: accepted"]


def test_nests_of_10_9_rounds_schedule_in_bounded_time_and_memory_under_every_policy():
    spec = [
        ["seed", seed, *[p for p in POLICIES if (seed, p) not in _STILL_WALKED]]
        for seed in range(320, 360)
    ]
    # A loop around one that states its period, its lanes held by a drive
    # before it: walked under rcp once its lines were grouped.
    spec.append(["seed", 84, "rcp"])
    found = _bounded(spec)
    # Each accepted where it is at its own few rounds, refused where it is.
    few = verdicts(spec, None)
    differ = [
        (at_scale, own)
        for at_scale, own in zip(found, few, strict=True)
        if at_scale.endswith(": accepted") != own.endswith(": accepted")
    ]
    assert not differ, differ


# A loop whose lines drift apart and then lock is two loops, the rounds
# before the lock and those after: its program is the same at any trip count
# past the lock (seed 27 drifts 97 rounds under alap_rcp, seed 4627 93 under
# rcp and alap_rcp). Under rcp the lanes move with the lines, each at a pace
# of its own. A loop on a grid that rounds its pace (seed 949: 41 and 42
# cycles a round, on a grid of 2) has its drifting rounds peeled off: as
# many at any trip count past them.
@pytest.mark.parametrize(
    ("seed", "branched", "tested", "policy"),
    [
        (27, False, False, "alap_rcp"),
        (27, False, True, "alap_rcp"),
        (4627, True, False, "rcp"),
        (4627, True, False, "alap_rcp"),
        (949, False, True, "rcp"),
    ],
)
def test_a_random_loop_lowers_to_the_same_program_at_more_trips_under_rcp(
    seed, branched, tested, policy
):
    from tests.test_unsynced_lowering import _random_kernel, _size

    sizes = {
        _size(_random_kernel(seed, trips, branched, tested), policy) for trips in (250, 1000, 10**9)
    }
    assert len(sizes) == 1


# A decoder called on a readout every round, its answer tested, after a
# measured if run twice: under alap and alap_rcp each request keeps its
# forward start, and the link's 64 slots fill one a round before the rounds
# repeat. The rounds past that are jumped over, the slots with them.
_DECODER = """
import cudaq_pulse as pulse
from cudaq_pulse.ops import *

@pulse.classical(max_latency_ns=200)
def decode(bits: pulse.Bits) -> bool:
    return bool(sum(bits) % 2)

def k(qs):
    d = [get_drive_line(qs[i]) for i in range(3)]
    r = get_readout_line(qs[0])
    for _ in range(ROUNDS):
        for _ in range(2):
            wait(d[2], 7)
            m = readout(r, square(10, 0.05))
            if m:
                drive(d[2], square(9, 0.1))
        x = decode.submit([m]).result()
        if x:
            drive(d[1], square(5, 0.1))
    sync(*d, r)
    drive(d[0], square(4, 0.1))
"""


# The decoder called in the inner loop, a branch on each answer there: the
# inner loop's call joins the groups the branch relates.
_DECODER_INNER = """
import cudaq_pulse as pulse
from cudaq_pulse.ops import *

@pulse.classical(max_latency_ns=200)
def decode(bits: pulse.Bits) -> bool:
    return bool(sum(bits) % 2)

def k(qs):
    d = [get_drive_line(qs[i]) for i in range(3)]
    r = get_readout_line(qs[0])
    for _ in range(ROUNDS):
        for _ in range(3):
            wait(d[2], 7)
            m = readout(r, square(10, 0.05))
            x = decode.submit([m]).result()
            if x:
                drive(DECIDED, square(9, 0.1))
        drive(d[1], square(5, 0.1))
    sync(*d, r)
    drive(d[0], square(4, 0.1))
"""


def decoder_program(rounds: int, policy: str, decided: str = "") -> str:
    """The decoder loop of `rounds` rounds lowered under `policy`, printed:
    with `decided` ("d[1]", "d[2]"), the one whose inner loop calls the
    decoder, its answer deciding a drive on that line."""
    import cudaq_pulse as pulse

    from tests._handles import ladder_target

    scope: dict = {}
    source = _DECODER_INNER.replace("DECIDED", decided) if decided else _DECODER
    exec(source.replace("ROUNDS", str(rounds)), scope)
    target = ladder_target(3, clock_ghz=1.0)
    system = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1, 2], readout_lines=[0, 1, 2])]
    )
    compiled = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0),
        control_system=system,
        quantum_system=target,
        schedule=policy,
    )
    return compiled.lower(target.qudits[:3]).mlir("pulse")


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_of_decoder_calls_lowers_alike_skipped_and_walked(policy):
    cases = [(rounds, policy) for rounds in (3, 70)]
    code = "import json\nfrom tests.test_scheduler_1e9 import decoder_program\n"
    code += f"print(json.dumps([decoder_program(n, p) for n, p in {cases!r}]))\n"
    walked = json.loads(_run(code, {"CUDAQ_PULSE_TEST_WALK_LOOPS": "1"}))
    assert [decoder_program(*case) for case in cases] == walked


@pytest.mark.parametrize("decided", ["d[1]", "d[2]"])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_of_decoder_calls_in_a_loop_lowers_alike_skipped_and_walked(policy, decided):
    cases = [(rounds, policy, decided) for rounds in (3, 70)]
    code = "import json\nfrom tests.test_scheduler_1e9 import decoder_program\n"
    code += f"print(json.dumps([decoder_program(*case) for case in {cases!r}]))\n"
    walked = json.loads(_run(code, {"CUDAQ_PULSE_TEST_WALK_LOOPS": "1"}))
    assert [decoder_program(*case) for case in cases] == walked


@pytest.mark.parametrize("decided", ["", "d[1]", "d[2]"])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_of_decoder_calls_lowers_to_the_same_program_at_10_9_rounds(policy, decided):
    code = _child.limits(60, 600)
    code += "from tests.test_scheduler_1e9 import decoder_program\n"
    sizes = f"decoder_program(n, {policy!r}, {decided!r}).count('start_cycles')"
    code += f"print(len({{{sizes} for n in (250, 1000, 10**9)}}))\n"
    assert _run(code, timeout=240) == "1"


def test_resource_nests_with_even_and_odd_rounds_agree_with_walking():
    # Use the same generator settings as the billion-round test. Compare
    # the events, including the tail after the last complete run of lanes.
    from tests.test_skip_walk_agree import outcome, program

    cases = [(seed, n, "alap_rcp", "square") for seed in (347, 330, 328, 356) for n in (37, 38)]
    cases += [
        (seed, n, policy, waveform)
        for seed in (29, 40)
        for n in (37, 38)
        for policy in ("rcp", "alap_rcp")
        for waveform in _CONDITIONAL_WAVEFORMS
    ]
    normal = []
    for seed, n, policy, waveform in cases:
        text, policies = program(seed, n, at_scale=True, conditional_waveform=waveform)
        scheduled = outcome(text, policy, dict(policies)[policy])
        assert scheduled and scheduled[0] != "refused", (seed, n, policy, scheduled[:2])
        normal.append(scheduled)
    code = """
import json, os
from cudaq_pulse._native import _cudaq_pulse_native
del os.environ['CUDAQ_PULSE_TEST_WALK_LOOPS']
from tests.test_skip_walk_agree import outcome, program
found = []
for seed, n, policy, waveform in CASES:
    text, policies = program(seed, n, at_scale=True, conditional_waveform=waveform)
    found.append(outcome(text, policy, dict(policies)[policy]))
print(json.dumps(found))
"""
    walked = json.loads(
        _run(code.replace("CASES", repr(cases)), {"CUDAQ_PULSE_TEST_WALK_LOOPS": "1"})
    )
    assert not [case for case, a, b in zip(cases, normal, walked, strict=True) if a != b]


def test_partial_lane_runs_preserve_the_enclosing_round():
    # Two rounds 120000 cycles apart. A partial run inside their 40-round
    # inner loop used to put a second-round drive in the first round.
    from tests.test_skip_walk_agree import compare

    compare([["seed", 284]])
