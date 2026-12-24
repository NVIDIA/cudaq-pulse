# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop kept as a loop in an arm of `if m:` that tests m again, with m
also held in a tuple: the arm settles each round's test, as with the loop
written out, and the two schedule alike, with rounds skipped or walked.

Also: finding whether a settled test leaves a value costs a look-up per
test, not a scan to the function's end (a kernel of many settled tests
compiled in the square of their number).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.kernel import _bytecode_normalize as bc
from cudaq_pulse.kernel import _settled

from tests.test_controller_clocks import _device, _system

POLICIES = ("asap", "alap", "rcp", "alap_rcp")

# What holds m (and n) as the loop begins: nothing else, a tuple, a tuple
# in a tuple.
HOLDERS = {
    "alone": "pass",
    "tuple": "tt = (m, n)",
    "tuple_in_tuple": "tt = ((m, 1), n)",
}

_SOURCE = """\
def k(p, q):
    a = get_drive_line(p)
    b = get_drive_line(q)
    m = readout(get_readout_line(p), square(16, 0.05))
    n = readout(get_readout_line(q), square(16, 0.05))
    {holder}
    if m:
        for _ in range(2):
            drive(b, square(8, 0.1))
            if not m:
                drive(b, square(4, 0.1))
            drive(a, square(16, 0.1))
            drive(a, square(24, 0.1))
"""


def _kernel(holder: str):
    scope: dict[str, object] = {}
    exec("from cudaq_pulse import *\n" + _SOURCE.format(holder=holder), scope)  # noqa: S102
    return pulse.kernel(scope["k"])


def _placed(holder: str, policy: str, unroll_threshold: int) -> list:
    """The program's duration, its kept ifs and its events, on two
    controllers of one 2 GHz clock."""
    qpu = _device(system=_system(2.0, 2.0), clock_ghz=2.0)
    lowered = pulse.compile(
        _kernel(HOLDERS[holder]),
        schedule=policy,
        unroll_threshold=unroll_threshold,
        passes=(),
        quantum_system=qpu,
    ).lower(qpu.qudits[0], qpu.qudits[2])
    events = sorted([e.kind, e.start_cycles, e.duration_cycles, e.qudit] for e in lowered.schedule)
    return [float(lowered.duration), lowered.mlir().count("scf.if"), events]


def _all_placed() -> dict[str, list]:
    return {
        f"{holder}/{policy}": _placed(holder, policy, 0)
        for holder in HOLDERS
        for policy in POLICIES
    }


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("holder", HOLDERS)
def test_a_result_in_a_tuple_keeps_what_the_arm_knows_in_a_kept_loop(holder, policy):
    duration, ifs, events = _placed(holder, policy, 0)
    written_duration, _, written_events = _placed(holder, policy, 10**6)
    assert (duration, events) == (written_duration, written_events)
    # The if on m around the loop is the only one: the arm settles the
    # body's test, and no drive of 4 cycles is placed.
    assert ifs == 1
    assert [e for e in events if e[0] == "drive" and e[2] == 4] == []


def test_a_result_in_a_tuple_schedules_alike_skipped_and_walked():
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).parent.parent,
    )
    assert json.loads(json.dumps(_all_placed())) == json.loads(run.stdout)


def _counted(decoded: bc.DecodedCode) -> tuple[bc.DecodedCode, list[int]]:
    """*decoded* with instructions that count each read by index."""
    reads = [0]

    class Counted(tuple):
        __slots__ = ()

        def __getitem__(self, index):
            reads[0] += 1
            return tuple.__getitem__(self, index)

    counted = bc.DecodedCode(
        decoded.code, Counted(decoded.instrs), decoded.positions, decoded.notes
    )
    return counted, reads


def _reads_of_tests(tests: int) -> int:
    """The instructions read to find, for each conditional jump of a
    function of *tests* ifs on m, whether its arms leave a value."""
    source = "def k(m, d):\n" + "".join(
        f"    if {'m' if t % 2 == 0 else 'not m'}:\n        d({t})\n" for t in range(tests)
    )
    scope: dict[str, object] = {}
    exec(source, scope)  # noqa: S102
    decoded, reads = _counted(bc.decode(scope["k"].__code__))
    jumps = [
        at
        for at, (op, _) in enumerate(decoded.instrs)
        if op is bc.JUMP_IF_FALSE or op is bc.JUMP_IF_TRUE
    ]
    assert len(jumps) == tests
    for at in jumps:
        assert not _settled._leaves_value(decoded, at)
    return reads[0]


def test_finding_whether_a_test_leaves_a_value_reads_a_few_instructions_per_test():
    # Four reads a test. A scan to the function's end for each test read
    # about 1.6 million instructions at 512 tests, four times as many as at
    # 256.
    small, large = _reads_of_tests(256), _reads_of_tests(512)
    assert large <= 16 * 512
    assert large <= 2.2 * small


if __name__ == "__main__":
    print(json.dumps(_all_placed()))
