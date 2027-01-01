# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``move`` on a move line: the statement, the ``pulse.move`` op through
scheduling, and the check of where the qudits are over time that compile
runs on a program that moves qudits.

The quantum system's sites are given through ``_sites.system_sites``, the
one place that reads them. The move line is a test line whose shortest move
takes 1 us per um of the longest distance carried.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import _move_lines, _sites
from cudaq_pulse._errors import InvalidTypeError, InvalidValueError, UnsupportedError
from cudaq_pulse.controller import ControllerLimitError, DriveLine, MoveLine
from cudaq_pulse.quantum_systems import PhysicalQudit

# Sixteen sites at y = 0 and sixteen at y = 40 um, 6 um apart; qudits 0..3
# start at sites 0..3.
POSITIONS = [(6.0 * i, 0.0) for i in range(16)] + [(6.0 * i, 40.0) for i in range(16)]
START = {q: q for q in range(4)}


class SlowLine(MoveLine):
    """A test line: 1 us per um of the longest distance a move carries a
    qudit; a move of qudits that would cross along x is not one it makes."""

    def __init__(self, *, name=None, ns_per_um=1000.0):
        super().__init__(name=name)
        self.ns_per_um = ns_per_um
        self.asked = []

    def shortest_ns(self, positions, at, moving):
        self.asked.append((dict(at), dict(moving)))
        qudits = sorted(moving)
        for i, a in enumerate(qudits):
            for b in qudits[i + 1 :]:
                before = positions[at[a]][0] - positions[at[b]][0]
                after = positions[moving[a]][0] - positions[moving[b]][0]
                if before * after < 0:
                    raise ControllerLimitError([f"qudits {a} and {b} would cross along x"])
        return self.ns_per_um * max(
            math.dist(positions[at[q]], positions[s]) for q, s in moving.items()
        )


QS = pulse.quantum_system(
    name="movable",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.5e8)
        for i in range(4)
    },
    clock_ghz=1.0,
)
LINE = SlowLine(name="mover")
BOX = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(i) for i in range(4)],
    readout_lines=list(range(4)),
    move_lines=[LINE],
)


@pytest.fixture(autouse=True)
def sites(monkeypatch):
    monkeypatch.setattr(_sites, "system_sites", lambda system: (POSITIONS, START))
    LINE.asked.clear()


def lowered(kernel, box=BOX, **options):
    q = QS.qudits
    return pulse.compile(kernel, quantum_system=QS, control_system=box, **options).lower(
        q[0], q[1], q[2], q[3]
    )


def moves_of(nodes):
    """The move nodes of a site tree, in program order, loops and arms
    walked."""
    found = []
    for node in nodes:
        if node[0] == "for":
            found += moves_of(node[2])
        elif node[0] == "if":
            found += moves_of(node[1]) + moves_of(node[2])
        elif node[0] == "move":
            found.append(node)
    return found


# ── The statement and its op ──────────────────────────────────────────────


@pulse.kernel
def there_and_back(a, b, c, d):
    mover = get_move_line()
    move(mover, a, b, to=(16, 17))
    move(mover, [a, b], to=(0, 1), duration=50 * pulse.us)


@pytest.mark.level0
def test_a_move_carries_qudits_on_its_line_for_the_lines_shortest_duration():
    # Its text: test/Python/moves_kept_loops.py.
    low = lowered(there_and_back)
    lines, tree = low._module.site_tree()
    assert ("move", 0) in lines
    first, second = moves_of(tree)
    # 40 um at 1 us per um, then the 50 us given.
    assert first[4:6] == (0, 40_000)
    assert second[4:6] == (40_000, 50_000)
    assert (first[8], first[9], first[10]) == ([0, 1], [0, 1], [16, 17])
    assert (second[8], second[9], second[10]) == ([0, 1], [16, 17], [0, 1])
    assert low.duration == 90 * pulse.us
    # The line was asked with where every qudit sat.
    assert LINE.asked[0] == ({0: 0, 1: 1, 2: 2, 3: 3}, {0: 16, 1: 17})
    # A move is no event of a line of a qudit.
    assert [event.kind for event in low.schedule] == []


@pulse.kernel
def too_short(a, b, c, d):
    move(get_move_line(), a, to=(16,), duration=10 * pulse.us)


@pulse.kernel
def half_a_cycle(a, b, c, d):
    move(get_move_line(), a, to=(16,), duration=40_000.5 * pulse.ns)


@pulse.kernel
def in_cycles(a, b, c, d):
    move(get_move_line(), a, to=(16,), duration=50_000)


@pulse.kernel
def crossing(a, b, c, d):
    move(get_move_line(), a, b, to=(5, 4))


@pytest.mark.level0
def test_a_move_shorter_than_its_line_allows_is_a_controller_limit():
    with pytest.raises(ControllerLimitError, match="needs at least 40000 ns"):
        lowered(too_short)
    with pytest.raises(ControllerLimitError, match="would cross along x"):
        lowered(crossing)
    with pytest.raises(pulse.CompilationError, match="not a whole number of them"):
        lowered(half_a_cycle)
    assert moves_of(lowered(in_cycles)._module.site_tree()[1])[0][5] == 50_000


@pulse.kernel
def named(a, b, c, d):
    move(get_move_line(line="slow"), a, to=(16,))
    move(get_move_line(line="fast"), b, to=(17,))


@pulse.kernel
def unnamed(a, b, c, d):
    move(get_move_line(), a, to=(16,))


@pulse.kernel
def misspelled(a, b, c, d):
    move(get_move_line(line="fsat"), a, to=(16,))


@pytest.mark.level0
def test_get_move_line_takes_the_only_line_or_the_one_named():
    two = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[DriveLine(i) for i in range(4)],
        readout_lines=list(range(4)),
        move_lines=[SlowLine(name="slow"), SlowLine(name="fast", ns_per_um=100.0)],
    )
    lines, tree = lowered(named, two)._module.site_tree()
    assert [entry for entry in lines if entry[0] == "move"] == [("move", 0), ("move", 1)]
    slow, fast = moves_of(tree)
    assert (slow[5], fast[5]) == (40_000, 4_000)
    with pytest.raises(pulse.CompilationError, match="has 2 move lines; name one"):
        lowered(unnamed, two)
    with pytest.raises(pulse.CompilationError, match="did you mean 'fast'"):
        lowered(misspelled, two)
    plain = pulse.Controller(
        clock_ghz=1.0, drive_lines=[DriveLine(i) for i in range(4)], readout_lines=list(range(4))
    )
    with pytest.raises(pulse.CompilationError, match="the control system has no move line"):
        lowered(unnamed, plain)


@pytest.mark.level0
def test_a_kernel_may_take_the_statements_from_ops_by_name():
    from cudaq_pulse.ops import get_move_line as take
    from cudaq_pulse.ops import move as carry

    @pulse.kernel
    def imported(a, b, c, d):
        carry(take(), a, to=(16,))

    (node,) = moves_of(lowered(imported)._module.site_tree()[1])
    assert node[9:] == ([0], [16])


@pulse.kernel
def misused(a, b, c, d):
    mover = get_move_line()
    move(mover, a, to=(16,), speed=2)


@pulse.kernel
def without_to(a, b, c, d):
    move(get_move_line(), a)


@pulse.kernel
def on_a_drive_line(a, b, c, d):
    move(get_drive_line(a), a, to=(16,))


@pulse.kernel
def line_of_a_qudit(a, b, c, d):
    get_move_line(a)


@pytest.mark.level0
def test_what_the_statements_refuse():
    with pytest.raises(pulse.CompilationError, match="unexpected keyword argument 'speed'"):
        lowered(misused)
    with pytest.raises(pulse.CompilationError, match="to= gives the site each qudit"):
        lowered(without_to)
    with pytest.raises(pulse.CompilationError, match="a move line from get_move_line"):
        lowered(on_a_drive_line)
    with pytest.raises(pulse.CompilationError, match="takes no qudit"):
        lowered(line_of_a_qudit)


# ── After scheduling: where the qudits are over time ──────────────────────


@pulse.kernel
def drive_in_transit(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    move(mover, a, b, to=(16, 17))
    drive(raman, square(1000, 0.1))


@pulse.kernel
def drive_after_sync(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    move(mover, a, b, to=(16, 17))
    sync(mover, raman)
    drive(raman, square(1000, 0.1))


@pytest.mark.level0
def test_compile_refuses_a_drive_on_a_qudit_in_transit_and_takes_the_one_synced_after():
    with pytest.raises(pulse.CompilationError) as caught:
        lowered(drive_in_transit)
    message = str(caught.value)
    assert message.startswith("qudits 0, 1 are carried")
    assert "'mover'" in message
    assert "sync" in caught.value.fix
    low = lowered(drive_after_sync)
    assert [(e.kind, e.start_cycles) for e in low.schedule] == [("drive", 40_000)]


@pulse.kernel
def kept_cycle(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        sync(mover, raman)
        drive(raman, square(200, 0.1))
        sync(raman, mover)
        move(mover, a, b, to=(0, 1))
        sync(mover, raman)


@pulse.kernel
def kept_cycle_unsynced(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        sync(mover, raman)
        drive(raman, square(200, 0.1))
        move(mover, a, b, to=(0, 1))


@pytest.mark.level0
def test_a_loop_whose_rounds_end_where_they_begin_stays_one_loop_with_its_shifts():
    low = lowered(kept_cycle)
    lines, tree = low._module.site_tree()
    assert [node[0] for node in tree] == ["for"]
    out, back = moves_of(tree)
    # Each round is 40 us out, 200 ns of drive, 40 us back: every move
    # starts a round later by the same shift, which the check reads.
    assert out[6] == back[6] == [80_200]
    assert (out[4], back[4]) == (0, 40_200)
    assert low.duration == 1000 * 80_200 * pulse.ns
    # The last move of a round overlaps the drive in the round's time.
    with pytest.raises(pulse.CompilationError, match="are carried"):
        lowered(kept_cycle_unsynced)


def out_and_back(a, b):
    """A helper that takes the move line itself, as a gate's kernel would."""
    mover = get_move_line()
    move(mover, a, b, to=(16, 17))
    move(mover, a, b, to=(0, 1))


@pulse.kernel
def line_taken_in_the_loop(a, b, c, d):
    for _ in range(1000):
        out_and_back(a, b)


@pytest.mark.level0
def test_a_move_line_first_taken_in_a_loop_is_taken_before_it_and_the_loop_kept():
    # One loop, the line taken before it: test/Python/moves_kept_loops.py.
    low = lowered(line_taken_in_the_loop)
    out, back = moves_of(low._module.site_tree()[1])
    assert out[6] == back[6] == [80_000]
    assert low.duration == 80 * pulse.ms


@pulse.kernel
def one_way_loop(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    for _ in range(1000):
        move(mover, a, to=(16,))
        sync(mover, raman)
        drive(raman, square(200, 0.1))
        sync(raman, mover)


@pytest.mark.level0
def test_a_loop_whose_first_round_ends_elsewhere_has_that_round_written_out():
    # Round 1 carries qudit 0 from site 0 to 16 (40 us); every later round
    # carries it from 16 to 16 (one cycle), and is kept as one loop.
    low = lowered(one_way_loop)
    lines, tree = low._module.site_tree()
    found = moves_of(tree)
    assert [(node[9], node[10]) for node in found] == [([0], [16]), ([16], [16])]
    assert [node[0] for node in tree].count("for") == 1
    assert (found[0][5], found[1][5]) == (40_000, 1)
    assert found[1][6] == [201]


@pulse.kernel
def refill(a, b, c, d):
    mover = get_move_line()
    m = readout(get_readout_line(c), square(400, 0.1))
    sync(get_readout_line(c), mover)
    if m:
        move(mover, a, to=(16,))
    move(mover, a, to=(20,))


@pytest.mark.level0
def test_after_a_measured_if_a_move_leaves_a_site_that_depends_on_the_path():
    low = lowered(refill)
    found = moves_of(low._module.site_tree()[1])
    assert [(node[9], node[10]) for node in found] == [([0], [16]), ([-1], [20])]
    # The line was asked once per path.
    assert {tuple(asked[0].items()) for asked in LINE.asked[1:]} == {
        ((0, 0), (1, 1), (2, 2), (3, 3)),
        ((0, 16), (1, 1), (2, 2), (3, 3)),
    }


@pulse.kernel
def waits_and_syncs(a, b, c, d):
    mover = get_move_line()
    wait(mover, 500)
    move(mover, a, to=(16,))
    raman = get_drive_line(b)
    sync(mover, raman)
    drive(raman, square(100, 0.1))


@pytest.mark.level0
def test_a_wait_and_a_sync_take_a_move_line():
    low = lowered(waits_and_syncs)
    (node,) = moves_of(low._module.site_tree()[1])
    assert node[4:6] == (500, 40_000)
    # Neither the move nor the wait on its line is an event of a qudit's line.
    assert [(e.kind, e.qudit, e.start_cycles) for e in low.schedule] == [("drive", 1, 40_500)]


@pytest.mark.level0
def test_a_program_that_moves_qudits_has_no_export():
    low = lowered(drive_after_sync)
    for version in (1, 2):
        with pytest.raises(UnsupportedError, match="it moves qudits"):
            low.export_to_controller(version=version)
    with pytest.raises(UnsupportedError, match="the program moves qudits"):
        low.export_to_emulator()


# ── Move lines on a controller ────────────────────────────────────────────


@pytest.mark.level0
def test_a_controllers_move_lines_are_checked_and_no_system_file_holds_them():
    with pytest.raises(InvalidTypeError, match=r"move_lines\[0\] is not a MoveLine"):
        pulse.Controller(move_lines=[object()])
    with pytest.raises(InvalidTypeError, match="states no rule for a move"):
        pulse.Controller(move_lines=[MoveLine()])
    with pytest.raises(InvalidValueError, match="names the line 'a' twice"):
        pulse.Controller(move_lines=[SlowLine(name="a"), SlowLine(name="a")])
    with pytest.raises(InvalidTypeError, match="non-empty str"):
        SlowLine(name="")
    assert BOX.move_lines == (LINE,)
    with pytest.raises(UnsupportedError, match="move lines, whose rules are code"):
        BOX.as_dict()
    # The limits a controller export lists do not hold them either.
    assert "move_lines" not in BOX._as_limits()
    # A straight path at constant speed, unless the line says otherwise.
    assert LINE.path((0.0, 0.0), (6.0, 8.0), 0.5) == (3.0, 4.0)
    assert pulse.Controller().move_lines == ()


def test_two_systems_of_one_name_whose_controllers_have_move_lines_say_they_differ():
    # No system file holds move lines, so the message names no field.
    @pulse.kernel
    def k(q0):
        drive(get_drive_line(q0), square(8, 0.1))

    def movable(box):
        return pulse.quantum_system(
            name="movable",
            qudits=dict(QS.physical_qudits),
            clock_ghz=1.0,
            control_system=pulse.ControlSystem(controllers=[box]),
        )

    a = movable(BOX)
    b = movable(dataclasses.replace(BOX, peer_latency_cycles=3))
    with pytest.raises(pulse.QuantumSystemMismatchError) as info:
        pulse.compile(k, quantum_system=a).lower(b.qudits[0])
    assert str(info.value) == (
        "k() is compiled for quantum system 'movable' and got qudits of another quantum "
        "system of that name: their control systems differ; take the qudits from the "
        "quantum system it is compiled for (its qudits[i])"
    )


class _Machine:
    def __init__(self, controller):
        self.controller = controller


class _Reaching(tuple):
    reaches_moving = True

    @property
    def qudits(self):
        return (self[0],)


@pytest.mark.level0
def test_the_lines_that_reach_moving_qudits_are_one_set_for_every_check():
    lines = [("drive", 0), ("move", 0), ("drive", 1), ("readout", 0), ("drive", (0, 1), "zone")]

    class Box:
        drive_lines = (_Reaching((1,)), DriveLine(0))
        move_lines = ()

    class Module:
        # Each drive and readout line's place on its qudit: one line each.
        def line_places(self):
            return [0, 0, 0, 0]

    assert _move_lines.reaching(lines, _Machine(Box), Module()) == frozenset({2})
    Box.drive_lines = (DriveLine(0), DriveLine(1))
    assert _move_lines.reaching(lines, _Machine(Box), Module()) == frozenset()
    assert _move_lines.named(lines, _Machine(BOX), Module())[1] == ("move", 0, "mover")


# ── A program without moves ───────────────────────────────────────────────

_PLAIN = """
import sys
import cudaq_pulse as p

@p.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, 0.2))
    sync(d, r)
    readout(r, square(500, 0.05))
    wait(d, 100)

dev = p.quantum_system("transmon_surface17")
low = p.compile(k).lower(dev.qudits[0])
low.export_to_controller(); low.schedule
print(sorted(m for m in (
    "cudaq_pulse._move_lines", "cudaq_pulse.kernel._moves", "cudaq_pulse._sites",
    "cudaq_pulse._sites_time", "cudaq_pulse.ops._moving",
) if m in sys.modules))
"""


def test_a_program_that_moves_no_qudit_loads_none_of_it(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(textwrap.dedent(_PLAIN))
    root = str(Path(pulse.__file__).parent.parent)
    result = subprocess.run(
        [sys.executable, str(script)],
        env=dict(os.environ, PYTHONPATH=root, PATH="/usr/bin:/bin"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"


# ── Beside a coupling line ────────────────────────────────────────────────


@pytest.mark.level0
def test_a_program_that_moves_qudits_and_holds_a_coupling_line_is_refused():
    from cudaq_pulse.controller import CouplingLine
    from cudaq_pulse.quantum_systems import Coupling
    from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    tuned = pulse.quantum_system(
        name="tuned_movable",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=tuning
            )
            for i in range(4)
        },
        couplings=[Coupling((0, 1), 4.0e6, control=exchange)],
        clock_ghz=1.0,
    )

    @pulse.kernel
    def both(a, b, c, d):
        drive(get_coupling_line(b), square(40, 0.1))
        move(get_move_line(), a, to=(16,))

    q = tuned.qudits
    # A control system plays both lines, but the walk of a module that holds
    # a coupling line has no move node: compile refuses the program rather
    # than check it without its moves.
    box = BOX.with_coupling_lines([CouplingLine(1)])
    with pytest.raises(
        UnsupportedError,
        match=r"a program that moves qudit 0 on move line 'mover' and holds the coupling "
        r"line of qudits \[1\] is not supported yet",
    ):
        pulse.compile(both, quantum_system=tuned, control_system=box).lower(q[0], q[1], q[2], q[3])


@pytest.mark.level0
def test_the_site_tree_of_a_module_that_moves_qudits_and_holds_a_coupling_line_is_refused():
    # Such a module is not compiled (above), but can be parsed: the walk of a
    # coupled module has no move node, so site_tree() refuses it rather than
    # read it without its moves.
    from cudaq_pulse._native import MLIRPipeline

    module = MLIRPipeline().parse_to_module(
        textwrap.dedent(
            """\
            module attributes {pulse.moves, pulse.coupling_lines} {
              func.func @both() {
                %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
                %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
                %c = pulse.get_coupling_line %q1 : (!pulse.qudit) -> !pulse.coupling_line
                %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
                %c1000 = arith.constant 1000 : i64
                %long = pulse.duration_from_int %c1000 : (i64) -> !pulse.duration
                %moved = pulse.move %mover, %long, %q0 {from_sites = array<i64: 0>,
                    to_sites = array<i64: 16>} : (!pulse.move_line, !pulse.duration,
                    !pulse.qudit) -> !pulse.move_line
                return
              }
            }
            """
        )
    )
    with pytest.raises(
        UnsupportedError,
        match="a program that moves qudits and holds a coupling line is not supported yet",
    ):
        module.site_tree()


# ── A wait whose length is a float argument ───────────────────────────────


@pulse.kernel
def drive_held_by_an_argument(a, b, c, d, tau: float):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    wait(raman, tau)
    drive(raman, square(200, 0.1))
    wait(mover, 1000)
    move(mover, a, to=(16,))


@pulse.kernel
def drive_held_5000(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    wait(raman, 5000)
    drive(raman, square(200, 0.1))
    wait(mover, 1000)
    move(mover, a, to=(16,))


def outcome(make):
    """The schedule *make* gives, or the message of the CompilationError."""
    try:
        low = make()
    except pulse.CompilationError as error:
        return str(error)
    return [(e.kind, e.start_cycles, e.duration_cycles) for e in low.schedule]


@pytest.mark.parametrize(
    "policy",
    [pytest.param("asap", marks=pytest.mark.level0), "alap", "rcp", "alap_rcp"],
)
def test_each_calls_schedule_is_checked_where_a_float_argument_sets_a_wait(policy):
    # Qudit 0 is carried 1 us..41 us; with tau = 5000 ns its second drive is at
    # 5.2 us under asap. The check of the module traced with tau unknown saw a
    # wait of 0: the call's schedule is checked again, as the same program
    # with 5000 written in is. Under alap the drives end with the move with
    # any tau, which compile refuses.
    q = QS.qudits

    def given(tau):
        def make():
            compiled = pulse.compile(
                drive_held_by_an_argument, quantum_system=QS, control_system=BOX, schedule=policy
            )
            return compiled.lower(q[0], q[1], q[2], q[3], tau)

        return make

    written = outcome(lambda: lowered(drive_held_5000, schedule=policy))
    assert "reaches qudit 0 meanwhile" in written
    assert "reaches qudit 0 meanwhile" in outcome(given(5000.0))
    if policy in ("asap", "rcp"):
        assert outcome(given(5000.0)) == written
        # Lengths with which nothing reaches the qudit in transit compile.
        assert outcome(given(0.0))[0] == ("drive", 0, 200)
        assert outcome(given(100_000.0))[-1] == ("drive", 100_200, 200)
        # So does every call of one compiled program, and its pickle.
        import pickle

        compiled = pulse.compile(
            drive_held_by_an_argument, quantum_system=QS, control_system=BOX, schedule=policy
        )
        generic = pickle.loads(pickle.dumps(compiled.lower(q[0], q[1], q[2], q[3], 0.0)._generic))
        for program in (compiled.lower(q[0], q[1], q[2], q[3], 0.0)._generic, generic):
            program.bind([100_000.0])
            with pytest.raises(pulse.CompilationError, match="reaches qudit 0 meanwhile"):
                program.bind([5000.0])


# ── The walk a backend reads ──────────────────────────────────────────────


class Carrier:
    """A backend that carries qudits between sites (``move_lines = True``)."""

    name = "carrier"

    def __init__(self, move_lines=True):
        if move_lines is not None:
            self.move_lines = move_lines


def walked(nodes):
    """The nodes of a walk's tree, loops and arms walked."""
    for node in nodes:
        if node[0] == "for":
            yield node
            yield from walked(node[2])
        elif node[0] == "if":
            yield from walked(node[1])
            yield from walked(node[2])
        else:
            yield node


@pytest.mark.parametrize(
    "policy",
    [pytest.param("asap", marks=pytest.mark.level0), "alap", "rcp", "alap_rcp"],
)
def test_a_backend_that_plays_move_lines_reads_the_moves_through_the_walk(policy):
    from cudaq_pulse import backends

    low = lowered(waits_and_syncs, schedule=policy)
    lines, nodes, _ = backends._program_tree(Carrier(), low)
    assert lines == [("move", (), "mover"), ("drive", 1)]
    found = list(walked(nodes))
    site_lines, site_tree = low._module.site_tree()
    (expected,) = moves_of(site_tree)
    (move_node,) = [node for node in found if node[0] == "move"]
    # The timed fields of any node, then the qudits, the sites they leave and
    # the sites they reach.
    assert move_node[0] == "move" and move_node[2] == 0 and move_node[3] == -1
    assert move_node[4:6] == tuple(expected[4:6]) == (expected[4], 40_000)
    assert move_node[8:] == ((0,), (0,), (16,))
    # The wait and the sync name the move line, as they name any line.
    (wait,) = [node for node in found if node[0] == "wait"]
    assert (wait[2], wait[4], wait[5]) == (0, expected[4] - 500, 500)
    (joined,) = [node for node in found if node[0] == "sync"]
    assert sorted(joined[2]) == [0, 1]


@pytest.mark.level0
def test_the_walk_gives_a_kept_loops_moves_their_shift_per_round():
    from cudaq_pulse import backends

    low = lowered(kept_cycle)
    lines, nodes, _ = backends._program_tree(Carrier(), low)
    loops = [node for node in nodes if node[0] == "for"]
    assert [loop[1] for loop in loops] == [1000]
    out, back = [node for node in walked(nodes) if node[0] == "move"]
    assert (out[4], back[4]) == (0, 40_200)
    assert out[6] == back[6] == [80_200]
    assert (out[8], out[9], out[10]) == ((0, 1), (0, 1), (16, 17))
    assert (back[8], back[9], back[10]) == ((0, 1), (16, 17), (0, 1))


@pytest.mark.level0
@pytest.mark.parametrize("says", [None, False, 1, "yes"])
def test_a_backend_that_does_not_play_move_lines_is_refused_by_name(says):
    import pickle

    from cudaq_pulse import backends

    low = lowered(waits_and_syncs)
    for program in (low, pickle.loads(pickle.dumps(low))):
        with pytest.raises(
            backends.IncompatibleBackendError,
            match=r"backend 'carrier' does not play move lines, and this program moves qudits "
            r"on move line 'mover' \(line 0\)",
        ):
            backends._program_tree(Carrier(move_lines=says), program)


@pulse.kernel
def drive_only(a, b, c, d):
    drive(get_drive_line(a), square(40, 0.1))


@pytest.mark.level0
def test_a_program_that_moves_no_qudit_is_walked_as_before():
    from cudaq_pulse import backends

    tree = backends._program_tree(Carrier(move_lines=None), lowered(drive_only))
    assert tree[0] == [("drive", 0)]


# ── Beside a classical call, a select and a kernel with its own schedule ──


@pulse.classical(max_latency_ns=200)
def decided(bits: pulse.Length[pulse.Bits, 1]) -> float:
    return 0.1 + 0.1 * bits[0]


@pulse.kernel
def moved_beside_a_call(a, b, c, d):
    mover = get_move_line()
    m = readout(get_readout_line(c), square(100, 0.2))
    amplitude = decided.submit([m]).result()
    drive(get_drive_line(b), gaussian(40, amplitude, 10.0))
    move(mover, a, to=(16,))


@pulse.kernel
def moved_beside_a_select(a, b, c, d):
    mover = get_move_line()
    if readout(get_readout_line(c), square(100, 0.05)):
        amplitude = 0.1
    else:
        amplitude = 0.2
    drive(get_drive_line(b), square(40, amplitude))
    move(mover, a, to=(16,))


@pulse.kernel(schedule="alap")
def scheduled_alone(a):
    drive(get_drive_line(a), square(40, 0.1))


@pulse.kernel
def moved_beside_a_scheduled_kernel(a, b, c, d):
    mover = get_move_line()
    drive(get_drive_line(b), gaussian(40, 0.2, 10.0))
    scheduled_alone(b)
    move(mover, a, to=(16,))


@pytest.mark.level0
@pytest.mark.parametrize(
    "kernel", ["moved_beside_a_call", "moved_beside_a_select", "moved_beside_a_scheduled_kernel"]
)
def test_a_program_that_moves_qudits_is_not_refused_what_only_a_coupling_line_is(kernel):
    # The refusals of a program that holds a coupling line do not concern one
    # that only moves qudits. In a process of its own: one that has compiled
    # a coupling line decodes every program as one that may hold one.
    root = str(Path(pulse.__file__).parent.parent)
    tests = str(Path(__file__).resolve().parent.parent)
    script = textwrap.dedent(
        f"""\
        from tests import test_moves as t

        t._sites.system_sites = lambda system: (t.POSITIONS, t.START)
        low = t.lowered(t.{kernel})
        (node,) = t.moves_of(low._module.site_tree()[1])
        print(node[5], low.duration)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, PYTHONPATH=f"{root}:{tests}", PATH="/usr/bin:/bin"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.split()[0] == "40000"


# ── Idle replacement beside a move ────────────────────────────────────────


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


@pulse.kernel
def carried_while_another_idles(a, b, c, d):
    mover = get_move_line()
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, mover)
    move(mover, a, to=(16,))
    sync(mover, da, db)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pytest.mark.parametrize(
    "policy",
    [pytest.param("asap", marks=pytest.mark.level0), "alap", "rcp", "alap_rcp"],
)
def test_a_qudit_that_idles_while_another_is_carried_is_filled(policy):
    # A move holds only its move line and the qudits it carries: qudit 1
    # idles 40..40040 while qudit 0 is carried, and its fill runs there; the
    # kernel's ops stay where they were, and qudit 0 gets no fill.
    q = QS.qudits
    compiled = pulse.compile(
        carried_while_another_idles, quantum_system=QS, control_system=BOX, schedule=policy
    ).replace_idle(pulse.IdleReplacement(echo, threshold=100 * pulse.ns))
    low = compiled.lower(q[0], q[1], q[2], q[3])
    events = [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in low.schedule]
    on = {qudit: [e[1:] for e in events if e[1] == qudit] for qudit in (0, 1)}
    assert on[0] == [(0, 0, 40), (0, 40_040, 40)]
    assert (1, 0, 40) in on[1] and (1, 40_040, 40) in on[1]
    fill = [e for e in events if e[1] == 1 and 40 <= e[2] < 40_040]
    assert sum(e[3] for e in fill) == 40_000
    assert ("drive", 1, 20_020, 40) in events


# ── The refusals name the qudits and the line ─────────────────────────────


@pulse.kernel
def carried_to_a_measured_site(a, b, c, d):
    mover = get_move_line()
    m = readout(get_readout_line(b), square(100, 0.2))
    move(mover, a, to=(m,))


@pulse.kernel
def carried_too_fast(a, b, c, d):
    move(get_move_line(), a, b, to=(16, 17), duration=39_999 * pulse.ns)


@pulse.kernel
def carried_with_too_few_sites(a, b, c, d):
    move(get_move_line(), a, b, to=(16,))


@pytest.mark.level0
def test_the_refusals_of_a_move_name_its_qudits_and_its_line():
    with pytest.raises(
        pulse.CompilationError,
        match=r"move\(\) of qudit 0 on move line 'mover': to= holds .*a destination site must be",
    ):
        lowered(carried_to_a_measured_site)
    with pytest.raises(
        pulse.CompilationError,
        match=r"move\(\) of qudits 0, 1 on move line 'mover' takes 2 sites in to=, got 1",
    ):
        lowered(carried_with_too_few_sites)
    with pytest.raises(
        ControllerLimitError,
        match=r"a move of qudits 0, 1 on mover lasts 39999 ns and the line needs at least",
    ):
        lowered(carried_too_fast)


# ── simulate ──────────────────────────────────────────────────────────────


@pulse.kernel
def ends_with_a_move(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    sync(raman, mover)
    move(mover, a, to=(16,))


def _number_operator(a):
    return a.conj().T @ a


@pulse.kernel
def moves_and_takes_an_expectation(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    sync(raman, mover)
    move(mover, a, to=(16,))
    pulse.ops.expectation(a, _number_operator)


@pulse.kernel
def moves_then_reads(a, b, c, d, amplitude: float):
    mover = get_move_line()
    raman, camera = get_drive_line(a), get_readout_line(a)
    drive(raman, square(200, amplitude))
    sync(raman, mover)
    move(mover, a, to=(16,))
    sync(mover, camera)
    return readout(camera, square(100, 0.05))


# What the refusal says, whatever the path to the simulator.
REFUSED = (
    r"^simulate\(\) does not simulate move\(\): this program moves qudits on a move line, and "
    r"the simulator keeps each atom at the site it starts at, so its results would be those of "
    r"the program without its moves; simulate a program without move\(\)"
)


@pytest.mark.level0
def test_simulate_refuses_a_program_that_moves_qudits():
    low = lowered(ends_with_a_move)
    assert low.duration == 40_200 * pulse.ns
    with pytest.raises(UnsupportedError, match=REFUSED):
        pulse.simulate(low)


@pytest.mark.parametrize(
    "options",
    [
        {"shots_count": 10, "seed": 1},
        {"shots_count": 10, "seed": 1, "readout": "model"},
        {"backend": "gpu"},
        {"backend": "gpu", "shots_count": 10},
        {"t_end": 100.0},
    ],
    ids=["shots", "readout-model", "gpu", "gpu-shots", "t_end"],
)
def test_simulate_refuses_moves_on_every_backend_and_with_shots(options):
    q = QS.qudits
    compiled = pulse.compile(moves_then_reads, quantum_system=QS, control_system=BOX)
    with pytest.raises(UnsupportedError, match=REFUSED):
        pulse.simulate(compiled, q[0], q[1], q[2], q[3], 0.1, **options)


def test_simulate_refuses_moves_in_a_sweep_a_bound_module_and_an_expectation():
    q = QS.qudits
    compiled = pulse.compile(moves_then_reads, quantum_system=QS, control_system=BOX)
    # A sweep of the amplitude: each member is refused before any is run.
    with pytest.raises(UnsupportedError, match=REFUSED):
        pulse.simulate(compiled, q[0], q[1], q[2], q[3], [0.05, 0.1], shots_count=10)
    # The module with a run-time parameter, bound by simulate().
    generic = compiled.lower(q[0], q[1], q[2], q[3], 0.1).generic
    with pytest.raises(UnsupportedError, match=REFUSED):
        pulse.simulate(generic, 0.1)
    # A program that takes an expectation.
    with pytest.raises(UnsupportedError, match=REFUSED):
        pulse.simulate(lowered(moves_and_takes_an_expectation), levels=2)


def test_simulate_still_runs_the_same_program_without_its_move():
    @pulse.kernel
    def stays(a, b, c, d):
        raman = get_drive_line(a)
        drive(raman, square(200, 0.1))

    result = pulse.simulate(lowered(stays), levels=2)
    assert result.level_population(1) > 0.0


def test_simulate_runs_a_program_that_takes_a_move_line_and_moves_nothing():
    # Only a move that runs is refused: waiting on or syncing with a move
    # line moves nothing, and nor does a move in a loop of no rounds.
    @pulse.kernel
    def waits_on_the_line(a, b, c, d):
        mover = get_move_line()
        raman = get_drive_line(a)
        drive(raman, square(200, 0.1))
        sync(raman, mover)
        wait(mover, 40)

    @pulse.kernel
    def moves_in_no_rounds(a, b, c, d, n: int):
        mover = get_move_line()
        raman = get_drive_line(a)
        drive(raman, square(200, 0.1))
        sync(raman, mover)
        for _ in range(n):
            move(mover, a, to=(16,))

    q = QS.qudits
    for kernel, extra in ((waits_on_the_line, ()), (moves_in_no_rounds, (0,))):
        compiled = pulse.compile(kernel, quantum_system=QS, control_system=BOX)
        low = compiled.lower(q[0], q[1], q[2], q[3], *extra)
        assert low._module.moves
        assert pulse.simulate(low, levels=2).level_population(1) > 0.0
    compiled = pulse.compile(moves_in_no_rounds, quantum_system=QS, control_system=BOX)
    with pytest.raises(UnsupportedError, match=REFUSED):
        pulse.simulate(compiled, q[0], q[1], q[2], q[3], 1, levels=2)


def test_calling_a_compiled_kernel_that_moves_qudits_says_it_runs_the_simulator():
    q = QS.qudits
    compiled = pulse.compile(moves_then_reads, quantum_system=QS, control_system=BOX)
    with pytest.raises(
        UnsupportedError,
        match=r"^calling a compiled kernel runs it on the simulator, which does not simulate "
        r"move\(\): this program moves qudits",
    ):
        compiled(q[0], q[1], q[2], q[3], 0.1)


# ── A drive line that reaches qudits in transit ───────────────────────────

POLICIES = [pytest.param("asap", marks=pytest.mark.level0), "alap", "rcp", "alap_rcp"]

REACHING = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(0, reaches_moving=True), DriveLine(1), DriveLine(2), DriveLine(3)],
    readout_lines=list(range(4)),
    move_lines=[LINE],
)


@pytest.mark.level0
def test_a_drive_line_says_it_reaches_moving_qudits_and_keeps_its_other_keywords():
    import pickle

    plain = DriveLine(0)
    line = DriveLine(0, reaches_moving=True)
    assert line.reaches_moving and not plain.reaches_moving
    assert isinstance(line, DriveLine) and line.qudits == (0,) and tuple(line) == tuple(plain)
    assert line != plain and line == DriveLine(0, reaches_moving=True)
    assert DriveLine(0, reaches_moving=False) == plain
    assert repr(line) == "DriveLine(0, reaches_moving=True)"
    shared = DriveLine([0, 1, 2], 4.0, broadcast=True, frequency_hz=5.0e9, reaches_moving=True)
    assert shared.broadcast and shared.frequency_hz == 5.0e9 and shared.delay_ns == 4.0
    assert repr(shared).endswith(", reaches_moving=True)") and shared.reaches_moving
    limited = DriveLine(1, max_slew_per_ns=0.2, reaches_moving=True)
    assert limited.max_slew_per_ns == 0.2 and limited.reaches_moving
    assert limited != DriveLine(1, max_slew_per_ns=0.2)
    assert limited != DriveLine(1, max_slew_per_ns=0.3, reaches_moving=True)
    for made in (line, shared, limited):
        assert pickle.loads(pickle.dumps(made)) == made
        assert type(pickle.loads(pickle.dumps(made))) is type(made)


@pytest.mark.level0
def test_only_a_drive_line_says_it_reaches_moving_qudits_and_only_with_a_bool():
    with pytest.raises(InvalidValueError, match="ReadoutLine states no reaches_moving"):
        pulse.controller.ReadoutLine(0, reaches_moving=True)
    with pytest.raises(InvalidTypeError, match="reaches_moving is True or False, got 'yes'"):
        DriveLine(0, reaches_moving="yes")


@pytest.mark.level0
def test_a_system_file_holds_a_line_that_reaches_moving_qudits():
    import json

    controller = pulse.Controller(
        drive_lines=[
            DriveLine(0, reaches_moving=True),
            DriveLine(1, max_slew_per_ns=0.2, reaches_moving=True),
            DriveLine([2, 3], broadcast=True, reaches_moving=True),
            4,
        ],
        readout_lines=[0, 1, 2, 3, 4],
    )
    system = pulse.ControlSystem(controllers=[controller])
    qs = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2, 3, 4], control_system=system)
    data = qs.as_dict()
    (written,) = data["control_system"]["controllers"]
    assert written["drive_lines"] == [
        {"qudit": 0, "reaches_moving": True},
        {"qudit": 1, "max_slew_per_ns": 0.2, "reaches_moving": True},
        {"qudits": [2, 3], "broadcast": True, "reaches_moving": True},
        4,
    ]
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back.control_system.controllers[0] == controller
    assert [line.reaches_moving for line in back.control_system.controllers[0].drive_lines] == [
        True,
        True,
        True,
        False,
    ]


@pytest.mark.level0
@pytest.mark.parametrize("delay", [0.0, 4.0])
def test_the_exports_list_a_line_that_reaches_moving_qudits_as_its_plain_line(delay):
    # reaches_moving is in a system file alone: a program's exports are
    # those of the same system whose line does not say it.
    import json

    @pulse.kernel
    def rabi(q):
        drive(get_drive_line(q), square(16, 0.1))

    def exports(first):
        controller = pulse.Controller(
            clock_ghz=1.0, drive_lines=[first, DriveLine(1, delay_ns=delay)], readout_lines=[0, 1]
        )
        qs = pulse.quantum_system(
            "transmon_surface17",
            layout=[0, 1],
            control_system=pulse.ControlSystem(controllers=[controller]),
        )
        low = pulse.compile(rabi, quantum_system=qs).lower(qs.qudits[0])
        # Format /2 is written for a controller without line delays.
        return [
            json.dumps(low.export_to_controller(version=v), sort_keys=True, default=repr)
            for v in ((1,) if delay else (1, 2))
        ]

    reaching, plain = exports(DriveLine(0, reaches_moving=True)), exports(DriveLine(0))
    assert reaching == plain
    assert "reaches_moving" not in "".join(reaching)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_drive_on_a_line_that_reaches_moving_qudits_may_play_while_they_are_carried(policy):
    # Qudit 0 is carried 0..40 us; its drive line says it reaches it then.
    low = lowered(drive_in_transit, box=REACHING, schedule=policy)
    (drive_event,) = [e for e in low.schedule if e.kind == "drive"]
    out = moves_of(low._module.site_tree()[1])[0]
    assert drive_event.start_cycles < out[4] + out[5]
    assert drive_event.start_cycles + drive_event.duration_cycles > out[4]
    # The same program on lines that do not is refused, naming the qudits.
    with pytest.raises(pulse.CompilationError, match="qudits 0, 1 are carried"):
        lowered(drive_in_transit, schedule=policy)


@pulse.kernel
def kept_cycle_reaching(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        drive(raman, square(200, 0.1))
        move(mover, a, b, to=(0, 1))


@pulse.kernel
def kept_cycle_reaching_other(a, b, c, d):
    mover = get_move_line()
    other = get_drive_line(b)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        drive(other, square(200, 0.1))
        move(mover, a, b, to=(0, 1))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_drives_a_qudit_in_transit_on_a_line_that_reaches_it(policy):
    low = lowered(kept_cycle_reaching, box=REACHING, schedule=policy)
    assert low.duration >= 1000 * 80_000 * pulse.ns
    # Qudit 1's line does not reach it in transit: the loop is refused.
    with pytest.raises(pulse.CompilationError, match="are carried"):
        lowered(kept_cycle_reaching_other, box=REACHING, schedule=policy)


@pytest.mark.level0
def test_the_lines_that_reach_moving_qudits_come_from_the_controllers_drive_lines():
    lines = [("drive", 0), ("move", 0), ("drive", 1), ("readout", 0)]

    class Box:
        drive_lines = REACHING.drive_lines

    class Machine:
        controller = Box

    class Module:
        # Each drive and readout line's place on its qudit: one line each.
        def line_places(self):
            return [0, 0, 0]

    assert _move_lines.reaching(lines, Machine, Module()) == frozenset({0})


@pytest.mark.level0
def test_a_named_drive_line_may_say_it_reaches_moving_qudits():
    import pickle

    line = DriveLine([0, 1], broadcast=True, name="raman", max_slew_per_ns=0.2, reaches_moving=True)
    assert line.reaches_moving and line.name == "raman" and line.max_slew_per_ns == 0.2
    assert line != DriveLine([0, 1], broadcast=True, name="raman", max_slew_per_ns=0.2)
    assert repr(line).endswith(", reaches_moving=True)") and "name='raman'" in repr(line)
    back = pickle.loads(pickle.dumps(line))
    assert back == line and back.name == "raman" and back.reaches_moving
    assert DriveLine(0, name="ef", reaches_moving=False) == DriveLine(0, name="ef")


# ── Reaching moving qudits is said by line ────────────────────────────────


@pulse.kernel
def own_line_in_transit(a, b, c, d):
    mover = get_move_line()
    own = get_drive_line(a)
    move(mover, a, b, to=(16, 17))
    drive(own, square(1000, 0.1))


@pulse.kernel
def named_line_in_transit(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a, line="raman")
    move(mover, a, b, to=(16, 17))
    drive(raman, square(1000, 0.1))


def reaching_box(*lines):
    return pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[*lines, DriveLine(1), DriveLine(2), DriveLine(3)],
        readout_lines=list(range(4)),
        move_lines=[LINE],
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_named_line_that_reaches_moving_qudits_says_it_of_itself_alone(policy):
    # Qudit 0 has its own line and the named line "raman"; only "raman"
    # reaches it in transit, so a drive on its own line is refused then.
    box = reaching_box(DriveLine(0), DriveLine(0, name="raman", reaches_moving=True))
    lowered(named_line_in_transit, box=box, schedule=policy)
    with pytest.raises(pulse.CompilationError, match="qudits 0, 1 are carried"):
        lowered(own_line_in_transit, box=box, schedule=policy)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_qudits_own_line_that_reaches_moving_qudits_says_it_of_itself_alone(policy):
    box = reaching_box(DriveLine(0, reaches_moving=True), DriveLine(0, name="raman"))
    lowered(own_line_in_transit, box=box, schedule=policy)
    # The refusal names the line by its name.
    with pytest.raises(pulse.CompilationError, match="the drive on 'raman' at"):
        lowered(named_line_in_transit, box=box, schedule=policy)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_broadcast_line_that_reaches_moving_qudits_says_it_of_itself_alone(policy):
    # The broadcast line "raman" reaches qudits 0 and 1 in transit; their
    # own lines do not.
    box = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[DriveLine(i) for i in range(4)]
        + [
            DriveLine([0, 1], broadcast=True, frequency_hz=5.0e9, name="raman", reaches_moving=True)
        ],
        readout_lines=list(range(4)),
        move_lines=[LINE],
    )
    lowered(named_line_in_transit, box=box, schedule=policy)
    with pytest.raises(pulse.CompilationError, match="qudits 0, 1 are carried"):
        lowered(own_line_in_transit, box=box, schedule=policy)


@pytest.mark.level0
def test_the_lines_that_reach_moving_qudits_are_found_by_qudit_and_place():
    # Two drive lines of qudit 0: the walk lists the named one second, at
    # place 1 on its qudit; the move line has no place.
    lines = [("drive", 0), ("move", 0), ("drive", 0), ("drive", 1), ("readout", 0)]
    box = reaching_box(DriveLine(0), DriveLine(0, name="raman", reaches_moving=True))

    class Machine:
        controller = box

    class Module:
        def line_places(self):
            return [0, 1, 0, 0]

    assert _move_lines.reaching(lines, Machine, Module()) == frozenset({2})
    named = _move_lines.named(lines, Machine, Module())
    assert named[1] == ("move", 0, "mover") and named[2] == ("drive", 0, "raman")
    assert named[0] == ("drive", 0) and named[3] == ("drive", 1)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_carried_qudit_idles_on_the_line_that_reaches_it_alone(policy):
    # Qudit 0 idles while it is carried only on a line that reaches it then:
    # its own line is not filled beside a named line that does, and is
    # where it does itself.
    q = QS.qudits

    def filled(box):
        compiled = pulse.compile(
            carried_while_another_idles, quantum_system=QS, control_system=box, schedule=policy
        ).replace_idle(pulse.IdleReplacement(echo, threshold=100 * pulse.ns))
        low = compiled.lower(q[0], q[1], q[2], q[3])
        return [e for e in low.schedule if e.qudit == 0 and 40 <= e.start_cycles < 40_040]

    assert filled(reaching_box(DriveLine(0), DriveLine(0, name="raman", reaches_moving=True))) == []
    assert filled(reaching_box(DriveLine(0, reaches_moving=True), DriveLine(0, name="raman")))


@pulse.kernel
def move_line_first_fetched_in_an_arm(a, b, c, d):
    m = readout(get_readout_line(c), square(400, 0.1))
    if m:
        move(get_move_line(), a, to=(16,))
    move(get_move_line(), a, to=(20,))


@pulse.kernel
def move_line_fetched_before_the_if(a, b, c, d):
    m = readout(get_readout_line(c), square(400, 0.1))
    get_move_line()
    if m:
        move(get_move_line(), a, to=(16,))
    move(get_move_line(), a, to=(20,))


def test_a_move_line_first_fetched_in_an_arm_is_fetched_before_the_if():
    """As a qudit's line is (tests/test_lines_fetched_in_arms.py): the
    program is the one that fetches the move line before the if."""

    def program(kernel):
        return re.sub(r"^module @\w+", "module", lowered(kernel).mlir(), count=1)

    assert program(move_line_first_fetched_in_an_arm) == program(move_line_fetched_before_the_if)
    counts = [
        lowered(k).metrics.op_count
        for k in (move_line_first_fetched_in_an_arm, move_line_fetched_before_the_if)
    ]
    assert counts[0] == counts[1]
