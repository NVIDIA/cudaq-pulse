# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/user_guide/kernels.rst runs, and its kernels do what it says.

The page's Python blocks run in order in one namespace, and each output
block (``.. code-block:: text`` with ``:class: output``) is what the block
before it prints, line for line. A block with ``:class: fragment`` is not
run. Each kernel of the page is then lowered on the quantum system the page
uses, and held to what the page says of its block. Level 3: the page's call
of four qudits with a readout takes more than 20 s on the CPU simulator."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from tests.test_tutorials import _runnable, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "kernels.rst"

pytestmark = [
    pytest.mark.level3,
    pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/"),
]


@pytest.fixture(scope="module")
def page():
    """The page's names after its blocks ran, each checked against its output block."""
    namespace: dict = {"__name__": "kernels_page"}
    ran = 0
    for number, (classes, code, shown) in enumerate(code_blocks(_PAGE), 1):
        if not _runnable(classes):
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(
                compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True), namespace
            )
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        assert printed == (shown or []), f"block {number}: printed {printed!r}, shows {shown!r}"
        ran += 1
    assert ran >= 17
    return namespace


def test_every_kernel_of_the_page_lowers_on_its_quantum_system(page):
    pulse, qs = page["pulse"], page["qs"]
    q = qs.qudits[0]
    x = (page["x_duration"], page["x_sigma"])
    drag = (*x, page["x_beta"])
    ro = page["readout_duration"]
    xs = {"duration": x[0], "sigma": x[1]}
    calls = {
        "rabi_oscillation": ((q, page["duration"], page["sigma"]), {}),
        "my_kernel": ((q, *x), {}),
        "two": ((q, qs.qudits[1], 0.3), {}),
        "x_all": ((0.3, q, qs.qudits[2]), xs),
        "x_then_measure_first": (tuple(qs.qudits[0:4]), {**xs, "readout_duration": ro}),
        "rabi": ((), {}),
        "pump": ((q, x[0]), {}),
        "x_then_wait": ((q, page["gap"], *x, page["x_amp"]), {}),
        "echo_sequence": ((q, x[0], *x), {}),
        "reset_until_zero": ((q, 3), {}),
        "train": ((q, x[0]), {}),
        "sweep": ((qs.qudits[0:2], x[0]), {}),
        "conditional_pulse": ((q, True, *drag), {}),
        "active_reset": ((q, *drag, ro), {}),
        "flip_on_one": ((q,), {}),
        "echo": ((q, 100.0, *drag, ro), {}),
        "flux_step": ((q, 60.0, 0.1), {}),
    }
    assert {n for n, v in page.items() if isinstance(v, pulse.Kernel)} == calls.keys()
    for name, (args, kwargs) in calls.items():
        program = page[name].lower(*args, **kwargs)
        assert program.quantum_system == qs, name
        # The body of ``two`` is ``...``.
        assert bool(program.schedule) == (name != "two"), name


def test_the_kernels_name_the_qudits_the_page_says(page):
    pulse, q = page["pulse"], page["qs"].qudits
    xs = {"duration": page["x_duration"], "sigma": page["x_sigma"]}
    # Annotated ``Qudit``: one compilation serves any two qudits.
    compiled = pulse.compile(page["x_all"])
    for pair in (q[0:2], q[2:4]):
        assert compiled.lower(0.3, *pair, **xs).qudits == tuple(x.index for x in pair)
    assert compiled.cache_info().compiled == 1
    # BUFFER[s] is the qudit the dict holds for s.
    assert page["pump"].lower(q[0], 40).qudits == (1,)
    assert page["pump"].lower(q[2], 40).qudits == (3,)
    with pytest.raises(pulse.CompilationError, match="has no key for it"):
        page["pump"].lower(q[1], 40)


def test_the_waits_take_the_cycles_the_page_says(page):
    xd, xs = page["x_duration"], page["x_sigma"]
    for system, cycles in ((page["fast"], [40, 200, 40]), (page["slow"], [20, 100, 20])):
        program = page["x_then_wait"].lower(system.qudits[0], page["gap"], xd, xs, page["x_amp"])
        assert [e.duration_cycles for e in program.schedule] == cycles

    def echo(tau):
        program = page["echo"].lower(
            page["q"], tau, xd, xs, page["x_beta"], page["readout_duration"]
        )
        waits = [e.duration_cycles for e in program.schedule if e.kind == "wait"]
        (readout,) = [e for e in program.schedule if e.kind == "readout"]
        assert readout.duration_cycles == 1000  # 500 ns
        return waits, readout.start_cycles

    assert page["compiled_echo"].cache_info().compiled == 1
    # The figure's three calls, at two cycles to a nanosecond.
    assert echo(0.0) == ([0, 0], 120)
    assert echo(100.1) == ([100, 100], 320)
    assert echo(200.2) == ([200, 200], 520)
    # Ties round up.
    assert echo(99.5)[0] == [100, 100]
    assert echo(99.49)[0] == [99, 99]


def test_the_loops_are_kept_or_unrolled_as_the_page_says(page):
    pulse, q, xd, xs = page["pulse"], page["q"], page["x_duration"], page["x_sigma"]

    def exported(program):
        return program.export_to_controller(version=2)["events"]

    # The figure's gap is as long as its pulse: 5 trips of 40 ns.
    rolled = page["echo_sequence"].lower(q, xd, xd, xs)
    (loop,) = exported(rolled)
    assert (loop["kind"], loop["trips"], loop["period_cycles"]) == ("loop", 5, 80)
    assert loop["duration_cycles"] == 400
    unrolled = pulse.compile(page["echo_sequence"], unroll_threshold=100).lower(q, xd, xd, xs)
    assert "loop" not in [e["kind"] for e in exported(unrolled)]
    assert unrolled.schedule == rolled.schedule

    (loop,) = exported(page["train"].lower(q, xd))
    assert (loop["kind"], loop["trips"]) == ("loop", 1000)
    # A loop over Python values is unrolled.
    events = exported(page["sweep"].lower(page["qs"].qudits[0:2], xd))
    assert [(e["kind"], e["line"]) for e in events] == [("play", 0), ("play", 1)] * 3


def test_the_ifs_are_taken_when_the_page_says(page):
    q = page["q"]
    drag = (page["x_duration"], page["x_sigma"], page["x_beta"])

    def drives(program):
        events = program.export_to_controller()["events"]
        return [e for e in events if e["kind"] == "drive"]

    # A compile-time condition leaves one branch and no condition.
    for use_drag, shape in ((True, "drag"), (False, "gaussian")):
        (drive,) = drives(page["conditional_pulse"].lower(q, use_drag, *drag))
        assert (drive["waveform"]["shape"], drive["conditions"]) == (shape, [])
    # A measurement's condition stays in the program.
    (drive,) = drives(page["active_reset"].lower(q, *drag, page["readout_duration"]))
    assert [(c["test"], c["arm"]) for c in drive["conditions"]] == [("is_set", True)]
    # Each branch drives with its own amplitude, after the readout.
    assert [
        (d["conditions"][0]["arm"], d["amplitude"]["re"], d["start_cycles"])
        for d in drives(page["flip_on_one"].lower(q))
    ] == [(True, 0.5, 1000), (False, 0.0, 1000)]


def test_a_new_waveform_length_is_not_a_new_compilation(page):
    pulse = page["pulse"]
    compiled = pulse.compile(page["flux_step"])
    call = compiled.lower(page["q"], 60.0, 0.1)
    call.rebind({"length": 68.0})
    assert compiled.cache_info().compiled == 1
    with pytest.raises(pulse.InvalidValueError, match="120.5 clock cycles"):
        call.rebind({"length": 60.25})
