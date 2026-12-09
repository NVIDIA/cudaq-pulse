# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the scheduling guide.

Usage: python docs/user_guide/figures/scheduling.py

Needs matplotlib (the ``[viz]`` extra). Runs the code blocks of
``docs/user_guide/scheduling.rst`` and writes, each with its ``-dark`` twin,
next to this file:

- ``scheduling_policies.svg``, the page's ``prepare_and_reset`` under
  ``asap`` and ``alap`` for its control system with no lanes, and under
  ``rcp`` and ``alap_rcp`` for its control system with two drive lanes;
- ``scheduling_idle.svg``, its ``excite_and_hold`` as early and as late as
  possible, with the time the read-out qudit waits excited.

Every schedule is read from its program's controller export.
"""

import contextlib
import io
import sys
import tempfile
from pathlib import Path

import cudaq_pulse as pulse
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tutorials" / "figures"))
from _style import _page_blocks, save_themed  # noqa: E402
from _timeline import Timeline, draw_stack, layout  # noqa: E402

PAGE = HERE.parent / "scheduling.rst"
LANE_IN = 0.34


def page_namespace() -> dict:
    """The names of the page's code blocks, run in order as the page has them."""
    namespace: dict = {"__name__": "guide"}
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
        for classes, code, _ in _page_blocks()(PAGE):
            if not {"fragment", "viz"} & classes:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(code, namespace)
    return namespace


def _lane(timeline, label: str):
    return next(ln.key for ln in timeline.lanes if ln.label == label)


def _on(timeline, label: str, kind: str = "drive"):
    lane = _lane(timeline, label)
    found = (pl for pl in timeline.pulses if pl.lane == lane and pl.kind == kind)
    return sorted(found, key=lambda pl: pl.start_ns)


def scheduling_policies(page) -> None:
    policies, lanes = page["policies"], page["two_lanes"].max_concurrent_drives
    # asap and alap as they place the kernel with no lanes; for two lanes
    # they are placed as rcp and alap_rcp are.
    timelines = [
        Timeline.of(
            pulse.compile(
                page["prepare_and_reset"],
                quantum_system=page["system"],
                control_system=page["two_lanes"] if "rcp" in policy else page["no_lanes"],
                schedule=policy,
            ).lower(*page["arguments"])
        )
        for policy in policies
    ]
    names = ("D1", "D2", "D3")

    def drives(timeline):
        return [pl for name in names for pl in _on(timeline, f"{name} drive")]

    def most_at_once(timeline) -> int:
        return max(
            sum(other.start_ns <= pl.start_ns < other.end_ns for other in drives(timeline))
            for pl in drives(timeline)
        )

    # The four schedules differ, and only the resource-constrained ones keep to the lanes.
    assert len({tuple(pl.start_ns for pl in drives(t)) for t in timelines}) == len(policies)
    at_once = dict(zip(policies, map(most_at_once, timelines), strict=True))
    assert at_once["rcp"] <= lanes and at_once["alap_rcp"] <= lanes
    assert at_once["asap"] > lanes and at_once["alap"] > lanes

    def told(policy, timeline) -> str:
        d1, d2, d3 = (_on(timeline, f"{name} drive") for name in names)
        (probe,) = _on(timeline, "D3 readout", "readout")
        # D3's drive line: the long pulse, then the pulse the readout decides.
        long, flip = d3
        assert flip.conditional and not long.conditional and len(d1) == 1 and len(d2) == 2
        return (
            f"{policy}: D1 at {d1[0].start_ns:g} ns, D2 at {d2[0].start_ns:g} and "
            f"{d2[1].start_ns:g} ns, D3 at {long.start_ns:g} ns, readout at "
            f"{probe.start_ns:g} ns, conditional pulse at {flip.start_ns:g} ns, "
            f"done at {flip.end_ns:g} ns"
        )

    long = _on(timelines[0], "D3 drive")[0]
    save_themed(
        lambda p: draw_stack(
            timelines,
            [f'schedule="{policy}"' for policy in policies],
            p,
            syncs="none",
            lane_in=LANE_IN,
        ),
        "scheduling_policies",
        title="One kernel under the four schedule policies",
        desc=(
            "Four timelines of prepare_and_reset on the drive lines of D1, D2 and D3 and on "
            "D3's readout line: one pi pulse on D1, two on D2 and a Gaussian pulse of "
            f"{long.end_ns - long.start_ns:g} ns on D3, then a sync, a readout of D3 and a pi "
            "pulse on D3 that plays only if the readout read 1. "
            + "; ".join(map(told, policies, timelines))
            + f". asap and alap drive {at_once['asap']} lines at once; rcp and alap_rcp never "
            f"more than {lanes}."
        ),
        directory=HERE,
    )


def scheduling_idle(page) -> None:
    system, d1, d2 = page["system"], page["d1"], page["d2"]
    hold_ns = 1000
    policies = ("asap", "alap")
    programs = [
        pulse.compile(page["excite_and_hold"], quantum_system=system, schedule=policy).lower(
            d1, d2, hold_ns * pulse.ns
        )
        for policy in policies
    ]
    timelines = [Timeline.of(program) for program in programs]
    reads_1 = [
        sum(b.probability for b in pulse.simulate(program).branches if b.levels == (1,))
        for program in programs
    ]
    flips = [_on(t, "D2 drive")[0] for t in timelines]
    probes = [_on(t, "D2 readout", "readout")[0] for t in timelines]
    waits = [probe.start_ns - flip.end_ns for flip, probe in zip(flips, probes, strict=True)]
    # Both read out at the same time; only as early as possible does D2 wait excited.
    assert probes[0].start_ns == probes[1].start_ns
    assert waits[0] > hold_ns and waits[1] == 0 and reads_1[0] < reads_1[1]
    titles = [
        f'schedule="asap": D2 waits {waits[0]:g} ns excited, reads 1 with probability '
        f"{reads_1[0]:.3f}",
        f'schedule="alap", the default: D2 is excited right before its readout, reads 1 '
        f"with probability {reads_1[1]:.3f}",
    ]

    def figure(p):
        fig = draw_stack(timelines, titles, p, syncs="none", lane_in=LANE_IN)
        lane = _lane(timelines[0], "D2 drive")
        base, h = layout(timelines[0], lane_in=LANE_IN)[1][lane]
        start, end = flips[0].end_ns, probes[0].start_ns
        fig.axes[0].add_patch(
            Rectangle((start, base), end - start, h * 0.92, color=p.muted, alpha=0.13, lw=0)
        )
        fig.axes[0].text(
            (start + end) / 2,
            base + h * 0.42,
            f"D2 excited and idle, {end - start:g} ns",
            ha="center",
            va="center",
            fontsize=8,
            color=p.text,
        )
        return fig

    save_themed(
        figure,
        "scheduling_idle",
        title="A qudit excited early or late before its readout",
        desc=(
            "Two timelines of excite_and_hold on the drive lines of D1 and D2 and on D2's "
            f"readout line. In both, D1 plays two pi pulses with a wait of {hold_ns} ns between "
            f"them and D2 is read out from {probes[0].start_ns:g} ns. As early as possible, "
            "D2's pi pulse plays "
            f"from {flips[0].start_ns:g} ns and D2 waits {waits[0]:g} ns excited, shaded, "
            f"before its readout, which gives 1 with probability {reads_1[0]:.3f}. As late as "
            f"possible, the pulse plays from {flips[1].start_ns:g} ns, right before the "
            f"readout, which gives 1 with probability {reads_1[1]:.3f}."
        ),
        directory=HERE,
    )


def main() -> None:
    page = page_namespace()
    scheduling_policies(page)
    scheduling_idle(page)


if __name__ == "__main__":
    main()
