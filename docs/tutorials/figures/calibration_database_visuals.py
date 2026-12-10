# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Keeping a Device's Gates in Its System File" tutorial.

Usage: python docs/tutorials/figures/calibration_database_visuals.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code and writes, each
with its ``-dark`` twin, next to this file:

- ``calibration_path-step01.svg`` to ``calibration_path-step04.svg``, the
  stills of the ``step-figure`` that takes the X gate from its kernel to the
  definition the system file keeps, to the shot's call of it, to where
  ``pulse.load`` places that call and the readout's after it;
- ``calibration_reshape.svg``: the page's shot loaded on the device with
  ``x`` and with ``x_longer`` in its place.

The kernel's signature, the definition's signature, drive and clock, the
shot's calls and values, and every start and length are read from what the
page made; the script checks that the definition's drive is the one the
loaded program places.
"""

import re
from dataclasses import replace

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
from _style import WIDTH_IN, page_namespace, save_themed
from _timeline import Timeline, draw_on, draw_stack, layout
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PAGE = "calibration_database.rst"
CODE_PT = 7.0


def _loaded(page, system):
    return pulse.load(
        page["SHOT"],
        entry="shot",
        qudits=[system.qudits[0]],
        schedule="asap",
        values=page["VALUES"],
    )


def _placed(program) -> list[tuple[str, int, int]]:
    return [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule]


def _labels(timeline: Timeline, names: dict[str, str]) -> dict:
    """A word above each pulse: the gate whose call placed it, by its kind."""
    return {(pl.lane, pl.start_ns): names[pl.kind] for pl in timeline.pulses}


def calibration_path(page) -> None:
    kernel, system, device = page["x"], page["system"], page["device"]
    text = system.mlir_definitions["x"]
    program = _loaded(page, device)
    placed = _placed(program)
    signature = re.search(r"func\.func @x\(([^)]*)\)", text)[1]
    types = [part.split(": ")[1] for part in signature.split(", ")]
    drive = re.search(r"pulse\.drive .*duration_cycles = (\d+) : i64, start_cycles = (\d+)", text)
    cycles, start = int(drive[1]), int(drive[2])
    period_fs = int(re.search(r"clock_period_fs = (\d+)", text)[1])
    clock_ghz = 1e6 / period_fs
    assert clock_ghz == device.clock_ghz
    assert placed[0] == ("drive", start, cycles), placed
    (_, ro_start, ro_cycles) = placed[1]
    calls = re.findall(r"pulse\.call (@\w+)\(", page["SHOT"])
    values = page["VALUES"]
    params = [
        f"{name}: {parameter.annotation.__name__}"
        for name, parameter in kernel.__signature__.parameters.items()
    ]
    amplitude, qudit = kernel.__signature__.parameters

    boxes = [
        ("the kernel", [
            "@pulse.kernel",
            f"def x({params[0]},",
            f"      {params[1]}):",
            f"  drive(get_drive_line({qudit}),",
            f"    square({cycles}, {amplitude}))",
        ]),
        ('its definition, "x"', [
            "func.func @x(",
            f"    {', '.join(types)})",
            f"drive: cycle {start},",
            f"    {cycles} cycles",
            f"clock: {clock_ghz:g} GHz",
        ]),
        ("the shot", [
            f"pulse.call {calls[0]}(%amp, ...)",
            f"pulse.call {calls[1]}(%ro, ...)",
            *(f"{name} = {value:g}" for name, value in values.items()),
        ]),
        ("pulse.load", [
            f"{calls[0]}, {calls[1]}: not in",
            "the module; run from",
            "mlir_definitions,",
            "each call placed",
            "asap",
        ]),
    ]  # fmt: skip
    timeline = Timeline.of(program)
    # The qudit as the lanes name it ("D1 drive").
    name = timeline.lanes[0].label.split()[0]
    lanes = layout(timeline, lane_in=0.42)
    words = _labels(timeline, {"drive": "x", "readout": "mz"})
    top, box_h = 3.45, 1.32
    height = top + 0.12
    # No character of these lines is wider than 0.6 of the font size.
    widths = [0.2 + 0.6 * CODE_PT / 72 * max(map(len, lines)) for _, lines in boxes]
    gap = (WIDTH_IN - 0.1 - sum(widths)) / (len(boxes) - 1)
    assert gap > 0.15, widths
    xs = [0.05 + sum(widths[:n]) + gap * n for n in range(len(boxes))]

    def figure(p, s: int):
        fig = plt.figure(figsize=(WIDTH_IN, height))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.axis("off")
        ax.set_xlim(0, WIDTH_IN)
        ax.set_ylim(0, height)
        y = top - box_h
        for n, ((title, lines), x, width) in enumerate(zip(boxes, xs, widths, strict=True)):
            on, seen = n == s, n <= s
            ax.add_patch(
                FancyBboxPatch((x, y), width, box_h, boxstyle="round,pad=0.02,rounding_size=0.05",
                               fc="none", ec=p.text if on else p.rule, lw=1.5 if on else 0.9)
            )  # fmt: skip
            ax.text(x + 0.08, top - 0.14, title, fontsize=8.5, va="center", color=p.text,
                    fontweight="bold" if on else "normal")  # fmt: skip
            for m, line in enumerate(lines):
                ax.text(x + 0.08, top - 0.38 - 0.19 * m, line, fontsize=CODE_PT, va="center",
                        color=p.text if seen else p.muted)  # fmt: skip
            if n:
                ax.add_patch(
                    FancyArrowPatch((x - gap + 0.02, y + box_h / 2), (x - 0.02, y + box_h / 2),
                                    arrowstyle="-|>,head_length=4,head_width=2.2", lw=1.0,
                                    shrinkA=0, shrinkB=0,
                                    color=p.drive if on else p.muted)
                )  # fmt: skip
        order, ys, total = lanes
        bottom = 0.36
        ax.text(0.05, bottom + total + 0.3, "the loaded program", fontsize=8.5, va="center",
                color=p.text if s == 3 else p.muted,
                fontweight="bold" if s == 3 else "normal")  # fmt: skip
        left = 1.25 / WIDTH_IN
        inset = fig.add_axes((left, bottom / height, 0.985 - left, (total + 0.12) / height))
        if s == 3:
            draw_on(inset, timeline, p, lanes=lanes, xlabel=True, pulse_labels=words)
        else:
            empty = replace(timeline, pulses=(), marks=(), syncs=(), waits=())
            end = max(pl.end_ns for pl in timeline.pulses) * 1.01
            draw_on(inset, empty, p, lanes=lanes, xlabel=True, xlim=(0, end))
        return fig

    said = [
        f"x is a kernel: {amplitude} is a float, a number the gate reads, and {qudit} a Qudit, "
        f"the qudit it acts on. It drives a square pulse of {cycles} cycles on the qudit's "
        "drive line.",
        "replace(mlir_definitions=...) compiles it on the quantum system to the definition "
        f'the system file keeps under "x": a function of {" and ".join(types)}, scheduled on '
        f"its own, its drive at cycle {start} for {cycles} cycles of the {clock_ghz:g} GHz "
        "program clock.",
        f"The shot holds no pulse of its own: it calls {calls[0]} and then {calls[1]} on "
        f"qudit 0, {name}, with the values "
        + " and ".join(f"{name} = {value:g}" for name, value in values.items())
        + ".",
        f"pulse.load runs each definition where the shot calls it: the drive of x at cycle "
        f"{start} for {cycles} cycles, then the readout of mz at cycle {ro_start} for "
        f"{ro_cycles} cycles, after the drive on {name}.",
    ]
    for s in range(len(boxes)):
        save_themed(
            lambda p, s=s: figure(p, s),
            f"calibration_path-step{s + 1:02d}",
            title=f"From a kernel to the loaded program, step {s + 1} of {len(boxes)}",
            desc=said[s],
        )


def calibration_reshape(page) -> None:
    device, longer = page["device"], page["longer"]
    first, second = _loaded(page, device), _loaded(page, longer)
    before, after = _placed(first), _placed(second)
    assert before[0][0] == after[0][0] == "drive" and before[0][2] < after[0][2]
    names = {"drive": "x", "readout": "mz"}
    timelines = [Timeline.of(first), Timeline.of(second)]
    titles = [
        f"x, a drive of {before[0][2]} cycles",
        f"x_longer in its place, a drive of {after[0][2]} cycles",
    ]
    save_themed(
        lambda p: draw_stack(timelines, titles, p, labels=[_labels(t, names) for t in timelines]),
        "calibration_reshape",
        title="The same shot on two versions of the X gate",
        desc=(
            f"The page's shot loaded on the device with x, a drive of {before[0][2]} cycles, "
            f"and with x_longer, a drive of {after[0][2]} cycles, in its place. The readout of "
            f"mz starts where the drive ends, at cycle {before[1][1]} and then at cycle "
            f"{after[1][1]}, for {after[1][2]} cycles both times. The shot is the same; the "
            "device's gate changed."
        ),
    )


def main() -> None:
    page = page_namespace(PAGE)
    calibration_path(page)
    calibration_reshape(page)


if __name__ == "__main__":
    main()
