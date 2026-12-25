# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Keeping a Device's Gates in Its System File" tutorial.

Usage: python docs/tutorials/figures/calibration_database_visuals.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code and writes, each
with its ``-dark`` twin, next to this file:

- ``calibration_path-step01.svg`` to ``calibration_path-step04.svg``, the
  stills of the ``step-figure`` that takes the X gate from its kernel,
  ``square_x``, to the definition the system file keeps under ``x``, to the
  shot's call of it, to where ``pulse.compile`` places that call and the
  readout's after it;
- ``calibration_reshape.svg``: the page's shot compiled on the device with
  ``x`` and with ``x_longer`` in its place.

The kernel's signature, the definition's signature, drive and clock, the
shot's calls and values, and every start and length are read from what the
page made; the script checks that the definition's drive is the one the
compiled program places.
"""

import re
from dataclasses import replace

import matplotlib.pyplot as plt
from _style import WIDTH_IN, page_namespace, save_themed, tutorial_page
from _timeline import Timeline, draw_on, draw_stack, layout
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PAGE = "calibration_database.rst"
CODE_PT = 7.0


# The numbers the page gives the shot, after its qudit.
_VALUES = (0.25, 0.1)


def _compiled(page, system):
    return page["compiled"].lower(system.qudits[0], *_VALUES)


def _placed(program) -> list[tuple[str, int, int]]:
    return [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule]


def _labels(timeline: Timeline, names: dict[str, str]) -> dict:
    """A word above each pulse: the gate whose call placed it, by its kind."""
    return {(pl.lane, pl.start_ns): names[pl.kind] for pl in timeline.pulses}


def calibration_path(page) -> None:
    kernel, system, device = page["square_x"], page["system"], page["device"]
    text = system.mlir_definitions["x"]
    program = _compiled(page, device)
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
    shot = page["shot"]
    # The shot's calls of the gates, as the page writes them: x(q, amplitude=...).
    calls = re.findall(
        r"\n {7}(?:return )?(\w+)\((\w+), (\w+)=(\w+)\)", tutorial_page(PAGE).read_text()
    )
    floats = [n for n, p in shot.__signature__.parameters.items() if p.annotation is float]
    values = dict(zip(floats, _VALUES, strict=True))
    params = [
        f"{name}: {parameter.annotation.__name__}"
        for name, parameter in kernel.__signature__.parameters.items()
    ]
    amplitude, qudit = kernel.__signature__.parameters

    boxes = [
        ("the kernel", [
            "@pulse.kernel",
            f"def {kernel.__name__}({params[0]},",
            f"{' ' * (len(kernel.__name__) + 5)}{params[1]}):",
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
            f"{calls[0][0]}({calls[0][1]},",
            f"  {calls[0][2]}={calls[0][3]})",
            f"{calls[1][0]}({calls[1][1]},",
            f"  {calls[1][2]}={calls[1][3]})",
            f"lower({calls[0][1]}, {', '.join(f'{value:g}' for value in values.values())})",
        ]),
        ("pulse.compile", [
            f"{calls[0][0]}, {calls[1][0]}: run",
            "from the device's",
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
        ax.text(0.05, bottom + total + 0.3, "the compiled program", fontsize=8.5, va="center",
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
        f"{kernel.__name__} is a kernel: {amplitude} is a float, a number the gate reads, and "
        f"{qudit} a Qudit, "
        f"the qudit it acts on. It drives a square pulse of {cycles} cycles on the qudit's "
        "drive line.",
        "replace(mlir_definitions=...) compiles it on the quantum system to the definition "
        f'the system file keeps under "x": a function of {" and ".join(types)}, scheduled on '
        f"its own, its drive at cycle {start} for {cycles} cycles of the {clock_ghz:g} GHz "
        "program clock.",
        f"The shot is a kernel that holds no pulse of its own: it calls {calls[0][0]} and then "
        f"{calls[1][0]} on qudit 0, {name}, with the values "
        + " and ".join(f"{key} = {value:g}" for key, value in values.items())
        + ".",
        f"pulse.compile runs each definition where the shot calls it: the drive of x at cycle "
        f"{start} for {cycles} cycles, then the readout of mz at cycle {ro_start} for "
        f"{ro_cycles} cycles, after the drive on {name}.",
    ]
    for s in range(len(boxes)):
        save_themed(
            lambda p, s=s: figure(p, s),
            f"calibration_path-step{s + 1:02d}",
            title=f"From a kernel to the compiled program, step {s + 1} of {len(boxes)}",
            desc=said[s],
        )


def calibration_reshape(page) -> None:
    device, longer = page["device"], page["longer"]
    first, second = _compiled(page, device), _compiled(page, longer)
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
            f"The page's shot compiled on the device with x, a drive of {before[0][2]} cycles, "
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
