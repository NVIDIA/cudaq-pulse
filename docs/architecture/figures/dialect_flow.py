# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the dialect figure of the architecture pages.

Usage: python docs/architecture/figures/dialect_flow.py

Needs matplotlib (the ``[viz]`` extra). Writes ``dialect_flow-step01.svg`` to
``dialect_flow-step06.svg``, each with its ``-dark`` twin, next to this file:
the stills of the ``step-figure`` of ``dialects.rst`` that builds up the forms
a program takes, each named by its dialect, and the passes between them, one
stage at a time. Each still shows the stages before it muted and its own in
full. The script reads the name of each dialect it draws from its ODS
definition, and checks that each pass it names is on the passes page and each
function on the calibration database page, so the figure names what the
compiler has.
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "tutorials" / "figures"))
from _style import WIDTH_IN, save_themed  # noqa: E402

DIALECTS = ROOT / "core" / "mlir" / "include" / "cudaq-pulse" / "Dialect"
PASSES = HERE.parent / "mlir_passes.rst"
CALIBRATIONS = HERE.parent / "calibration_database.rst"
HEIGHT_IN = 5.4
BOX_H = 0.42


@dataclass(frozen=True)
class Box:
    """A form of the program: its words, where it stands, its role's color."""

    words: str
    x: float
    y: float
    width: float
    role: str
    dashed: bool = False


@dataclass(frozen=True)
class Arrow:
    """A step from one form to the next, named by its pass or function."""

    start: tuple[float, float]
    end: tuple[float, float]
    words: str
    side: str
    role: str
    # How far above the arrow's middle its words stand, for a slanted arrow.
    rise: float = 0.0


def dialect_names() -> dict[str, str]:
    """The name of each dialect, by the folder of its ODS definition."""
    names = {}
    for file in sorted(DIALECTS.rglob("*.td")):
        m = re.search(r'Dialect \{\s*let name = "(\w+)";', file.read_text())
        if m:
            names[file.parent.name] = m.group(1)
    return names


def stages() -> list[tuple[str, list[Box], list[Arrow], str]]:
    """(title, boxes, arrows, description) of each stage, in order."""
    name = dialect_names()
    pulse, classical, simulation = name["Pulse"], name["Classical"], name["Simulation"]
    qop, cudm = name["QOp"], name["CuDensityMat"]
    passes = PASSES.read_text()
    calibrations = CALIBRATIONS.read_text()
    named = [
        "pulse-schedule-asap",
        "pulse-expand-calls",
        "pulse-to-qop",
        "qop-to-cudm",
        "cudm-to-llvm",
    ]
    documented = [p for p in named if f"``{p}``" in passes or re.search(rf"(?m)^{p}\b", passes)]
    assert documented == named, set(named) - set(documented)
    assert "pulse::makeCallee" in calibrations and "pulse.load" in calibrations

    middle, left, right = 3.6, 1.55, 5.65
    wide = 2.9
    kernel = Box("@pulse.kernel function", 0.35, 4.85, 2.5, "drive")
    system = Box("system file: calibrations", 4.35, 4.85, 2.5, "readout")
    unscheduled = Box(f"{pulse}, unscheduled", middle - wide / 2, 3.75, wide, "drive")
    beside = Box(classical, 0.1, 3.75, 1.35, "classical")
    statements = Box(simulation, 5.75, 3.75, 1.35, "q", dashed=True)
    scheduled = Box(f"{pulse}, scheduled: timed or placed", middle - 1.65, 2.65, 3.3, "drive")
    written = Box(f"{pulse} and {classical}, calls written out", left - 1.45, 1.4, 2.9, "drive")
    backend = Box("a controller backend", left - 1.1, 0.3, 2.2, "drive")
    lindblad = Box(qop, right - 0.8, 1.7, 1.6, "q", dashed=True)
    calls = Box(cudm, right - 0.8, 0.95, 1.6, "q", dashed=True)
    llvm = Box("llvm", right - 0.8, 0.2, 1.6, "q", dashed=True)

    def down(a: Box, b: Box, words: str, side: str, role: str, rise: float = 0.0) -> Arrow:
        start = (a.x + a.width / 2, a.y - 0.01)
        end = (b.x + b.width / 2, b.y + BOX_H + 0.01)
        return Arrow(start, end, words, side, role, rise)

    return [
        (
            "The kernel becomes the pulse dialect",
            [kernel, unscheduled, beside, statements],
            [down(kernel, unscheduled, "pulse.compile", "left", "drive")],
            f"Step 1 of 6. pulse.compile traces the @pulse.kernel function and builds the "
            f"{pulse} dialect, unscheduled: qudits, lines, tones, waveforms, readouts and "
            f"waits. Beside it, the {classical} dialect holds the classical functions the "
            f"program calls while it runs, and the {simulation} dialect its expectation "
            "statements, which only a simulation answers.",
        ),
        (
            "The calibration definitions join it",
            [system],
            [down(system, unscheduled, "pulse.load, pulse::makeCallee", "right", "readout")],
            "Step 2 of 6. The system file's calibrations block holds each gate as a "
            f"{pulse} function of its qudits. pulse.load makes the function a pulse.call "
            "runs of each one a program calls by name, with pulse::makeCallee: a function "
            "of lines and tones, scheduled on its own.",
        ),
        (
            "The passes schedule it",
            [scheduled],
            [down(unscheduled, scheduled, "passes=, then pulse-schedule-*", "left", "drive")],
            f"Step 3 of 6. The passes of passes= rewrite the {pulse} dialect, and a schedule "
            "pass, pulse-schedule-asap, -alap or -rcp, writes each timed operation's start "
            "and length and marks each function timed, or placed when a line delay moved "
            "an operation. Calls are placed by their callees' own schedules.",
        ),
        (
            "To control electronics",
            [written, backend],
            [
                down(scheduled, written, "pulse-expand-calls", "left", "drive"),
                down(written, backend, "the controller export", "left", "drive"),
            ],
            "Step 4 of 6. To control electronics: pulse-expand-calls writes each call out at "
            f"its start, and the controller export hands the {pulse} and {classical} "
            "operations to a controller backend.",
        ),
        (
            "To a simulator",
            [lindblad],
            [down(scheduled, lindblad, "pulse-to-qop", "right", "q", rise=0.16)],
            f"Step 5 of 6. To a simulator: pulse-to-qop lowers the scheduled program to the "
            f"{qop} dialect, one Lindbladian of its drives, couplings and decay, evolved by "
            "qop.evolve.",
        ),
        (
            "On to the GPU",
            [calls, llvm],
            [
                down(lindblad, calls, "qop-to-cudm", "right", "q"),
                down(calls, llvm, "cudm-to-llvm", "right", "q"),
            ],
            f"Step 6 of 6, the whole path, the steps before it muted. A @pulse.kernel "
            f"function becomes the {pulse} dialect, unscheduled, through pulse.compile, with "
            f"the {classical} and {simulation} dialects beside it; the system file's "
            "calibrations join it through pulse.load and pulse::makeCallee; passes= and "
            "pulse-schedule-* make it scheduled, timed or placed. From there "
            "pulse-expand-calls and the controller export lead to a controller backend, and "
            f"pulse-to-qop leads to {qop}. Now qop-to-cudm writes the {cudm} calls that build "
            "the operator and evolve the state, and cudm-to-llvm lowers them to the llvm "
            "dialect, calls into the cuDensityMat runtime that the JIT links.",
        ),
    ]


def draw(p, shown: list[tuple[list[Box], list[Arrow]]], current: int):
    fig, ax = plt.subplots(figsize=(WIDTH_IN, HEIGHT_IN))
    ax.axis("off")
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    for k, (boxes, arrows) in enumerate(shown):
        now = k == current
        for box in boxes:
            color = getattr(p, box.role) if now else p.rule
            ax.add_patch(
                FancyBboxPatch(
                    (box.x, box.y),
                    box.width,
                    BOX_H,
                    boxstyle="round,pad=0.0,rounding_size=0.06",
                    fc="none",
                    ec=color,
                    lw=1.6 if now else 1.0,
                    ls=(0, (4, 2)) if box.dashed else "solid",
                )
            )
            ax.text(
                box.x + box.width / 2,
                box.y + BOX_H / 2,
                box.words,
                ha="center",
                va="center",
                fontsize=8.5,
                color=p.text if now else p.muted,
                weight="bold" if now else "normal",
            )
        for arrow in arrows:
            color = getattr(p, arrow.role) if now else p.rule
            ax.annotate(
                "",
                arrow.end,
                arrow.start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2 if now else 0.9),
            )
            x = (arrow.start[0] + arrow.end[0]) / 2
            y = (arrow.start[1] + arrow.end[1]) / 2 + arrow.rise
            dx = -0.1 if arrow.side == "left" else 0.1
            ax.text(
                x + dx,
                y,
                arrow.words,
                ha="right" if arrow.side == "left" else "left",
                va="center",
                fontsize=8,
                color=p.text if now else p.muted,
            )
    return fig


def main() -> None:
    found = stages()
    for k, (title, _, _, desc) in enumerate(found):
        shown = [(boxes, arrows) for _, boxes, arrows, _ in found[: k + 1]]
        save_themed(
            lambda p, shown=shown, k=k: draw(p, shown, k),
            f"dialect_flow-step{k + 1:02d}",
            title=f"The dialects and passes, step {k + 1} of {len(found)}: {title}",
            desc=desc,
            directory=HERE,
        )


if __name__ == "__main__":
    main()
