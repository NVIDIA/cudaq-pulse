# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the neutral-atom tab of "Measure and React".

Usage: python docs/tutorials/figures/measure_and_react_neutral_atoms.py

Needs matplotlib (the ``[viz]`` extra). Writes ``atom_superposition_shots.svg``,
``atom_reset_outcomes.svg``, ``atom_reset_branches.svg`` and
``atom_reset_timeline.svg``, each with its ``-dark`` twin, next to this file,
from the kernels the tab defines and simulates.
"""

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import end_label, page_namespace, plot_axes, save_themed
from _timeline import Timeline, draw

PAGE, TARGET = "measure_and_react.rst", "neutral-atoms"


def atom_superposition_shots(page) -> None:
    result = pulse.simulate(page["measure_superposition"], page["qubit"], shots_count=1000, seed=7)
    outcomes = np.asarray(result.records)[:, 0]
    columns = 100
    rows = len(outcomes) // columns
    ones = int(outcomes.sum())

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.05)
        ax.axis("off")
        ax.set_aspect("equal")
        for k, value in enumerate(outcomes[: rows * columns]):
            x, y = k % columns, -(k // columns)
            ax.add_patch(
                plt.Rectangle((x, y), 0.82, 0.82, color=p.readout if value else p.grid, lw=0)
            )
        ax.set_xlim(-0.2, columns)
        ax.set_ylim(-rows + 0.8, 1.9)
        ax.text(0, 1.1, f"read 1: {ones} of {len(outcomes)}", color=p.readout, fontsize=8.5)
        ax.text(
            columns, 1.1, "one square per shot, in order", color=p.muted, fontsize=8, ha="right"
        )
        return fig

    alt = (
        f"The {len(outcomes)} shots of measure_superposition on the atom, one square per shot in "
        f"the order they were taken, {columns} to a row. {ones} read 1, the Rydberg level, and "
        f"{len(outcomes) - ones} read 0, with no pattern in which do."
    )
    save_themed(figure, "atom_superposition_shots", title="A thousand images of an atom", desc=alt)


def atom_reset_outcomes(page) -> None:
    result = pulse.simulate(page["active_reset"], page["qubit"], shots_count=1000, seed=7)
    first, second = np.asarray(result.records).mean(axis=0)

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.3)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=p.grid)
        y = np.array([0.0, -1.0])
        ax.barh(y, [first, second], height=0.45, color=p.readout, alpha=0.85, lw=0)
        for x, yy in zip((first, second), y, strict=True):
            end_label(ax, x, yy, f"{x:.3f}", p.text, dx=5, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_yticks(y, ("first image", "second image"))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("shots that read 1")
        return fig

    alt = (
        f"The share of the atom's active reset's 1000 shots that read 1: {first:.3f} at the "
        f"first image, after the pi/2 pulse, and {second:.3f} at the second, after the "
        "conditional pi pulse."
    )
    save_themed(figure, "atom_reset_outcomes", title="Before and after the atom's reset", desc=alt)


def atom_reset_branches(page) -> None:
    result = pulse.simulate(page["active_reset"], page["qubit"], shots_count=1000, seed=7)
    first: dict[int, float] = {}
    both: dict[tuple[int, int], float] = {}
    for b in result.branches:
        first[b.levels[0]] = first.get(b.levels[0], 0.0) + b.probability
        both[b.levels] = both.get(b.levels, 0.0) + b.probability
    outcomes, leaves = sorted(first), sorted(both)

    def fmt(x: float) -> str:
        return f"{x:.3f}" if x >= 0.001 else f"{x:.0e}".replace("e-0", "e-")

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.8)
        ax.axis("off")
        y_leaf = {leaf: -k for k, leaf in enumerate(leaves)}
        y_first = {a: np.mean([y_leaf[lf] for lf in leaves if lf[0] == a]) for a in outcomes}
        mid = np.mean(list(y_first.values()))

        def edge(x0, y0, x1, y1, prob):
            xs = np.linspace(0, 1, 40)
            ys = y0 + (y1 - y0) * (3 * xs**2 - 2 * xs**3)
            ax.plot(
                x0 + (x1 - x0) * xs,
                ys,
                color=p.readout,
                lw=0.6 + 7 * prob,
                alpha=0.35 + 0.65 * min(1.0, prob * 2),
                solid_capstyle="butt",
            )

        for a in outcomes:
            edge(0.0, mid, 1.0, y_first[a], first[a])
            ax.plot([1.0], [y_first[a]], "o", ms=3.5, color=p.readout, mec="none")
            ax.text(
                1.0,
                y_first[a] + 0.22,
                f"read {a}: {fmt(first[a])}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=p.text if first[a] > 0.01 else p.muted,
            )
        for leaf in leaves:
            edge(1.0, y_first[leaf[0]], 2.0, y_leaf[leaf], both[leaf])
            ax.text(
                2.06,
                y_leaf[leaf],
                f"then {leaf[1]}: {fmt(both[leaf])}",
                ha="left",
                va="center",
                fontsize=8.5,
                color=p.text if both[leaf] > 0.01 else p.muted,
            )
        ax.text(-0.04, mid, "start", ha="right", va="center", fontsize=8.5, color=p.muted)
        for x, word in ((1.0, "first image"), (2.0, "second image")):
            ax.text(x, 0.75, word, ha="center", va="bottom", fontsize=8, color=p.muted)
        ax.set_xlim(-0.35, 2.75)
        ax.set_ylim(-len(leaves) + 0.4, 1.1)
        return fig

    alt = (
        "The branches of the atom's active reset, by the outcome of each image: "
        + "; ".join(f"first read {a} with probability {fmt(first[a])}" for a in outcomes)
        + ". Then: "
        + ", ".join(f"{leaf[0]} then {leaf[1]}: {fmt(both[leaf])}" for leaf in leaves)
        + "."
    )
    save_themed(figure, "atom_reset_branches", title="Every outcome of the atom's reset", desc=alt)


def atom_reset_timeline(page) -> None:
    timeline = Timeline.of(page["active_reset"].lower(page["qubit"]))
    drives = sorted(
        (pl for pl in timeline.pulses if pl.kind == "drive"), key=lambda pl: pl.start_ns
    )
    readouts = [pl for pl in timeline.pulses if pl.kind == "readout"]
    words = {(drives[0].lane, round(drives[0].start_ns, 3)): "π/2"}
    words[(drives[1].lane, round(drives[1].start_ns, 3))] = ("π if read 1", "right")
    words |= {
        (pl.lane, round(pl.start_ns, 3)): w
        for pl, w in zip(readouts, ("image", "check"), strict=True)
    }
    flip = drives[1]
    alt = (
        "Timeline of the atom's active reset on its laser and readout lines. A pi/2 pulse, a "
        f"{(readouts[0].end_ns - readouts[0].start_ns) / 1000:g} microsecond image, then a pi "
        f"pulse from {flip.start_ns:g} to {flip.end_ns:g} ns that is driven only if the image "
        f"read 1, and a second image from {readouts[1].start_ns:g} ns that starts at the same "
        "time either way. The laser pulses are short beside the images."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, syncs="none"),
        "atom_reset_timeline",
        title="The schedule of the atom's active reset",
        desc=alt,
    )


def main() -> None:
    page = page_namespace(PAGE, target=TARGET)
    atom_superposition_shots(page)
    atom_reset_outcomes(page)
    atom_reset_branches(page)
    atom_reset_timeline(page)


if __name__ == "__main__":
    main()
