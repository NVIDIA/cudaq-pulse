# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Measure and React" tutorial.

Usage: python docs/tutorials/figures/measure_and_react.py

Needs matplotlib (the ``[viz]`` extra). Writes ``superposition_shots.svg``,
``reset_outcomes.svg``, ``reset_timeline.svg`` and ``reset_branches.svg``,
each with its ``-dark`` twin, next to this file, from the kernels the page
defines and simulates.
"""

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import end_label, page_namespace, plot_axes, save_themed
from _timeline import Timeline, draw


def reset_timeline(page) -> None:
    timeline = Timeline.of(page["active_reset"].lower(page["qubit"]))
    drives = [pl for pl in timeline.pulses if pl.kind == "drive"]
    readouts = [pl for pl in timeline.pulses if pl.kind == "readout"]
    words = {(pl.lane, round(pl.start_ns, 3)): "π/2" for pl in drives[:1]}
    words |= {(pl.lane, round(pl.start_ns, 3)): ("π if read 1", "right") for pl in drives[1:]}
    words |= {
        (pl.lane, round(pl.start_ns, 3)): w
        for pl, w in zip(readouts, ("measure", "check"), strict=True)
    }
    flip = drives[1]
    alt = (
        "Timeline of the active reset on D1's drive and readout lines. A pi/2 pulse, a "
        f"{readouts[0].end_ns - readouts[0].start_ns:g} ns readout, then a pi pulse from "
        f"{flip.start_ns:g} to {flip.end_ns:g} ns that plays only if the readout read 1, and a "
        f"second readout from {readouts[1].start_ns:g} ns that starts at the same time either way."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, syncs="none"),
        "reset_timeline",
        title="The schedule of the active reset",
        desc=alt,
    )


def reset_branches(
    page,
    kernel="active_reset",
    args=("qubit",),
    name="reset_branches",
    what="the active reset's",
    title="Every outcome the simulator follows",
    rest_apart: bool = False,
) -> None:
    result = pulse.simulate(page[kernel], *(page[a] for a in args), shots_count=1000, seed=7)
    first: dict[int, float] = {}
    both: dict[tuple[int, int], float] = {}
    for b in result.branches:
        first[b.levels[0]] = first.get(b.levels[0], 0.0) + b.probability
        both[b.levels] = both.get(b.levels, 0.0) + b.probability
    outcomes = sorted(first)
    leaves = sorted(both)

    def fmt(x: float) -> str:
        return f"{x:.3f}" if x >= 0.001 else f"{x:.0e}".replace("e-0", "e-")

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.5)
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
        for x, word in ((1.0, "first readout"), (2.0, "second readout")):
            ax.text(x, 0.75, word, ha="center", va="bottom", fontsize=8, color=p.muted)
        ax.set_xlim(-0.35, 2.75)
        ax.set_ylim(-len(leaves) + 0.4, 1.1)
        return fig

    def listed(chosen):
        return ", ".join(f"{leaf[0]} then {leaf[1]}: {fmt(both[leaf])}" for leaf in chosen)

    firsts = "; ".join(f"first read {a} with probability {fmt(first[a])}" for a in outcomes)
    alt = f"The branches of {what} simulation, by the outcome of each readout: {firsts}"
    if rest_apart:
        likely = [leaf for leaf in leaves if both[leaf] > 0.01]
        rest = [leaf for leaf in leaves if both[leaf] <= 0.01]
        alt += f". The likely branches: {listed(likely)}"
        alt += f"; the rest, {listed(rest)}." if rest else "."
    else:
        alt += f". Every likely branch reads 0 the second time; {listed(leaves)}."
    save_themed(figure, name, title=title, desc=alt)


def superposition_shots(
    page,
    kernel="measure_superposition",
    args=("qubit",),
    name="superposition_shots",
    title="A thousand shots of a π/2 pulse",
) -> None:
    result = pulse.simulate(page[kernel], *(page[a] for a in args), shots_count=1000, seed=7)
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
            color = p.readout if value else p.grid
            ax.add_patch(plt.Rectangle((x, y), 0.82, 0.82, color=color, lw=0))
        ax.set_xlim(-0.2, columns)
        ax.set_ylim(-rows + 0.8, 1.9)
        ax.text(0, 1.1, f"read 1: {ones} of {len(outcomes)}", color=p.readout, fontsize=8.5)
        ax.text(
            columns,
            1.1,
            "one square per shot, in order",
            color=p.muted,
            fontsize=8,
            ha="right",
        )
        return fig

    alt = (
        f"The {len(outcomes)} shots of {kernel}, one square per shot in the order "
        f"they were taken, {columns} to a row. {ones} read 1 and {len(outcomes) - ones} read 0, "
        "with no pattern in which do."
    )
    save_themed(figure, name, title=title, desc=alt)


def reset_outcomes(
    page,
    kernel="active_reset",
    args=("qubit",),
    name="reset_outcomes",
    names=("first readout", "second readout"),
    what="the active reset's",
    before="after the pi/2 pulse",
    title="Before and after the reset",
) -> None:
    result = pulse.simulate(page[kernel], *(page[a] for a in args), shots_count=1000, seed=7)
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
        ax.set_yticks(y, names)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("shots that read 1")
        return fig

    alt = (
        f"The share of {what} 1000 shots that read 1: {first:.3f} at the first "
        f"readout, {before}, and {second:.3f} at the second, after the conditional "
        "pi pulse."
    )
    save_themed(figure, name, title=title, desc=alt)


def parity_photons(page) -> None:
    levels = np.asarray(
        pulse.simulate(page["measure_parity"], page["storage"], page["ancilla"]).level_populations(
            page["storage"]
        )
    )
    shown = 10
    n = np.arange(shown)
    even = float(levels[0::2].sum())

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.3)
        for parity, color, hatch, word in ((0, p.q, None, "even"), (1, p.readout, "////", "odd")):
            ax.bar(
                n[parity::2],
                levels[parity:shown:2],
                width=0.6,
                color=color if hatch is None else "none",
                edgecolor=color,
                hatch=hatch,
                lw=1.0,
                zorder=2,
            )
            k = parity + 2
            end_label(ax, n[k], levels[k], word, color, dx=0, dy=8, ha="center", va="bottom")
        ax.set_xticks(n)
        ax.set_xlim(-0.6, shown - 0.4)
        ax.set_ylim(0, levels.max() * 1.35)
        ax.set_xlabel("photon number of the storage mode")
        ax.set_ylabel("population")
        ax.text(
            shown - 0.5,
            levels.max() * 1.25,
            f"even in all: {even:.3f}",
            ha="right",
            fontsize=8.5,
            color=p.q,
        )
        return fig

    mean = float(np.dot(np.arange(len(levels)), levels))
    alt = (
        f"The population of each photon number of the storage mode in measure_parity, from 0 to "
        f"{shown - 1}, even numbers as solid bars and odd numbers hatched. The coherent state of "
        f"{mean:.2f} photons on average is spread over both parities, {even:.3f} of it on even "
        "numbers, so the parity readout is close to a coin toss."
    )
    save_themed(figure, "parity_photons", title="The parities the readout tells apart", desc=alt)


def parity_reset_timeline(page) -> None:
    timeline = Timeline.of(page["parity_and_reset"].lower(page["storage"], page["ancilla"]))
    drives = sorted(
        (pl for pl in timeline.pulses if pl.kind == "drive"), key=lambda pl: pl.start_ns
    )
    readouts = [pl for pl in timeline.pulses if pl.kind == "readout"]
    push, *turns, flip = drives
    words = {(push.lane, round(push.start_ns, 3)): "push"}
    words |= {(pl.lane, round(pl.start_ns, 3)): "π/2" for pl in turns}
    words[(flip.lane, round(flip.start_ns, 3))] = ("π if read 1", "right")
    words |= {
        (pl.lane, round(pl.start_ns, 3)): w
        for pl, w in zip(readouts, ("parity", "check"), strict=True)
    }
    alt = (
        "Timeline of the parity measurement and reset on the storage mode's drive line and the "
        "ancilla's drive and readout lines. A push displaces the mode; the ancilla plays a pi/2 "
        f"pulse, waits {turns[1].start_ns - turns[0].end_ns:g} ns, plays a second pi/2 pulse and "
        f"is read out for {readouts[0].end_ns - readouts[0].start_ns:g} ns; then a pi pulse from "
        f"{flip.start_ns:g} to {flip.end_ns:g} ns plays only if that readout read 1, and a "
        f"second readout from {readouts[1].start_ns:g} ns starts at the same time either way."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, syncs="none"),
        "parity_reset_timeline",
        title="The schedule of the parity measurement and reset",
        desc=alt,
    )


def main() -> None:
    page = page_namespace("measure_and_react.rst")
    superposition_shots(page)
    reset_outcomes(page)
    reset_timeline(page)
    reset_branches(page)


def cat_qubits() -> None:
    page = page_namespace("measure_and_react.rst", target="cat-qubits")
    pair = ("storage", "ancilla")
    superposition_shots(
        page, "measure_parity", pair, "parity_shots", title="A thousand parity readouts"
    )
    parity_photons(page)
    reset_outcomes(
        page,
        "parity_and_reset",
        pair,
        "parity_reset_outcomes",
        names=("parity readout", "second readout"),
        what="the parity measurement and reset's",
        before="which reads the storage mode's parity",
        title="Before and after the ancilla's reset",
    )
    parity_reset_timeline(page)
    reset_branches(
        page,
        "parity_and_reset",
        pair,
        "parity_reset_branches",
        what="the parity measurement and reset's",
        title="Every outcome of the parity measurement and reset",
        rest_apart=True,
    )


if __name__ == "__main__":
    main()
    cat_qubits()
