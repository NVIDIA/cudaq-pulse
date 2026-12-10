# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the neutral-atom tab of "Several Qubits".

Usage: python docs/tutorials/figures/several_qubits_neutral_atoms.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the tab's atoms, kernels and example:

- ``atom_register.svg``, its ``flip_all`` on three atoms;
- ``atom_sites.svg``, the three atoms at their sites, with their blockade radii;
- ``atom_alap_asap.svg``, its ``uneven`` kernel under both scheduling policies;
- ``atom_interaction.svg``, the interaction of two atoms against their distance;
- ``atom_blockade_distance.svg``, the pair after a collective pi pulse, against it;
- ``atom_global_laser.svg``, the schedule of the global laser on the pair;
- ``atom_collective_rabi.svg``, the blockaded pair's oscillation.
"""

import math

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import end_label, page_namespace, plot_axes, save_themed
from _timeline import Timeline, draw, draw_stack

PAGE, TARGET = "several_qubits.rst", "neutral-atoms"


def atom_register(page) -> None:
    timeline = Timeline.of(page["scheduled"])
    words = {(pl.lane, round(pl.start_ns, 3)): "π" for pl in timeline.pulses}
    lanes = [ln.label for ln in timeline.lanes]
    alt = (
        f"Timeline of flip_all on {len(lanes)} laser lines, "
        + ", ".join(lanes)
        + ". Each drives a square pi pulse, all from 0 to "
        f"{max(pl.end_ns for pl in timeline.pulses):g} ns."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, lane_in=0.36),
        "atom_register",
        title="Three atoms driven in parallel",
        desc=alt,
    )


def atom_sites(page) -> None:
    system = page["system"]
    scale = system.physical_qudits[0].drive.amplitude_scale_rad_per_ns
    rabi_hz = scale / (2 * math.pi) * 1e9
    radius = system.model.blockade_radius_um(rabi_hz)
    atoms = [(q.label, system.sites[q.site]) for q in system.physical_qudits.values()]
    gap = math.dist(atoms[0][1], atoms[1][1])

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.7)
        ax.grid(False)
        ax.set_yticks([])
        theta = np.linspace(0, 2 * math.pi, 200)
        for label, (x, y) in atoms:
            ax.plot(
                x + radius * np.cos(theta),
                y + radius * np.sin(theta),
                color=p.q,
                lw=0.9,
                ls=(0, (3, 2)),
            )
            ax.plot([x], [y], "o", ms=7, color=p.text)
            ax.annotate(
                label, (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5
            )
        x0, y0 = atoms[0][1]
        ax.annotate(
            "", (x0 + radius, y0), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=p.q, lw=0.9)
        )
        ax.annotate(
            f"blockade radius {radius:.1f} µm",
            (x0, y0 - radius),
            xytext=(0, -10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=p.q,
        )
        ax.set_aspect("equal")
        ax.set_xlim(atoms[0][1][0] - radius * 1.3, atoms[-1][1][0] + radius * 1.3)
        ax.set_ylim(-radius * 1.6, radius * 1.25)
        ax.set_xlabel("position (µm)")
        return fig

    alt = (
        f"The atoms {', '.join(a for a, _ in atoms)} at their sites, {gap:g} µm apart in a row, "
        f"each drawn with its blockade radius at the {rabi_hz / 1e6:g} MHz Rabi rate, "
        f"{radius:.1f} µm: no atom is inside another's radius."
    )
    save_themed(figure, "atom_sites", title="A register of atoms at their sites", desc=alt)


def atom_alap_asap(page) -> None:
    a, b = page["data"][0], page["data"][1]
    timelines = [
        Timeline.of(pulse.compile(page["uneven"], schedule=policy).lower(a, b))
        for policy in ("alap", "asap")
    ]
    lanes = [next(ln.key for ln in t.lanes if ln.label == "A2 drive") for t in timelines]
    moved = [
        next(pl for pl in t.pulses if pl.kind == "drive" and pl.lane == lane)
        for t, lane in zip(timelines, lanes, strict=True)
    ]
    readout = next(pl for pl in timelines[0].pulses if pl.kind == "readout")
    titles = [
        'schedule="alap", the default: as late as possible',
        'schedule="asap": as early as possible',
    ]
    alt = (
        "Two timelines of the uneven kernel on the atoms A1 and A2. A1 is driven with three pi "
        f"pulses and A2 with one, and both images start at {readout.start_ns:g} ns, cut at the "
        f"right edge. As late as possible, A2's pulse starts at {moved[0].start_ns:g} ns, right "
        f"before the images; as early as possible, at {moved[1].start_ns:g} ns, and A2 then "
        "waits in its Rydberg level until it is imaged."
    )
    # Back-to-back pulses on one line are drawn as one bar: name how many it holds.
    one = moved[0].end_ns - moved[0].start_ns

    def word(pl) -> str:
        count = round((pl.end_ns - pl.start_ns) / one)
        return "π" if count == 1 else f"{count} π pulses"

    labels = [
        {(pl.lane, round(pl.start_ns, 3)): word(pl) for pl in t.pulses if pl.kind == "drive"}
        for t in timelines
    ]
    save_themed(
        lambda p: draw_stack(
            timelines,
            titles,
            p,
            labels=labels,
            lane_in=0.34,
            syncs="none",
            xlim=(0, readout.start_ns + 600),
        ),
        "atom_alap_asap",
        title="One kernel on atoms under two scheduling policies",
        desc=alt,
    )


def atom_interaction(page) -> None:
    model, rabi = page["model"], page["RABI_HZ"]
    radius = model.blockade_radius_um(rabi)
    r = np.geomspace(3, 30, 200)
    v = np.array([model.interaction_hz(x) for x in r])
    marks = [(d, model.interaction_hz(d)) for d in (5.0, 20.0)]

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.5)
        ax.plot(r, v / 1e6, color=p.q, lw=1.4)
        ax.axhline(rabi / 1e6, color=p.drive, lw=1.0, ls=(0, (3, 2)))
        end_label(ax, r[-1], rabi / 1e6, "laser's Rabi rate", p.drive, dx=-4, dy=8, ha="right")
        ax.axvline(radius, color=p.rule, lw=0.9, ls=(0, (1, 2)))
        ax.annotate(
            f"blockade radius {radius:.2f} µm",
            (radius, v.max() / 1e6),
            xytext=(5, -4),
            textcoords="offset points",
            fontsize=8,
            va="top",
        )
        for d, value in marks:
            ax.plot([d], [value / 1e6], "o", ms=4.5, color=p.text)
            ax.annotate(
                f"{d:g} µm", (d, value / 1e6), xytext=(5, 4), textcoords="offset points", fontsize=8
            )
        ax.set_xscale("log")
        ax.set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
        ax.xaxis.set_minor_formatter(lambda v, _: "")
        ax.set_yscale("log")
        ax.set_xlabel("distance between the atoms (µm)")
        ax.set_ylabel("C6 / r^6 (MHz)")
        return fig

    alt = (
        "The interaction of two atoms in their Rydberg level against their distance, from 3 to "
        f"30 µm on log scales, falling as the sixth power of the distance, and the laser's Rabi "
        f"rate of {rabi / 1e6:g} MHz. They cross at the blockade radius, {radius:.2f} µm. At "
        + " and at ".join(
            f"{d:g} µm the interaction is {value / 1e6:.4f} MHz" for d, value in marks
        )
        + "."
    )
    save_themed(figure, "atom_interaction", title="The interaction against distance", desc=alt)


def atom_blockade_distance(page) -> None:
    model, rabi, pair, laser = page["model"], page["RABI_HZ"], page["pair"], page["global_laser"]
    duration = page["collective_pi_ns"]
    radius = model.blockade_radius_um(rabi)
    distances = np.arange(3.0, 20.01, 0.5)
    one, both = [], []
    for d in distances:
        system = pair(float(d))
        rho = pulse.simulate(laser, system.qudits[0:2], duration * pulse.ns).density_matrix
        populations = np.real(np.diag(rho))
        one.append(populations[1] + populations[2])
        both.append(populations[3])

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.6)
        ax.plot(distances, one, "o-", ms=3, lw=1.2, color=p.q)
        ax.plot(distances, both, "s--", ms=3, lw=1.2, color=p.readout)
        end_label(ax, distances[-1], one[-1], "one atom excited", p.q, dy=-8, ha="right", dx=-4)
        end_label(ax, distances[-1], both[-1], "both excited", p.readout, dy=8, ha="right", dx=-4)
        ax.axvline(radius, color=p.rule, lw=0.9, ls=(0, (1, 2)))
        ax.annotate(
            f"blockade radius {radius:.2f} µm",
            (radius, 1.02),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=8,
            va="top",
        )
        ax.set_xlabel("distance between the atoms (µm)")
        ax.set_ylabel("population")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(distances[0], distances[-1])
        return fig

    deep = distances <= 0.75 * radius
    alt = (
        f"The pair of atoms after a collective pi pulse of {duration} ns from both in the ground "
        f"level, against their distance from {distances[0]:g} to {distances[-1]:g} µm: the "
        "population with one atom excited (circles, solid) and with both (squares, dashed). "
        f"Well inside the blockade radius of {radius:.2f} µm, up to {distances[deep][-1]:g} µm, "
        f"one atom is excited with at least {min(np.array(one)[deep]):.3f} and both with at most "
        f"{max(np.array(both)[deep]):.3f}"
        f"; at {distances[-1]:g} µm, {one[-1]:.3f} and {both[-1]:.3f}."
    )
    save_themed(figure, "atom_blockade_distance", title="The blockade against distance", desc=alt)


def atom_global_laser(page) -> None:
    system = page["pair"](5.0)
    timeline = Timeline.of(
        page["global_laser"].lower(system.qudits[0:2], page["collective_pi_ns"] * pulse.ns)
    )
    words = {(pl.lane, round(pl.start_ns, 3)): "global laser" for pl in timeline.pulses}
    pl = timeline.pulses[0]
    alt = (
        f"Timeline of the laser kernel on the pair of atoms: one square pulse from {pl.start_ns:g} "
        f"to {pl.end_ns:g} ns on the one drive line that reaches both atoms."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, lane_in=0.5),
        "atom_global_laser",
        title="One laser line for two atoms",
        desc=alt,
    )


def atom_collective_rabi(page) -> None:
    durations, one = np.asarray(page["durations"]), np.asarray(page["one"])
    scale, ratio = page["SCALE"], page["ratio"]
    fine = np.linspace(0, durations[-1], 400)

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.6)
        ax.plot(fine, np.sin(ratio * scale * fine / 2) ** 2, color=p.muted, lw=1.0)
        ax.plot(fine, np.sin(scale * fine / 2) ** 2, color=p.rule, lw=1.0, ls=(0, (3, 2)))
        ax.plot(durations, one, "o", ms=3, color=p.q, mec="none", zorder=3)
        end_label(
            ax,
            fine[118],
            np.sin(ratio * scale * fine[118] / 2) ** 2,
            f"fit, {ratio:.4f} × one atom's rate",
            p.muted,
            dx=12,
            dy=-6,
        )
        end_label(
            ax,
            fine[-1],
            np.sin(scale * fine[-1] / 2) ** 2,
            "one atom alone",
            p.muted,
            dx=-4,
            dy=-8,
            ha="right",
        )
        ax.set_xlabel("laser duration (ns)")
        ax.set_ylabel("one atom excited")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, durations[-1])
        return fig

    alt = (
        "The population of the blockaded pair with one atom excited, at 5 µm, against the "
        f"laser's duration from {durations[0]:g} to {durations[-1]:g} ns, simulated, with the "
        f"fitted oscillation at {ratio:.4f} times one atom's rate, close to the square root of "
        "2, and, dashed, one atom's own oscillation for comparison: the pair turns faster."
    )
    save_themed(figure, "atom_collective_rabi", title="A blockaded pair turns faster", desc=alt)


def main() -> None:
    register = page_namespace(PAGE, stop_before="def pair(", target=TARGET)
    atom_register(register)
    atom_sites(register)
    atom_alap_asap(register)
    page = page_namespace(PAGE, target=TARGET)
    atom_interaction(page)
    atom_blockade_distance(page)
    atom_global_laser(page)
    atom_collective_rabi(page)
    plt.close("all")


if __name__ == "__main__":
    main()
