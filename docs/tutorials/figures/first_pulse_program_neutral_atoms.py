# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the neutral-atom tab of "Your First Pulse Program".

Usage: python docs/tutorials/figures/first_pulse_program_neutral_atoms.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the tab's atom, its ``rabi`` kernel, the sweep and
the shots:

- ``atom_levels.svg``, the two levels the simulator keeps for the atom;
- ``atom_rabi_pulse.svg``, the kernel's laser pulse at amplitude 1;
- ``atom_rabi_levels.svg``, the population of each level after it;
- ``atom_rabi_sweep.svg``, the Rydberg population against the amplitude;
- ``atom_shots.svg``, what the shots read through the imaging's errors;
- ``atom_rabi_schedule.svg``, the schedule of one call.
"""

import cudaq_pulse as pulse
import numpy as np
from _style import end_label, page_namespace, plot_axes, save_themed
from _timeline import Timeline, draw

TARGET = "neutral-atoms"


def rabi_hz(page) -> float:
    scale = page["system"].physical_qudits[0].drive.amplitude_scale_rad_per_ns
    return scale / (2 * np.pi) * 1e9


def atom_levels(page) -> None:
    qudit = page["system"].physical_qudits[0]
    rate_mhz = rabi_hz(page) / 1e6

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.8, width_in=4.2)
        ax.axis("off")
        for level, (e, word) in enumerate(((0.0, "ground"), (1.0, "Rydberg"))):
            ax.plot([0, 1], [e, e], color=p.text, lw=1.8)
            ax.text(-0.08, e, f"level {level}: {word}", ha="right", va="center", fontsize=8.5)
        ax.annotate(
            "", (0.4, 1.0), (0.4, 0.0), arrowprops=dict(arrowstyle="<|-|>", color=p.drive, lw=1.1)
        )
        ax.text(
            0.45, 0.5, f"laser: {rate_mhz:g} MHz Rabi rate", va="center", fontsize=8, color=p.drive
        )
        ax.text(1.05, 1.0, f"T1 {qudit.t1_us:g} µs", va="center", fontsize=8, color=p.muted)
        ax.set_xlim(-0.9, 1.6)
        ax.set_ylim(-0.3, 1.3)
        return fig

    alt = (
        "The two levels the simulator keeps for the atom: the ground level 0 and the Rydberg "
        f"level 1, joined by the laser at a Rabi rate of {rate_mhz:g} MHz at amplitude 1; the "
        f"Rydberg level decays with a T1 of {qudit.t1_us:g} microseconds."
    )
    save_themed(figure, "atom_levels", title="The two levels of an atom", desc=alt)


def atom_rabi_pulse(page) -> None:
    timeline = Timeline.of(page["rabi"].lower(page["atom"], 1.0))
    drive = next(pl for pl in timeline.pulses if pl.kind == "drive")
    words = {(drive.lane, round(drive.start_ns, 3)): ("square, amplitude 1", "right")}

    def figure(p):
        return draw(
            timeline,
            p,
            pulse_labels=words,
            only={drive.lane},
            xlim=(-5, drive.end_ns * 2.4),
            lane_in=0.8,
        )

    alt = (
        "The laser pulse of the rabi kernel at amplitude 1: a square pulse "
        f"{drive.end_ns - drive.start_ns:g} ns long, at one height from its start to its end."
    )
    save_themed(figure, "atom_rabi_pulse", title="The kernel's laser pulse", desc=alt)


def atom_rabi_levels(page) -> None:
    levels = pulse.simulate(page["rabi"], page["atom"], 1.0).level_populations(page["atom"])

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.2)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=p.grid)
        y = -np.arange(len(levels))
        ax.hlines(y, 0, levels, color=p.grid, lw=2)
        ax.scatter(levels, y, color=[p.muted, p.drive], s=26, zorder=3, lw=0)
        for x, yy in zip(levels, y, strict=True):
            end_label(ax, x, yy, f"{x:.3f}", p.text, dx=6, fontsize=8)
        ax.set_xlim(0, 1.1)
        ax.set_yticks(y, ["level 0, ground", "level 1, Rydberg"])
        ax.set_xlabel("population after the pulse")
        return fig

    alt = (
        "The population of each level of the atom after the pulse at amplitude 1: "
        + "; ".join(f"level {k}, {x:.3f}" for k, x in enumerate(levels))
        + "."
    )
    save_themed(figure, "atom_rabi_levels", title="Where the atom ends", desc=alt)


def fit_rabi(amplitudes: np.ndarray, p1: np.ndarray) -> tuple[float, np.ndarray]:
    """The pi amplitude of ``B + A (1 - cos(pi a / a_pi)) / 2`` that fits *p1* best."""
    best = None
    for a_pi in np.arange(0.5, 1.5, 1e-4):
        basis = np.column_stack(
            [np.ones_like(amplitudes), (1 - np.cos(np.pi * amplitudes / a_pi)) / 2]
        )
        coef, residual, *_ = np.linalg.lstsq(basis, p1, rcond=None)
        if best is None or residual[0] < best[0]:
            best = (residual[0], a_pi, coef)
    _, a_pi, coef = best
    return float(a_pi), coef


def atom_rabi_sweep(page) -> None:
    amplitudes, p1 = np.asarray(page["amplitudes"]), np.asarray(page["populations"])
    a_pi, (b, a) = fit_rabi(amplitudes, p1)
    fine = np.linspace(amplitudes[0], amplitudes[-1], 400)
    model = b + a * (1 - np.cos(np.pi * fine / a_pi)) / 2

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.7)
        ax.plot(fine, model, color=p.muted, lw=1.0, zorder=2)
        ax.plot(amplitudes, p1, "o", ms=3.6, color=p.drive, mec="none", zorder=3)
        ax.axvline(a_pi, color=p.rule, lw=0.9, ls=(0, (1, 2)), zorder=1)
        ax.annotate(
            f"π pulse at {a_pi:.3f}",
            (a_pi, 1.02),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=8.5,
            va="top",
        )
        end_label(ax, amplitudes[-1], p1[-1], "simulated", p.drive, dy=8, ha="right", dx=-4)
        end_label(ax, fine[300], model[300], "cosine fit", p.muted, dx=8)
        ax.set_xlabel("laser amplitude")
        ax.set_ylabel("Rydberg population")
        ax.set_ylim(0, 1.04)
        ax.set_xlim(0, amplitudes[-1])
        ax.set_yticks([0, 0.5, 1])
        return fig

    alt = (
        "Simulated Rydberg population of the atom after the 250 ns laser pulse, for amplitudes "
        f"from 0 to {amplitudes[-1]:g}, with a cosine fit. The population rises from "
        f"{p1[0]:.2f} to {p1.max():.2f}; the fit puts the pi pulse at amplitude {a_pi:.3f}, and "
        f"the population falls back to {p1[-1]:.2f} at {amplitudes[-1]:g}, a full turn."
    )
    save_themed(figure, "atom_rabi_sweep", title="Rabi oscillation of one atom", desc=alt)


def atom_shots(page) -> None:
    outcomes = np.asarray(page["outcomes"])[:, 0]
    levels = pulse.simulate(page["rabi"], page["atom"], 1.0).level_populations(page["atom"])
    imaging = page["system"].physical_qudits[0].readout
    e10, e01 = imaging.error_1to0, imaging.error_0to1
    expected = levels[1] * (1 - e10) + levels[0] * e01
    found = outcomes.mean()

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.6)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=p.grid)
        names = ("Rydberg population", "expected through the errors", "shots that read 1")
        values = (levels[1], expected, found)
        colors = (p.drive, p.muted, p.readout)
        y = -np.arange(3.0)
        ax.barh(y, values, height=0.5, color=colors, alpha=0.85, lw=0)
        for x, yy in zip(values, y, strict=True):
            end_label(ax, x, yy, f"{x:.3f}", p.text, dx=5, fontsize=8)
        ax.set_yticks(y, names)
        ax.set_xlim(0.8, 0.96)
        ax.set_xlabel("fraction")
        return fig

    alt = (
        f"What {len(outcomes)} shots of the pi pulse read through the imaging's errors: the "
        f"Rydberg population is {levels[1]:.3f}; reporting a Rydberg atom as 0 with probability "
        f"{e10:g} and a ground atom as 1 with probability {e01:g}, the expected fraction that "
        f"reads 1 is {expected:.3f}, and the shots read 1 in {found:.3f} of cases."
    )
    save_themed(figure, "atom_shots", title="Imaging miscounts a few atoms", desc=alt)


def atom_rabi_schedule(page) -> None:
    timeline = Timeline.of(page["scheduled"])
    words = {(pl.lane, round(pl.start_ns, 3)): pl.kind for pl in timeline.pulses}
    drive = next(pl for pl in timeline.pulses if pl.kind == "drive")
    image = next(pl for pl in timeline.pulses if pl.kind == "readout")
    shown = drive.end_ns + 1500
    alt = (
        f"Timeline of one call of the rabi kernel on the atom: a {drive.end_ns - drive.start_ns:g}"
        f" ns square laser pulse on its drive line, then, where sync puts it, the image on its "
        f"readout line, shown for its first {shown - image.start_ns:g} ns of "
        f"{(image.end_ns - image.start_ns) / 1000:g} microseconds."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, xlim=(0, shown)),
        "atom_rabi_schedule",
        title="The schedule of one call on an atom",
        desc=alt,
    )


def main() -> None:
    page = page_namespace("first_pulse_program.rst", target=TARGET)
    atom_levels(page)
    atom_rabi_pulse(page)
    atom_rabi_levels(page)
    atom_rabi_sweep(page)
    atom_shots(page)
    atom_rabi_schedule(page)


if __name__ == "__main__":
    main()
