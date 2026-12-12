# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Your first pulse program" tutorial.

Usage: python docs/tutorials/figures/first_pulse_program.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the quantum system, the kernel, the sweep and the
shots the tutorial runs:

- ``qudit_levels.svg``, the three levels the simulator keeps for qudit 0;
- ``rabi_pulse.svg``, the kernel's drive pulse at amplitude 0.16;
- ``rabi_levels.svg``, the population of each level after it;
- ``rabi_sweep.svg``, ``rabi_shots.svg`` and ``rabi_schedule.svg``.

and, from the cat-qubit tab's storage mode and ``displace`` kernel:

- ``storage_levels.svg``, the lowest levels the simulator keeps for the mode;
- ``displace_pulse.svg``, the kernel's drive pulse at the tab's amplitude;
- ``displace_photons.svg``, the photon numbers of the mode after it;
- ``displace_wigner.svg``, the Wigner function after the same pulse with no readout;
- ``displace_sweep.svg``, ``displace_shots.svg`` and ``displace_schedule.svg``.
"""

import math

import cudaq_pulse as pulse
import matplotlib.colors as mcolors
import numpy as np
from _style import end_label, page_namespace, plot_axes, save_themed
from _timeline import Timeline, draw


def fit_rabi(amplitudes: np.ndarray, p1: np.ndarray) -> tuple[float, np.ndarray]:
    """The π amplitude of ``B + A (1 - cos(π a / a_π)) / 2`` that fits *p1* best."""
    best = None
    for a_pi in np.arange(0.05, 0.4, 1e-4):
        basis = np.column_stack(
            [np.ones_like(amplitudes), (1 - np.cos(np.pi * amplitudes / a_pi)) / 2]
        )
        coef, residual, *_ = np.linalg.lstsq(basis, p1, rcond=None)
        if best is None or residual[0] < best[0]:
            best = (residual[0], a_pi, coef)
    _, a_pi, coef = best
    return float(a_pi), coef


def qudit_levels(page) -> None:
    qudit = page["system"].physical_qudits[0]
    f01 = qudit.frequency_hz / 1e9
    f12 = f01 + qudit.anharmonicity_hz / 1e9

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.9, width_in=4.2)
        ax.axis("off")
        energies = [0.0, f01, f01 + f12]
        for level, e in enumerate(energies):
            color = p.muted if level == 2 else p.text
            ax.plot([0, 1], [e, e], color=color, lw=1.8)
            ax.text(-0.08, e, f"level {level}", ha="right", va="center", fontsize=8.5, color=color)
        for k, (lo, hi, word, color) in enumerate(
            (
                (energies[0], energies[1], f"0-1: {f01:.3f} GHz", p.drive),
                (energies[1], energies[2], f"1-2: {f12:.3f} GHz", p.muted),
            )
        ):
            x = 0.35 + 0.3 * k
            ax.annotate(
                "", (x, hi), (x, lo), arrowprops=dict(arrowstyle="<|-|>", color=color, lw=1.1)
            )
            ax.text(x + 0.05, (lo + hi) / 2, word, va="center", fontsize=8, color=color)
        ax.set_xlim(-0.55, 1.45)
        ax.set_ylim(-0.6, energies[-1] + 0.6)
        return fig

    alt = (
        f"The three lowest levels of qudit 0, the levels the simulator keeps: the 0-1 "
        f"transition at {f01:.3f} GHz, the one the drive is tuned to, and the 1-2 transition "
        f"at {f12:.3f} GHz, {abs(f01 - f12) * 1000:.0f} MHz lower."
    )
    save_themed(figure, "qudit_levels", title="The three levels of a transmon", desc=alt)


def rabi_pulse(page) -> None:
    timeline = Timeline.of(page["rabi"].lower(page["qubit"], 0.16))
    drive = next(pl for pl in timeline.pulses if pl.kind == "drive")
    words = {(drive.lane, round(drive.start_ns, 3)): ("Gaussian, amplitude 0.16", "right")}

    def figure(p):
        return draw(
            timeline,
            p,
            pulse_labels=words,
            only={drive.lane},
            xlim=(-2, drive.end_ns * 2.4),
            lane_in=0.8,
        )

    alt = (
        f"The drive pulse of the rabi kernel at amplitude 0.16: a Gaussian "
        f"{drive.end_ns - drive.start_ns:g} ns long, peaking in the middle and cut off at each end "
        "at about 14% of its peak."
    )
    save_themed(figure, "rabi_pulse", title="The kernel's drive pulse", desc=alt)


def rabi_levels(page) -> None:
    levels = pulse.simulate(page["rabi"], page["qubit"], 0.16).level_populations(page["qubit"])

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.5)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=p.grid)
        y = -np.arange(len(levels))
        colors = [p.muted, p.drive, p.readout]
        ax.hlines(y, 1e-4, levels, color=p.grid, lw=2)
        ax.scatter(levels, y, color=colors[: len(levels)], s=26, zorder=3, lw=0)
        for x, yy in zip(levels, y, strict=True):
            end_label(ax, x, yy, f"{x:.3f}", p.text, dx=6, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 3)
        ax.set_yticks(y, [f"level {k}" for k in range(len(levels))])
        ax.set_xlabel("population after the pulse")
        return fig

    alt = (
        "The population of each level of qudit 0 after the 0.16 pulse: "
        + "; ".join(f"level {k}, {x:.3f}" for k, x in enumerate(levels))
        + "."
    )
    save_themed(figure, "rabi_levels", title="Where the population ends", desc=alt)


def main() -> None:
    page = page_namespace("first_pulse_program.rst")
    qudit_levels(page)
    rabi_pulse(page)
    rabi_levels(page)
    rabi, q, amplitudes = page["rabi"], page["qubit"], page["amplitudes"]
    levels = np.array([pulse.simulate(rabi, q, a).level_populations(q) for a in amplitudes])
    a_pi, (b, a) = fit_rabi(amplitudes, levels[:, 1])
    fine = np.linspace(amplitudes[0], amplitudes[-1], 400)
    model = b + a * (1 - np.cos(np.pi * fine / a_pi)) / 2

    def sweep(p):
        fig, ax = plot_axes(p, height_in=2.7)
        ax.plot(fine, model, color=p.muted, lw=1.0, zorder=2)
        ax.plot(amplitudes, levels[:, 1], "o", ms=3.6, color=p.drive, mec="none", zorder=3)
        for x in (a_pi, 2 * a_pi):
            ax.axvline(x, color=p.rule, lw=0.9, ls=(0, (1, 2)), zorder=1)
        ax.annotate(
            f"π pulse at {a_pi:.3f}",
            (a_pi, 1.02),
            xytext=(5, 0),
            textcoords="offset points",
            color=p.text,
            fontsize=8.5,
            va="top",
        )
        ax.annotate(
            "full turn",
            (2 * a_pi, 1.02),
            xytext=(5, 0),
            textcoords="offset points",
            color=p.muted,
            fontsize=8.5,
            va="top",
        )
        end_label(ax, amplitudes[-1], levels[-1, 1], "simulated", p.drive, dy=7)
        end_label(ax, fine[-1], model[-1], "cosine fit", p.muted, dy=-7)
        ax.set_xlabel("drive amplitude")
        ax.set_ylabel("excited-state population")
        ax.set_ylim(0, 1.04)
        ax.set_xlim(0, amplitudes[-1])
        ax.set_yticks([0, 0.5, 1])
        return fig

    sweep_alt = (
        "Simulated excited-state population after the 32 ns Gaussian pulse, for drive "
        f"amplitudes from 0 to {amplitudes[-1]:g}, with a cosine fit. The population rises "
        f"from {levels[0, 1]:.2f} to {levels[:, 1].max():.2f}; the fit puts the pi pulse at "
        f"amplitude {a_pi:.3f}, and the population falls back near {2 * a_pi:.2f}, a full turn."
    )
    save_themed(sweep, "rabi_sweep", title="Rabi oscillation of qudit 0", desc=sweep_alt)

    shots(page, levels_at=pulse.simulate(rabi, q, 0.16).level_population(1))

    timeline = Timeline.of(rabi.lower(q, 0.16))
    words = {(pl.lane, round(pl.start_ns, 3)): pl.kind for pl in timeline.pulses}
    schedule_alt = (
        "Timeline of one call of the Rabi kernel on D1: a 32 ns Gaussian drive pulse, then, "
        "where sync puts it, a 300 ns square readout pulse on the readout line."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words),
        "rabi_schedule",
        title="The schedule of one Rabi call",
        desc=schedule_alt,
    )


def shots(page, levels_at: float) -> None:
    outcomes = np.asarray(page["outcomes"])[:, 0]
    n = np.arange(1, len(outcomes) + 1)
    running = np.cumsum(outcomes) / n
    # On a log axis, about 300 points spaced evenly in log(n) draw the same curve.
    keep = np.unique(np.geomspace(1, len(n), 300).astype(int)) - 1
    n, running = n[keep], running[keep]
    spread = 2 * np.sqrt(levels_at * (1 - levels_at) / n)

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.4)
        ax.fill_between(
            n,
            levels_at - spread,
            np.minimum(levels_at + spread, 1.0),
            color=p.muted,
            alpha=0.12,
            lw=0,
        )
        ax.axhline(levels_at, color=p.muted, lw=1.0, ls=(0, (1, 2)))
        ax.plot(n, running, color=p.drive, lw=1.4)
        end_label(
            ax,
            n[-1],
            running[-1],
            f"mean of shots {running[-1]:.3f}",
            p.drive,
            dy=-9,
            ha="right",
            dx=0,
        )
        end_label(
            ax, n[-1], levels_at, f"population {levels_at:.3f}", p.muted, dy=8, ha="right", dx=0
        )
        ax.set_xscale("log")
        ax.set_xlim(1, n[-1])
        ax.set_ylim(0.7, 1.02)
        ax.set_xlabel("shots")
        ax.set_ylabel("fraction that read 1")
        return fig

    alt = (
        f"The fraction of the first n of {len(outcomes)} sampled shots that read 1, against n on "
        f"a log scale. It wanders at first and settles at {running[-1]:.3f}, inside a band of two "
        f"standard errors around the excited-state population of {levels_at:.3f}, which narrows "
        "as the shots add up."
    )
    save_themed(figure, "rabi_shots", title="Shots converge on the population", desc=alt)


def storage_levels(page, shown: int = 5) -> None:
    qudit = page["system"].physical_qudits[0]
    energies = np.asarray(page["model"].energies_hz(qudit, shown)) / 1e9
    spacing = energies[1] - energies[0]
    assert np.allclose(np.diff(energies), spacing)
    kerr_khz = (energies[2] - 2 * energies[1]) * 1e6

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.4, width_in=4.2)
        ax.axis("off")
        for level, e in enumerate(energies):
            ax.plot([0, 1], [e, e], color=p.text, lw=1.8)
            ax.text(-0.08, e, f"level {level}", ha="right", va="center", fontsize=8.5, color=p.text)
        for k in range(shown - 1):
            x = 0.25 + 0.15 * k
            ax.annotate(
                "",
                (x, energies[k + 1]),
                (x, energies[k]),
                arrowprops=dict(arrowstyle="<|-|>", color=p.drive, lw=1.1),
            )
        ax.text(
            1.05,
            (energies[0] + energies[1]) / 2,
            f"each step: {spacing:.3f} GHz",
            va="center",
            fontsize=8,
            color=p.drive,
        )
        ax.text(
            0.5,
            energies[-1] + spacing * 0.45,
            f"... up to level {page['LEVELS'] - 1}",
            ha="center",
            fontsize=8,
            color=p.muted,
        )
        ax.set_xlim(-0.55, 1.75)
        ax.set_ylim(energies[0] - spacing * 0.4, energies[-1] + spacing * 0.9)
        return fig

    alt = (
        f"The {shown} lowest of the {page['LEVELS']} levels the simulator keeps for the storage "
        f"mode, nearly evenly spaced: every step is {spacing:.3f} GHz, the frequency the drive is "
        f"tuned to, less {abs(kerr_khz):.0f} kHz for each photon already there, so a drive moves "
        "population up and down the whole ladder."
    )
    save_themed(figure, "storage_levels", title="The levels of a storage mode", desc=alt)


def displace_pulse(page) -> None:
    amplitude = page["amplitude"]
    timeline = Timeline.of(page["displace"].lower(page["storage"], amplitude))
    drive = next(pl for pl in timeline.pulses if pl.kind == "drive")
    words = {
        (drive.lane, round(drive.start_ns, 3)): (f"square, amplitude {amplitude:.3f}", "right")
    }

    def figure(p):
        return draw(
            timeline,
            p,
            pulse_labels=words,
            only={drive.lane},
            xlim=(-2, drive.end_ns * 2.4),
            lane_in=0.8,
        )

    alt = (
        f"The drive pulse of the displace kernel at amplitude {amplitude:.3f}: a square pulse "
        f"{drive.end_ns - drive.start_ns:g} ns long, at one height from its start to its end."
    )
    save_themed(figure, "displace_pulse", title="The kernel's drive pulse", desc=alt)


def poisson(mean: float, count: int) -> np.ndarray:
    return np.array([math.exp(-mean) * mean**n / math.factorial(n) for n in range(count)])


def displace_photons(page, shown: int = 15) -> None:
    levels = np.asarray(page["result"].level_populations(page["storage"]))
    mean = float(np.dot(np.arange(len(levels)), levels))
    expected = poisson(mean, shown)
    n = np.arange(shown)
    peak = int(np.argmax(levels))
    peaks = " and ".join(str(k) for k in n if levels[k] > levels[peak] - 1e-3)

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.4)
        ax.bar(n, levels[:shown], width=0.6, color=p.q, alpha=0.85, lw=0, zorder=2)
        ax.plot(n, expected, "o", ms=4.5, mfc="none", mec=p.text, mew=1.0, zorder=3)
        end_label(ax, n[peak], levels[peak], "simulated", p.q, dx=-8, dy=6, ha="right")
        end_label(ax, n[peak + 2], expected[peak + 2], "Poisson, same mean", p.text, dx=8, dy=4)
        ax.set_xticks(n)
        ax.set_xlim(-0.6, shown - 0.4)
        ax.set_xlabel("photon number")
        ax.set_ylabel("population after the pulse")
        return fig

    gap = float(np.max(np.abs(levels[:shown] - expected)))
    below = f"{10.0 ** (np.floor(np.log10(gap)) + 1):.0e}".replace("e-0", "e-")
    alt = (
        f"The population of each photon number of the storage mode after the pulse, from 0 "
        f"to {shown - 1} photons, beside a Poisson distribution of the same mean, {mean:.3f} "
        f"photons. Both peak at {peaks} photons, at {levels[peak]:.3f}, and the two differ "
        f"by less than {below}."
    )
    save_themed(figure, "displace_photons", title="A coherent state's photon numbers", desc=alt)


def wigner(rho: np.ndarray, x: np.ndarray, y: np.ndarray, size: int = 120) -> np.ndarray:
    """The Wigner function of *rho* at alpha = x + iy, as (2/pi) Tr[D(-alpha) rho D(alpha) P]
    in a space of *size* levels, into which *rho* is padded so the displacements stay exact
    where *rho* has population."""
    padded = np.zeros((size, size), dtype=complex)
    padded[: len(rho), : len(rho)] = rho
    a = np.diag(np.sqrt(np.arange(1, size)), 1)
    # a^dagger - a is anti-Hermitian: diagonalise it once, then each displacement
    # D(r e^(i theta)) = R V e^(i r lambda) V^dagger R^dagger with R = e^(i theta n).
    lam, vec = np.linalg.eigh(1j * (a.T - a))
    parity = (-1.0) ** np.arange(size)
    n = np.arange(size)
    values = np.empty((len(y), len(x)))
    for i, yy in enumerate(y):
        for j, xx in enumerate(x):
            r, theta = abs(xx + 1j * yy), math.atan2(yy, xx)
            rot = np.exp(1j * theta * n)
            d = (rot[:, None] * vec) @ np.diag(np.exp(-1j * r * lam)) @ (vec.conj().T * rot.conj())
            shifted = d.conj().T @ padded @ d
            values[i, j] = 2 / math.pi * float(np.real(np.dot(parity, np.diag(shifted))))
    return values


def displace_wigner(page) -> None:
    rho = np.asarray(page["state"])
    a = np.diag(np.sqrt(np.arange(1, len(rho))), 1)
    beta = complex(np.trace(rho @ a))
    x = np.linspace(-3.5, 3.5, 57)
    y = np.linspace(beta.imag - 3.5, beta.imag + 3.5, 57)
    values = wigner(rho, x, y)
    # A coherent state's Wigner function is nowhere negative; the simulated state, with
    # the storage's self-Kerr and loss, may dip below zero by less than 1e-4 of the peak.
    dip = max(0.0, -float(values.min()) / float(values.max()))
    assert dip < 1e-4, dip
    peak = np.unravel_index(np.argmax(values), values.shape)
    where = f"{abs(beta.real):.2f}{beta.imag:+.2f}i"

    def figure(p):
        fig, ax = plot_axes(p, height_in=3.0, width_in=3.6)
        ax.grid(False)
        cmap = mcolors.LinearSegmentedColormap.from_list("w", [p.surface, p.q])
        levels = np.linspace(0, values.max(), 8)
        ax.contourf(x, y, values, levels=levels[1:], cmap=cmap, extend="max")
        ax.contour(x, y, values, levels=levels[1:], colors=p.q, linewidths=0.6)
        ax.axhline(0, color=p.rule, lw=0.8)
        ax.axvline(0, color=p.rule, lw=0.8)
        ax.plot([beta.real], [beta.imag], "+", color=p.text, ms=8, mew=1.2)
        ax.annotate(
            f"β = {where}",
            (beta.real, beta.imag),
            xytext=(1.3, beta.imag - 2.6),
            fontsize=8,
            color=p.text,
            arrowprops=dict(arrowstyle="-", color=p.text, lw=0.7),
        )
        ax.plot([0], [0], "o", ms=3, color=p.muted)
        ax.annotate(
            "vacuum", (0, 0), xytext=(6, 4), textcoords="offset points", fontsize=8, color=p.muted
        )
        ax.set_aspect("equal")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_xlabel("Re α")
        ax.set_ylabel("Im α")
        return fig

    alt = (
        "The Wigner function of the storage mode after the pulse with no readout, over the "
        "plane of the complex amplitude alpha: one round peak, the shape of the vacuum's, moved "
        f"from the origin to the state's mean amplitude, beta = {where}, and nowhere negative "
        f"but for a dip of {dip:.0e} of its peak. "
        f"Its highest point is at {abs(x[peak[1]]):.2f}{y[peak[0]]:+.2f}i."
    )
    save_themed(figure, "displace_wigner", title="The Wigner function of the mode", desc=alt)


def displace_sweep(page) -> None:
    amplitudes, photons = np.asarray(page["amplitudes"]), np.asarray(page["photons"])
    timeline = Timeline.of(page["scheduled"])
    drive = next(pl for pl in timeline.pulses if pl.kind == "drive")
    length_ns = drive.end_ns - drive.start_ns
    scale = page["system"].physical_qudits[0].drive.amplitude_scale_rad_per_ns
    fine = np.linspace(0, amplitudes[-1], 200)
    closed = (scale * fine * length_ns / 2) ** 2

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.7)
        ax.plot(fine, closed, color=p.muted, lw=1.0, zorder=2)
        ax.plot(amplitudes, photons, "o", ms=3.6, color=p.q, mec="none", zorder=3)
        end_label(ax, amplitudes[-1], photons[-1], "simulated", p.q, dx=-8, ha="right", dy=4)
        end_label(ax, fine[100], closed[100], "(A s T / 2)²", p.muted, dy=-9)
        ax.set_xlabel("drive amplitude")
        ax.set_ylabel("mean photon number")
        ax.set_xlim(0, amplitudes[-1] * 1.02)
        ax.set_ylim(0, photons.max() * 1.08)
        return fig

    alt = (
        f"The simulated mean photon number after the {length_ns:g} ns square pulse, for drive "
        f"amplitudes from 0 to {amplitudes[-1]:.3f}, with the closed form (A s T / 2) squared. It "
        f"grows from {photons[0]:.2f} to {photons[-1]:.2f} as the square of the amplitude, every "
        "simulated point on the curve, and has no maximum: a linear mode has no pi pulse."
    )
    save_themed(figure, "displace_sweep", title="Photons against drive amplitude", desc=alt)


def displace_shots(page) -> None:
    outcomes = np.asarray(page["outcomes"])[:, 0].astype(int)
    levels = np.asarray(page["result"].level_populations(page["storage"]))
    top = int(outcomes.max())
    n = np.arange(top + 1)
    found = np.bincount(outcomes, minlength=top + 1) / len(outcomes)
    exact = float(np.dot(np.arange(len(levels)), levels))

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.4)
        ax.bar(n, found, width=0.6, color=p.readout, alpha=0.85, lw=0, zorder=2)
        ax.plot(n, levels[: top + 1], "_", ms=14, mew=1.6, color=p.text, zorder=3)
        peak = int(np.argmax(found))
        end_label(ax, n[peak], found[peak], "shots", p.readout, dx=-8, dy=6, ha="right")
        end_label(ax, n[peak + 2], levels[peak + 2], "population", p.text, dx=10)
        ax.set_xticks(n)
        ax.set_xlim(-0.6, top + 0.6)
        ax.set_xlabel("photons found")
        ax.set_ylabel("fraction of the shots")
        return fig

    alt = (
        f"The photon numbers that {len(outcomes)} sampled shots found, as the fraction of the "
        f"shots at each number from 0 to {top}, beside the simulated population of each. The "
        f"shots scatter around the populations; their mean, {outcomes.mean():.2f} photons, is "
        f"near the simulated mean of {exact:.3f}."
    )
    save_themed(figure, "displace_shots", title="Shots sample the photon numbers", desc=alt)


def displace_schedule(page) -> None:
    timeline = Timeline.of(page["scheduled"])
    words = {(pl.lane, round(pl.start_ns, 3)): pl.kind for pl in timeline.pulses}
    drive = next(pl for pl in timeline.pulses if pl.kind == "drive")
    readout = next(pl for pl in timeline.pulses if pl.kind == "readout")
    alt = (
        f"Timeline of one call of the displace kernel on the storage mode: a "
        f"{drive.end_ns - drive.start_ns:g} ns square drive pulse, then, where sync puts it, a "
        f"{readout.end_ns - readout.start_ns:g} ns square readout pulse on the readout line."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words),
        "displace_schedule",
        title="The schedule of one displace call",
        desc=alt,
    )


def cat_qubits() -> None:
    page = page_namespace("first_pulse_program.rst", target="cat-qubits")
    storage_levels(page)
    displace_pulse(page)
    displace_photons(page)
    displace_wigner(page)
    displace_sweep(page)
    displace_shots(page)
    displace_schedule(page)


if __name__ == "__main__":
    main()
    cat_qubits()
