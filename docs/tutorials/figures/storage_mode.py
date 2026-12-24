# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "A Storage Mode and Its Ancilla" tutorial.

Usage: python docs/tutorials/figures/storage_mode.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the examples the page shows:

- ``storage_wigner.svg``, the Wigner function of the displaced mode;
- ``storage_counts.svg``, the photon numbers its readout finds;
- ``storage_loss.svg``, the photon number and amplitude of a coherent state
  losing photons, beside the closed forms;
- ``cat_photons.svg``, the photon numbers of the even cat, the odd cat and
  the coherent state, and how often the parity readout reads 1 on each;
- ``cat_wigner.svg``, the Wigner functions of the two cats;
- ``phase_change.svg``, the photons left after the tone is turned between
  two pushes.
"""

import math

import cudaq_pulse as pulse
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, end_label, page_namespace, plot_axes, save_themed
from first_pulse_program import wigner


def panels(p, count: int, height_in: float, sharey: bool = True):
    fig, axes = plt.subplots(1, count, figsize=(WIDTH_IN, height_in), sharey=sharey)
    for ax in axes:
        ax.spines["bottom"].set_color(p.rule)
    return fig, axes


def storage_wigner(page) -> None:
    rho = np.asarray(page["result"].density_matrix)
    beta = complex(page["amplitude"])
    x = np.linspace(-3.5, 3.5, 57)
    y = np.linspace(beta.imag - 3.5, beta.imag + 3.5, 57)
    values = wigner(rho, x, y)
    assert values.min() > -1e-6, "a coherent state's Wigner function is nowhere negative"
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
            f"<a> = {where}",
            (beta.real, beta.imag),
            xytext=(1.3, beta.imag - 2.6),
            fontsize=8,
            color=p.text,
            arrowprops=dict(arrowstyle="-", color=p.text, lw=0.7),
        )
        ax.set_aspect("equal")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_xlabel("Re α")
        ax.set_ylabel("Im α")
        return fig

    alt = (
        "The Wigner function of the storage mode after the displacing pulse, over the plane of "
        "the complex amplitude alpha: the vacuum's round peak moved to the mean amplitude "
        f"<a> = {where}, and nowhere negative, as a pure coherent state's is."
    )
    save_themed(figure, "storage_wigner", title="A displaced storage mode", desc=alt)


def storage_counts(page, shown: int = 13) -> None:
    probability = np.array([page["outcomes"].get(n, 0.0) for n in range(shown)])
    poisson = np.asarray(page["poisson"])[:shown]
    records = np.asarray(page["counted"].records)[:, 0].astype(int)
    found = np.bincount(records, minlength=shown)[:shown] / len(records)
    n = np.arange(shown)
    assert np.max(np.abs(probability - poisson)) < 1e-6

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.4)
        ax.bar(n, found, width=0.6, color=p.readout, alpha=0.85, lw=0, zorder=2)
        ax.plot(n, probability, "_", ms=14, mew=1.6, color=p.text, zorder=3)
        ax.plot(n, poisson, "o", ms=4.5, mfc="none", mec=p.q, mew=1.0, zorder=4)
        end_label(ax, n[3], found[3], "shots", p.readout, dx=-10, dy=6, ha="right")
        end_label(ax, n[5], probability[5], "outcome probability", p.text, dx=10)
        end_label(ax, n[7], poisson[7], "Poisson", p.q, dx=8, dy=4)
        ax.set_xticks(n)
        ax.set_xlim(-0.6, shown - 0.4)
        ax.set_xlabel("photons the readout found")
        ax.set_ylabel("probability")
        return fig

    alt = (
        f"The photon numbers the readout of the displaced mode finds, from 0 to {shown - 1}: the "
        "probability of each outcome, which equals the Poisson distribution of mean 4 to within "
        f"a millionth, and the fraction of {len(records)} shots that found each, scattered "
        "around it."
    )
    save_themed(
        figure, "storage_counts", title="Counting the photons of a coherent state", desc=alt
    )


def storage_loss(page) -> None:
    beta, t1_us, levels = page["BETA"], page["T1_US"], page["LEVELS"]
    number, lowering = page["number"], page["lowering"]
    start = page["coherent"](beta, levels)
    waits = np.linspace(0, 2000, 9)
    photons, amplitudes, purities = [], [], []
    for wait_ns in waits:
        rho = pulse.simulate(
            page["idle_mode"], page["storage"], float(wait_ns), initial_state=start, dt_ns=1.0
        ).density_matrix
        photons.append(np.real(np.trace(rho @ number)))
        amplitudes.append(np.real(np.trace(rho @ lowering)))
        purities.append(np.real(np.trace(rho @ rho)))
    fine = np.linspace(0, waits[-1], 200)
    t1_ns = 1000.0 * t1_us

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.6)
        for values, closed, color, word, dy in (
            (photons, beta**2 * np.exp(-fine / t1_ns), p.q, "<n>, e^(-t / T1)", -6),
            (amplitudes, beta * np.exp(-fine / (2 * t1_ns)), p.drive, "<a>, e^(-t / (2 T1))", 6),
        ):
            ax.plot(fine, closed, color=p.muted, lw=1.0, zorder=2)
            ax.plot(waits, values, "o", ms=4, color=color, mec="none", zorder=3)
            end_label(ax, waits[-1], values[-1], word, color, dx=6, dy=dy)
        ax.set_xlabel("idle time (ns)")
        ax.set_ylabel("mean value")
        ax.set_xlim(0, waits[-1] * 1.02)
        ax.set_ylim(0, beta**2 * 1.08)
        return fig

    alt = (
        f"A coherent state of {beta**2:g} photons on a storage mode with a T1 of {t1_us:g} "
        f"microsecond, idling from 0 to {waits[-1]:g} ns: the simulated mean photon number "
        f"falls from {photons[0]:.2f} to {photons[-1]:.2f} and the mean amplitude from "
        f"{amplitudes[0]:.2f} to {amplitudes[-1]:.2f}, each point on its closed form, the photon "
        f"number at the rate 1 / T1 and the amplitude at half of it; the purity stays at "
        f"{min(purities):.6f}."
    )
    save_themed(figure, "storage_loss", title="A coherent state losing photons", desc=alt)


def cat_photons(page, shown: int = 10) -> None:
    states, read_one = page["states"], page["read_one"]
    names = list(states)
    n = np.arange(shown)

    def figure(p):
        fig, axes = panels(p, len(names), 2.3)
        for ax, name in zip(axes, names, strict=True):
            weights = np.abs(states[name][:shown]) ** 2
            for parity, color, hatch in ((0, p.q, None), (1, p.readout, "////")):
                ax.bar(
                    n[parity::2],
                    weights[parity::2],
                    width=0.6,
                    color=color if hatch is None else "none",
                    edgecolor=color,
                    hatch=hatch,
                    lw=1.0,
                    zorder=2,
                )
            ax.set_title(f"{name}: reads 1 with {read_one[name]:.3f}", fontsize=8.5, color=p.text)
            ax.set_xticks(n[::2])
            ax.set_xlabel("photon number")
        axes[0].set_ylabel("population")
        axes[0].text(0.5, 0.85, "even: solid", fontsize=7.5, color=p.q, transform=axes[0].transAxes)
        axes[0].text(
            0.5, 0.75, "odd: hatched", fontsize=7.5, color=p.readout, transform=axes[0].transAxes
        )
        fig.tight_layout()
        return fig

    alt = (
        "The photon numbers of the three states given to the parity measurement, even numbers "
        "as solid bars and odd numbers hatched, with how often the ancilla reads 1 on each: "
        + "; ".join(f"the {name}, {read_one[name]:.3f}" for name in names)
        + ". The even cat holds only even numbers, the odd cat only odd ones, and the coherent "
        "state both, in near equal parts."
    )
    save_themed(
        figure, "cat_photons", title="The parity of two cats and a coherent state", desc=alt
    )


def cat_wigner(page) -> None:
    states = page["states"]
    names = ("even cat", "odd cat")
    x = np.linspace(-3.2, 3.2, 65)
    y = np.linspace(-2.4, 2.4, 49)
    # Exact symmetric ties decide whether contourpy closes a path, so round them away.
    values = {
        name: np.round(wigner(np.outer(states[name], states[name].conj()), x, y), 10)
        for name in names
    }
    # The two cats' extremes tie at 2/pi; the outermost level must not sit on that tie.
    top = 1.01 * max(float(np.abs(v).max()) for v in values.values())
    levels = np.linspace(-top, top, 13)
    origin = {name: v[len(y) // 2, len(x) // 2] for name, v in values.items()}

    def figure(p):
        fig, axes = panels(p, 2, 2.4)
        cmap = mcolors.LinearSegmentedColormap.from_list("w", [p.readout, p.surface, p.q])
        for ax, name in zip(axes, names, strict=True):
            ax.grid(False)
            ax.contourf(x, y, values[name], levels=levels, cmap=cmap)
            ax.contour(
                x,
                y,
                values[name],
                levels=levels,
                colors=p.text,
                linewidths=0.4,
                linestyles=["dashed" if v < 0 else "solid" for v in levels],
            )
            ax.set_aspect("equal")
            ax.set_title(name, fontsize=8.5, color=p.text)
            ax.set_xlabel("Re α")
        axes[0].set_ylabel("Im α")
        fig.tight_layout()
        return fig

    beta = page["BETA"]
    alt = (
        f"The Wigner functions of the even and odd cats of amplitude {beta:g} given as initial "
        f"states, over the plane of the complex amplitude alpha: each has two round peaks, at "
        f"alpha = {beta:g} and {-beta:g}, and between them fringes that swing negative, dashed "
        f"contours where they do. At the origin the even cat's is {origin['even cat']:.2f} and "
        f"the odd cat's {origin['odd cat']:.2f}: the sign of the parity."
    )
    save_themed(figure, "cat_wigner", title="The Wigner functions of two cats", desc=alt)


def phase_change(page) -> None:
    beta, kernel, storage = page["BETA"], page["there_and_back"], page["storage"]
    number = np.diag(np.arange(40, dtype=float))
    turns = np.linspace(0, 2 * math.pi, 13)
    photons = []
    for turn in turns:
        rho = pulse.simulate(kernel, storage, float(turn), levels={0: 40}).density_matrix
        photons.append(abs(np.real(np.trace(rho @ number))))
    fine = np.linspace(0, 2 * math.pi, 200)
    closed = (2 * beta * np.cos(fine / 2)) ** 2

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.4)
        ax.plot(fine, closed, color=p.muted, lw=1.0, zorder=2)
        ax.plot(turns, photons, "o", ms=4, color=p.q, mec="none", zorder=3)
        end_label(ax, turns[3], photons[3], "simulated", p.q, dx=8)
        end_label(ax, fine[150], closed[150], "(2 β cos(θ / 2))²", p.muted, dx=8, dy=6)
        ax.set_xticks([0, math.pi, 2 * math.pi], ["0", "π", "2π"])
        ax.set_xlabel("turn of the storage tone between the two pushes, θ (rad)")
        ax.set_ylabel("mean photon number")
        ax.set_xlim(0, 2 * math.pi)
        return fig

    alt = (
        "The mean photon number of the storage mode after two equal pushes with the tone turned "
        f"by an angle between them, from 0 to 2 pi: {photons[0]:.2f} photons with no turn, "
        f"{photons[6]:.2f} with a turn of pi, when the second push undoes the first, and every "
        "simulated point on the closed form (2 beta cos(theta / 2)) squared."
    )
    save_themed(figure, "phase_change", title="X as a turn of the storage tone", desc=alt)


def main() -> None:
    # The examples reuse names (storage, BETA, number, ...): each figure takes the page
    # as it stands after its own step.
    page = page_namespace("storage_mode.rst", stop_before="def displace_and_count")
    storage_wigner(page)
    page = page_namespace("storage_mode.rst", stop_before="lossy-storage-mode")
    storage_counts(page)
    page = page_namespace("storage_mode.rst", stop_before="transmon-and-mode")
    storage_loss(page)
    page = page_namespace("storage_mode.rst")
    cat_photons(page)
    cat_wigner(page)
    phase_change(page)


if __name__ == "__main__":
    main()
