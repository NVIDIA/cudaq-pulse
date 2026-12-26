# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Coherence: T1, Ramsey and Echo" tutorial that show
the qubit's levels and Bloch vector, beside the schedules and sweeps of
``coherence.py``.

Usage: python docs/tutorials/figures/coherence_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the kernels the page defines:

- ``t1_levels.svg``, the populations of D1's three levels after each wait of
  the T1 sweep;
- ``echo_detunings.svg``, what ``detuned`` reads after 2 µs at each detuning
  from 0 to 1 MHz, without and with the π pulse;
- ``echo_refocus-step01.svg`` to ``echo_refocus-step10.svg``, the stills of
  the ``step-figure`` that follows the Bloch vector of each detuning of the
  page's table through the wait;
- ``echo_contrast.svg``, the echo's contrast against the wait for the three
  settings the page fits.

The simulator reports the state in the qudit's own reference, in which a
detuned tone leaves the state still between pulses while the tone's phase
advances at ``2 pi detuning t`` (docs/user_guide/conventions.rst). The
stills turn each Bloch vector by that phase, so they show it as the drive's
tone sees it. The script checks the picture against the page: the vector at
the end of the wait, turned by the last π/2 pulse, gives the excited
population the page prints.
"""

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, end_label, page_namespace, plot_axes, save_themed
from _timeline import Timeline
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

# The detunings of the page's table, in Hz, and its wait.
DETUNINGS = (0.0, 100e3, 250e3, 400e3, 1e6)
TAU_NS = 2000.0
# How far into the wait each still is, in ns; the π pulse falls between the
# fifth and the sixth.
INTO_WAIT = (0.0, 250.0, 500.0, 750.0, 1000.0, 1000.0, 1250.0, 1500.0, 1750.0, 2000.0)
AFTER_PI = 5


def bloch(rho) -> np.ndarray:
    """The Bloch vector of levels 0 and 1 of the one-qudit state *rho*."""
    r = np.asarray(rho)[:2, :2]
    return np.array([2 * r[0, 1].real, -2 * r[0, 1].imag, (r[0, 0] - r[1, 1]).real])


def against_tone(vector: np.ndarray, detuning_hz: float, t_ns: float) -> np.ndarray:
    """*vector* turned by the phase a tone *detuning_hz* above the qudit has
    gathered by *t_ns*."""
    theta = 2 * np.pi * detuning_hz * t_ns * 1e-9
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]])


def drives(lowered) -> list:
    timeline = Timeline.of(lowered)
    return sorted((p for p in timeline.pulses if p.kind == "drive"), key=lambda p: p.start_ns)


def _log_ticks(ax, ticks) -> None:
    """A log axis labelled at *ticks*, written as plain numbers."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def t1_levels(page) -> None:
    q = page["qubit"]
    waits = np.linspace(0, 60_000, 25)
    results = [pulse.simulate(page["t1"], q, w) for w in waits]
    levels = np.array([[r.level_population(k) for k in range(3)] for r in results])
    at = int(np.argmin(abs(waits - 20_000)))
    leaked = pulse.simulate(page["t1"], q, 20_000.0).level_population(2)
    assert abs(leaked - levels[at, 2]) < 1e-9
    peak = int(np.argmax(levels[:, 2]))
    # The page's caption says level 2 peaks at 20 µs.
    assert peak == at, waits[peak]

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.7)
        styles = ((p.q, (0, (4, 2))), (p.drive, "-"), (p.muted, (0, (1, 1.6))))
        for k, (color, ls) in enumerate(styles):
            ax.plot(waits / 1e3, levels[:, k], color=color, ls=ls, lw=1.5)
        ax.plot(waits[at] / 1e3, leaked, "o", color=p.muted, ms=4, mec="none")
        _log_ticks(ax, (0.001, 0.01, 0.1, 1))
        ax.set_ylim(1e-3, 1.5)
        ax.set_xlim(0, waits[-1] / 1e3)
        end_label(ax, waits[-1] / 1e3, levels[-1, 0], "level 0", p.q, dx=4)
        end_label(ax, waits[-1] / 1e3, levels[-1, 1], "level 1", p.drive, dx=4)
        end_label(ax, waits[-1] / 1e3, levels[-1, 2], "level 2", p.muted, dx=4)
        end_label(ax, waits[at] / 1e3, leaked, f"{leaked:.3f} after 20 µs", p.muted, dy=-11, dx=2)
        ax.set_xlabel("wait (µs)")
        ax.set_ylabel("population")
        return fig

    alt = (
        f"Populations of D1's three levels after the T1 sweep's waits from 0 to "
        f"{waits[-1] / 1000:g} microseconds, on a log scale. Level 1 falls from "
        f"{levels[0, 1]:.2f} to {levels[-1, 1]:.3f} and level 0 rises from {levels[0, 0]:.3f} to "
        f"{levels[-1, 0]:.3f}. Level 2 rises from {levels[0, 2]:.4f} to {levels[peak, 2]:.3f} at "
        f"{waits[peak] / 1000:g} microseconds and comes back down to {levels[-1, 2]:.3f}; the "
        f"point marks the {leaked:.3f} the page prints after 20 microseconds."
    )
    save_themed(
        figure, "t1_levels", title="Populations of D1's levels during the T1 sweep", desc=alt
    )


def _listed(detunings) -> str:
    """The detunings in kHz, as a list in words: "0, 100 and 250"."""
    words = [f"{d / 1e3:g}" for d in detunings]
    return ", ".join(words[:-1]) + f" and {words[-1]}"


def echo_detunings(page) -> None:
    q, detuned = page["qubit"], page["detuned"]
    sweep = np.linspace(0, 1e6, 101)

    def run(detunings, refocus):
        return np.array(
            [
                pulse.simulate(detuned, q, TAU_NS, d, refocus, 1).level_population(1)
                for d in detunings
            ]
        )

    curves = [run(sweep, 0), run(sweep, 1)]
    marks = [run(DETUNINGS, 0), run(DETUNINGS, 1)]

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.6)
        khz = sweep / 1e3
        ax.plot(khz, curves[0], color=p.drive, lw=1.5)
        ax.plot(khz, curves[1], color=p.q, lw=1.5, ls=(0, (4, 2)))
        ax.plot(np.array(DETUNINGS) / 1e3, marks[0], "o", color=p.drive, ms=4.5, mec="none")
        ax.plot(np.array(DETUNINGS) / 1e3, marks[1], "s", color=p.q, ms=4, mec="none")
        top = int(np.argmax(curves[0][30:70])) + 30
        end_label(ax, khz[top], curves[0][top], "without the π pulse", p.drive, dx=8, va="bottom")
        end_label(ax, khz[-1], curves[1][-1], "with the π pulse", p.q, dy=9, dx=0, ha="right")
        ax.set_xlabel("detuning (kHz); points at the page's five")
        ax.set_ylabel("excited-state population")
        ax.set_ylim(0, 1.08)
        ax.set_xlim(0, khz[-1])
        return fig

    alt = (
        f"Excited-state population after the detuned kernel with a 2 microsecond wait, at "
        f"detunings from 0 "
        f"to {sweep[-1] / 1e3:g} kHz. Without the pi pulse it swings between "
        f"{curves[0].min():.2f} and {curves[0].max():.2f}, with minima at "
        f"{sweep[int(np.argmin(curves[0][:50]))] / 1e3:g} and "
        f"{sweep[50 + int(np.argmin(curves[0][50:]))] / 1e3:g} kHz. With it, it stays between "
        f"{curves[1].min():.3f} and {curves[1].max():.3f}. Points mark the page's five "
        f"detunings, {_listed(DETUNINGS)} kHz."
    )
    save_themed(figure, "echo_detunings", title="An echo at every detuning", desc=alt)


def _apart(a, b) -> float:
    """The angle between the directions of *a* and *b* in the x-y plane, in degrees."""
    turn = np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0])
    return abs(np.degrees(np.angle(np.exp(1j * turn))))


def _angles(vectors: dict[float, np.ndarray]) -> str:
    """The direction of each vector, in whole degrees from x."""
    return ", ".join(
        str(int(round(np.degrees(np.arctan2(vectors[d][1], vectors[d][0]))))) for d in DETUNINGS
    )


def _disc(ax, p, vectors: dict[float, np.ndarray], label: str) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.3, 1.62)
    ring = np.linspace(0, 2 * np.pi, 121)
    ax.plot(np.cos(ring), np.sin(ring), color=p.rule, lw=0.9)
    ax.plot([-1, 1], [0, 0], color=p.grid, lw=0.8)
    ax.plot([0, 0], [-1, 1], color=p.grid, lw=0.8)
    ax.text(0.97, -0.06, "x", color=p.muted, fontsize=8.5, ha="right", va="top")
    ax.text(0.06, 0.97, "y", color=p.muted, fontsize=8.5, ha="left", va="top")
    ax.plot([0, 0], [0, -1], color=p.muted, lw=0.9, ls=(0, (1, 2)))
    ax.text(-1.55, 1.62, label, color=p.text, fontsize=9, va="top")
    # Vectors that point within a few degrees of each other share one label.
    groups: list[list[float]] = []
    for d in DETUNINGS:
        a = np.arctan2(vectors[d][1], vectors[d][0])
        for g in groups:
            b = np.arctan2(vectors[g[0]][1], vectors[g[0]][0])
            if abs(np.angle(np.exp(1j * (a - b)))) < np.radians(9):
                g.append(d)
                break
        else:
            groups.append([d])
    for d in DETUNINGS:
        x, y = vectors[d][:2]
        ax.annotate(
            "",
            (x, y),
            (0, 0),
            arrowprops={"arrowstyle": "-|>", "color": p.drive, "lw": 1.4, "mutation_scale": 9},
        )
    for g in groups:
        x, y = vectors[g[0]][:2]
        r = np.hypot(x, y)
        text = ", ".join(f"{d / 1e3:g}" for d in g) + (" kHz" if len(g) > 1 else "")
        ha = "left" if x > 0.2 else "right" if x < -0.2 else "center"
        va = "bottom" if y > 0.2 else "top" if y < -0.2 else "center"
        ax.text(1.12 * x / r, 1.12 * y / r, text, color=p.text, fontsize=8, ha=ha, va=va)


def _strip(ax, p, pulses: list, ghost, t_ns: float, end_ns: float) -> None:
    ax.axis("off")
    ax.set_xlim(-0.02 * end_ns, 1.02 * end_ns)
    ax.set_ylim(-1.2, 1.2)
    ax.plot([0, end_ns], [0, 0], color=p.rule, lw=0.9)
    names = ("π/2", "π", "π/2") if len(pulses) == 3 else ("π/2", "π/2")
    for pl, name in zip(pulses, names, strict=True):
        width = pl.end_ns - pl.start_ns
        ax.add_patch(plt.Rectangle((pl.start_ns, -0.45), width, 0.9, color=p.drive, lw=0))
        ax.text(pl.start_ns + width / 2, 0.62, name, color=p.drive, fontsize=8, ha="center")
    if ghost is not None:
        width = ghost.end_ns - ghost.start_ns
        ax.add_patch(
            plt.Rectangle(
                (ghost.start_ns, -0.45), width, 0.9, fill=False, ec=p.rule, lw=0.9, ls=(0, (2, 1.5))
            )
        )
        ax.text(ghost.start_ns + width / 2, 0.62, "no π", color=p.muted, fontsize=8, ha="center")
    ax.plot([t_ns, t_ns], [-0.75, 0.5], color=p.text, lw=1.3)
    ax.text(t_ns, -1.05, f"{t_ns:.0f} ns", color=p.text, fontsize=8, ha="center", va="top")


def echo_refocus(page) -> None:
    q, detuned = page["qubit"], page["detuned"]
    plain = drives(detuned.lower(q, TAU_NS, DETUNINGS[-1], 0, 1))
    echoed = drives(detuned.lower(q, TAU_NS, DETUNINGS[-1], 1, 1))
    start = plain[0].end_ns
    assert echoed[0].end_ns == start and len(plain) == 2 and len(echoed) == 3
    pi_ns = echoed[1].end_ns - echoed[1].start_ns
    assert echoed[1].start_ns == start + INTO_WAIT[AFTER_PI - 1]
    end_ns = echoed[-1].end_ns

    def state(d, refocus, t_ns):
        rho = pulse.simulate(detuned, q, TAU_NS, d, refocus, 1, t_end=t_ns).density_matrix
        return against_tone(bloch(rho), d, t_ns)

    # The picture holds the page's result: the last π/2 pulse turns the vector
    # at the end of the wait about x, which leaves (1 - y) / 2 in level 1.
    for d in DETUNINGS:
        for refocus, ends in ((0, plain), (1, echoed)):
            v = state(d, refocus, ends[-1].start_ns)
            read = pulse.simulate(detuned, q, TAU_NS, d, refocus, 1).level_population(1)
            assert abs((1 - v[1]) / 2 - read) < 0.04, (d, refocus, v, read)

    count = len(INTO_WAIT)
    for k, into in enumerate(INTO_WAIT):
        after = k >= AFTER_PI
        times = (start + into, start + into + (pi_ns if after else 0.0))
        left = {d: state(d, 0, times[0]) for d in DETUNINGS}
        right = {d: state(d, 1, times[1]) for d in DETUNINGS}
        for v in (*left.values(), *right.values()):
            assert abs(v[2]) < 0.1, v
        # What the page's caption says: all five start along -y, the echo
        # brings them back together, and 1 MHz ends near 0 kHz either way.
        if k == 0:
            assert all(_apart(v, (0, -1)) < 10 for v in left.values())
        if k == count - 1:
            assert all(_apart(v, right[0.0]) < 10 for v in right.values())
            assert all(_apart(side[1e6], side[0.0]) < 15 for side in (left, right))

        def figure(p, left=left, right=right, times=times):
            fig = plt.figure(figsize=(WIDTH_IN, 3.55))
            grid = fig.add_gridspec(2, 2, height_ratios=(5, 1), hspace=0.05, wspace=0.08)
            _disc(fig.add_subplot(grid[0, 0]), p, left, "without the π pulse")
            _disc(fig.add_subplot(grid[0, 1]), p, right, "with the π pulse")
            _strip(fig.add_subplot(grid[1, 0]), p, plain, echoed[1], times[0], end_ns)
            _strip(fig.add_subplot(grid[1, 1]), p, echoed, None, times[1], end_ns)
            return fig

        if k == 0:
            moment = "The wait starts, after the first pi/2 pulse"
        elif k == AFTER_PI - 1:
            moment = f"{into:g} ns into the wait, just before the pi pulse"
        elif k == AFTER_PI:
            moment = f"{into:g} ns into the wait, just after the pi pulse"
        elif k == count - 1:
            moment = f"The end of the {into:g} ns wait, before the last pi/2 pulse"
        else:
            moment = f"{into:g} ns into the wait"
        lengths = [np.hypot(*v[:2]) for v in (*left.values(), *right.values())]
        shortest, longest = f"{min(lengths):.2f}", f"{max(lengths):.2f}"
        size = shortest if shortest == longest else f"{shortest} to {longest}"
        alt = (
            f"{moment}. Bloch vectors of D1 seen from above the pole, against the drive's tone, "
            f"for detunings of {_listed(DETUNINGS)} kHz, each {size} long. Without the pi pulse "
            "they point at "
            f"{_angles(left)} degrees from x; with it, at {_angles(right)} degrees."
        )
        save_themed(
            figure,
            f"echo_refocus-step{k + 1:02d}",
            title=f"Echo, step {k + 1} of {count}: {moment[0].lower() + moment[1:]}",
            desc=alt,
        )


def echo_contrast(page) -> None:
    q, detuned, waits = page["qubit"], page["detuned"], np.asarray(page["waits"])
    settings = (
        ("default dephasing", {}),
        ("dephasing='t2_echo'", {"dephasing": "t2_echo"}),
        ("the same, two levels", {"dephasing": "t2_echo", "levels": 2}),
    )
    rows = []
    for name, options in settings:
        contrast = []
        for tau_ns in waits:
            ends = [
                pulse.simulate(detuned, q, tau_ns, 0.0, 1, last, **options).level_population(1)
                for last in (-1, 1)
            ]
            contrast.append(ends[0] - ends[1])
        slope, intercept = np.polyfit(waits, np.log(contrast), 1)
        rows.append((name, np.array(contrast), -1 / slope / 1000, slope, intercept))

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.7)
        styles = (
            (p.muted, (0, (1, 1.6)), "o", 0),
            (p.q, (0, (4, 2)), "s", -6),
            (p.drive, "-", "D", 6),
        )
        for (name, contrast, t2, slope, intercept), (color, ls, marker, dy) in zip(
            rows, styles, strict=True
        ):
            ax.plot(waits / 1e3, np.exp(intercept + slope * waits), color=color, ls=ls, lw=1.2)
            ax.plot(waits / 1e3, contrast, marker, color=color, ms=3.8, mec="none")
            end_label(ax, waits[-1] / 1e3, contrast[-1], f"{name}: {t2:.1f} µs", color, dy=dy)
        _log_ticks(ax, (0.2, 0.3, 0.5, 1))
        ax.set_xlim(0, waits[-1] / 1e3)
        ax.set_xlabel("wait (µs)")
        ax.set_ylabel("contrast")
        return fig

    fits = "; ".join(f"{name}, {t2:.1f} microseconds" for name, _, t2, _, _ in rows)
    alt = (
        f"The echo's contrast, ending with -pi/2 minus ending with +pi/2, after waits from 0 to "
        f"{waits[-1] / 1000:g} microseconds, on a log scale, with the straight-line fit of each "
        f"setting. It falls from about {min(r[1][0] for r in rows):.2f} to between "
        f"{min(r[1][-1] for r in rows):.2f} and {max(r[1][-1] for r in rows):.2f}. The fits give "
        f"T2: {fits}."
    )
    save_themed(figure, "echo_contrast", title="The echo's contrast and its T2 fits", desc=alt)


def main() -> None:
    page = page_namespace("coherence.rst", stop_before="def echo_t2_us", target="transmons")
    t1_levels(page)
    echo_detunings(page)
    echo_refocus(page)
    echo_contrast(page)


if __name__ == "__main__":
    main()
