# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "A Storage Mode and Its Ancilla" tutorial that
follow its states in time, beside the results of ``storage_mode.py``.

Usage: python docs/tutorials/figures/storage_mode_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the examples the page shows:

- ``loss_wigner-step01.svg`` to ``loss_wigner-step06.svg``, the stills of the
  ``step-figure`` that follows the Wigner function and the photon numbers of
  the coherent state through the waits of ``idle_mode``;
- ``parity_turns-step01.svg`` to ``parity_turns-step09.svg``, the stills of
  the ``step-figure`` that follows the ancilla through ``parity``, with one
  Bloch vector for each photon number of the coherent state;
- ``phase_path-choice01.svg`` to ``phase_path-choice04.svg``, the stills of
  the ``choose-figure`` that follows ``<a>`` through ``there_and_back`` for
  four turns of the storage tone.

The simulator gives each state in its qudit's own reference, which turns
with the qudit's drive tone (docs/user_guide/conventions.rst). No tone here
is detuned from its qudit, so the states are drawn as the simulator gives
them. The script checks the pictures against the page: the photon numbers,
amplitudes and purities it prints after each wait, how often the parity
readout reads 1 on the coherent state, and the photons left after each
turn it prints.
"""

import math
import re

import cudaq_pulse as pulse
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, end_label, page_namespace, save_themed, tutorial_page
from _timeline import Timeline
from matplotlib.patches import Rectangle

# The waits of the loss figure, in ns: the page's three among them.
WAITS = (0.0, 250.0, 500.0, 1000.0, 1500.0, 2000.0)
# A coherent state's Wigner function falls to half its peak this far from it.
HALF = math.sqrt(math.log(2) / 2)
# The photon numbers whose ancilla vectors the parity figure draws.
SHOWN = 6
# The turns of the storage tone the phase figure offers, and their names.
TURNS = ((0.0, "0", "0"), (math.pi / 2, "π/2", "pi/2"), (math.pi, "π", "pi"))
TURNS += ((3 * math.pi / 2, "3π/2", "3 pi/2"),)


def printed(pattern: str) -> list:
    """What the page's output blocks show, as *pattern* matches it."""
    return re.findall(pattern, tutorial_page("storage_mode.rst").read_text())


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


def _at(rho: np.ndarray, alpha: complex) -> float:
    return float(wigner(rho, np.array([alpha.real]), np.array([alpha.imag]))[0, 0])


def loss_wigner(page) -> None:
    beta, levels, t1_us = page["BETA"], page["LEVELS"], page["T1_US"]
    storage, number, lowering = page["storage"], page["number"], page["lowering"]
    start = page["coherent"](beta, levels)
    x = np.linspace(-2.4, 4.4, 41)
    y = np.linspace(-2.21, 2.21, 27)
    stills = []
    for wait_ns in WAITS:
        idle = page["idle_mode"]
        result = pulse.simulate(idle, storage, float(wait_ns), initial_state=start, dt_ns=1.0)
        rho = np.asarray(result.density_matrix)
        a = complex(np.trace(rho @ lowering))
        n = float(np.real(np.trace(rho @ number)))
        purity = float(np.real(np.trace(rho @ rho)))
        values = wigner(rho, x, y)
        photons = np.real(np.diag(rho))
        # What the caption says: the state stays coherent. Its Wigner function is
        # nowhere negative, its peak sits at <a>, as high (2 / pi) and as wide
        # (half of it HALF away) as at the start, and its photon numbers are Poisson.
        assert abs(a.imag) < 1e-9 and values.min() > -1e-6, (wait_ns, a, values.min())
        assert abs(_at(rho, a) - 2 / math.pi) < 1e-6, wait_ns
        assert abs(_at(rho, a + HALF) - 1 / math.pi) < 1e-6, wait_ns
        poisson = [math.exp(-n) * n**k / math.factorial(k) for k in range(levels)]
        assert np.max(np.abs(photons - poisson)) < 1e-6, wait_ns
        stills.append((wait_ns, a.real, n, purity, values, photons))
    # The page's result: each wait it prints is a still, with its numbers.
    rows = printed(
        r"t = +(\d+) ns: <n> = ([\d.]+) \(closed form [\d.]+\), <a> = ([\d.]+) "
        r"\(closed form [\d.]+\), purity ([\d.]+)"
    )
    assert len(rows) == 3
    for wait, n_text, a_text, purity_text in rows:
        _, a, n, purity, _, _ = stills[WAITS.index(float(wait))]
        assert (f"{n:.6f}", f"{a:.6f}", f"{purity:.9f}") == (n_text, a_text, purity_text)

    first = stills[0]
    shown = 11
    count = len(stills)
    for k, (wait_ns, a, n, purity, values, photons) in enumerate(stills):

        def figure(p, k=k, wait_ns=wait_ns, a=a, n=n, values=values, photons=photons):
            fig = plt.figure(figsize=(WIDTH_IN, 2.75))
            grid = fig.add_gridspec(1, 2, width_ratios=(1.6, 1), wspace=0.22)
            ax = fig.add_subplot(grid[0])
            ax.grid(False)
            cmap = mcolors.LinearSegmentedColormap.from_list("w", [p.surface, p.q])
            levels = np.linspace(0, 2 / math.pi, 8)[1:]
            ax.contourf(x, y, values, levels=levels, cmap=cmap)
            ax.contour(x, y, values, levels=levels, colors=p.q, linewidths=0.6)
            ax.axhline(0, color=p.rule, lw=0.8)
            ax.axvline(0, color=p.rule, lw=0.8)
            if k:
                ax.contour(
                    x,
                    y,
                    first[4],
                    levels=[1 / math.pi],
                    colors=p.muted,
                    linewidths=1.0,
                    linestyles="dotted",
                )
                ax.text(first[1], -1.1, "start", color=p.muted, fontsize=8, ha="center", va="top")
            for earlier in stills[1:k]:
                ax.plot([earlier[1]], [0], "o", ms=4, mfc="none", mec=p.muted, mew=0.9)
            ax.plot([a], [0], "+", color=p.text, ms=8, mew=1.2)
            ax.text(a, 1.08, f"<a> = {a:.2f}", color=p.text, fontsize=8.5, ha="center")
            moment = "at the start" if k == 0 else f"after {wait_ns:g} ns"
            ax.text(x[0], y[-1], moment, color=p.text, fontsize=9, va="top")
            ax.set_aspect("equal")
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(y[0], y[-1])
            ax.set_xticks(range(-2, 5))
            ax.set_yticks(range(-2, 3))
            ax.set_xlabel("Re α")
            ax.set_ylabel("Im α")

            bx = fig.add_subplot(grid[1])
            bx.spines["bottom"].set_color(p.rule)
            numbers = np.arange(shown)
            bx.bar(numbers, photons[:shown], width=0.62, color=p.q, lw=0, zorder=2)
            if k:
                bx.plot(numbers, first[5][:shown], "_", ms=9, mew=1.4, color=p.muted, zorder=3)
                end_label(bx, 6, first[5][6], "start", p.muted, dx=6, dy=4)
            bx.text(
                0.98,
                0.97,
                f"<n> = {n:.2f}",
                color=p.q,
                fontsize=8.5,
                ha="right",
                va="top",
                transform=bx.transAxes,
            )
            bx.set_xticks(numbers[::2])
            bx.set_xlim(-0.6, shown - 0.4)
            bx.set_ylim(0, 0.62)
            bx.set_xlabel("photon number")
            bx.set_ylabel("population")
            return fig

        if k == 0:
            moment = "the start"
            alt = (
                f"The start: the coherent state of amplitude {beta:g}, before any wait. Its "
                "Wigner function over the plane of the complex amplitude alpha is one round "
                f"peak at <a> = {a:.2f}, {2 / math.pi:.2f} high; beside it, its photon numbers, "
                f"a Poisson distribution of mean {n:.2f}. Purity {purity:.6f}."
            )
        else:
            moment = f"after {wait_ns:g} ns"
            alt = (
                f"After {wait_ns:g} ns of idling on the storage mode with a T1 of {t1_us:g} "
                "microsecond. The Wigner function is the same round peak, as high and as wide, "
                f"moved to <a> = {a:.2f}; the start's is dotted, at {first[1]:.2f}"
                + (", and circles mark the earlier steps" if k > 1 else "")
                + ". Beside it, the photon numbers, a Poisson distribution of mean "
                f"{n:.2f}, with the start's marked. Purity {purity:.6f}."
            )
        save_themed(
            figure,
            f"loss_wigner-step{k + 1:02d}",
            title=f"Losing photons, step {k + 1} of {count}: {moment}",
            desc=alt,
        )


def _bloch(block: np.ndarray) -> np.ndarray:
    """The Bloch vector of the two-level state *block*, normalized to trace 1."""
    r = block / np.trace(block).real
    return np.array([2 * r[0, 1].real, -2 * r[0, 1].imag, (r[0, 0] - r[1, 1]).real])


def _turn(v: np.ndarray) -> float:
    """The direction of *v* in the x-y plane, in degrees from x."""
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _apart(a: float, b: float) -> float:
    """How far apart two directions are, in degrees."""
    return abs(float(np.degrees(np.angle(np.exp(1j * np.radians(a - b))))))


def _top_view(ax, p, vectors) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.3, 1.62)
    ring = np.linspace(0, 2 * np.pi, 121)
    ax.plot(np.cos(ring), np.sin(ring), color=p.rule, lw=0.9)
    ax.plot([-1, 1], [0, 0], color=p.grid, lw=0.8)
    ax.plot([0, 0], [-1, 1], color=p.grid, lw=0.8)
    ax.text(0.92, -0.08, "x", color=p.muted, fontsize=8.5, ha="right", va="top")
    ax.text(-0.08, 0.92, "y", color=p.muted, fontsize=8.5, ha="right", va="top")
    ax.text(-1.55, 1.62, "seen from above the pole", color=p.text, fontsize=9, va="top")
    lying = [n for n in range(SHOWN) if np.hypot(*vectors[n][:2]) > 0.3]
    if not lying:
        ax.plot([0], [0], "o", color=p.text, ms=3.5, mec="none")
        ax.text(0, -0.14, "each at a pole", color=p.text, fontsize=8, ha="center", va="top")
        return
    for n in lying:
        x, y = vectors[n][:2]
        even = n % 2 == 0
        ax.annotate(
            "",
            (x, y),
            (0, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": p.drive if even else p.q,
                "lw": 1.4,
                "ls": "-" if even else (0, (3, 1.5)),
                "mutation_scale": 9,
            },
        )
    # Vectors that point within a few degrees of each other share one label.
    groups: list[list[int]] = []
    for n in lying:
        for g in groups:
            if _apart(_turn(vectors[n]), _turn(vectors[g[0]])) < 14:
                g.append(n)
                break
        else:
            groups.append([n])
    for g in groups:
        x, y = vectors[g[0]][:2]
        r = np.hypot(x, y)
        kinds = {n % 2 for n in g}
        color = p.text if len(kinds) > 1 else p.drive if kinds == {0} else p.q
        ha = "left" if x > 0.2 else "right" if x < -0.2 else "center"
        va = "bottom" if y > 0.2 else "top" if y < -0.2 else "center"
        text = ", ".join(str(n) for n in g)
        ax.text(1.12 * x / r, 1.12 * y / r, text, color=color, fontsize=8, ha=ha, va=va)


def _bars(ax, p, excited) -> None:
    ax.spines["bottom"].set_color(p.rule)
    for parity, color, hatch in ((0, p.drive, None), (1, p.q, "////")):
        numbers = np.arange(parity, SHOWN, 2)
        ax.bar(
            numbers,
            excited[parity:SHOWN:2],
            width=0.6,
            color=color if hatch is None else "none",
            edgecolor=color,
            hatch=hatch,
            lw=1.0,
            zorder=2,
        )
    ax.text(0.02, 1.06, "even: solid", color=p.drive, fontsize=8, transform=ax.transAxes)
    ax.text(0.32, 1.06, "odd: hatched", color=p.q, fontsize=8, transform=ax.transAxes)
    ax.set_xticks(range(SHOWN))
    ax.set_xlim(-0.6, SHOWN - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("photons in the storage mode")
    ax.set_ylabel("ancilla in |1⟩")


def _strip(ax, p, turns, probe, t_ns, wait_ns) -> None:
    ax.axis("off")
    end = probe.end_ns
    ax.set_xlim(-0.06 * end, 1.01 * end)
    ax.set_ylim(-1.2, 1.2)
    ax.plot([0, end], [0, 0], color=p.rule, lw=0.9)
    ax.text(-0.015 * end, 0, "ancilla", color=p.text, fontsize=8, ha="right", va="center")
    for pl in turns:
        width = pl.end_ns - pl.start_ns
        ax.add_patch(Rectangle((pl.start_ns, -0.45), width, 0.9, color=p.drive, lw=0))
        ax.text(pl.start_ns + width / 2, 0.62, "π/2", color=p.drive, fontsize=8, ha="center")
    middle = (turns[0].end_ns + turns[1].start_ns) / 2
    ax.text(middle, 0.62, f"wait {wait_ns:g} ns", color=p.muted, fontsize=8, ha="center")
    width = probe.end_ns - probe.start_ns
    ax.add_patch(Rectangle((probe.start_ns, -0.45), width, 0.9, color=p.readout, lw=0))
    ax.text(probe.start_ns + width / 2, 0.62, "readout", color=p.readout, fontsize=8, ha="center")
    ax.plot([t_ns, t_ns], [-0.75, 0.5], color=p.text, lw=1.3)
    ax.text(t_ns, -1.05, f"{t_ns:g} ns", color=p.text, fontsize=8, ha="center", va="top")


def _listed(values: list[str]) -> str:
    if len(set(values)) == 1:
        return f"{values[0]} for every one"
    return ", ".join(values[:-1]) + f" and {values[-1]}"


def parity_turns(page) -> None:
    storage, ancilla, parity = page["storage"], page["ancilla"], page["parity"]
    chi, wait_ns, coherent = page["CHI"], page["WAIT_NS"], page["states"]["coherent"]
    timeline = Timeline.of(parity.lower(storage, ancilla))
    turns = sorted((pl for pl in timeline.pulses if pl.kind == "drive"), key=lambda pl: pl.start_ns)
    (probe,) = (pl for pl in timeline.pulses if pl.kind == "readout")
    assert len(turns) == 2 and turns[1].start_ns - turns[0].end_ns == wait_ns
    assert probe.start_ns == turns[1].end_ns
    into = np.linspace(0.0, wait_ns, 7)
    times = [0.0, *(turns[0].end_ns + into), turns[1].end_ns]
    ground = np.array([1.0, 0.0], dtype=complex)
    stills = []
    for t_ns in times:
        result = pulse.simulate(
            parity,
            storage,
            ancilla,
            initial_state=np.kron(ground, coherent),
            dt_ns=0.25,
            t_end=float(t_ns),
        )
        levels = result.dims
        # Digit 0 of the state index is the storage, digit 1 the ancilla.
        rho = np.asarray(result.density_matrix).reshape(levels[1], levels[0], levels[1], levels[0])
        weights = np.array([np.trace(rho[:, n, :, n]).real for n in range(levels[0])])
        vectors = [_bloch(rho[:, n, :, n]) for n in range(levels[0])]
        stills.append((float(t_ns), weights, vectors))

    # The page's result: what the ancilla holds after the second quarter turn,
    # weighted by the photon numbers, is how often the readout reads 1.
    _, weights, vectors = stills[-1]
    reads_one = float(sum(w * (1 - v[2]) / 2 for w, v in zip(weights, vectors, strict=True)))
    assert abs(reads_one - page["read_one"]["coherent"]) < 1e-6
    (shown,) = printed(r"coherent : P\(ancilla reads 1\) = ([\d.]+)")
    assert f"{reads_one:.4f}" == shown
    # What the caption says. The ancilla starts in |0> and the quarter turn
    # tips it towards -y. Then each photon turns it at chi, clockwise seen from
    # above; the photon numbers stay as they were.
    assert all(v[2] > 0.999 for v in stills[0][2][:SHOWN])
    assert all(_apart(_turn(v), -90) < 25 for v in stills[1][2][:SHOWN])
    for (t0, w0, before), (t1, w1, after) in zip(stills[1:7], stills[2:8], strict=True):
        assert np.max(np.abs(w1 - w0)) < 1e-9
        for n in range(SHOWN):
            expected = -360.0 * chi * n * (t1 - t0) * 1e-9
            assert _apart(_turn(after[n]) - _turn(before[n]), expected) < 0.5, (t1, n)
    # At the end of the wait the even numbers point along -y, the odd ones along
    # +y; the second quarter turn sends the even ones to |1>, the odd ones to |0>.
    for n in range(SHOWN):
        assert _apart(_turn(stills[7][2][n]), -90 if n % 2 == 0 else 90) < 15, n
        assert (stills[8][2][n][2] < -0.95) if n % 2 == 0 else (stills[8][2][n][2] > 0.95), n

    count = len(stills)
    for k, (t_ns, _, vectors) in enumerate(stills):
        excited = np.array([(1 - v[2]) / 2 for v in vectors])

        def figure(p, t_ns=t_ns, vectors=vectors, excited=excited):
            fig = plt.figure(figsize=(WIDTH_IN, 3.7))
            grid = fig.add_gridspec(
                2, 2, height_ratios=(5, 1), width_ratios=(1, 1.15), hspace=0.45, wspace=0.18
            )
            _top_view(fig.add_subplot(grid[0, 0]), p, vectors)
            _bars(fig.add_subplot(grid[0, 1]), p, excited)
            _strip(fig.add_subplot(grid[1, :]), p, turns, probe, t_ns, wait_ns)
            return fig

        if k == 0:
            moment = "the start"
        elif k == 1:
            moment = "after the first quarter turn"
        elif k == count - 2:
            moment = "the end of the wait"
        elif k == count - 1:
            moment = "after the second quarter turn"
        else:
            moment = f"{into[k - 1]:g} ns into the wait"
        lying = [n for n in range(SHOWN) if np.hypot(*vectors[n][:2]) > 0.3]
        if lying == list(range(SHOWN)):
            angles = ", ".join(str(int(round(_turn(vectors[n])))) for n in range(SHOWN))
            seen = f"point at {angles} degrees from x"
        else:
            assert not lying, (t_ns, lying)
            seen = "each point at a pole"
        alt = (
            f"{moment[0].upper() + moment[1:]}, {t_ns:g} ns into the parity measurement of the "
            f"coherent state of amplitude {page['BETA']:g}. Seen from above the pole, the "
            f"ancilla's Bloch vectors, one for each photon number from 0 to {SHOWN - 1}, {seen}; "
            "even numbers solid, odd ones dashed. Its population of level 1, given each photon "
            f"number, is {_listed([f'{e:.2f}' for e in excited[:SHOWN]])}."
        )
        save_themed(
            figure,
            f"parity_turns-step{k + 1:02d}",
            title=f"Parity measurement, step {k + 1} of {count}: {moment}",
            desc=alt,
        )


def _complex(z: complex) -> str:
    """*z* with two decimals, as the page writes <a>; never -0.00."""
    re_, im = (round(v, 2) + 0.0 for v in (z.real, z.imag))
    return f"{re_:.2f}{im:+.2f}i"


def phase_path(page) -> None:
    storage, kernel = page["storage"], page["there_and_back"]
    number = page["number"]
    size = len(number)
    lowering = np.diag(np.sqrt(np.arange(1, size)), 1)
    paths = {}
    for turn, name, _ in TURNS:
        pushes = sorted(Timeline.of(kernel.lower(storage, turn)).pulses, key=lambda pl: pl.start_ns)
        assert len(pushes) == 2 and pushes[0].end_ns == pushes[1].start_ns
        times = np.arange(0.0, pushes[1].end_ns + 1e-9, 1.0)
        amplitudes, photons = [], []
        for t_ns in times:
            result = pulse.simulate(kernel, storage, turn, levels={0: size}, t_end=float(t_ns))
            rho = np.asarray(result.density_matrix)
            amplitudes.append(complex(np.trace(rho @ lowering)))
            photons.append(abs(float(np.real(np.trace(rho @ number)))))
        amplitudes, photons = np.array(amplitudes), np.array(photons)
        middle = int(np.flatnonzero(times == pushes[0].end_ns)[0])
        first = amplitudes[middle]
        # What the caption says. The first push goes in a straight line; after
        # shift_phase by +turn the same push goes as far along a line turned by
        # -turn (docs/user_guide/conventions.rst), and the state stays coherent.
        for z in amplitudes[1 : middle + 1]:
            assert _apart(math.degrees(np.angle(z)), math.degrees(np.angle(first))) < 0.2
        for z in amplitudes[middle + 1 :]:
            turned = math.degrees(np.angle(first) - turn)
            assert _apart(math.degrees(np.angle(z - first)), turned) < 0.2, (name, z)
        assert abs(abs(amplitudes[-1] - first) - abs(first)) < 1e-3
        assert abs(photons[-1] - abs(amplitudes[-1]) ** 2) < 1e-6
        paths[name] = (turn, times, middle, amplitudes, photons)
    # The page's result: the photons it prints after the turns it tries.
    rows = printed(r"tone turned by ([\d.]+) rad: mean photon number ([\d.]+)")
    assert len(rows) == 2
    for turn_text, photons_text in rows:
        (path,) = [v for v in paths.values() if f"{v[0]:.4f}" == turn_text]
        assert f"{path[4][-1]:.6f}" == photons_text

    for k, (turn, name, words) in enumerate(TURNS, start=1):
        _, times, middle, amplitudes, photons = paths[name]
        first, last = amplitudes[middle], amplitudes[-1]

        def figure(
            p, name=name, times=times, middle=middle, amplitudes=amplitudes, photons=photons
        ):
            fig = plt.figure(figsize=(WIDTH_IN, 2.9))
            grid = fig.add_gridspec(1, 2, width_ratios=(1, 1.3), wspace=0.3)
            ax = fig.add_subplot(grid[0])
            ax.grid(False)
            ax.axhline(0, color=p.rule, lw=0.8)
            ax.axvline(0, color=p.rule, lw=0.8)
            for other, (_, _, _, path, _) in paths.items():
                if other != name:
                    ax.plot(path.real, path.imag, color=p.muted, lw=0.9, ls=(0, (1, 1.6)))
                    end = path[-1]
                    if abs(end) > 0.3:
                        ax.text(
                            end.real,
                            end.imag - 0.14,
                            f"turn {other}",
                            color=p.muted,
                            fontsize=8,
                            ha="center",
                            va="top",
                        )
            ax.plot(amplitudes.real, amplitudes.imag, color=p.drive, lw=1.6)
            arrow = {"arrowstyle": "-|>", "color": p.drive, "lw": 1.4, "mutation_scale": 10}
            # A third of the way along each push, so the two never meet.
            for a, b in ((0, middle), (middle, len(times) - 1)):
                h = a + (b - a) // 3
                tip, tail = amplitudes[h + 1], amplitudes[h]
                ax.annotate("", (tip.real, tip.imag), (tail.real, tail.imag), arrowprops=arrow)
            ax.plot([0], [0], "o", ms=4.5, mfc=p.surface, mec=p.text, mew=1.0, zorder=4)
            turned = amplitudes[middle]
            ax.plot([turned.real], [turned.imag], "D", ms=5, color=p.drive, mec="none", zorder=4)
            ax.text(
                turned.real + 0.14,
                turned.imag + 0.16,
                "shift_phase",
                color=p.drive,
                fontsize=8,
                va="bottom",
            )
            end = amplitudes[-1]
            ax.plot([end.real], [end.imag], "o", ms=5, color=p.drive, mec="none", zorder=5)
            ax.text(0.12, 0.12, "start", color=p.text, fontsize=8, va="bottom")
            ax.set_aspect("equal")
            ax.set_xlim(-2.2, 2.2)
            ax.set_ylim(-3.6, 0.7)
            ax.set_xticks(range(-2, 3))
            ax.set_xlabel("Re <a>")
            ax.set_ylabel("Im <a>")

            bx = fig.add_subplot(grid[1])
            bx.spines["bottom"].set_color(p.rule)
            ends: dict[str, list[str]] = {}
            for other, (_, t, _, _, n) in paths.items():
                ends.setdefault(f"{n[-1]:.2f}", []).append(other)
                if other != name:
                    bx.plot(t, n, color=p.muted, lw=0.9, ls=(0, (1, 1.6)))
            bx.plot(times, photons, color=p.drive, lw=1.6)
            for value, names in ends.items():
                ours = name in names
                bx.text(
                    times[-1] + 1,
                    float(value),
                    f"turn {', '.join(names)}" + (f": {value}" if ours else ""),
                    color=p.drive if ours else p.muted,
                    fontsize=8,
                    va="center",
                )
            bx.axvline(times[middle], color=p.muted, lw=0.9, ls=(0, (1, 2)))
            bx.text(
                times[middle],
                10.0,
                "shift_phase",
                color=p.muted,
                fontsize=8,
                ha="center",
                va="bottom",
            )
            bx.set_xlim(0, times[-1])
            bx.set_ylim(0, 9.9)
            bx.set_xlabel("time (ns)")
            bx.set_ylabel("mean photon number")
            return fig

        if turn == 0:
            how = "carries it as far again, straight on"
        elif abs(turn - math.pi) < 1e-12:
            how = "takes it as far along a line turned clockwise by 180 degrees, straight back"
        else:
            how = f"takes it as far along a line turned clockwise by {math.degrees(turn):g} degrees"
        alt = (
            "The storage mode's mean amplitude <a> in its phase plane through there_and_back, "
            f"with the tone turned by {words} between the two pushes. The first push takes it "
            f"in a straight line from 0 to {_complex(first)}; the second {how}, to <a> = "
            f"{_complex(last)}. Beside it, the mean photon number over the {times[-1]:g} ns: "
            f"{photons[middle]:.2f} after the first push and {photons[-1]:.2f} at the end. "
            "The other turns are dotted."
        )
        save_themed(
            figure,
            f"phase_path-choice{k:02d}",
            title=f"The mean amplitude through there_and_back: turn {name}",
            desc=alt,
        )


def main() -> None:
    # The examples reuse names (storage, number, ...): each figure takes the page
    # as it stands after its own step.
    loss_wigner(page_namespace("storage_mode.rst", stop_before="transmon-and-mode"))
    page = page_namespace("storage_mode.rst")
    parity_turns(page)
    phase_path(page)


if __name__ == "__main__":
    main()
