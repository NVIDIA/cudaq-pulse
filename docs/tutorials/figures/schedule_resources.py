# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "What a Program Takes" tutorial.

Usage: python docs/tutorials/figures/schedule_resources.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file:

- ``resources_round.svg``, each line's busy and idle time in the page's
  transmon round, from its ``summary``;
- ``resources_at_once.svg``, the drives that run at once in that round,
  without a limit and with two lanes;

and, from the cat-qubit tab:

- ``resources_parity.svg``, each line's busy and idle time in its parity
  round;

and, from the neutral-atom tab:

- ``resources_atoms.svg``, each line's busy and idle time in its round on
  two atoms.
"""

from _style import end_label, page_namespace, plot_axes, save_themed

_ROLE = {"drive": "drive", "readout": "readout"}


def _lines_figure(row, names, p, *, height_in):
    """Each line of *row* as a bar of the round's length: its busy cycles in its
    role's colour, then its idle cycles, in ns."""
    clock = row["clock_ghz"]
    length_ns = row["duration_cycles"] / clock
    lines = list(row["lines"])
    fig, ax = plot_axes(p, height_in=height_in)
    for y, line in enumerate(reversed(lines)):
        busy_ns = line["busy_cycles"] / clock
        color = getattr(p, _ROLE[line["role"]])
        ax.barh(y, busy_ns, height=0.56, color=color, edgecolor=color, linewidth=0.8)
        ax.barh(
            y,
            length_ns - busy_ns,
            left=busy_ns,
            height=0.56,
            color="none",
            edgecolor=p.rule,
            linewidth=0.8,
            hatch="////",
        )
        share = 100 * line["busy_cycles"] / row["duration_cycles"]
        plural = "pulse" if line["pulses"] == 1 else "pulses"
        end_label(
            ax,
            length_ns,
            y,
            f"{line['pulses']} {plural}, busy {busy_ns:g} ns ({share:.0f}%)",
            p.text,
        )
    ax.set_yticks(range(len(lines)))
    ax.set_yticklabels(
        [f"{names[line['qudit']]} {line['role']}" for line in reversed(lines)], color=p.text
    )
    ax.set_xlim(0, length_ns)
    ax.set_ylim(-0.6, len(lines) - 0.4)
    ax.set_xlabel("ns, the round's length; solid: busy, hatched: idle")
    ax.grid(False)
    fig.subplots_adjust(left=0.16, right=0.66)
    return fig


def _bars_desc(what, row, names) -> str:
    clock = row["clock_ghz"]
    parts = [
        f"{names[line['qudit']]} {line['role']} busy {line['busy_cycles'] / clock:g} ns "
        f"in {line['pulses']} pulse{'s' if line['pulses'] != 1 else ''}"
        for line in row["lines"]
    ]
    length_ns = row["duration_cycles"] / clock
    return (
        f"Bars for each line of {what}, the length of the round, {length_ns:g} ns: the busy "
        "part solid, the idle part hatched. " + "; ".join(parts) + ". "
        "Every line is idle for most of the round."
    )


def resources_round(page) -> None:
    row, names = page["row"], page["names"]
    assert all(line["busy_cycles"] < row["duration_cycles"] / 2 for line in row["lines"])
    z2 = next(
        line for line in row["lines"] if line["role"] == "drive" and names[line["qudit"]] == "Z2"
    )
    assert (z2["pulses"], z2["waveform_samples"]) == (3, 80)
    desc = _bars_desc("the transmon round on Z2 and its four data qubits", row, names)
    save_themed(
        lambda p: _lines_figure(row, names, p, height_in=2.5),
        "resources_round",
        title="Busy and idle time on each line of the round",
        desc=desc,
    )


def resources_parity(page) -> None:
    row, names = page["row"], page["names"]
    assert all(line["busy_cycles"] < row["duration_cycles"] / 2 for line in row["lines"])
    drive = next(
        line for line in row["lines"] if line["role"] == "drive" and names[line["qudit"]] == "A01"
    )
    assert (drive["pulses"], drive["waveform_samples"]) == (3, 20 + 40)
    desc = _bars_desc("the cat-qubit parity round", row, names)
    save_themed(
        lambda p: _lines_figure(row, names, p, height_in=1.55),
        "resources_parity",
        title="Busy and idle time on each line of the parity round",
        desc=desc,
    )


def _drives(program):
    return [(e.start, e.end, e.line) for e in program.schedule if e.kind == "drive"]


def _at_once(drives):
    """The drives that run at once, as steps: a list of (time in cycles, count)."""
    edges = sorted({t for start, end, _ in drives for t in (start, end)})
    return [(t, sum(1 for start, end, _ in drives if start <= t < end)) for t in edges]


def resources_at_once(page) -> None:
    check, ancilla, data = page["check"], page["ancilla"], page["data"]
    free = check.lower(ancilla, *data)
    two_lanes = page["two_lanes"]
    limited = page["limited"].lower(two_lanes.qudit("Z2"), *page["handles"])
    clock = free.quantum_system.clock_ghz
    assert float(free.duration) == float(limited.duration)
    steps = {
        name: _at_once(_drives(program)) for name, program in (("free", free), ("two", limited))
    }
    assert max(n for _, n in steps["free"]) == 5 and max(n for _, n in steps["two"]) == 2

    # The page's claims: as late as possible, the four echoes run at the end
    # with Z2's flip, five at once; "rcp" starts each echo as soon as its CZ is
    # done, the CZ being the wait on its line.
    z2_line = next(e.line for e in free.schedule if e.kind == "drive" and e.qudit == ancilla.index)
    readout = next(e for e in free.schedule if e.kind == "readout")
    flip = max(start for start, _, line in _drives(free) if line == z2_line)
    free_echoes = [start for start, _, line in _drives(free) if line != z2_line]
    assert len(free_echoes) == 4 and set(free_echoes) == {flip} and flip >= readout.end
    for event in limited.schedule:
        if event.kind == "drive" and event.line != z2_line:
            cz = next(e for e in limited.schedule if e.kind == "wait" and e.line == event.line)
            assert event.start == cz.end
    peak_at = next(t for t, n in steps["free"] if n == 5)
    assert peak_at == flip

    length_ns = float(free.duration)

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.4)
        for found, style, color, label in (
            (steps["free"], "-", p.drive, "no limit"),
            (steps["two"], "--", p.q, "two drive lanes"),
        ):
            xs = [t / clock for t, _ in found] + [length_ns]
            ys = [n for _, n in found] + [0]
            ax.step(xs, ys, where="post", color=color, linestyle=style)
            peak = max(ys)
            at = next(x for x, y in zip(xs, ys, strict=True) if y == peak)
            end_label(ax, at, peak, f"{label}: {peak} at once", color, dy=7, ha="left", va="bottom")
        ax.axhline(2, color=p.muted, linewidth=0.8, linestyle=":")
        end_label(ax, 0, 2, "the two lanes", p.muted, ha="left", dx=2, dy=4, va="bottom")
        ax.axvspan(
            readout.start / clock, readout.end / clock, color=p.readout, alpha=p.fill_alpha, lw=0
        )
        end_label(
            ax, readout.start / clock, 6.0, "Z2 read out", p.readout, dx=3, ha="left", va="top"
        )
        ax.set_xlim(0, length_ns)
        ax.set_ylim(0, 6.2)
        ax.set_yticks(range(0, 6))
        ax.set_xlabel("ns")
        ax.set_ylabel("drives at once")
        return fig

    two_peaks = sorted({t / clock for t, n in steps["two"] if n == 2})
    desc = (
        f"The number of drives that run at once over the {length_ns:g} ns round, as late as "
        "possible without a limit and with rcp on two drive lanes. Without a limit, the four "
        "data qubits' echoes and Z2's flip run together at the end, 5 at once from "
        f"{flip / clock:g} ns, after Z2's readout from {readout.start / clock:g} to "
        f"{readout.end / clock:g} ns. With two lanes, each echo starts as soon as its CZ is "
        f"done, and never more than 2 drives overlap (from {two_peaks[0]:g} ns). Both rounds "
        f"are {length_ns:g} ns long."
    )
    save_themed(
        figure, "resources_at_once", title="Drives at once, with and without a limit", desc=desc
    )


def cat_claims(page) -> None:
    """The cat tab's notes: with one lane the quarter turn waits for the
    displacement; in a loop, a round's displacement starts during the last flip."""
    one_lane, limited = page["one_lane"], page["limited"]
    program = limited.lower(one_lane.qudit("C0"), one_lane.qudit("A01"))
    events = list(program.schedule)
    storage_line = next(e.line for e in events if e.kind == "drive" and e.qudit == 0)
    displacement = next(e for e in events if e.kind == "drive" and e.line == storage_line)
    quarter = next(e for e in events if e.kind == "drive" and e.line != storage_line)
    assert quarter.start >= displacement.end
    many = page["rounds_of"].lower(10, page["storage"], page["ancilla"])
    loop = list(many.schedule)
    flips = [
        e
        for e in loop
        if e.kind == "drive"
        and e.line != storage_line
        and e.duration_cycles == round(2 * page["quarter_ns"] * one_lane.clock_ghz)
    ]
    displacements = [e for e in loop if e.kind == "drive" and e.line == storage_line]
    assert flips[0].start < displacements[1].start < flips[0].end


def resources_atoms(page) -> None:
    row, names = page["row"], page["names"]
    drives = [line for line in row["lines"] if line["role"] == "drive"]
    images = [line for line in row["lines"] if line["role"] == "readout"]
    assert all(line["busy_cycles"] == 40 * drives[0]["busy_cycles"] for line in images)
    assert all(line["waveform_samples"] == 10_000 for line in images)
    limited = page["limited"].lower(*page["one_lane"].qudits)
    pulses = sorted((e.start, e.end) for e in limited.schedule if e.kind == "drive")
    assert pulses[0][1] <= pulses[1][0]
    assert page["row_two"]["duration_cycles"] - row["duration_cycles"] == 250
    desc = _bars_desc("the neutral-atom round on two atoms", row, names).replace(
        "Every line is idle for most of the round.",
        "The imaging lines are busy for almost all of the round; the drive lines idle for "
        "most of it.",
    )
    save_themed(
        lambda p: _lines_figure(row, names, p, height_in=1.9),
        "resources_atoms",
        title="Busy and idle time on each line of the round on two atoms",
        desc=desc,
    )


def main() -> None:
    page = page_namespace("schedule_resources.rst")
    resources_round(page)
    resources_at_once(page)


def cat_qubits() -> None:
    page = page_namespace("schedule_resources.rst", target="cat-qubits")
    resources_parity(page)
    cat_claims(page)


def neutral_atoms() -> None:
    resources_atoms(page_namespace("schedule_resources.rst", target="neutral-atoms"))


if __name__ == "__main__":
    main()
    cat_qubits()
    neutral_atoms()
