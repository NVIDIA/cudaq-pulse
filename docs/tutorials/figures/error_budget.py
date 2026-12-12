# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Budgeting a Round's Errors from Coherence and Readout" tutorial.

Usage: python docs/tutorials/figures/error_budget.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file:

- ``error_budget_round.svg``, the budget of each qudit of the transmon
  round, from the page's ``budget``;

and, from the cat-qubit tab:

- ``error_budget_parity.svg``, the budget of the storage and the ancilla.
"""

from _style import end_label, page_namespace, plot_axes, save_themed

_PARTS = ("idle decay", "idle dephasing", "pulse time, a bound", "readout")


def _figure(rows, p, height_in):
    styles = {
        "idle decay": (p.drive, None),
        "idle dephasing": (p.q, None),
        "pulse time, a bound": ("none", "////"),
        "readout": (p.readout, None),
    }
    labels = list(rows)
    fig, ax = plot_axes(p, height_in=height_in)
    for y, label in enumerate(reversed(labels)):
        left = 0.0
        for part, value in zip(_PARTS, rows[label], strict=True):
            if value <= 0:
                continue
            face, hatch = styles[part]
            edge = p.rule if face == "none" else face
            ax.barh(
                y, value, left=left, height=0.56, color=face, edgecolor=edge, hatch=hatch, lw=0.8
            )
            left += value
        end_label(ax, left, y, f"{100 * left:.2f}%", p.text)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(list(reversed(labels)), color=p.text)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    top = max(sum(parts) for parts in rows.values())
    ax.set_xlim(0, top * 1.18)
    ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:g}%")
    ax.set_xlabel(
        "error a round; green: idle decay, blue: idle dephasing, hatched: pulse-time bound, "
        "rose: readout"
    )
    ax.grid(False)
    return fig


def _desc(what, rows) -> str:
    parts = "; ".join(
        f"{label}: "
        + ", ".join(f"{name} {100 * v:.2f}%" for name, v in zip(_PARTS, values, strict=True))
        + f", {100 * sum(values):.2f}% in all"
        for label, values in rows.items()
    )
    return f"One bar per qudit of {what}, its error a round split into its parts: {parts}."


def error_budget_round(page) -> None:
    rows = page["rows"]
    sums = {label: sum(parts) for label, parts in rows.items()}
    data = [label for label in rows if label.startswith("D")]
    # The page's notes.
    assert all(1.5e-2 <= sums[label] <= 2.8e-2 for label in data)
    assert all(rows[label][3] == 0 for label in data)
    assert max(rows, key=lambda label: rows[label][2]) == "Z2"
    assert rows["Z2"][3] < rows["Z2"][0]
    exposure = page["many"].exposure
    d5 = [row for row in exposure if page["names"][row.qudit] == "D5"]
    assert sorted(row.rounds for row in d5) == [1, 99]
    assert len({row.decay for row in d5}) == 1
    assert abs(page["relaxed"] - (1 - page["thermal"]) * page["decay"]) < 1e-6
    save_themed(
        lambda p: _figure(rows, p, 2.4),
        "error_budget_round",
        title="The error budget of each qudit of the round",
        desc=_desc("the transmon round", rows),
    )


def error_budget_parity(page) -> None:
    rows = page["rows"]
    sums = {label: sum(parts) for label, parts in rows.items()}
    # The page's notes.
    assert 4.5 < sums["A01"] / sums["C0"] < 5.5
    assert rows["C0"][3] == 0 and max(rows["A01"]) == rows["A01"][3]
    names = page["names"]
    storage_rows = [row for row in page["many"].exposure if names[row.qudit] == "C0"]
    outside = next(row for row in storage_rows if row.loop is None)
    inside = next(row for row in storage_rows if row.loop is not None)
    assert inside.rounds == 100 and outside.cycles / page["system"].clock_ghz == 20.0
    assert abs(page["lost"] / (page["beta"] ** 2 * page["held"].exposure[0].decay) - 1) < 1e-3
    save_themed(
        lambda p: _figure(rows, p, 1.4),
        "error_budget_parity",
        title="The error budget of the storage and its ancilla",
        desc=_desc("the cat-qubit parity round", rows),
    )


def main() -> None:
    error_budget_round(page_namespace("error_budget.rst"))


def cat_qubits() -> None:
    error_budget_parity(page_namespace("error_budget.rst", target="cat-qubits"))


if __name__ == "__main__":
    main()
    cat_qubits()
