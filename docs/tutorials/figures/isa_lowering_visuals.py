# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Lowering to Your Controller's Instruction Set"
tutorial that show the pass at work, beside the wiring and the schedule of
``isa_lowering.py``.

Usage: python docs/tutorials/figures/isa_lowering_visuals.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code, with the pass
of ``examples/isa_lowering/toy_isa.py`` it shows, and writes, each with its
``-dark`` twin, next to this file:

- ``lowering_units-step01.svg`` to ``lowering_units-step04.svg``, the stills
  of the ``step-figure`` that goes through ``lower(program)`` one unit at a
  time: the export's events, the listing so far, and the cycle the
  sequencer has reached;
- ``tone_changes.svg``, the drive's tone at each drive of the export, and
  the instructions the listing writes to go from one to the next.

The stills take each unit through the pass's own functions, ``units``,
``EMIT`` and ``branch``, as ``lower`` does; the script checks that the
pieces make the page's listing, and the tone figure that each phase shift
the listing writes is the difference of the export's phases.
"""

import math
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from _style import HERE, WIDTH_IN, page_namespace, save_themed
from _timeline import Timeline
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(HERE.parents[2] / "examples" / "isa_lowering"))

import toy_isa  # noqa: E402

PAGE = "isa_lowering.rst"
# The listing's pulse instructions, by the kind of export event each issues.
PULSE_OPS = toy_isa.PULSES


@dataclass(frozen=True)
class Unit:
    kind: str
    number: int
    members: list
    code: list[str]
    listing: list[str]
    now: int


def units_of(program) -> tuple[object, list[Unit]]:
    """The toy program of *program*, and what each unit adds to it, from
    the pass's own functions in the order ``lower`` calls them."""
    toy = toy_isa.ToyProgram(program)
    found = []
    for (kind, number), members in toy_isa.units(program):
        start = len(toy.code)
        if kind == "branch":
            toy_isa.branch(toy, number, members)
        else:
            toy_isa.EMIT[members[0]["kind"]](toy, members[0])
        found.append(Unit(kind, number, members, toy.code[start:], str(toy).splitlines(), toy.now))
    return toy, found


def said(line: str) -> str:
    """An instruction of the listing, for a description."""
    op, *args = line.split()
    if op in PULSE_OPS and PULSE_OPS[op] == "readout":
        return f"an acquisition of {args[1]} on {args[0]} at gain {args[2]} into {args[3]}"
    if op in PULSE_OPS:
        return f"a pulse of {args[1]} on {args[0]} at gain {args[2]}"
    if line.endswith(":"):
        return f"the label {line[:-1]}"
    return line


_COUNTS = {1: "a", 2: "two", 3: "three", 4: "four"}
_WORDS = {"wait": "wait", "sync": "sync", "frame_update": "tone update"}


def _kinds(folded) -> str:
    """The folded events by kind, in words, with the arm of any that is in a branch."""
    parts = []
    for kind in dict.fromkeys(e["kind"] for e in folded):
        mine = [e for e in folded if e["kind"] == kind]
        words = f"{_COUNTS[len(mine)]} {_WORDS[kind]}{'s' if len(mine) > 1 else ''}"
        arms = {(c["readouts"][0], c["arm"]) for e in mine for c in e["conditions"]}
        if len(arms) == 1 and all(e["conditions"] for e in mine):
            ((readout, arm),) = arms
            words += f" in the arm where m{readout} is {'set' if arm else 'not set'}"
        parts.append(words)
    return ", ".join(parts[:-1]) + f" and {parts[-1]}" if len(parts) > 1 else parts[0]


def _pane(fig, rect, height_in):
    ax = fig.add_axes(rect)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, height_in)
    return ax


def lowering_units(page) -> None:
    program, scheduled = page["program"], page["scheduled"]
    toy, found = units_of(program)
    # The pieces make the page's listing, and the pass's own result.
    assert str(toy).splitlines() == page["listing"] == str(page["toy"]).splitlines()
    events = sorted(program["events"], key=lambda e: e["index"])
    folded = [e for e in events if e["kind"] in toy_isa.FOLDED]
    issued = {e["index"] for u in found for e in u.members}
    assert issued | {e["index"] for e in folded} == {e["index"] for e in events}
    assert not issued & {e["index"] for e in folded}
    step = program["limits"]["cycles_per_timestep"]
    feedback = program["limits"]["feedback_latency_cycles"]
    (readout,) = (e for e in events if e["kind"] == "readout")
    (branch,) = (u for u in found if u.kind == "branch")
    bit = f"m{readout['index']}"
    # The page's notes: the branch waits out the readout and the latency, the
    # Gaussians share w0, and the second x90 sets the detuned frequency.
    assert branch.code[0] == f"wait {(readout['duration_cycles'] + feedback) // step}"
    assert branch.code[1] == f"branch !{bit} end{branch.number}"
    pulses = [line for line in toy.code if line.split()[0] in PULSE_OPS]
    drive_op = next(op for op, kind in PULSE_OPS.items() if kind == "drive")
    assert {line.split()[2] for line in pulses if line.startswith(drive_op)} == {"w0"}
    # Only a wait moves the cycle the sequencer has reached.
    now = 0
    for unit in found:
        waits = [int(line.split()[1]) for line in unit.code if line.split()[0] == "wait"]
        now += sum(waits) * step
        assert unit.now == now, (unit.now, now)
    detuned = next(e for e in events if e["kind"] == "drive" and e["phase_rad"])
    assert f"set_freq ch0 {detuned['frequency_hz']:.0f}" in found[1].code

    timeline = Timeline.of(scheduled)
    lane_of = {name: line for name, line in toy.channels.items()}
    names = {line: f"{name}  {toy.wiring[line].label}" for name, line in lane_of.items()}
    end = max(e["end_cycles"] for e in events)
    clock = program["clock_ghz"]
    member = {e["index"]: k for k, u in enumerate(found) for e in u.members}
    final = found[-1].listing
    head_rows = sum(1 for line in final if line.startswith("."))

    def row_text(e) -> str:
        text = f"{e['index']}  {e['kind']} at {e['start_cycles']}"
        if e["conditions"]:
            (c,) = e["conditions"]
            assert c["test"] == "is_set"
            text += f", if {'' if c['arm'] else 'not '}m{c['readouts'][0]}"
        return text + (": folded" if e in folded else "")

    def figure(p, k: int):
        unit = found[k]
        height, pane = 3.25, 1.95
        fig = plt.figure(figsize=(WIDTH_IN, height))
        strip = fig.add_axes((0.2, (pane + 0.36) / height, 0.78, 0.82 / height))
        for side in ("left", "top", "right"):
            strip.spines[side].set_visible(False)
        strip.spines["bottom"].set_color(p.rule)
        strip.set_yticks([])
        strip.grid(axis="y", visible=False)
        strip.grid(axis="x", color=p.grid, lw=0.8)
        strip.set_xlim(-4, end + 6)
        strip.set_ylim(-1.0, 0.18)
        ticks = sorted({e["start_cycles"] for e in events} | {end})
        strip.set_xticks(ticks)
        strip.tick_params(axis="x", labelsize=8)
        strip.set_xlabel(f"cycles of the {clock:g} GHz clock", loc="right", labelpad=1, fontsize=8)
        bases = {line: -0.45 - 0.5 * n for n, line in enumerate(sorted(names))}
        peak = {}
        for pl in timeline.pulses:
            peak[pl.kind] = max(peak.get(pl.kind, 0.0), float(np.max(np.hypot(pl.i, pl.q))))
        starts = {
            (e["line"], e["start_cycles"]): e["index"] for e in events if e["line"] is not None
        }
        for line, base in bases.items():
            strip.axhline(base, color=p.grid, lw=0.8, zorder=0)
            strip.text(-0.015, base + 0.12, names[line], transform=strip.get_yaxis_transform(),
                       ha="right", va="center", fontsize=8, color=p.text)  # fmt: skip
        for pl in timeline.pulses:
            line = pl.lane[1]
            index = starts[(line, round(pl.start_ns * clock))]
            at = member[index]
            weight = 1.0 if at == k else 0.6 if at < k else 0.22
            color = p.drive if pl.kind == "drive" else p.readout
            mag = np.hypot(pl.i, pl.q) / peak[pl.kind] * 0.3
            t = np.asarray(pl.t_ns) * clock
            base = bases[line]
            strip.fill_between(t, base, base + mag, color=color, lw=0, alpha=p.fill_alpha * weight)
            strip.plot(t, base + mag, color=color, lw=1.3 if at == k else 1.0, alpha=weight,
                       ls=(0, (3, 1.8)) if pl.conditional else "solid")  # fmt: skip
        for e in events:
            if e["kind"] == "wait":
                y = bases[e["line"]] + 0.06
                strip.plot([e["start_cycles"], e["end_cycles"]], [y, y], color=p.muted, lw=0.9)
                for x in (e["start_cycles"], e["end_cycles"]):
                    strip.plot([x, x], [y - 0.03, y + 0.03], color=p.muted, lw=0.9)
        strip.axvline(unit.now, color=p.text, lw=1.0, alpha=0.6, zorder=5)
        late = unit.now > 0.6 * end
        strip.text(unit.now + (-4 if late else 4), 0.08, f"sequencer at cycle {unit.now}",
                   ha="right" if late else "left", va="center", fontsize=8,
                   color=p.text)  # fmt: skip

        rows_in = 0.158
        left = _pane(fig, (0.02, 0.0, 0.42, pane / height), pane)
        top = pane - 0.12
        left.text(0, top, "program['events']", fontsize=8.5, color=p.text, va="center")
        for n, e in enumerate(events):
            on = e["index"] in {m["index"] for m in unit.members}
            seen = e not in folded and member[e["index"]] <= k
            left.text(
                0, top - rows_in * (n + 1.3), ("▸ " if on else "   ") + row_text(e),
                fontsize=8.5, va="center", color=p.text if seen else p.muted,
                fontweight="bold" if on else "normal",
            )  # fmt: skip
        left.text(
            0, top - rows_in * (len(events) + 2.4),
            "folded: already in the start times\nand in each pulse's tone",
            fontsize=8, va="center", color=p.muted, linespacing=1.3,
        )  # fmt: skip

        right = _pane(fig, (0.46, 0.0, 0.54, pane / height), pane)
        right.text(0, top, "the listing so far", fontsize=8.5, color=p.text, va="center")
        listing = unit.listing
        heads = [line for line in listing if line.startswith(".")]
        code = [line for line in listing if not line.startswith(".")]
        new = len(code) - len(unit.code)
        for n, prefix in enumerate((".chan", ".wave")):
            right.text(0, top - rows_in * (n + 1.3),
                       "   ".join(h for h in heads if h.startswith(prefix)), fontsize=8,
                       va="center", color=p.muted)  # fmt: skip
        rows = len(final) - head_rows
        half = (rows + 1) // 2
        for n, line in enumerate(code):
            column, row = divmod(n, half)
            on = n >= new
            right.text(
                0.5 * column, top - rows_in * (row + 3.5), ("▸ " if on else "   ") + line,
                fontsize=8.5, va="center", color=p.text, fontweight="bold" if on else "normal",
            )  # fmt: skip
        return fig

    def what(unit: Unit) -> str:
        if unit.kind == "branch":
            (e,) = unit.members
            return (
                f"branch {unit.number}, event {e['index']}: the drive at cycle "
                f"{e['start_cycles']} that is sent only when {bit} is set"
            )
        (e,) = unit.members
        return f"event {e['index']}, the {e['kind']} at cycle {e['start_cycles']}"

    for k, unit in enumerate(found):
        desc = (
            f"Unit {k + 1} of {len(found)} of lower(program). On top, the schedule on channels "
            f"{' and '.join(toy.channels)}, with the sequencer at cycle {unit.now}; below, the "
            f"export's events and the listing so far. This unit is {what(unit)}. It adds "
            f"{len(unit.code)} instructions: " + "; ".join(said(line) for line in unit.code) + "."
        )
        if k == len(found) - 1:
            desc += (
                f" The listing is complete, {len(toy.code)} instructions under its "
                f"{head_rows} lines of channels and waveforms. Events "
                + ", ".join(str(e["index"]) for e in folded[:-1])
                + f" and {folded[-1]['index']}, {_kinds(folded)}, are folded: they issue nothing."
            )
        save_themed(
            lambda p, k=k: figure(p, k),
            f"lowering_units-step{k + 1:02d}",
            title=f"lower(program), unit {k + 1} of {len(found)}",
            desc=desc,
        )


def tone_changes(page) -> None:
    program, toy = page["program"], page["toy"]
    events = sorted(program["events"], key=lambda e: e["index"])
    drives = [e for e in events if e["kind"] == "drive"]
    (wait,) = (e for e in events if e["kind"] == "wait")
    (line,) = (ln for ln in program["lines"] if ln["role"] == "drive")
    native = line["native_frequency_hz"]
    channel = next(name for name, n in toy.channels.items() if n == line["line"])
    first, second, flip = drives
    detuning = second["frequency_hz"] - native
    # The page's sums: the frequency change takes effect at the second x90,
    # so the wait before it gains nothing and the folded quarter turn is all;
    # then the second x90 at the detuned frequency.
    assert abs(second["phase_rad"] - math.pi / 2) < 1e-9
    # From the second x90's start to the flip's, at the detuned frequency.
    apart = flip["start_cycles"] - second["start_cycles"]
    during = 2 * math.pi * detuning * apart / program["clock_ghz"] * 1e-9
    # The export lists a phase in (-π, π], so the sum holds up to whole turns.
    turned = flip["phase_rad"] - second["phase_rad"] - during
    assert abs(math.remainder(turned, 2 * math.pi)) < 1e-9
    assert first["phase_rad"] == 0 and flip["frequency_hz"] == first["frequency_hz"] == native

    # The listing's instructions on the drive's channel between one pulse and the next.
    drive_op = next(op for op, kind in PULSE_OPS.items() if kind == "drive")
    between = [[]]
    for instruction in toy.code:
        op, *args = instruction.split()
        if op == drive_op and args[0] == channel:
            between.append([])
        elif op in ("set_freq", "shift_phase") and args[0] == channel:
            between[-1].append(instruction)
    assert len(between) == len(drives) + 1
    phases = [first["phase_rad"]]
    for k, e in enumerate(drives):
        shifts = [float(i.split()[2]) for i in between[k] if i.startswith("shift_phase")]
        if k:
            assert (
                abs(sum(shifts) - math.remainder(e["phase_rad"] - phases[-1], 2 * math.pi)) < 1e-6
            )
        phases.append(e["phase_rad"])
        sets = [float(i.split()[2]) for i in between[k] if i.startswith("set_freq")]
        assert sets == (
            [e["frequency_hz"]]
            if k == 0 or e["frequency_hz"] != drives[k - 1]["frequency_hz"]
            else []
        )
    restore = [float(i.split()[2]) for i in between[-1]]
    after = math.remainder(phases[-1] + sum(restore), 2 * math.pi)
    # What follows the branch does not depend on its outcome.
    assert abs(after - second["phase_rad"]) < 1e-6
    assert toy.frames[channel] == (None, second["phase_rad"])
    mhz = detuning / 1e6
    pulse_ns = apart / program["clock_ghz"]
    sums = [
        "",
        "π/2 (the change takes effect here)",
        f"2π × {mhz:g} MHz × {pulse_ns:g} ns",
        "back to the phase before the branch",
    ]
    bit = f"m{flip['conditions'][0]['readouts'][0]}"
    cards = [
        (
            f"event {e['index']}: drive at {e['start_cycles']}"
            + (f", if {bit}" if e["conditions"] else ""),
            [f"{e['frequency_hz'] / 1e9:.3f} GHz", f"{e['phase_rad']:.6f} rad"],
        )
        for e in drives
    ]
    cards.append(
        (
            f"after end{flip['conditions'][0]['branch']}",
            ["set by the next pulse", f"{after:.6f} rad"],
        )
    )

    def figure(p):
        fig, ax = plt.subplots(figsize=(WIDTH_IN, 1.6))
        fig.subplots_adjust(0, 0, 1, 1)
        ax.axis("off")
        ax.set_xlim(0, WIDTH_IN)
        ax.set_ylim(0.1, 1.7)
        w, h, y = 1.38, 0.7, 0.2
        xs = [0.08 + k * (WIDTH_IN - 0.16 - w) / (len(cards) - 1) for k in range(len(cards))]
        for x, (title, lines) in zip(xs, cards, strict=True):
            ax.add_patch(
                FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                               fc="none", ec=p.drive, lw=1.2,
                               ls=(0, (3, 1.8)) if bit in title else "solid")
            )  # fmt: skip
            ax.text(x + w / 2, y + h - 0.15, title, ha="center", va="center", fontsize=8,
                    color=p.text)  # fmt: skip
            for n, text in enumerate(lines):
                ax.text(x + w / 2, y + h - 0.36 - 0.17 * n, text, ha="center", va="center",
                        fontsize=8, color=p.muted)  # fmt: skip
        for k in range(1, len(cards)):
            a, b = xs[k - 1] + w, xs[k]
            ax.add_patch(
                FancyArrowPatch((a + 0.03, y + h / 2), (b - 0.03, y + h / 2),
                                arrowstyle="-|>,head_length=4,head_width=2.2", color=p.muted,
                                lw=1.0, shrinkA=0, shrinkB=0)
            )  # fmt: skip
            words = between[k] if k < len(drives) else between[-1]
            for n, instruction in enumerate(words):
                ax.text((a + b) / 2, y + h + 0.17 + 0.17 * (len(words) - 1 - n), instruction,
                        ha="center", va="center", fontsize=8, color=p.text)  # fmt: skip
            ax.text((a + b) / 2, y + h + 0.17 + 0.17 * len(words), sums[k], ha="center",
                    va="center", fontsize=8, color=p.drive)  # fmt: skip
        return fig

    said = []
    for k, e in enumerate(drives):
        words = between[k + 1]
        when = f", only if {bit} is set" if e["conditions"] else ""
        said.append(
            f"Event {e['index']}, the drive at cycle {e['start_cycles']}{when}: "
            f"{e['frequency_hz'] / 1e9:.3f} GHz, {e['phase_rad']:.6f} rad; then "
            f"{' and '.join(words)}, {sums[k + 1]}."
        )
    said.append(
        f"After end{flip['conditions'][0]['branch']} the phase is {after:.6f} rad, and the next "
        "pulse sets the frequency."
    )
    alt = (
        f"Diagram of the drive's tone on {channel} at each drive of the export, and the "
        "instructions the listing writes between them. " + " ".join(said)
    )
    save_themed(figure, "tone_changes", title="The drive's tone at each pulse", desc=alt)


def main() -> None:
    page = page_namespace(PAGE)
    lowering_units(page)
    tone_changes(page)


if __name__ == "__main__":
    main()
