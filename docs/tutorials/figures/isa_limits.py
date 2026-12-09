# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Getting More out of Your Controller's Instruction Set" tutorial.

Usage: python docs/tutorials/figures/isa_limits.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code, lowers its
programs with ``examples/isa_lowering/toy_isa.py``, and writes next to this
file:

- ``toy_flow.json``: each animated program's listings, the cycle its bits are
  ready on each controller, its decoder call, and, for each outcome, every
  instruction the emulated controllers issue (``toy_isa.run``) with the
  sentence the animation shows at each moment. ``docs/_static/toy-flow.js``
  plays it.
- ``controller_memory.json``: what each of the page's programs uses of a toy
  controller's instruction memory, waveform memory and oscillators, against
  the description's limits, and whether the compiler refuses it.
  ``docs/_static/mem-gauge.js`` draws it.
- ``isa_feedback.svg`` and ``isa_deadline.svg``, each with its ``-dark``
  twin: the branch on another controller's readout, as the default schedule
  places it on the page's two toy controllers, and the page's QEC round with
  its decoder deadline. The feedback figure is what readers without
  JavaScript see in place of the flip_other animation.
- ``correct_across.svg``, ``controller_memory-train.svg`` and
  ``controller_memory-rabi.svg``, each with its ``-dark`` twin: the stills of
  the correct_across animation and of the page's two memory gauges, drawn
  from the same data, that the cards of ``docs/visuals.rst`` show.
"""

import dataclasses
import json
import sys

import matplotlib.pyplot as plt
from _style import HERE, WIDTH_IN, output_dir, page_namespace, plot_axes, save_themed
from _timeline import Timeline, draw
from matplotlib.patches import Rectangle

sys.path.insert(0, str(HERE.parents[2] / "examples" / "isa_lowering"))

import cudaq_pulse as pulse  # noqa: E402
from cudaq_pulse.controller import ControllerLimitError  # noqa: E402
from toy_isa import lower, peer_latency, ready_cycles, run  # noqa: E402

PAGE = "isa_limits.rst"


def write_json(name: str, data: dict) -> None:
    text = json.dumps(data, indent=1, ensure_ascii=False)
    (output_dir(HERE) / name).write_text(text + "\n")


# ── The data-flow animation ───────────────────────────────────────────


def qudit_of(program, channel: str) -> int:
    label = program.wiring[program.channels[channel]].label
    return int(label.split("q")[1])


def controllers_of(qpu, programs) -> list[dict]:
    """Each controller: the qudits it is wired to, and its listing and
    channels in this program."""
    found = []
    for number, controller in enumerate(qpu.control_system.controllers):
        wired = set()
        for line in (*controller.drive_lines, *controller.readout_lines):
            wired.update(line.qudits)

        program = programs[number]
        channels = []
        for name, line in program.channels.items():
            role = program.wiring[line].label.split()[0]
            channels.append({"name": name, "role": role, "qudit": qudit_of(program, name)})

        found.append(
            {
                "id": number,
                "model": controller.model,
                "qudits": sorted(wired),
                "listing": program.code,
                "channels": channels,
            }
        )
    return found


def branches_on(program, bit: str) -> bool:
    for instruction in program.code:
        op, *args = instruction.split()
        if op == "branch" and args[0].removeprefix("!") == bit:
            return True
    return False


def bits_of(programs) -> list[dict]:
    """Each acquired bit: its controller, when its acquisition ends, and
    when it is ready there and on each other controller that branches on it."""
    by_number = {program.controller: program for program in programs}
    found = []
    for bit, (reader, ready) in sorted(ready_cycles(programs).items()):
        sender = by_number[reader]
        feedback = sender.limits.get("feedback_latency_cycles") or 0
        peers = []
        for other, program in by_number.items():
            if other != reader and branches_on(program, bit):
                at = ready + peer_latency(sender, other)
                peers.append({"controller": other, "ready_cycles": at})
        found.append(
            {
                "name": bit,
                "controller": reader,
                "ends_cycles": ready - feedback,
                "ready_cycles": ready,
                "peers": peers,
            }
        )
    return found


def calls_of(parts, clock_ghz: float) -> list[dict]:
    """Each decoder call: who submits which bits, the deadline, and which
    controllers take the answer."""
    found = []
    first = parts[0]
    for call in first.get("calls") or []:
        link = first["links"][str(call["link"])]
        submits, answers = [], []
        for part in parts:
            for event in part["events"]:
                if event["kind"] == "submit" and event["start_cycles"] == call["submit_cycles"]:
                    submits.append((part["controller"], event))
                if event["kind"] == "answer" and event["start_cycles"] == call["taken_cycles"]:
                    answers.append((part["controller"], event))
        ((sender, submit),) = submits
        _, answer = answers[0]
        sent = call["submit_cycles"] + call["submit_duration_cycles"]
        timeout = round(answer["timeout_ns"] * clock_ghz)
        found.append(
            {
                "link": call["link"],
                "name": link["name"],
                "controller": sender,
                "bits": [f"m{m}" for m in submit["measurements"]],
                "answer": f"a{answer['index']}",
                "submit_cycles": call["submit_cycles"],
                "sent_cycles": sent,
                "deadline_cycles": sent + timeout,
                "taken_cycles": call["taken_cycles"],
                "takers": [controller for controller, _ in answers],
            }
        )
    return found


def pulses_of(programs, issued) -> list[dict]:
    """The pulses one outcome plays, from the instructions issued."""
    found = []
    for step in issued:
        if not step.plays():
            continue
        program = programs[step.controller]
        op, channel, waveform, *rest = step.instruction.split()
        samples = program.waveforms[int(waveform.removeprefix("w"))]
        pulse_ = {
            "controller": step.controller,
            "channel": channel,
            "qudit": qudit_of(program, channel),
            "kind": "readout" if op == "acquire" else "drive",
            "start_cycles": step.start_cycles,
            "duration_cycles": len(samples),
        }
        if op == "acquire":
            pulse_["bit"] = rest[-1]
        found.append(pulse_)
    return found


def drives(pulses) -> set[tuple[int, int, int]]:
    return {
        (p["controller"], p["qudit"], p["start_cycles"]) for p in pulses if p["kind"] == "drive"
    }


def effect(played, others) -> str:
    """What an outcome does that another doesn't: the drives it plays or skips."""
    words = []
    for controller, qudit, _ in sorted(played - others):
        words.append(f"controller {controller} drives q{qudit}")
    for controller, qudit, _ in sorted(others - played):
        words.append(f"controller {controller} skips its drive on q{qudit}")
    return " and ".join(words)


def moments(scene: dict, shot: dict, others: set) -> list[list]:
    """The sentences the animation shows, each from the cycle it starts at."""
    said = []
    reads = [p for p in shot["pulses"] if p["kind"] == "readout"]
    names = " and ".join(p["bit"] for p in reads)
    qudits = " and ".join(f"q{p['qudit']}" for p in reads)
    end = reads[0]["start_cycles"] + reads[0]["duration_cycles"]
    said.append([0, f"Controller {reads[0]['controller']} acquires {names} from {qudits}."])

    feedback = scene["bits"][0]["ready_cycles"] - scene["bits"][0]["ends_cycles"]
    which = "Each bit" if len(reads) > 1 else names
    said.append(
        [
            end,
            f"The acquisition ends at {end}. {which} takes {feedback} cycles of feedback latency.",
        ]
    )

    for call in scene["calls"]:
        bits = " ".join(call["bits"])
        said.append(
            [
                call["submit_cycles"],
                f"submit sends {bits} over link L{call['link']} to the {call['name']}.",
            ]
        )
        window = call["deadline_cycles"] - call["sent_cycles"]
        said.append(
            [
                call["sent_cycles"],
                f"The answer may come any time in the next {window} cycles.",
            ]
        )
        takers = " and ".join(str(c) for c in call["takers"])
        if shot["outcomes"].get(f"{call['answer']}.ok"):
            value = shot["outcomes"].get(call["answer"], 0)
            got = f"the answer is there, {call['answer']} = {value}"
        else:
            got = f"no answer, so {call['answer']}.ok = 0"
        said.append(
            [
                call["taken_cycles"],
                f"Controllers {takers} poll at {call['taken_cycles']}: {got}. "
                f"Then {effect(drives(shot['pulses']), others)}.",
            ]
        )

    if not scene["calls"]:
        for bit in scene["bits"]:
            for peer in bit["peers"]:
                hop = peer["ready_cycles"] - bit["ready_cycles"]
                said.append(
                    [
                        bit["ready_cycles"],
                        f"{bit['name']} is on the bus at {bit['ready_cycles']}. "
                        f"It reaches controller {peer['controller']} {hop} cycles later.",
                    ]
                )
                value = shot["outcomes"].get(bit["name"], 0)
                said.append(
                    [
                        peer["ready_cycles"],
                        f"Controller {peer['controller']}'s wait ends at "
                        f"{peer['ready_cycles']}. It branches on {bit['name']} = {value}, "
                        f"so {effect(drives(shot['pulses']), others)}.",
                    ]
                )
    return said


def scene(name: str, title: str, qpu, scheduled, outcomes: list[tuple[str, dict]]) -> dict:
    parts = [scheduled.export_to_controller(controller=n) for n in range(2)]
    programs = [lower(part) for part in parts]
    clock_ghz = parts[0]["clock_ghz"]
    data = {
        "name": name,
        "title": title,
        "clock_ghz": clock_ghz,
        "controllers": controllers_of(qpu, programs),
        "bits": bits_of(programs),
        "calls": calls_of(parts, clock_ghz),
        "shots": [],
    }

    shots = []
    for label, chosen in outcomes:
        issued = run(programs, chosen)
        steps = [[s.controller, s.start_cycles, s.counter] for s in issued]
        shots.append(
            {
                "label": label,
                "outcomes": chosen,
                "issued": steps,
                "pulses": pulses_of(programs, issued),
            }
        )

    ends = []
    for shot in shots:
        others = set()
        for other in shots:
            if other is not shot:
                others |= drives(other["pulses"])
        played = drives(shot["pulses"])
        shot["label"] = f"{shot['label']}, {effect(played, others)}."
        shot["moments"] = moments(data, shot, others)
        for p in shot["pulses"]:
            ends.append(p["start_cycles"] + p["duration_cycles"])
        data["shots"].append(shot)
    data["end_cycles"] = max(ends)
    return data


def flow(page: dict) -> dict:
    qpu, q0, q1, q2 = page["qpu"], page["q0"], page["q1"], page["q2"]
    feedback = scene(
        "flip_other",
        "A branch on another controller's readout",
        qpu,
        page["split"],
        [("If m0 reads 1", {"m0": 1}), ("If m0 reads 0", {"m0": 0})],
    )
    compiled = pulse.compile(page["correct_across"], quantum_system=qpu)
    decoder = scene(
        "correct_across",
        "A decoder between two controllers",
        qpu,
        compiled.lower(q0, q1, q2),
        [
            ("If the answer is in time with a3 = 1", {"a3.ok": 1, "a3": 1}),
            ("If the answer is late", {"a3.ok": 0, "a3": 0}),
        ],
    )
    return {"source": f"docs/tutorials/{PAGE}", "scenes": [feedback, decoder]}


# ── The memory gauges ─────────────────────────────────────────────────


def usage(exports) -> dict:
    """The pulses one program issues, its waveform table's entries, and the
    tone frequencies on its line, over every program a kernel lowers to
    (the points of a sweep share one table)."""
    entries: dict[int, int] = {}
    frequencies = set()
    pulses = 0
    for export in exports:
        toy = lower(export)
        for number, samples in enumerate(toy.waveforms):
            entries[number] = len(samples)
        played = [e for e in export["events"] if e["kind"] in ("drive", "readout")]
        for event in played:
            frequencies.add(event["frequency_hz"])
        pulses = max(pulses, len(played))
    sizes = [entries[k] for k in sorted(entries)]
    return {
        "pulses": pulses,
        "samples": sum(sizes),
        "entries": sizes,
        "frequencies": len(frequencies),
    }


def refused(qpu, kernel, *args, control_system=None) -> bool:
    """Whether the compiler refuses *kernel* on the toy controllers."""
    compiled = pulse.compile(kernel, quantum_system=qpu, control_system=control_system)
    try:
        compiled.lower(qpu.qudits[0], *args)
    except ControllerLimitError:
        return True
    return False


def memory(page: dict) -> dict:
    qpu, q0, first, second = page["qpu"], page["q0"], page["first"], page["second"]
    looping = page["looping"]
    roomy = dataclasses.replace(
        first,
        max_pulses=10**6,
        waveform_memory_samples=10**6,
        max_frequencies_per_line=10**3,
    )
    roomy_system = pulse.ControlSystem(
        controllers=[roomy, second],
        reference_clock_ghz=qpu.control_system.reference_clock_ghz,
    )

    def measured(kernel, *points, control_system=roomy_system):
        compiled = pulse.compile(kernel, quantum_system=qpu, control_system=control_system)
        return [compiled.lower(q0, *point).export_to_controller() for point in points]

    rows = []
    sweep = measured(page["rabi"], (0.2,), (0.4,), control_system=None)
    gains = " and ".join(lower(p).code[-1].split()[-1] for p in sweep)
    rows.append(
        {
            "name": "rabi",
            "label": f"Rabi sweep at {gains}",
            "note": f"one entry, played at {gains}",
            **usage(sweep),
            "refused": refused(qpu, page["rabi"], 0.2),
        }
    )
    rows.append(
        {
            "name": "widths",
            "label": "30 pulse widths",
            **usage(measured(page["widths"], ())),
            "refused": refused(qpu, page["widths"]),
        }
    )
    rows.append(
        {
            "name": "hops",
            "label": "3 frequencies on one line",
            **usage(measured(page["hops"], ())),
            "refused": refused(qpu, page["hops"]),
        }
    )
    train = usage(measured(page["train"], ()))
    rows.append(
        {
            "name": "train",
            "label": f"{train['pulses']:,}-pulse train, no loop",
            **train,
            "refused": refused(qpu, page["train"]),
        }
    )

    looped = measured(page["train"], (), control_system=looping)
    rolled = pulse.compile(page["train"], quantum_system=qpu, control_system=looping)
    loop = rolled.lower(q0).export_to_controller(version=2)["events"][0]
    body = [e for e in loop["body"] if e["kind"] in ("play", "readout")]
    rows.append(
        {
            "name": "train_loop",
            "label": f"{loop['trips']:,}-pulse train, with loop",
            "note": f"one body, {loop['trips']:,} trips",
            **usage(looped),
            "pulses": len(body),
            "refused": refused(qpu, page["train"], control_system=looping),
        }
    )

    limits = {
        "pulses": first.max_pulses,
        "samples": first.waveform_memory_samples,
        "frequencies": first.max_frequencies_per_line,
    }
    return {
        "source": f"docs/tutorials/{PAGE}",
        "model": first.model,
        "limits": limits,
        "rows": rows,
    }


# ── The static figures ────────────────────────────────────────────────


NAMES = {0: "q0", 1: "q1", 2: "q2"}


def feedback(page) -> None:
    timeline = Timeline.of(page["split"], names=NAMES)
    words = {}
    for pl in timeline.pulses:
        key = (pl.lane, round(pl.start_ns, 3))
        words[key] = ("play if m0 is 1", "left") if pl.conditional else "acquire into m0"
    forward = timeline.forwards[0]
    readout_end = forward.source[1]
    flip = forward.use[1]
    alt = (
        "Timeline of flip_other on two toy controllers, in nanoseconds of the 1 GHz clock. "
        f"Controller 0 acquires q0 from 0 to {readout_end:g} ns into bit m0. The bit is ready "
        f"on controller 0 {forward.feedback_ns:g} ns later, after its feedback latency, and "
        f"on controller 1 another {forward.peer_ns:g} ns later, after the peer latency. "
        f"Controller 1 plays the flip of q2 from {flip:g} ns, only when the bit is 1."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, syncs="groups"),
        "isa_feedback",
        title="An outcome read on one controller and branched on by another",
        desc=alt,
    )


def deadline(page) -> None:
    timeline = Timeline.of(page["qec"], names=NAMES)
    words = {}
    for pl in timeline.pulses:
        key = (pl.lane, round(pl.start_ns, 3))
        words[key] = ("flip if needed", "right") if pl.conditional else "syndrome"
    call = timeline.calls[0]
    alt = (
        "Timeline of one QEC round on the toy QPU: both syndromes are read at once on the "
        f"feedline's two tones, and the request leaves for the decoder at {call.submit_ns:g} ns. "
        f"The kernel waits for the answer with a {call.timeout_ns:g} ns timeout, plus the "
        f"link's {call.link['feedback_ns']:g} ns back, so it is due at {call.due_ns:g} ns. "
        "Two flips that play only on the shots that need them start there: the correction "
        "and the fallback."
    )
    save_themed(
        lambda p: draw(timeline, p, pulse_labels=words, breakdown=True),
        "isa_deadline",
        title="A QEC round with a decoder deadline, on the toy QPU",
        desc=alt,
    )


# ── The stills of the animations ──────────────────────────────────────

# The rows and columns of each memory gauge of the page, by its first row.
GAUGES = {
    "train": (("train", "train_loop"), ("pulses",)),
    "rabi": (("rabi", "widths", "hops"), ("samples", "frequencies")),
}
COLUMNS = {
    "pulses": ("instruction memory", "pulse", "pulses"),
    "samples": ("waveform memory", "sample", "samples"),
    "frequencies": ("oscillators", "frequency", "frequencies"),
}


def amount(value: int, key: str) -> str:
    _, one, many = COLUMNS[key]
    return f"{value:,} {one if value == 1 else many}"


# As in mem-gauge.js: the limit sits at this fraction of a track, and a use
# past the end is cut there, with its number.
LIMIT_AT = 0.7


def decoder_still(scene: dict) -> None:
    """The correct_across round as one picture: both outcomes' pulses, the
    decoder's window and the poll, from the data the animation shows."""
    lanes = []
    for controller in scene["controllers"]:
        for channel in controller["channels"]:
            lanes.append((controller["id"], channel["name"], channel["role"], channel["qudit"]))
    (call,) = scene["calls"]
    shots = scene["shots"]
    always = set.intersection(
        *({(p["controller"], p["channel"], p["start_cycles"]) for p in s["pulses"]} for s in shots)
    )
    words = {0: "if in time", 1: "if late"}

    def draw(p):
        fig, ax = plot_axes(p, height_in=2.5)
        rows = len(lanes) + 1
        y_of = {(c, ch): rows - 1 - i for i, (c, ch, _, _) in enumerate(lanes)}
        for c, ch, role, qudit in lanes:
            ax.text(
                -8,
                y_of[(c, ch)],
                f"controller {c} · q{qudit} {role}",
                ha="right",
                va="center",
                color=p.muted,
                fontsize=8.5,
            )
        ax.text(
            -8,
            0,
            f"link L{call['link']} · {call['name']}",
            ha="right",
            va="center",
            color=p.muted,
            fontsize=8.5,
        )
        seen = set()
        for number, shot in enumerate(shots):
            for pl in shot["pulses"]:
                key = (pl["controller"], pl["channel"], pl["start_cycles"])
                if key in seen:
                    continue
                seen.add(key)
                color = p.readout if pl["kind"] == "readout" else p.drive
                y = y_of[(pl["controller"], pl["channel"])]
                solid = key in always
                ax.add_patch(
                    Rectangle(
                        (pl["start_cycles"], y - 0.3),
                        pl["duration_cycles"],
                        0.6,
                        facecolor=color if solid else "none",
                        edgecolor=color,
                        linewidth=1.4,
                        linestyle="-" if solid else (0, (3, 2)),
                    )
                )
                label = pl.get("bit") or words[number]
                ax.text(
                    pl["start_cycles"] + pl["duration_cycles"] + 4,
                    y,
                    label,
                    va="center",
                    color=p.text,
                    fontsize=8,
                )
        ax.add_patch(
            Rectangle(
                (call["sent_cycles"], -0.3),
                call["deadline_cycles"] - call["sent_cycles"],
                0.6,
                facecolor=p.classical,
                alpha=p.fill_alpha,
                edgecolor=p.classical,
            )
        )
        ax.text(
            (call["sent_cycles"] + call["deadline_cycles"]) / 2,
            0,
            "answer window",
            ha="center",
            va="center",
            color=p.text,
            fontsize=8,
        )
        ax.plot([call["submit_cycles"]] * 2, [-0.35, 0.35], color=p.classical, linewidth=2)
        ax.axvline(call["taken_cycles"], color=p.muted, linewidth=0.9, linestyle=(0, (1, 2)))
        ax.text(
            call["taken_cycles"],
            rows - 0.35,
            f"poll at {call['taken_cycles']}",
            ha="center",
            va="bottom",
            color=p.muted,
            fontsize=8,
        )
        ax.set_xlim(0, scene["end_cycles"] + 60)
        ax.set_ylim(-0.7, rows - 0.1)
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel(f"cycles of the {scene['clock_ghz']:g} GHz clock")
        return fig

    pulses = [p for s in shots for p in s["pulses"] if p["kind"] == "drive"]
    desc = (
        f"The round of correct_across on two toy controllers, in cycles. Controller 0 reads "
        f"q0 and q1 from 0 to {shots[0]['pulses'][0]['duration_cycles']} into m0 and m1, and "
        f"submit sends them to the {call['name']} at {call['submit_cycles']}. Its answer may "
        f"come from {call['sent_cycles']} to the deadline at {call['deadline_cycles']}, and "
        f"both controllers poll at {call['taken_cycles']}. Outlined: the drives of one outcome "
        f"only, q{pulses[0]['qudit']} when the answer is in time and q{pulses[1]['qudit']} "
        "when it is late."
    )
    save_themed(draw, scene["name"], title=scene["title"], desc=desc)


def gauge_still(data: dict, first: str) -> None:
    """The memory gauges of the page whose first row is *first*, full, as
    mem-gauge.js shows them to a reader who asks for reduced motion."""
    rows, columns = GAUGES[first]
    by_name = {row["name"]: row for row in data["rows"]}
    shown = [by_name[name] for name in rows]

    def draw(p):
        fig, axs = plt.subplots(
            1, len(columns), figsize=(WIDTH_IN, 0.55 * len(shown) + 0.75), squeeze=False
        )
        for ax, key in zip(axs[0], columns, strict=True):
            limit = data["limits"][key]
            ax.set_title(f"{COLUMNS[key][0]}: holds {limit:,}", loc="left", color=p.text)
            for i, row in enumerate(shown):
                y = len(shown) - 1 - i
                scaled = row[key] / limit * LIMIT_AT
                reach = min(scaled, 1.0)
                color = p.readout if row[key] > limit else p.drive
                ax.add_patch(
                    Rectangle((0, y - 0.18), 1.0, 0.36, facecolor=p.grid, edgecolor="none")
                )
                ax.add_patch(
                    Rectangle((0, y - 0.18), reach, 0.36, facecolor=color, edgecolor="none")
                )
                text = f"{row['label']}: {amount(row[key], key)}"
                text += " (cut)" if scaled > 1 else ""
                text += ", refused" if row["refused"] and row[key] > limit else ""
                ax.text(0, y + 0.3, text, color=p.text, fontsize=8, va="bottom")
                ax.plot([LIMIT_AT] * 2, [y - 0.26, y + 0.26], color=p.text, linewidth=1.2)
            ax.set_xlim(0, 1.0)
            ax.set_ylim(-0.5, len(shown) - 0.1)
            ax.set_axis_off()
        fig.subplots_adjust(wspace=0.12)
        return fig

    parts = []
    for key in columns:
        uses = "; ".join(f"{row['label']}, {amount(row[key], key)}" for row in shown)
        limit = amount(data["limits"][key], key)
        parts.append(f"{COLUMNS[key][0].capitalize()}, {limit} at most: {uses}.")
    refused = [row["label"] for row in shown if row["refused"]]
    if refused:
        parts.append(f"The compiler refuses {' and '.join(refused)}.")
    desc = f"What each program uses of a {data['model']}, against its limits. " + " ".join(parts)
    title = " and ".join(COLUMNS[key][0] for key in columns)
    save_themed(
        draw,
        f"controller_memory-{first}",
        title=f"{title[0].upper()}{title[1:]} against the controller's limits",
        desc=desc,
    )


def main() -> None:
    page = page_namespace(PAGE)
    flows = flow(page)
    gauges = memory(page)
    write_json("toy_flow.json", flows)
    write_json("controller_memory.json", gauges)
    feedback(page)
    deadline(page)
    decoder_still(next(s for s in flows["scenes"] if s["name"] == "correct_across"))
    for first in GAUGES:
        gauge_still(gauges, first)


if __name__ == "__main__":
    main()
