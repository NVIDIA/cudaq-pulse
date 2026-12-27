# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record timeline geometry and styles from the Python plotting API."""

import json
from pathlib import Path
from types import SimpleNamespace

import cudaq_pulse as pulse
import matplotlib
from cudaq_pulse._target import export
from matplotlib import colors

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/parity/timeline.json"


@pulse.kernel
def two_lines(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    drive(d0, square(40, 0.1))
    wait(d1, 16)
    drive(d1, gaussian(40, 0.1, 10.0))
    sync(d0, r0)
    readout(r0, square(100, 0.05))


@pulse.classical(link="decoder", max_latency_ns=60)
def decode(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.kernel
def decode_and_drive(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    measured = readout(r, square(40, 0.05))
    correction = decode.submit([measured]).result()
    sync(d, r)
    if correction:
        drive(d, square(60, 0.1))


def snapshot(program):
    figure = pulse.viz.plot_schedule(program, title="Timing <demo> & feedback")
    try:
        (axis,) = figure.axes
        return {
            "labels": [text.get_text() for text in axis.get_yticklabels() if text.get_text()],
            "axis": list(axis.get_xlim()),
            "axis_label": axis.get_xlabel(),
            "title": axis.get_title(),
            "legend": [text.get_text() for text in axis.get_legend().get_texts()],
            "bars": [
                {
                    "start": round(patch.get_x()),
                    "width": round(patch.get_width()),
                    "row": round(patch.get_y() + patch.get_height() / 2),
                    "height": patch.get_height(),
                    "face": colors.to_hex(patch.get_facecolor()),
                    "alpha": patch.get_facecolor()[3],
                    "hatch": patch.get_hatch(),
                }
                for patch in axis.patches
            ],
            "markers": [
                {
                    "start": int(line.get_xdata()[0]),
                    "row": int(line.get_ydata()[0]),
                    "face": colors.to_hex(line.get_color()),
                    "symbol": line.get_marker(),
                }
                for line in axis.lines
                if line.get_marker() == "v"
            ],
        }
    finally:
        plt.close(figure)


def fixture():
    system = pulse.quantum_system("transmon_surface17")
    lowered = pulse.compile(two_lines, quantum_system=system, schedule="asap").lower(
        system.qudits[3], system.qudits[7]
    )
    raw = [
        ("answer", 1, 50, 0),
        ("readout", 2, 20, 70),
        ("wait", 1, 0, 15),
        ("submit", 1, 16, 0),
        ("wait", 2, 0, 0),
        ("drive", 1, 15, 20),
        ("probe", 2, 100, 10),
        ("answer", 3, 101, 0),
        ("submit", 3, 95, 4),
    ]
    link_events = [
        SimpleNamespace(kind=kind, line=line, start_cycles=start, duration_cycles=duration)
        for kind, line, start, duration in raw
    ]
    links = pulse.ControlSystem(links={"decoder": pulse.Link(fixed_ns=4, feedback_ns=8)})
    linked = pulse.compile(
        decode_and_drive, quantum_system=system, control_system=links, schedule="asap"
    ).lower(system.qudits[3])
    return {
        "compiled": snapshot(lowered),
        "linked": snapshot(linked),
        "linked_control": export(system, links)["control_system"],
        "events": snapshot(list(lowered.schedule)),
        "links": snapshot(link_events),
        "link_events": raw,
        "empty": snapshot([]),
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
