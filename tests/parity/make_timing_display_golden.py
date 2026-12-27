# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python timing-record text for the Rust P12 test."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.compiler import (
    LoopTiming,
    ReservedAnswer,
    ScheduledEvent,
    Segment,
    Timing,
    TimingBreak,
)
from cudaq_pulse.ops import drive, get_drive_line, square


@pulse.kernel
def _short(qudit):
    drive(get_drive_line(qudit), square(16, 0.1))


def run():
    program = _short.lower(pulse.quantum_system("transmon_surface17").qudits[0])
    point = TimingBreak("wait", None, 0, "phase", 0, (0, 80), (0, 80), (0,), (), 1, 10)
    cases = {
        "stated loop": LoopTiming("remote's/écho.py", 19, 100, 78, 45),
        "unspecified period": LoopTiming(None, 0, 100, None, 45),
        "unbound loop": LoopTiming(None, 0, -1, None, 0),
        "reserved answer": ReservedAnswer("phase", 3, 400),
        "reserved answer with escaped characters": ReservedAnswer(
            "classical'\"\t\r\n\\\b\xa0\u200b\u200d\u0301\u20dd\U000e0001", 1, 3
        ),
        "initial segment": Segment(0, "start", -1, 0, 0, 0),
        "bounded segment": Segment(1, "wait", 0, 1264, 0, 160),
        "unbounded segment": Segment(2, "answer", 1, 1292, 0, None),
        "fixed timing summary": program.timing,
        "one elastic timing break": Timing(program, (("drive", 0),), (point,)),
        "multiple elastic timing breaks": Timing(program, (("drive", 0),), (point, point)),
        "scheduled drive": ScheduledEvent("drive", 2, 1, 16, 40),
        "scheduled answer": ScheduledEvent("answer", 3, -1, 56, 0),
        "unscheduled wait": ScheduledEvent("wait", 5, 2, None, None),
    }
    values = {name: repr(value) for name, value in cases.items()}
    Path(__file__).with_name("timing_display.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
