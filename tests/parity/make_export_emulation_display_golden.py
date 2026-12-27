# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python export names and emulation report text for the Rust P12 test."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import ns
from cudaq_pulse.classical.emulation import (
    CallTrace,
    EmulationResult,
    InProcess,
    Transport,
    UdpChannel,
)
from cudaq_pulse.compiler import ClassicalCall, IRLevel
from cudaq_pulse.controller import Event, LinkUsage


def classical_declarations():
    @pulse.classical(max_latency_ns=8)
    def notify() -> None:
        pass

    @pulse.classical(max_latency_ns=100, link=7, name="mix_µ")
    def mixed(
        bits: pulse.Length[pulse.Bits, 3],
        levels: pulse.Length[list[int], 2],
        point: complex,
        gain: float,
        count: int,
        coefficients: pulse.Length[list[float], 2],
    ) -> tuple[float, int, bool]:
        return gain * point.real + sum(coefficients), count + levels[0], bool(bits[0])

    return {
        "no request or response fields": str(notify),
        "mixed fixed wire fields": str(mixed),
    }


def classical_call_timing():
    timed = ClassicalCall(
        function="decode",
        compiled_name="decode",
        dispatch_key=7,
        link=2,
        iteration=(3, 0),
        submit_cycles=24,
        submit_duration_cycles=4,
        due_cycles=64,
        taken_cycles=65,
        first_use_cycles=85,
        deadline_cycles=63,
        segment=1,
        link_name="controller",
        exposed_cycles=15,
        controller=1,
    )
    rows = {
        "reply with overlap and missed deadline": timed,
        "reply with no known consumer or deadline": replace(
            timed,
            taken_cycles=None,
            first_use_cycles=None,
            deadline_cycles=None,
            exposed_cycles=None,
        ),
        "fully exposed reply": replace(
            timed, first_use_cycles=64, deadline_cycles=70, exposed_cycles=43
        ),
    }
    return {
        name: {
            "call": asdict(call),
            "hidden_cycles": call.hidden_cycles,
            "slack_cycles": call.slack_cycles,
            "deadline_slack_cycles": call.deadline_slack_cycles,
        }
        for name, call in rows.items()
    }


def run():
    late = CallTrace("decode", 0.0, 4.0, 3.0, False, (), ())
    ready = CallTrace("decode", 6.0, 1.0, 3.0, True, (), ())
    several = EmulationResult(calls=[[late, late], [ready]], wall_s=1.23456789e-5)
    several._sent = [(0, 1)]
    callbacks = dict.fromkeys(("zeta", "Alpha", "écho's"), lambda: False)
    udp_default = UdpChannel(("127.0.0.1", 53907))
    udp_custom = UdpChannel(("127.0.0.1", 54001), slot_bytes=256, timeout_s=0.125)
    try:
        udp_channels = {
            "default UDP settings": str(udp_default),
            "custom UDP settings": str(udp_custom),
        }
    finally:
        udp_default.close()
        udp_custom.close()
    values = {
        "classical call timing": classical_call_timing(),
        "classical declarations": classical_declarations(),
        "controller events": {event.name: str(event) for event in Event},
        "IR levels": {level.name: str(level) for level in IRLevel},
        "UDP channels": udp_channels,
        "reports and channels": {
            "numbered link": str(LinkUsage(3, 0, 0, 4, 0, 64, 0)),
            "named link": str(LinkUsage('log "écho\'s"\\\t', 2, 1, 4, 64, 128, 110, 1)),
            "empty emulation": str(EmulationResult()),
            "single call": str(EmulationResult(calls=[[late]], wall_s=0.125)),
            "several calls": str(several),
            "empty channel": str(InProcess((), {})),
            "named handlers": str(InProcess((), callbacks)),
            "unlimited transport": str(Transport()),
            "configured transport": str(Transport(125.25 * ns, 64.0, 0.3 * ns)),
        },
    }
    Path(__file__).with_name("export_emulation_display.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
