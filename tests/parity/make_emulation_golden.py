# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the Rust classical callback emulation reference from Python."""

import json
import math
import runpy
from dataclasses import asdict
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export as export_target
from cudaq_pulse.classical import emulation
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests.parity.make_emulator_artifacts_golden import bounded_wait

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("emulation_runs.json")


@pulse.classical(max_latency_ns=200, latency_mode="blocking", link="gpu")
def decide(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(max_latency_ns=200, link="controller")
def log(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.kernel
def blocking_reply(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(300, 0.05))
    # A service may return a value even when the program discards the answer.
    log.submit([m])
    flip = decide.submit([m]).result()
    sync(d, r)
    if flip:
        drive(d, square(40, 0.1))
    sync(d, r)
    log.submit([readout(r, square(300, 0.05))]).result()


def blocking_traces(system, controls):
    compiled = pulse.compile(blocking_reply, quantum_system=system, control_system=controls)
    program = compiled.lower(system.qudits[0])
    cases = []
    for fixed_ns in (0.0, 5000.0):
        result = emulation.emulate(
            program,
            transport={
                "gpu": emulation.Transport(fixed_ns=fixed_ns),
                "controller": emulation.Transport(fixed_ns=120.0),
            },
            outcomes=lambda *_: 1,
            service_time="none",
        )
        cases.append(
            {
                "fixed_ns": fixed_ns,
                "outcomes": result.outcomes[0],
                "calls": [asdict(call) for call in result.calls[0]],
                "end_ns": result.ends_ns[0],
                "late_fraction": result.late_fraction,
            }
        )
    return cases


def trace(program, transport, shots_count, seed):
    """Record the NumPy draws so the drivers can be compared independently of the sampler."""
    levels = []
    jitters = []

    def outcome(_qudit, _shot, rng):
        level = int(rng.integers(0, 2))
        levels.append(level)
        return level

    class RecordedTransport(emulation.Transport):
        def delay_ns(self, byte_count, rng):
            if self.jitter_ns == 0:
                return super().delay_ns(byte_count, rng)
            assert self.bytes_per_ns == 0
            jitter = float(rng.exponential(self.jitter_ns))
            jitters.append(jitter)
            return self.fixed_ns + jitter

    result = emulation.emulate(
        program,
        shots_count=shots_count,
        transport=RecordedTransport(**transport),
        outcomes=outcome,
        service_time="none",
        seed=seed,
    )
    return {
        "shots_count": shots_count,
        "seed": seed,
        "transport": transport,
        "levels": levels,
        "jitters": jitters,
        "outcomes": result.outcomes,
        "calls": [[asdict(call) for call in shot] for shot in result.calls],
        "ends_ns": result.ends_ns,
        "late_fraction": result.late_fraction,
    }


def fixture():
    example = runpy.run_path(str(ROOT / "examples/19_classical_calls.py"))
    system = pulse.quantum_system(
        name="classical-demo",
        qudits={
            0: PhysicalQudit(
                index=0,
                frequency_hz=5e9,
                anharmonicity_hz=-2e8,
                t1_us=10.0,
                t2_star_us=0.0,
            )
        },
    )
    controls = example["control_system"]
    decoded = pulse.compile(
        example["decoded_feed_forward"], quantum_system=system, control_system=controls
    ).lower(system.qudits[0], 20 * pulse.ns, math.pi / 20, readout_duration=500 * pulse.ns)
    decoder = trace(decoded, {"fixed_ns": 1500, "jitter_ns": 300}, 200, 1)
    decoder["target"] = export_target(system, controls)
    blocking = blocking_traces(system, controls)

    system = pulse.quantum_system(
        name="virtual_wait",
        clock_ghz=2.0,
        qudits={
            0: PhysicalQudit(
                index=0, frequency_hz=5e9, anharmonicity_hz=-300e6, t1_us=0.0, t2_star_us=0.0
            )
        },
    )
    controls = pulse.ControlSystem(links={"decoder": pulse.Link(feedback_ns=5, slots=8)})
    waiting = pulse.compile(
        bounded_wait, quantum_system=system, control_system=controls, unroll_threshold=0
    ).lower(system.qudits[0])
    # 25 bytes of request and 32 bytes of answer each move at 10 bytes/ns.
    wait = trace(waiting, {"fixed_ns": 2, "bytes_per_ns": 10}, 4, 17)
    wait["target"] = export_target(system, controls)
    return {"blocking": blocking, "decoder": decoder, "wait": wait}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), separators=(",", ":"), sort_keys=True) + "\n")
