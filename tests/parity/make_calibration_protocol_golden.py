# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the calibration example's schedule, sampled calls, and processor costs."""

import argparse
import dataclasses
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse._op_tables import _COUNTED
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies
from cudaq_pulse.runtime import _calls

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("calibration_protocol.json")


def simulated_device(system):
    qudit = system.physical_qudits[0]
    return {
        "frequency_hz": layout_frequencies(system._description, (0,))[0],
        "anharmonicity_hz": layout_anharmonicities(system._description, (0,), (3,))[0],
        "t1_ns": qudit.t1_us * 1000,
        "t2_ns": qudit.t2_star_us * 1000,
        "thermal": qudit.thermal_population,
        "drive_scale": system.drive_amplitude_scale(0),
        "assignment": qudit.readout.confusion,
    }


def records(result):
    (branch,) = result.branches
    return [
        {
            "name": call.function,
            "start_ns": call.start_ns,
            "args": [
                {"bits": arg} if isinstance(arg, list) else {"number": arg} for arg in call.inputs
            ],
            "answer": call.answer if isinstance(call.answer, tuple) else (call.answer,),
        }
        for call in branch.calls
    ]


class ShotSampler:
    """Use the same uniform draws in each frontend's native branch walk."""

    mask = (1 << 64) - 1

    def __init__(self, seed):
        self.state = seed

    def multinomial(self, count, probabilities):
        assert count == 1
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.mask
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & self.mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & self.mask
        draw = ((value ^ (value >> 31)) >> 11) / (1 << 53) * sum(probabilities)
        counts = np.zeros(len(probabilities), dtype=np.int64)
        last = 0
        for index, probability in enumerate(probabilities):
            if probability > 0.0:
                last = index
                if draw < probability:
                    break
                draw -= probability
        counts[last] = 1
        return counts


def simulate(program, system, seed):
    simulate_tree = _calls.simulate_tree

    def with_sampler(module, engine, dims, state, start, end, count, _rng, *args, **kwargs):
        return simulate_tree(
            module, engine, dims, state, start, end, count, ShotSampler(seed), *args, **kwargs
        )

    with patch.object(_calls, "simulate_tree", with_sampler):
        return pulse.simulate(
            program,
            quantum_system=system,
            shots_count=1,
            branches="sampled",
            readout="model",
            seed=seed,
        )


def function_usage(function):
    return {
        key: getattr(function, key)
        for key in (
            "function",
            "link",
            "op_count",
            "state_bytes",
            "request_bytes",
            "answer_bytes",
            "compute_cycles",
            "max_latency_ns",
            "calls_per_shot",
        )
    } | {
        "operations": {kind: function.cost.ops[kind] for kind in _COUNTED},
        "iterations": function.cost.iteration_count,
    }


def link_usage(chain, usage):
    calls = chain.classical_report()
    rows = []
    for row in usage.links:
        matching = [
            call
            for call in calls
            if (call.link_name if call.link_name is not None else call.link) == row.link
            and call.controller == row.controller
        ]
        rows.append(
            dataclasses.asdict(row)
            | {
                "busy_cycles": sum(call.submit_duration_cycles for call in matching),
                "min_slack_cycles": min(
                    (call.slack_cycles for call in matching if call.slack_cycles is not None),
                    default=None,
                ),
            }
        )
    return rows


def fixture():
    example = runpy.run_path(str(ROOT / "examples/21_calibration_protocol.py"))
    system = example["transmon_surface17"]()
    controls = example["control_system"]
    qudit = system.qudits[0]
    pulse_args = [example[key] for key in ("pulse_time", "readout_time", "readout_amplitude")]
    compiled = pulse.compile(
        example["calibration_chain"], quantum_system=system, control_system=controls
    )
    chain = compiled.lower(qudit, 40_000.0, *pulse_args)
    actual = example["chain_system"](system)
    result = simulate(chain, actual, 7)
    usage = chain.controller_usage
    (processor,) = usage.controllers[0].processors
    slow = dataclasses.replace(
        example["processor"], cycles_per_op=example["processor"].cycles_per_op.replace(exp=400)
    )
    slow_system = pulse.ControlSystem(
        controllers=[pulse.Controller(processors=[slow])], links=example["links"]
    )
    try:
        pulse.compile(
            example["calibration_chain"], quantum_system=system, control_system=slow_system
        ).lower(qudit, 40_000.0, *pulse_args)
    except example["controller"].ControllerLimitError as error:
        slow_violations = [dataclasses.asdict(row) for row in error.usage.exceeded]
    else:
        raise AssertionError("the slow processor should exceed its timing budget")
    binary = pulse.compile(
        example["binary_search"], quantum_system=system, control_system=controls
    ).lower(qudit, 15, *pulse_args)
    cases = []
    for seed in range(4):
        offset = (seed - 1.5) * 300e3
        drifting = example["search_system"](system, offset)
        searched = simulate(binary, drifting, seed)
        cases.append(
            {
                "seed": seed,
                "offset": offset,
                "device": simulated_device(drifting),
                "calls": records(searched),
            }
        )
    return {
        "control_system": export(system, controls)["control_system"],
        "chain": {
            "device": simulated_device(actual),
            "readouts": sum(event.kind == "readout" for event in chain.schedule),
            "calls_count": len(chain.classical_report()),
            "segments": len(chain.segments()),
            "static_end": max(
                event.start_cycles + event.duration_cycles
                for event in chain.schedule
                if event.start_cycles is not None and event.duration_cycles is not None
            ),
            "calls": records(result),
        },
        "search": cases,
        "usage": {
            "clock_ghz": processor.clock_ghz,
            "processor_calls_per_shot": processor.calls_per_shot,
            "processor_bytes_per_shot": processor.bytes_per_shot,
            "processor_peak_concurrent_calls": processor.peak_concurrent_calls,
            "functions": [function_usage(function) for function in processor.functions],
            "links": link_usage(chain, usage),
            "cycles_per_op": {
                kind: processor.processor.cycles_per_op[kind] for kind in (*_COUNTED, "loop")
            },
            "slow_violations": slow_violations,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        if GOLDEN.read_text() != output:
            raise SystemExit(f"{GOLDEN.name} differs from the Python calibration protocol")
    else:
        GOLDEN.write_text(output)
