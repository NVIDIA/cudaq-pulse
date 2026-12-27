# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python's static resource summary and processor cost evaluation."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._op_tables import _COUNTED
from cudaq_pulse._target import export
from cudaq_pulse.controller import OpCycles


def double(value):
    return 2 * value


@pulse.classical(max_latency_ns=240, link="controller")
def accumulate(value: int) -> int:
    total = value
    for _ in range(5):
        total += value
    if total > 10:
        total = double(total)
    else:
        total -= 1
    return total


@pulse.classical(max_latency_ns=240, link="controller")
def dynamic(value: int) -> int:
    while value > 0:
        value -= 1
    return value


def profile(cost):
    return {
        "name": cost.name,
        "ops": {operation: cost.ops[operation] for operation in _COUNTED},
        "size": cost.size,
        "local_count": cost.local_count,
        "loop_count": cost.loop_count,
        "helpers": cost.helpers,
        "violations": cost.violations,
        "iteration_count": cost.iteration_count,
        "unrolled_size": cost.unrolled_size,
        "uses": {operation.value: source for operation, source in cost.uses.items()},
        "total": cost.total,
        "runs_on_processor": cost.runs_on_processor,
    }


def main():
    system = pulse.quantum_system("transmon_surface17")
    cases = {}
    for mode, loops in (("rolled", True), ("unrolled", False)):
        table = OpCycles(add=2, mul=7, branch=4, compare=3, loop=9 if loops else 1)
        processor = pulse.Processor(
            clock_ghz=0.25, cycles_per_op=table, unsupported=() if loops else ("loop",)
        )
        control = pulse.ControlSystem(
            controllers=[pulse.Controller(processors=[processor])],
            links={"controller": pulse.Link()},
        )
        usage = processor.usage(accumulate)
        cases[mode] = {
            "profile": profile(usage.cost),
            "control_system": export(system, control)["control_system"],
            "cost": {
                key: getattr(usage, key)
                for key in (
                    "op_count",
                    "unrolled",
                    "state_bytes",
                    "compute_cycles",
                    "compute_ns",
                    "slack_ns",
                )
            },
        }
    data = {"cases": cases, "dynamic_profile": profile(pulse.Processor().usage(dynamic).cost)}
    Path(__file__).with_name("controller_function_cost.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
