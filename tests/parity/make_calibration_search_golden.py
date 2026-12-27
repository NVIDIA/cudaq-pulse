# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python ask-and-tell states, costs and requested points for Rust."""

import json
import math
from itertools import product
from pathlib import Path

from cudaq_pulse.classical import calibration as cal

GOLDEN = Path(__file__).with_name("calibration_search.json")


def packed(state):
    return [None if math.isnan(value) else value for value in state.as_floats()]


def record(state, step, cost):
    result = {"initial": packed(state), "steps": []}
    point = state.next_point()
    for _ in range(1000):
        value = cost(point)
        state, point, done = step(state, value)
        result["steps"].append({"cost": value, "state": packed(state), "next": point, "done": done})
        if done:
            return result
    raise AssertionError("the recorded search did not converge")


def simplex_case(x0, step, tolerance, cost):
    return {
        "x0": x0,
        "step": step,
        "tolerance": tolerance,
        "trajectory": record(cal.NelderMead.start(x0, step, tolerance), cal.nelder_mead_step, cost),
    }


def fixture():
    return {
        "golden": record(
            cal.GoldenSection.start(0.0, 1.0, 1e-4),
            cal.golden_section_step,
            lambda x: (x - 0.3137) ** 2,
        ),
        "simplex": [
            simplex_case(
                [0.0, 0.0],
                0.3,
                1e-5,
                lambda p: (
                    (p[0] - 0.4) ** 2 + 3 * (p[1] + 0.2) ** 2 + 0.5 * (p[0] - 0.4) * (p[1] + 0.2)
                ),
            ),
            simplex_case(
                [-1.2, 1.0],
                0.5,
                1e-6,
                lambda p: (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2,
            ),
            simplex_case(
                [0.0, 0.0, 0.0],
                0.25,
                1e-3,
                lambda _p: 1.0,
            ),
        ],
        "feedback": [record_feedback(outcomes) for outcomes in product((0, 1), repeat=4)],
    }


def record_feedback(outcomes):
    state = cal.GoldenSection.start(-4e6, 4e6, 3.1e6)
    answers = []
    for outcome in outcomes:
        state, point, done = cal.golden_section_step(state, 1.0 - outcome)
        answers.append([packed(state), point, float(done)])
    return {"outcomes": outcomes, "answers": answers}


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    )
