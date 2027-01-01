# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared constraints for the authored simulation checkpoints."""

import re

OPERATORS = ("number", "parity")
RESERVED_METRICS = {"population", "simulated_duration_ns"}


def metric_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", value):
        raise ValueError(
            "Use a metric name of at most 80 letters, digits, or underscores, starting with "
            "a letter"
        )
    if value in RESERVED_METRICS:
        raise ValueError(f"Metric name {value!r} is already used by the simulator")
    return value


def simulation_observations(options, backend, shots):
    observations = options.get("visual_observations", [])
    if not isinstance(observations, list) or len(observations) > 1_000:
        raise ValueError("Expectations must be a list of at most 1,000 checkpoints")
    if not observations:
        return observations
    names = set()
    for observation in observations:
        if not isinstance(observation, dict) or set(observation) != {
            "metric",
            "carrier",
            "operator",
        }:
            raise ValueError("An expectation needs a metric, physical carrier and operator")
        name = metric_name(observation["metric"])
        if name in names:
            raise ValueError(f"Expectation metric {name!r} is already used")
        names.add(name)
        carrier = observation["carrier"]
        if (
            type(carrier) is not int
            or not 0 <= carrier <= 1_000_000
            or observation["operator"] not in OPERATORS
        ):
            raise ValueError(
                "An expectation needs a valid physical carrier and Number or Parity operator"
            )
    simulation = options.get("simulation", {})
    if not isinstance(simulation, dict):
        raise ValueError("Simulation options must be an object")
    if backend != "simulator" or simulation.get("backend", "cpu") != "cpu":
        raise ValueError("Expectations require the CPU simulator")
    if shots != 1 or simulation.get("shots_count") is not None:
        raise ValueError(
            "Set Shots per point to 1 and omit simulation.shots_count for exact "
            "expectations without sampled shots"
        )
    if (
        simulation.get("branches", "all") != "all"
        or simulation.get("iq")
        or options.get("classical_handlers")
        or simulation.get("handlers")
    ):
        raise ValueError(
            "Expectations require exact branches and cannot be combined with IQ or "
            "classical callbacks"
        )
    return observations
