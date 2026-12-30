# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ideal readout, expectation checkpoints and feedback over the public C ABI."""

import json
import math
import random
from bisect import bisect_right
from contextlib import ExitStack
from dataclasses import dataclass, replace
from itertools import accumulate

from capi import Complex, ideal_expectation, thermal_density

MIN_WEIGHT = 1e-14
TIME_TOLERANCE_NS = 1e-9
MAX_BRANCH_NODES = 2048
MAX_PENDING_DENSITY_CELLS = 2_000_000
MAX_SHOT_COLUMNS = 4_000_000


@dataclass(frozen=True)
class Branch:
    probability: float
    time_ns: float
    density: object
    path: tuple
    outcomes: tuple
    module: object
    finish_ns: float
    checkpoint: int = 0
    calls: tuple = ()


@dataclass(frozen=True)
class Observation:
    metric: str
    operator: str
    carrier: int
    time_ns: float
    readouts_before: int

    def precedes(self, stop):
        if stop is None:
            return True
        difference = self.time_ns - stop["end_ns"]
        return difference < -TIME_TOLERANCE_NS or (
            abs(difference) <= TIME_TOLERANCE_NS and self.readouts_before <= stop["index"]
        )


def observations(clock, stops, declared):
    if len(stops) > 1_000:
        raise ValueError("The native simulator supports at most 1,000 expectation checkpoints.")
    by_number = {stop["number"]: stop for stop in stops}
    if len(by_number) != len(stops) or (declared and set(by_number) != set(range(len(declared)))):
        raise ValueError("The scheduled MLIR does not contain the declared observation sequence.")
    ordered = sorted(
        stops, key=lambda stop: (stop["start_cycles"], stop["readouts_before"], stop["number"])
    )
    result = []
    for stop in ordered:
        if stop["start_cycles"] < 0 or stop["readouts_before"] < 0:
            raise ValueError(
                "Native expectation checkpoints need concrete timing and readout order."
            )
        number, name, carriers = stop["number"], stop["name"], stop["qudits"]
        if len(carriers) != 1:
            raise ValueError(
                "Native expectation checkpoints support single-carrier Number and Parity."
            )
        (carrier,) = carriers
        if declared:
            spec = declared[number]
            metric, operator = spec["metric"], spec["operator"]
            if spec["carrier"] != carrier or name not in (operator, f"{metric}__{number}"):
                raise ValueError(
                    f"Scheduled MLIR does not match the observation {spec['metric']!r}."
                )
        else:
            metric, operator = f"expectation_{number}", name
        if operator not in ("number", "parity"):
            raise ValueError(
                "Native expectation checkpoints support single-carrier Number and Parity."
            )
        result.append(
            Observation(
                metric, operator, carrier, stop["start_cycles"] / clock, stop["readouts_before"]
            )
        )
    return result


def register(settings):
    modes = settings["modes"]
    levels = settings["level_counts"]
    if (
        not modes
        or len(modes) != len(set(modes))
        or any(
            type(carrier) is not int
            or not 0 <= carrier < len(levels)
            or type(levels[carrier]) is not int
            or levels[carrier] < 1
            for carrier in modes
        )
    ):
        raise ValueError(
            "Set modes to distinct physical carriers and give their level_counts to "
            "simulate readout."
        )
    dimensions = [levels[carrier] for carrier in modes]
    dimension = math.prod(dimensions)
    if not 1 <= dimension <= 81:
        raise ValueError("The CPU simulator supports at most 81 total register levels.")
    return modes, dimensions, dimension


def groups_by_carrier(modes, dimensions, dimension):
    result = {}
    stride = 1
    for carrier, count in zip(modes, dimensions, strict=False):
        groups = [[] for _ in range(count)]
        for index in range(dimension):
            groups[index // stride % count].append(index)
        result[carrier] = groups
        stride *= count
    return result


def projections(state, dimension, groups):
    for outcome, indices in enumerate(groups):
        weight = math.fsum(state[index * (dimension + 1)].real for index in indices)
        if not math.isfinite(weight) or weight < -1e-9:
            raise ValueError("Native simulation produced an invalid measurement probability.")
        if weight <= MIN_WEIGHT:
            continue
        collapsed = (Complex * (dimension**2))()
        for row in indices:
            for column in indices:
                index = row * dimension + column
                element = state[index]
                collapsed[index] = Complex(element.real / weight, element.imaginary / weight)
        yield outcome, weight, collapsed


def timing(end, finish, start):
    if (
        not math.isfinite(end)
        or end < start - TIME_TOLERANCE_NS
        or end > finish + TIME_TOLERANCE_NS
    ):
        raise ValueError("A simulation event falls outside the native simulation window.")
    return min(finish, max(start, end))


def evolve_to(abi, branch, settings, time_ns, dimension, bounded_classical):
    end = timing(time_ns, branch.finish_ns, branch.time_ns)
    if end == branch.time_ns:
        return branch
    state, actual_dimension = abi.evolve(
        branch.module,
        settings,
        end - branch.time_ns,
        path=branch.path,
        window=(branch.time_ns, end),
        initial=branch.density,
        bounded_classical=bounded_classical,
    )
    if actual_dimension != dimension:
        raise ValueError("The native simulator returned an unexpected register dimension.")
    return replace(branch, time_ns=end, density=state)


def ensemble(
    abi, module, settings, duration_ns, first_stop, checkpoints, feedback, *, final_density=None
):
    modes, dimensions, dimension = register(settings)
    groups = groups_by_carrier(modes, dimensions, dimension)
    initial = thermal_density(settings["level_counts"], modes, settings["thermal_populations"])
    density = (Complex * (dimension**2))()
    if initial.size:
        density[:] = initial.data[: initial.size]
    else:
        density[0].real = 1.0
    pending = [Branch(1.0, 0.0, density, (), (), module, duration_ns)]
    seen = {}
    leaves = []
    probabilities = [0.0] * dimension
    if final_density is not None:
        final_density[:] = [0j] * (dimension**2)
    values = {checkpoint.metric: 0.0 for checkpoint in checkpoints}
    longest = 0.0
    visited = 0
    with ExitStack() as modules:
        while pending:
            branch = pending.pop()
            if isinstance(branch, ExitStack):
                branch.close()
                continue
            visited += 1
            if visited > MAX_BRANCH_NODES:
                raise ValueError("The native simulation ensemble exceeds the branch limit.")
            stop = first_stop
            if abi.has_measurement_walk and (branch.path or branch.calls):
                stop = abi.next_measurement(branch.module, branch.path)
            call = feedback.next_call(branch.module, branch.path) if feedback else None
            if call is not None and (
                stop is None or call.start_ns < stop["end_ns"] - TIME_TOLERANCE_NS
            ):
                branch = evolve_to(abi, branch, settings, call.start_ns, dimension, True)
                answer, record = feedback.reply(call)
                scope = ExitStack()
                modules.callback(scope.close)
                bound = scope.enter_context(feedback.bind(branch.module, call, answer))
                finish = abi.duration_cycles(bound) / settings["clock_ghz"]
                timing(branch.time_ns, finish, branch.time_ns)
                # Binding owns a new module. Release ancestors whose last path is being replaced.
                while pending and isinstance(pending[-1], ExitStack):
                    pending.pop().close()
                pending.extend(
                    (
                        scope,
                        replace(
                            branch, module=bound, finish_ns=finish, calls=(*branch.calls, record)
                        ),
                    )
                )
                continue
            next_index = branch.checkpoint
            while next_index < len(checkpoints) and checkpoints[next_index].precedes(stop):
                checkpoint = checkpoints[next_index]
                branch = evolve_to(abi, branch, settings, checkpoint.time_ns, dimension, False)
                values[checkpoint.metric] += branch.probability * ideal_expectation(
                    branch.density,
                    modes,
                    dimensions,
                    checkpoint.carrier,
                    checkpoint.operator,
                )
                next_index += 1
            end = stop["end_ns"] if stop is not None else branch.finish_ns
            branch = evolve_to(abi, branch, settings, end, dimension, feedback is not None)
            if stop is None:
                for index in range(dimension):
                    probabilities[index] += (
                        branch.probability * branch.density[index * (dimension + 1)].real
                    )
                if final_density is not None:
                    for index, entry in enumerate(branch.density):
                        final_density[index] += branch.probability * complex(
                            entry.real, entry.imaginary
                        )
                longest = max(longest, branch.time_ns)
                leaves.append((branch.probability, branch.outcomes, branch.calls))
                continue
            carrier = stop["qudit"]
            if carrier not in groups:
                raise ValueError(
                    f"Readout carrier {carrier} is outside the configured simulation register."
                )
            physical = (stop["index"], *stop["iteration"])
            if any(entry[:-1] == physical for entry in branch.path):
                raise ValueError("The native measurement walk revisited a resolved readout.")
            identity = (
                (stop["readout"], stop["kernel_iteration"])
                if stop["readout"] >= 0
                else (
                    stop["index"],
                    stop["iteration"],
                )
            )
            if identity not in seen or stop["end_ns"] < seen[identity]["end_ns"]:
                seen[identity] = {
                    "readout": identity[0],
                    "iteration": identity[1],
                    "qudit": carrier,
                    "start_ns": stop["start_ns"],
                    "end_ns": stop["end_ns"],
                }
            for outcome, weight, collapsed in projections(
                branch.density, dimension, groups[carrier]
            ):
                probability = branch.probability * weight
                if probability > MIN_WEIGHT:
                    pending.append(
                        replace(
                            branch,
                            probability=probability,
                            density=collapsed,
                            checkpoint=next_index,
                            path=(*branch.path, (*physical, outcome)),
                            outcomes=(*branch.outcomes, (identity, outcome)),
                        )
                    )
            if (
                sum(isinstance(entry, Branch) for entry in pending) * dimension**2
                > MAX_PENDING_DENSITY_CELLS
            ):
                raise ValueError("The native readout ensemble exceeds the pending density limit.")
    if not math.isclose(math.fsum(probability for probability, _, _ in leaves), 1.0, abs_tol=1e-7):
        raise ValueError("The native readout ensemble failed to conserve probability.")
    keys = sorted(seen, key=lambda identity: (seen[identity]["end_ns"], identity))
    measurements = [seen[key] for key in keys]
    branches = []
    for probability, outcomes, calls in leaves:
        selected = dict(outcomes)
        row = {"probability": probability, "levels": [selected.get(key, -1) for key in keys]}
        if calls:
            row["calls"] = calls
        branches.append(row)
    return probabilities, measurements, branches, values, longest


def shot_artifact(path, measurements, branches, shots, seed):
    if shots * len(measurements) > MAX_SHOT_COLUMNS:
        raise ValueError("The native simulator's shot table is too large. Reduce Shots per point.")
    cumulative = list(accumulate(branch["probability"] for branch in branches))
    encoded = [json.dumps(branch["levels"], separators=(",", ":")) for branch in branches]
    generator = random.Random(seed)
    with path.open("w", encoding="utf-8") as stream:
        stream.write('{"measurements":')
        json.dump(measurements, stream, separators=(",", ":"))
        stream.write(',"records":[')
        for index in range(shots):
            branch = bisect_right(cumulative, generator.random() * cumulative[-1])
            stream.write(("," if index else "") + encoded[min(branch, len(encoded) - 1)])
        stream.write("]}\n")
