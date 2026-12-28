# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare direct C ABI feedback with Rust on the same compiled program."""

import argparse
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.check_visual_parity import run_both
from tests.engine_fixture import EngineFixture, read_profile
from tests.visual_cases import CASES


def run(engine, path):
    job = engine.call("submit", path=path)
    result = engine.service.runs.wait(job["id"], 120)
    assert result["status"] == "succeeded", (path, result.get("error"))
    return result, engine.point(result)


def association(point):
    return {tuple(branch["levels"]): branch["probability"] for branch in point["branches"]}


def run_concrete(engine, rust, stem, index=0, handlers=None):
    artifact = engine.call("read_artifact", id=rust["id"], index=index, name="scheduled_mlir")
    source = f"routines/{stem}-concrete.mlir"
    engine.call("create_file", path=source, text=artifact["text"])
    recipe = copy.deepcopy(rust["recipe"])
    options = recipe["routine"]["options"]
    options.pop("target_json", None)
    options["concrete"] = True
    if handlers is not None:
        options["classical_handlers"] = handlers
    recipe["axes"] = []
    recipe["parameters"] = {}
    recipe.update(
        name=f"{rust['recipe']['name']} · Native C ABI",
        routine={
            "kind": "mlir",
            "source": source,
            "entry": "main",
            "options": options,
        },
    )
    direct_path = f"experiments/{stem}-native.lab.json"
    engine.call("create_recipe", path=direct_path, recipe=recipe)
    return run(engine, direct_path)


def compare(engine, rust, expected, stem):
    native, actual = run_concrete(engine, rust, stem)
    assert actual["measurements"] == expected["measurements"], (
        actual["measurements"],
        expected["measurements"],
    )
    assert actual["branch_count"] >= 2 and actual["record_count"] == 64, actual
    direct_probabilities = association(actual)
    rust_probabilities = association(expected)
    assert direct_probabilities.keys() == rust_probabilities.keys(), (
        direct_probabilities,
        rust_probabilities,
    )
    assert math.isclose(math.fsum(direct_probabilities.values()), 1.0, abs_tol=1e-8)
    errors = {
        levels: abs(p - rust_probabilities[levels]) for levels, p in direct_probabilities.items()
    }
    population_error = abs(actual["metrics"]["population"] - expected["metrics"]["population"])
    assert max(errors.values()) < 1e-7 and population_error < 1e-7, (errors, population_error)
    assert actual["metrics"]["population"] > 0.99
    shot_record = engine.artifact_json(native, "shot_records")
    assert len(shot_record["records"]) == 64
    assert all(tuple(shot) in direct_probabilities for shot in shot_record["records"])
    assert shot_record == engine.artifact_json(
        run(engine, native["recipe_path"])[0], "shot_records"
    )
    return actual, {
        "measurement_windows": actual["measurements"],
        "branches": len(direct_probabilities),
        "shots": len(shot_record["records"]),
        "population_error": population_error,
        "max_branch_probability_error": max(errors.values()),
    }


def check(engine):
    rust, expected = run(engine, "experiments/active-reset-rust.lab.json")
    actual, result = compare(engine, rust, expected, "active-reset")
    assert association(actual)[(1, 0)] > 0.4, (
        "Conditional drive must reset the measured excited branch"
    )
    return result


def check_retained_readouts(engine):
    case = "retained_measurement"
    runs = run_both(engine, case, CASES[case]())
    rust, python = runs["rust"], runs["python"]
    actual, result = compare(engine, rust, engine.point(rust), "retained-feedback")
    python_probabilities = association(engine.point(python))
    direct_probabilities = association(actual)
    assert direct_probabilities.keys() == python_probabilities.keys()
    assert [[0], [1], [2]] == [window["iteration"] for window in actual["measurements"]]
    result["max_python_branch_probability_error"] = max(
        abs(probability - python_probabilities[levels])
        for levels, probability in direct_probabilities.items()
    )
    assert result["max_python_branch_probability_error"] < 1e-7
    return result


def check_classical_numeric(engine):
    case = "classical_numeric"
    references = run_both(engine, case, CASES[case]())
    rust, python = references["rust"], references["python"]
    points = []
    for index, delay in enumerate((4.0, 16.0)):
        native, point = run_concrete(engine, rust, f"numeric-{int(delay)}ns", index)
        record = engine.artifact_json(native, "measurement_branches")
        assert record["measurements"] == []
        (branch,) = record["branches"]
        (call,) = branch["calls"]
        assert call == {
            "function": "provide_delay",
            "start_ns": 0.0,
            "in_time": True,
            "inputs": [[delay]],
            "answer": [[delay]],
        }
        for reference in (rust, python):
            expected = engine.point(reference, index)["metrics"]
            assert math.isclose(
                point["metrics"]["population"], expected["population"], abs_tol=1e-8
            )
            assert math.isclose(
                point["metrics"]["simulated_duration_ns"],
                expected["simulated_duration_ns"],
                abs_tol=1e-9,
            )
        points.append({"reply_ns": delay, **point["metrics"]})
    early, late = points
    assert early["population"] < 0.05 and late["population"] > 0.5
    assert late["simulated_duration_ns"] > early["simulated_duration_ns"]
    remapped, point = run_concrete(
        engine,
        rust,
        "lookup-delay",
        handlers={
            "provide_delay": {"kind": "lookup", "values": [[4, 16], [16, 4]]},
        },
    )
    trace = engine.artifact_json(remapped, "measurement_branches")["branches"][0]["calls"][0]
    assert trace["inputs"] == [[4]] and trace["answer"] == [[16]]
    assert math.isclose(point["metrics"]["population"], late["population"], abs_tol=1e-8)
    assert point["metrics"]["simulated_duration_ns"] == late["simulated_duration_ns"]
    return points


def check_classical_bits(engine):
    case = "classical_feedback"
    graph = CASES[case]()
    submit = next(node for node in graph["operations"] if node["kind"] == "classical_submit")
    submit["simulator_handler"] = "not_bit"
    references = run_both(engine, case, graph)
    rust = references["rust"]
    result, actual = run_concrete(engine, rust, "inverted-classical-feedback")
    expected = engine.point(rust)
    assert actual["measurements"] == expected["measurements"]
    assert math.isclose(
        actual["metrics"]["population"], expected["metrics"]["population"], abs_tol=1e-8
    )
    actual_branches, reference_branches = association(actual), association(expected)
    assert actual_branches.keys() == reference_branches.keys()
    assert max(abs(p - reference_branches[levels]) for levels, p in actual_branches.items()) < 1e-7
    branches = engine.artifact_json(result, "measurement_branches")["branches"]
    for branch in branches:
        sampled = int(branch["levels"][0] != 0)
        (call,) = branch["calls"]
        assert call["function"] == "decode_bit" and call["in_time"]
        assert call["start_ns"] == actual["measurements"][0]["end_ns"]
        assert call["inputs"] == [[sampled]] and call["answer"] == [[1 - sampled]]
    return {"branches": len(branches), "population": actual["metrics"]["population"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    arguments = parser.parse_args()
    profile = read_profile(arguments.profile)
    with TemporaryDirectory(prefix="pulse-native-feedback-", dir=arguments.scratch) as directory:
        checks = {
            "active_reset": check,
            "retained_readouts": check_retained_readouts,
            "classical_numeric": check_classical_numeric,
            "classical_bits": check_classical_bits,
        }
        report = {}
        for name, verify in checks.items():
            with EngineFixture(Path(directory) / name, profile) as engine:
                report[name] = verify(engine)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
