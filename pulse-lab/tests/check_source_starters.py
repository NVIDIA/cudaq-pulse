# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile and simulate the shipped source experiments with an installed Pulse profile."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from pulselab.starters import STARTERS, read_toolchain
from pulselab.workspace import WorkspaceError
from pulselab.workspace_registry import WorkspaceRegistry

EXPECTED_DURATIONS_NS = {
    "transmons": {"lattice-rabi": 24, "lattice-ramsey": 108},
    "neutral-atoms": {"rydberg-rabi": 250, "rydberg-ramsey": 450},
    "cat-qubits": {"storage-displacement": 32, "displacement-cancellation": 64},
}
EXPECTED_DEVICE_SIZES = {"transmons": 17, "neutral-atoms": 16, "cat-qubits": 14}
EXPECTED_LEVELS = {"transmons": 3, "neutral-atoms": 2, "cat-qubits": 20}
EXAMPLE_DURATIONS_NS = {
    "transmons": {"transmon-hahn-echo": 152},
    "neutral-atoms": {"rydberg-composite-drive": 250, "rydberg-spin-echo": 980},
    "cat-qubits": {
        "storage-spectroscopy": 96,
        "phase-space-loop": 128,
        "storage-two-photon-population": 48,
    },
}


def run_recipe(service, path, family, duration=None):
    recipe = service.call("read_recipe", {"path": path})
    routine = recipe["recipe"]["routine"]
    if routine["options"].get("compile_only") is True:
        return compile_transport(service, path, recipe)
    language = routine["options"].get("language", routine["kind"])
    inventory = json.loads(
        service.call("read_file", {"path": routine["options"]["device_profile"]})["text"]
    )
    assert len(inventory["qudits"]) == EXPECTED_DEVICE_SIZES[family], path
    for action in ("compile", "run"):
        job = service.call(
            "submit", {"path": path, "revision": recipe["revision"], "action": action}
        )
        result = service.runs.wait(job["id"], 90)
        if result["status"] != "succeeded":
            log = service.workspace.root / ".pulse-lab" / "runs" / job["id"] / "worker.log"
            detail = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
            raise AssertionError(f"{path} ({action}): {result.get('error')}\n{detail}")
        point = service.call("get_point", {"id": job["id"], "index": 0})
        if duration is not None:
            assert point["schedule"]["duration_ns"] == duration, (path, action, point["schedule"])
        assert "scheduled_mlir" in point["artifacts"], (path, action, point["artifacts"])
    for summary in result["results"]:
        point = service.call("get_point", {"id": job["id"], "index": summary["index"]})
        if language == "python":
            assert point["simulation_modes"] == [0] and point["population_qudit"] == 0, (
                path,
                point,
            )
        else:
            assert (
                routine["options"]["modes"] == [0]
                and len(point["populations"]) == EXPECTED_LEVELS[family]
            ), (path, point)
    return [point["metrics"]["population"] for point in result["results"]]


def compile_transport(service, path, recipe):
    try:
        service.call("submit", {"path": path, "revision": recipe["revision"], "action": "run"})
    except WorkspaceError as error:
        assert error.code == "unsupported_action", error
    else:
        raise AssertionError("The transport inspection recipe accepted Run.")
    job = service.call(
        "submit", {"path": path, "revision": recipe["revision"], "action": "compile"}
    )
    result = service.runs.wait(job["id"], 30)
    assert result["status"] == "succeeded", result.get("error")
    point = service.call("get_point", {"id": job["id"], "index": 0})
    assert point["schedule"]["duration_ns"] == 80_100
    assert "scheduled_mlir" in point["artifacts"]
    routes = [
        {key: event[key] for key in ("start_cycles", "duration_cycles", "moves")}
        for event in point["schedule"]["motion_events"]
    ]
    assert routes == [
        {
            "start_cycles": 0,
            "duration_cycles": 40_000,
            "moves": [{"carrier": 0, "from": 0, "to": 16}],
        },
        {
            "start_cycles": 40_100,
            "duration_cycles": 40_000,
            "moves": [{"carrier": 0, "from": 16, "to": 0}],
        },
    ]
    target = recipe["recipe"]["routine"]["options"]["target_profile"]
    captured = service.call("read_snapshot_file", {"id": job["id"], "path": target})
    assert json.loads(captured["text"])["zones"]["parking"] == [16]
    return {"duration_ns": point["schedule"]["duration_ns"], "routes": routes}


def check_family(starter, environment, scratch):
    with TemporaryDirectory(prefix=f"starter-{starter.id}-", dir=scratch) as directory:
        registry = WorkspaceRegistry(Path(directory).resolve(), starter_environment=environment)
        try:
            opened = registry.call("open_starter", {"id": starter.id}, None)
            service = registry.service(opened["id"])
            curves = {}
            for experiment, duration in EXPECTED_DURATIONS_NS[starter.id].items():
                python, rust = [
                    run_recipe(
                        service,
                        f"experiments/{experiment}-{language}.lab.json",
                        starter.id,
                        duration,
                    )
                    for language in ("python", "rust")
                ]
                assert len(python) == len(rust), experiment
                assert all(
                    math.isclose(a, b, abs_tol=1e-7, rel_tol=0)
                    for a, b in zip(python, rust, strict=True)
                ), experiment
                assert max(python) - min(python) > 0.5, (experiment, python)
                if experiment.endswith("ramsey"):
                    assert python[0] > 0.9 and python[len(python) // 2] < 0.05, (experiment, python)
                if experiment == "displacement-cancellation":
                    assert python[len(python) // 2] > 0.99, python
                curves[experiment] = python
            for experiment, duration in EXAMPLE_DURATIONS_NS[starter.id].items():
                path = f"experiments/{experiment}-python.lab.json"
                samples = run_recipe(service, path, starter.id, duration)
                assert max(samples) - min(samples) > 1e-3, (path, samples)
                curves[experiment] = samples
            for recipe in service.call("list_recipes"):
                if recipe["kind"] == "visual":
                    curves[recipe["path"]] = run_recipe(service, recipe["path"], starter.id)
            return starter.id, curves
        finally:
            registry.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    environment = read_toolchain(args.profile)
    with ThreadPoolExecutor(max_workers=len(STARTERS)) as pool:
        checks = [
            pool.submit(check_family, starter, environment, args.scratch) for starter in STARTERS
        ]
        print(json.dumps(dict(check.result() for check in checks), indent=2))


if __name__ == "__main__":
    main()
