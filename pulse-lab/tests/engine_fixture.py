# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an isolated Pulse Lab project from a selected local Pulse profile."""

import copy
import json
from pathlib import Path

from pulselab.__main__ import create_example
from pulselab.service import Service


def read_profile(path):
    """Resolve configured executable and toolchain paths against the source project."""
    path = Path(path).resolve()
    profile = json.loads(path.read_text(encoding="utf-8"))["environment"]
    required = ("python", "capi_library")
    for field in required:
        if not profile.get(field):
            raise ValueError(f"The profile needs environment.{field}")
    for field in required:
        value = profile.get(field)
        if value:
            profile[field] = str(path.parent / Path(value).expanduser())
    return profile


class EngineFixture:
    def __init__(self, directory, profile):
        self.directory = Path(directory)
        self.project = self.directory / "project"
        self.state = self.directory / "state"
        self.profile = profile
        create_example(self.project, Path(profile["capi_library"]))
        config_file = self.project / "pulse-lab.json"
        config = json.loads(config_file.read_text(encoding="utf-8"))
        config["environment"] = profile
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        self.service = Service(self.project, self.state)
        target = Path(__file__).resolve().parents[1] / "browser-starter/devices/chevron-target.json"
        self.call(
            "create_file",
            path="routines/transmon-target.json",
            text=target.read_text(encoding="utf-8"),
        )

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.service.runs.close()

    def call(self, method, **params):
        return self.service.call(method, params)

    def run_source(
        self,
        language,
        name,
        generated,
        *,
        mode="run",
        carriers=(0,),
        axes=(),
        overrides=None,
        shots=1,
        dependencies=(),
    ):
        """Materialize a generated routine and run it through the normal API."""
        recipe = copy.deepcopy(
            self.call("read_recipe", path=f"experiments/rabi-{language}.lab.json")["recipe"]
        )
        source = generated.get("path", generated["suggested_path"])
        if "path" not in generated:
            self.call("create_file", path=source, text=generated["text"])
        recipe["name"] = name
        recipe["axes"] = list(axes)
        swept = {axis["name"] for axis in axes}
        recipe["parameters"] = {
            parameter["name"]: parameter["default"]
            for parameter in generated["parameters"]
            if parameter["name"] not in swept
        }
        recipe["shots"] = shots
        recipe["routine"]["source"] = source
        recipe["routine"]["entry"] = generated["entry"]
        if dependencies:
            recipe["routine"]["dependencies"] = list(dependencies)
        options = recipe["routine"]["options"]
        if language == "python":
            options["qudits"] = list(carriers)
        options.update(generated.get("routine_options", {}))
        options.update(overrides or {})
        recipe_path = f"experiments/{name}-{language}.lab.json"
        created = self.call("create_recipe", path=recipe_path, recipe=recipe)
        submitted = self.call("submit", path=recipe_path, revision=created["revision"], action=mode)
        run = self.service.runs.wait(submitted["id"], 120)
        if run["status"] != "succeeded":
            worker_log = self.state / "runs" / submitted["id"] / "worker.log"
            diagnostic = (
                worker_log.read_text(encoding="utf-8", errors="replace")
                if worker_log.exists()
                else ""
            )
            raise AssertionError(
                f"{name} / {language}: {run.get('error')}\n{diagnostic}\n{generated['text']}"
            )
        return run

    def point(self, run, index=0):
        return self.call("get_point", id=run["id"], index=index)

    def artifact_json(self, run, label, index=0):
        artifact = self.call("read_artifact", id=run["id"], index=index, name=label)
        return json.loads(artifact["text"])
