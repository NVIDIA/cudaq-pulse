# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the selected recipe's setup without executing its project code."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pulselab.__main__ import create_example
from pulselab.service import Service


class ToolchainReadinessTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.project = self.directory / "project"
        create_example(self.project)
        self.profile_path = self.project / "pulse-lab.json"
        self.service = Service(self.project, self.directory / "state")
        self.addCleanup(self.service.runs.close)

    def write_profile(self, environment, **fields):
        profile = json.loads(self.profile_path.read_text())
        self.profile_path.write_text(json.dumps({**profile, **fields, "environment": environment}))

    def readiness(self, recipe, action="run"):
        return self.service.call(
            "toolchain_readiness", {"path": f"experiments/{recipe}.lab.json", "action": action}
        )

    def make_executable(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\ntouch {self.directory / 'ran-tool'}\n")
        path.chmod(0o755)

    def test_python_extension_check_uses_selected_paths_without_launching_python(self):
        python = self.project / "tools" / "bin" / "python3.12"
        self.make_executable(python)
        (python.parent.parent / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
        self.write_profile({"python": "tools/bin/python3.12"})

        missing = self.readiness("rabi-python")
        self.assertEqual(missing["status"], "missing")
        self.assertEqual(missing["checks"][-1]["field"], "python")

        package_root = self.directory / "build" / "python"
        package = package_root / "cudaq_pulse"
        extension = package / "_native"
        extension.mkdir(parents=True)
        (package / "__init__.py").write_text(
            "raise RuntimeError('Package should not be imported')\n"
        )
        (extension / "_cudaq_pulse_native.cpython-311-darwin.so").touch()
        self.write_profile(
            {"python": "tools/bin/python3.12", "variables": {"PYTHONPATH": str(package_root)}}
        )
        self.assertEqual(self.readiness("rabi-python")["status"], "missing")

        (extension / "_cudaq_pulse_native.cpython-312-darwin.so").touch()
        before = self.profile_path.read_bytes()
        readiness = self.readiness("rabi-python")
        self.assertEqual(readiness["status"], "ready")
        self.assertEqual(
            {check["id"] for check in readiness["checks"]}, {"python", "python_extension"}
        )
        self.assertEqual(self.profile_path.read_bytes(), before)
        self.assertFalse((self.directory / "ran-tool").exists())
        self.assertFalse(self.service.call("list_runs"))

    def test_native_checks_the_project_library_path(self):
        with patch.dict("os.environ", {"CUDAQ_PULSE_CAPI_LIBRARY": ""}):
            self.assertEqual(self.readiness("rabi")["checks"][0]["field"], "capi_library")
        library = self.project / "install" / "lib" / "libcudaq_pulse_c.so"
        library.parent.mkdir(parents=True)
        library.touch()
        self.write_profile({"capi_library": "install/lib/libcudaq_pulse_c.so"})
        self.assertEqual(self.readiness("rabi", "compile")["status"], "ready")
        self.write_profile({"variables": {"CUDAQ_PULSE_CAPI_LIBRARY": str(library)}})
        self.assertEqual(self.readiness("rabi", "compile")["status"], "ready")
        library.unlink()
        self.assertEqual(self.readiness("rabi", "compile")["checks"][0]["field"], "capi_library")

    def test_external_workers_and_hardware_runs_keep_dependencies_unchecked(self):
        recipe = self.service.call("read_recipe", {"path": "experiments/rabi.lab.json"})["recipe"]
        recipe["routine"].update(kind="command", command=["unavailable-command"])
        self.service.call(
            "create_recipe", {"path": "experiments/command.lab.json", "recipe": recipe}
        )
        self.assertEqual(self.readiness("command")["status"], "unchecked")

        self.write_profile(
            {"capi_library": "missing.dylib"},
            hardware_backends={
                "lab": {
                    "command": ["instrument-command"],
                    "targets": [recipe["target"]],
                    "max_points": 153,
                    "max_shots": 1,
                },
            },
        )
        recipe["backend"] = "hardware:lab"
        recipe["routine"].update(kind="mlir")
        self.service.call(
            "create_recipe", {"path": "experiments/hardware.lab.json", "recipe": recipe}
        )
        self.assertEqual(self.readiness("hardware")["adapter"], "hardware")
        self.assertEqual(self.readiness("hardware")["status"], "unchecked")
        self.assertEqual(
            self.readiness("hardware", "compile")["checks"][0]["field"], "capi_library"
        )
