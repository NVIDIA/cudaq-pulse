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

    def test_native_and_rust_check_actual_library_and_selected_executable_paths(self):
        with patch.dict("os.environ", {"CUDAQ_PULSE_CAPI_LIBRARY": ""}):
            self.assertEqual(self.readiness("rabi")["checks"][0]["field"], "capi_library")
        library = self.project / "install" / "lib" / "libcudaq_pulse_c.so"
        library.parent.mkdir(parents=True)
        library.touch()
        cargo = self.project / "tools" / "bin" / "cargo"
        self.make_executable(cargo)
        self.write_profile(
            {"capi_library": "install/lib/libcudaq_pulse_c.so", "cargo": "tools/bin/cargo"}
        )
        self.assertEqual(self.readiness("rabi", "compile")["status"], "ready")

        readiness = self.readiness("rabi-rust")
        self.assertEqual(readiness["status"], "missing")
        self.assertEqual(
            [check["field"] for check in readiness["checks"] if check["status"] == "missing"],
            ["rust_crate"],
        )
        crate = self.project / "rust" / "cudaq-pulse"
        crate.mkdir(parents=True)
        (crate / "Cargo.toml").write_text('[package]\nname = "cudaq-pulse"\n')
        self.write_profile(
            {
                "rust_crate": "rust/cudaq-pulse",
                "cargo": "tools/bin/cargo",
                "variables": {"CUDAQ_PULSE_CAPI_LIBRARY": str(library)},
            }
        )
        self.assertEqual(self.readiness("rabi-rust")["status"], "ready")
        self.assertFalse((self.directory / "ran-tool").exists())

    def test_rust_library_override_does_not_change_the_direct_c_abi_library(self):
        rust = "rust-install/lib/libcudaq_pulse_c.so"
        native = "native-install/lib/libcudaq_pulse_c.so"
        for path in (rust, native):
            (self.project / path).parent.mkdir(parents=True)
        (self.project / rust).touch()
        self.write_profile({"rust_capi_library": rust, "capi_library": native})
        rust_check = self.readiness("rabi-rust")["checks"][0]
        native_check = self.readiness("rabi")["checks"][0]
        self.assertEqual((rust_check["id"], rust_check["status"]), ("rust_capi_library", "ready"))
        self.assertEqual((native_check["id"], native_check["status"]), ("capi_library", "missing"))

        (self.project / native).touch()
        (self.project / rust).unlink()
        self.assertEqual(self.readiness("rabi-rust")["checks"][0]["field"], "rust_capi_library")
        self.assertEqual(self.readiness("rabi")["checks"][0]["status"], "ready")
        self.write_profile({"capi_library": native})
        self.assertEqual(self.readiness("rabi-rust")["checks"][0]["status"], "ready")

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
