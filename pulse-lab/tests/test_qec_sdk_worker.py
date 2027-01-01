# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pulselab.qec_sdk_worker import _retry_with_wheel_libraries, check_decoder
from pulselab.service import ApiError, Service


class StockDecoderScopeTests(unittest.TestCase):
    def test_rotated_cat_check_rejects_z_before_opening_the_stock_decoder(self):
        sdk = Mock()
        with self.assertRaisesRegex(ValueError, "Select X memory"):
            check_decoder(sdk, None, "cat-qubits", "Z")
        sdk.get_code.assert_not_called()
        sdk.get_decoder.assert_not_called()

    def test_linux_missing_runtime_retries_once_with_installed_wheel_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = Path("nvidia/cu13/lib/libcudart.so.13")
            stabilizer = Path("cuquantum/lib/libcustabilizer.so.0")
            for library in (runtime, stabilizer):
                (root / library).parent.mkdir(parents=True)
                (root / library).touch()
            wheels = {
                "cudaq-qec-cu13": SimpleNamespace(),
                "nvidia-cuda-runtime": SimpleNamespace(
                    files=[runtime], locate_file=lambda path: root / path
                ),
                "custabilizer-cu13": SimpleNamespace(
                    files=[stabilizer], locate_file=lambda path: root / path
                ),
            }
            error = ImportError(
                "libcudart.so.13: cannot open shared object file: No such file or directory"
            )
            with (
                patch("pulselab.qec_sdk_worker.sys.platform", "linux"),
                patch.dict(os.environ, {"LD_LIBRARY_PATH": "/sdk/custom"}, clear=True),
                patch("pulselab.qec_sdk_worker._installed_wheel", side_effect=wheels.get),
                patch("pulselab.qec_sdk_worker.os.execve") as restart,
            ):
                _retry_with_wheel_libraries(error)
                executable, arguments, environment = restart.call_args.args
                self.assertEqual(executable, sys.executable)
                expected = getattr(
                    sys, "orig_argv", [sys.executable, "-m", "pulselab.qec_sdk_worker"]
                )
                self.assertEqual(arguments, [sys.executable, *expected[1:]])
                self.assertEqual(
                    environment["LD_LIBRARY_PATH"],
                    f"/sdk/custom:{root / runtime.parent}:{root / stabilizer.parent}",
                )
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/sdk/custom")
                with patch.dict(os.environ, environment, clear=True):
                    _retry_with_wheel_libraries(error)
                restart.assert_called_once()

    def test_unsupported_platform_and_unrelated_sdk_errors_leave_loader_alone(self):
        missing_runtime = ImportError(
            "libcudart.so.13: cannot open shared object file: No such file or directory"
        )
        with patch("pulselab.qec_sdk_worker._installed_wheel") as installed:
            with patch("pulselab.qec_sdk_worker.sys.platform", "darwin"):
                _retry_with_wheel_libraries(missing_runtime)
            with patch("pulselab.qec_sdk_worker.sys.platform", "linux"):
                _retry_with_wheel_libraries(ImportError("No module named 'cudaq_qec'"))
            installed.assert_not_called()


class StockDecoderReportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        project = directory / "project"
        project.mkdir()
        (project / "pulse-lab.json").write_text(
            json.dumps({"version": 1, "name": "Stock decoder check"})
        )
        self.service = Service(project, directory / "state")
        self.addCleanup(self.service.runs.close)
        self.report = {
            "decoder": "single_error_lut",
            "code": "repetition",
            "qubit_count": 3,
            "checks": [[0, 1], [1, 2]],
            "cases": [
                {
                    "qubit": 0,
                    "syndrome": [1, 0],
                    "correction": [1, 2],
                    "matched": True,
                    "time_ns": 20,
                },
                {"qubit": 1, "syndrome": [1, 1], "correction": [1], "matched": True, "time_ns": 21},
                {"qubit": 2, "syndrome": [0, 1], "correction": [], "matched": False, "time_ns": 22},
            ],
        }

    def receive(self, response):
        completed = SimpleNamespace(stdout=json.dumps(response).encode())
        with patch("pulselab.service.subprocess.run", return_value=completed):
            return self.service.call("check_qec_decoder", {"code": "cat-qubits", "basis": "X"})

    def test_matches_and_mismatches_are_checked_against_parity_supports(self):
        checked = self.receive({"result": self.report})
        self.assertEqual(checked, self.report)
        self.assertEqual([case["matched"] for case in checked["cases"]], [True, True, False])

    def test_sdk_check_uses_qec_interpreter_then_workspace_and_service_defaults(self):
        project = self.service.workspace.root
        workspace_python = ".pulse env/bin/python"
        qec_python = ".qec env/bin/python"
        profiles = [
            ({"python": workspace_python, "qec_python": qec_python}, str(project / qec_python)),
            ({"python": workspace_python, "qec_python": "python-qec"}, "python-qec"),
            ({"python": workspace_python}, str(project / workspace_python)),
            ({}, sys.executable),
        ]
        for environment, interpreter in profiles:
            with self.subTest(environment=environment):
                current = self.service.call("read_file", {"path": "pulse-lab.json"})
                config = {**json.loads(current["text"]), "environment": environment}
                self.service.call(
                    "write_file",
                    {
                        "path": "pulse-lab.json",
                        "text": json.dumps(config),
                        "revision": current["revision"],
                    },
                )
                completed = SimpleNamespace(stdout=json.dumps({"result": self.report}).encode())
                with patch("pulselab.service.subprocess.run", return_value=completed) as launch:
                    report = self.service.call(
                        "check_qec_decoder", {"code": "cat-qubits", "basis": "X"}
                    )
                self.assertEqual(report, self.report)
                self.assertEqual(
                    launch.call_args.args[0], [interpreter, "-m", "pulselab.qec_sdk_worker"]
                )
                self.assertEqual(
                    self.service.call("hardware_adapters", {})["python"],
                    str(project / workspace_python) if environment else sys.executable,
                )

    def test_missing_faults_and_inconsistent_matches_are_rejected(self):
        missing = deepcopy(self.report)
        missing["cases"].pop()
        false_match = deepcopy(self.report)
        false_match["cases"][2]["matched"] = True
        wrong_syndrome = deepcopy(self.report)
        wrong_syndrome["cases"][0]["syndrome"] = [0, 0]
        invalid_correction = deepcopy(self.report)
        invalid_correction["cases"][0]["correction"] = [3]
        for report in (missing, false_match, wrong_syndrome, invalid_correction):
            with self.subTest(report=report), self.assertRaises(ApiError) as caught:
                self.receive({"result": report})
            self.assertEqual(caught.exception.code, "qec_sdk_failed")

    def test_workspace_code_checks_saved_parity_and_distinguishes_logical_flips(self):
        document = {
            "version": 1,
            "name": "Custom phase detector",
            "qubits": 2,
            "memory_basis": "X",
            "checks": [{"id": "X01", "basis": "X", "support": [1, 0]}],
            "logical": {"X": [0], "Z": [0, 1]},
        }
        source = self.service.call(
            "create_file", {"path": "qec/memory.json", "text": json.dumps(document)}
        )
        request = {"code": "workspace", "basis": "X", "revision": source["revision"]}
        report = {
            "decoder": "single_error_lut",
            "code": document["name"],
            "qubit_count": 2,
            "checks": [[0, 1]],
            "check_ids": ["X01"],
            "cases": [
                {
                    "qubit": 0,
                    "syndrome": [1],
                    "correction": [0],
                    "matched": True,
                    "time_ns": 1,
                    "logical_flip": False,
                },
                {
                    "qubit": 1,
                    "syndrome": [1],
                    "correction": [0],
                    "matched": True,
                    "time_ns": 1,
                    "logical_flip": True,
                },
            ],
        }
        with patch(
            "pulselab.service.subprocess.run",
            return_value=SimpleNamespace(stdout=json.dumps({"result": report})),
        ) as launch:
            self.assertEqual(self.service.call("check_qec_decoder", request), report)
        sent = json.loads(launch.call_args.kwargs["input"])
        self.assertEqual(
            sent["workspace_code"],
            {
                "code": document["name"],
                "qubit_count": 2,
                "checks": [[0, 1]],
                "check_ids": ["X01"],
                "logical": [0],
            },
        )

        for altered in (
            {"check_ids": ["other"]},
            {"cases": [report["cases"][0], {**report["cases"][1], "logical_flip": False}]},
        ):
            response = {"result": {**report, **altered}}
            with (
                patch(
                    "pulselab.service.subprocess.run",
                    return_value=SimpleNamespace(stdout=json.dumps(response)),
                ),
                self.assertRaises(ApiError) as error,
            ):
                self.service.call("check_qec_decoder", request)
            self.assertEqual(error.exception.code, "qec_sdk_failed")

        with (
            patch("pulselab.service.subprocess.run") as launch,
            self.assertRaises(ApiError) as error,
        ):
            self.service.call("check_qec_decoder", {**request, "revision": "stale"})
        self.assertEqual(error.exception.code, "conflict")
        launch.assert_not_called()

    def test_unavailable_sdk_remains_a_distinct_error(self):
        with self.assertRaises(ApiError) as caught:
            self.receive({"error": "The SDK is missing.", "code": "qec_sdk_missing"})
        self.assertEqual(caught.exception.code, "qec_sdk_missing")
