# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pulselab import python_worker
from pulselab.runner import RunManager
from pulselab.workspace import Workspace, WorkspaceError


class PythonShotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "pulse-lab.json").write_text('{"version":1}')
        (self.root / "kernel.py").touch()
        self.workspace = Workspace(self.root)
        self.options = {}
        self.recipe = {
            "version": 1,
            "name": "Sample",
            "target": "test",
            "routine": {
                "kind": "python",
                "source": "kernel.py",
                "entry": "sample",
                "options": self.options,
            },
            "axes": [{"name": "gain", "start": 0, "stop": 1, "count": 2}],
        }

    def test_simulator_receives_planned_shots(self):
        runs = RunManager(self.workspace, self.root / "runs")
        self.addCleanup(runs.close)
        pulse = Mock(__file__="mock", __version__="test")
        pulse.simulate.return_value = Mock(
            qudits=[], times_ns=(0, 1), branches=[], measurements=[], records=None
        )

        def run_worker(run_id, command, project, environment, request, timeout, hardware):
            self.assertFalse(hardware)
            return python_worker.run(request)

        cases = [
            ({}, {}, None),
            ({}, {"branches": "sampled"}, 1),
            ({"shots": 64}, {}, 64),
            ({"shots": 64}, {"shots_count": None}, 64),
            ({"shots": 64}, {"shots_count": 64}, 64),
            ({}, {"shots_count": 7, "branches": "sampled"}, 7),
        ]
        with (
            patch.object(runs, "_run_process", run_worker),
            patch.dict(sys.modules, {"cudaq_pulse": pulse}),
            patch.multiple(
                python_worker,
                load_routine=Mock(),
                resolve_quantum_system=Mock(return_value=Mock(qudits=[0])),
                lower_and_capture=Mock(return_value=(None, None, None)),
                scheduled=Mock(return_value={}),
                write_artifacts=Mock(return_value=({}, [])),
            ),
        ):
            for index, (top, simulation, expected) in enumerate(cases):
                with self.subTest(top=top, simulation=simulation):
                    pulse.simulate.reset_mock()
                    self.options["simulation"] = simulation
                    path = f"experiment-{index}.lab.json"
                    self.workspace.write_recipe(path, {**self.recipe, **top})
                    run = runs.wait(runs.submit(path)["id"], 5)
                    self.assertEqual(run["status"], "succeeded", run.get("error"))
                    planned = expected or 1
                    self.assertEqual(run["execution"]["shots"], planned)
                    self.assertEqual(run["execution"]["total_shots"], 2 * planned)
                    self.assertEqual(run["recipe"].get("shots", 1), planned)
                    self.assertEqual(pulse.simulate.call_count, 2)
                    for call in pulse.simulate.call_args_list:
                        if expected is None:
                            self.assertNotIn("shots_count", call.kwargs)
                            self.assertNotIn("seed", call.kwargs)
                        else:
                            self.assertEqual(call.kwargs["shots_count"], expected)
                    if "shots_count" in simulation and not top:
                        replay = runs.reproduce(run["id"], run["input_revision"])
                        self.assertEqual(runs.wait(replay["id"], 5)["status"], "succeeded")

    def test_rejects_mismatched_and_invalid_counts(self):
        self.options["simulation"] = {"shots_count": 7}
        with self.assertRaisesRegex(WorkspaceError, "must agree"):
            self.workspace.validate({**self.recipe, "shots": 64})
        for shots in (0, -1, 1_000_001, True, 1.5, "7"):
            self.options["simulation"] = {"shots_count": shots}
            with self.subTest(shots=shots), self.assertRaisesRegex(WorkspaceError, "shots_count"):
                self.workspace.validate(self.recipe)

    def test_other_adapters_ignore_python_simulation_shots(self):
        self.options["simulation"] = {"shots_count": 7}
        self.recipe["shots"] = 64
        adapter = {"targets": ["test"], "max_points": 2, "max_shots": 64}
        hardware = self.workspace.validate(
            {**self.recipe, "backend": "hardware:fixture"},
            project_config={"hardware_backends": {"fixture": adapter}},
        )
        self.assertEqual(hardware["execution"]["shots"], 64)
        self.options["mode"] = "protocol"
        self.assertEqual(self.workspace.validate(self.recipe)["execution"]["shots"], 64)
        del self.options["mode"]
        self.recipe["routine"].update(kind="command", command=["custom"])
        self.assertEqual(self.workspace.validate(self.recipe)["execution"]["shots"], 64)
