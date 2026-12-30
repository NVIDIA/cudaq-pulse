# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

from pulselab.dataset import export_dataset, read_recording, to_dataset
from pulselab.workspace_transfer import WORKSPACE_FORMAT

try:
    import h5netcdf  # noqa: F401
    import xarray as xr
except ImportError:
    xr = None


def part(value):
    text = json.dumps(value)
    return {"text": text, "revision": sha256(text.encode()).hexdigest()}


IQ = {
    "format": "pulse-lab.readout-iq/1",
    "measurements": [
        {"qudit": 5, "readout": 0, "start_ns": 10, "end_ns": 20, "iteration": []},
        {"qudit": 2, "readout": 1, "start_ns": 20, "end_ns": 30, "iteration": [1]},
    ],
    "shots": [[[1.5, -0.25, 1], None], [[0.2, 0.3, 0], [-1.5, 0.55, 1]]],
}
STATUS = {
    "id": "run-fixture",
    "status": "succeeded",
    "action": "run",
    "recipe": {
        "name": "Two carriers",
        "target": "simulator",
        "axes": [{"name": "detuning", "label": "Drive offset", "unit": "MHz"}],
    },
}
ROWS = [
    {
        "index": index,
        "point": {"detuning": value * 1e6},
        "display_point": {"detuning": value},
        "metrics": {"population": 0.25 + index / 10},
    }
    for index, value in enumerate((2, 3))
]


class DatasetTests(unittest.TestCase):
    def test_iq_recording_refuses_changed_metadata(self):
        artifact = part(IQ)
        metadata = part(
            {
                "origin": {
                    "id": STATUS["id"],
                    "name": STATUS["recipe"]["name"],
                    "target": "simulator",
                    "input_revision": "fixture-revision",
                },
                "point": ROWS[0],
                "artifact_revision": artifact["revision"],
            }
        )
        bundle = {
            "format": "cudaq-pulse.lab.iq-recording/1",
            "artifact": artifact,
            "metadata": metadata,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recording.json"
            path.write_text(json.dumps(bundle), encoding="utf-8")
            run, rows, selected = read_recording(path)
            self.assertEqual((run["id"], selected), (STATUS["id"], 0))
            self.assertEqual(json.loads(rows[0]["artifacts"]["iq_samples"]), IQ)
            metadata["text"] += " "
            path.write_text(json.dumps(bundle), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recorded revision"):
                read_recording(path)

    @unittest.skipIf(xr is None, "requires optional NetCDF stack")
    def test_browser_recording_round_trips_coordinates_and_sparse_iq(self):
        recording = {
            "format": WORKSPACE_FORMAT,
            "opening_run": {"id": STATUS["id"], "point": 1},
            "history": [
                {
                    "key": f"job/{STATUS['id']}",
                    "value": {
                        "status": STATUS,
                        "engine": {"options": {"modes": [5, 2]}},
                        "results": [
                            ROWS[0],
                            {**ROWS[1], "artifacts": {"iq_samples": json.dumps(IQ)}},
                        ],
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "recording.json"
            source.write_text(json.dumps(recording), encoding="utf-8")
            output = Path(directory) / "run.nc"
            self.assertEqual(export_dataset(output, recording=source)["points"], 2)
            with xr.open_dataset(output, engine="h5netcdf") as dataset:
                self.assertEqual(dataset.axis_detuning.attrs["units"], "MHz")
                self.assertEqual(dataset.axis_detuning.values.tolist(), [2, 3])
                self.assertEqual(dataset.binding_detuning.values.tolist(), [2e6, 3e6])
                self.assertEqual(dataset.simulation_qudit.values.tolist(), [5, 2])
                self.assertEqual(dataset.iq_window_point.values.tolist(), [1, 1])
                self.assertEqual(dataset.iq_window_physical_qudit.values.tolist(), [5, 2])
                self.assertEqual(dataset.iq_window.values.tolist(), [0, 1])
                self.assertEqual(dataset.iq_window_index.values.tolist(), [0, 0, 1])
                self.assertEqual(dataset.iq_shot.values.tolist(), [0, 1, 1])
                self.assertEqual(dataset.iq_q.values.tolist(), [-0.25, 0.3, 0.55])
                self.assertEqual(dataset.attrs["selected_point"], 1)
            with self.assertRaisesRegex(ValueError, "Destination already exists"):
                export_dataset(output, recording=source)

    @unittest.skipIf(xr is None, "requires optional NetCDF stack")
    def test_downloaded_local_iq_checks_revision_and_can_be_omitted(self):
        artifact = part(IQ)
        client = Mock()
        client.call.side_effect = [
            {**STATUS, "results": ROWS[:1]},
            {"artifacts": {"iq_samples": {"revision": artifact["revision"]}}},
            {"encoding": "download"},
        ]
        client.download_artifact.return_value = artifact["text"].encode()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "download.nc"
            export_dataset(output, client=client, run_id=STATUS["id"], include_iq=True)
            with xr.open_dataset(output, engine="h5netcdf") as dataset:
                self.assertEqual(dataset.sizes["iq_sample"], 3)
            client.download_artifact.assert_called_once()
        self.assertNotIn("iq_i", to_dataset(STATUS, ROWS))
