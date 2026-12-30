# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Labeled measurements and sweep coordinates for xarray and NetCDF."""

import json
import math
import os
import re
import tempfile
from hashlib import sha256
from pathlib import Path

from .workspace_transfer import WORKSPACE_FORMAT

_RECORDING_LIMIT = 32 * 1024 * 1024
_IQ_FORMAT = "pulse-lab.readout-iq/1"
_IQ_RECORDING_FORMAT = "cudaq-pulse.lab.iq-recording/1"


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object.")
    return value


def _verified_text(value, label, limit):
    value = _object(value, label)
    text = value.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{label} must contain text.")
    content = text.encode("utf-8")
    if len(content) > limit or sha256(content).hexdigest() != value.get("revision"):
        raise ValueError(f"{label} exceeds its size limit or does not match its recorded revision.")
    return text


def _read_iq_recording(bundle):
    metadata = _verified_text(bundle.get("metadata"), "I/Q metadata", 128 * 1024)
    artifact = _verified_text(bundle.get("artifact"), "I/Q artifact", 2 * 1024 * 1024)
    selected = _object(json.loads(metadata), "I/Q metadata")
    if selected.get("artifact_revision") != bundle["artifact"]["revision"]:
        raise ValueError("I/Q metadata does not match the selected artifact.")
    origin = _object(selected.get("origin"), "I/Q origin")
    point = _object(selected.get("point"), "I/Q point")
    if any(
        not isinstance(origin.get(key), str) or not origin[key].strip()
        for key in ("id", "input_revision", "name", "target")
    ):
        raise ValueError("I/Q metadata does not describe its original run.")
    status = {
        "status": "succeeded",
        "action": "run",
        "id": origin["id"],
        "input_revision": origin["input_revision"],
        "recipe": {"name": origin["name"], "target": origin["target"]},
    }
    return status, [{**point, "artifacts": {"iq_samples": artifact}}], point.get("index")


def read_recording(path):
    """Return the run, point records and selection from a Lab recording download."""
    with Path(path).open("rb") as stream:
        raw = stream.read(_RECORDING_LIMIT + 1)
    if len(raw) > _RECORDING_LIMIT:
        raise ValueError("Choose a Pulse Lab recording of at most 32 MiB.")
    bundle = _object(json.loads(raw), "Pulse Lab recording")
    if bundle.get("format") == _IQ_RECORDING_FORMAT:
        return _read_iq_recording(bundle)
    if bundle.get("format") != WORKSPACE_FORMAT:
        raise ValueError("Choose a Pulse Lab recording downloaded from Share or Recorded I/Q.")
    opening = bundle.get("opening_run")
    history = bundle.get("history")
    if not isinstance(opening, dict) or not isinstance(history, list):
        raise ValueError("The bundle does not select a recorded run.")
    run_id = opening.get("id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("The bundle does not select a recorded run.")
    runs = [
        row.get("value")
        for row in history
        if isinstance(row, dict) and row.get("key") == f"job/{run_id}"
    ]
    if len(runs) != 1 or not isinstance(runs[0], dict):
        raise ValueError("The bundle must contain one selected recorded run.")
    run = runs[0]
    status = run.get("status")
    if not isinstance(status, dict) or status.get("id") != run_id:
        raise ValueError("The recorded run does not match the bundle selection.")
    engine = _object(run.get("engine", {}), "Recorded engine")
    options = _object(engine.get("options", {}), "Recorded engine options")
    modes = options.get("modes")
    return (
        {**status, "input_revision": run.get("input_revision"), "simulation_modes": modes},
        run.get("results"),
        opening.get("point"),
    )


def _name(prefix, value):
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        return prefix + value
    return prefix + "_" + value.encode("utf-8").hex()


def _numeric(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _series(values, label):
    if all(value is None or _numeric(value) for value in values):
        return [float("nan") if value is None else value for value in values]
    if all(isinstance(value, str) for value in values):
        return values
    raise ValueError(f"{label} must contain finite numbers or text labels.")


def _iq_data(rows, text_for_point):
    windows = {
        key: []
        for key in (
            "point",
            "physical_qudit",
            "readout",
            "start_ns",
            "end_ns",
            "iteration",
            "shot_count",
        )
    }
    observations = {key: [] for key in ("window_index", "shot", "i", "q", "level")}
    for row in rows:
        artifact = text_for_point(row)
        if artifact is None:
            continue
        data = json.loads(artifact)
        if not isinstance(data, dict) or data.get("format") != _IQ_FORMAT:
            raise ValueError("Choose an I/Q artifact in pulse-lab.readout-iq/1 format.")
        acquired, shots = data.get("measurements"), data.get("shots")
        if not isinstance(acquired, list) or not isinstance(shots, list):
            raise ValueError("The I/Q artifact does not describe its windows and shots.")
        offset = len(windows["point"])
        for window in acquired:
            if not isinstance(window, dict):
                raise ValueError("I/Q windows must be objects.")
            qudit, readout = window.get("qudit"), window.get("readout")
            start, end = window.get("start_ns"), window.get("end_ns")
            iteration = window.get("iteration")
            if (
                any(type(value) is not int or value < 0 for value in (qudit, readout))
                or not _numeric(start)
                or not _numeric(end)
                or end < start
                or not isinstance(iteration, list)
                or any(type(value) is not int or value < 0 for value in iteration)
            ):
                raise ValueError("The I/Q artifact contains invalid acquisition coordinates.")
            values = (row["index"], qudit, readout, start, end, json.dumps(iteration), len(shots))
            for column, value in zip(windows.values(), values, strict=True):
                column.append(value)
        for shot, samples in enumerate(shots):
            if not isinstance(samples, list) or len(samples) != len(acquired):
                raise ValueError("I/Q shots must match the acquired window count.")
            for index, sample in enumerate(samples):
                if sample is None:
                    continue
                if (
                    not isinstance(sample, list)
                    or len(sample) != 3
                    or not all(_numeric(value) for value in sample[:2])
                    or type(sample[2]) is not int
                    or sample[2] < 0
                ):
                    raise ValueError("The I/Q artifact contains an invalid sample.")
                for column, value in zip(
                    observations.values(), (offset + index, shot, *sample), strict=True
                ):
                    column.append(value)
    return windows, observations


def to_dataset(run, rows, *, selected_point=None, iq_reader=None):
    """Build an xarray Dataset with physical labels and sparse I/Q window indices."""
    try:
        import xarray as xr
    except ImportError as error:
        raise ValueError("Install xarray and h5netcdf to export a Pulse Lab dataset.") from error

    if run.get("status") != "succeeded" or run.get("action") != "run" or not rows:
        raise ValueError("Choose a completed Pulse Lab run with recorded points.")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("A recorded run must contain point objects.")
    indices = [row.get("index") for row in rows]
    if any(type(index) is not int or index < 0 for index in indices) or len(set(indices)) != len(
        indices
    ):
        raise ValueError("The recorded points require distinct nonnegative indices.")
    if selected_point is not None and (
        type(selected_point) is not int or selected_point not in indices
    ):
        raise ValueError("The selected point is missing from the recorded results.")

    recipe = _object(run.get("recipe", {}), "Recorded experiment")
    axes = run.get("axes") or recipe.get("axes", [])
    if not isinstance(axes, list) or any(
        not isinstance(axis, dict) or not isinstance(axis.get("name"), str) or not axis["name"]
        for axis in axes
    ):
        raise ValueError("Recorded axes require names.")
    if len({axis["name"] for axis in axes}) != len(axes):
        raise ValueError("Recorded axis names must be unique.")
    for row in rows:
        for key in ("point", "display_point", "metrics"):
            _object(row.get(key, {}), f"Recorded point {key}")
    coords = {"point": indices}
    data_vars = {
        "bindings_json": (
            "point",
            [json.dumps(row.get("point", {}), allow_nan=False, ensure_ascii=False) for row in rows],
        )
    }
    for axis in axes:
        name = axis["name"]
        attrs = {
            "pulse_name": name,
            "long_name": axis.get("label") or name,
            "units": axis.get("unit") or "",
        }
        display = [
            row.get("display_point", {}).get(name, row.get("point", {}).get(name)) for row in rows
        ]
        resolved = [row.get("point", {}).get(name) for row in rows]
        coords[_name("axis_", name)] = ("point", _series(display, name), attrs)
        if resolved != display:
            coords[_name("binding_", name)] = (
                "point",
                _series(resolved, name),
                {"pulse_name": name},
            )

    metric_names = sorted({key for row in rows for key in row.get("metrics", {})})
    for name in metric_names:
        values = [row.get("metrics", {}).get(name) for row in rows]
        if any(_numeric(value) for value in values):
            data_vars[_name("metric_", name)] = (
                "point",
                _series(values, name),
                {"pulse_name": name},
            )
    if modes := run.get("simulation_modes"):
        if (
            not isinstance(modes, list)
            or any(type(mode) is not int or mode < 0 for mode in modes)
            or len(set(modes)) != len(modes)
        ):
            raise ValueError("Simulation modes require distinct physical qudit IDs.")
        coords["simulation_qudit"] = modes

    if iq_reader is not None:
        windows, observations = _iq_data(rows, iq_reader)
        if windows["point"]:
            coords["iq_window"] = list(range(len(windows["point"])))
            for name, values in windows.items():
                attrs = {"units": "ns"} if name.endswith("_ns") else {}
                data_vars["iq_window_" + name] = ("iq_window", values, attrs)
            for name, values in observations.items():
                data_vars["iq_" + name] = ("iq_sample", values)
    attrs = {
        "format": "cudaq-pulse.lab.dataset/1",
        "run_id": run["id"],
        "experiment": recipe.get("name", ""),
        "target": recipe.get("target", ""),
        "input_revision": run.get("input_revision") or "",
        "axes_json": json.dumps(axes, allow_nan=False, ensure_ascii=False),
    }
    if selected_point is not None:
        attrs["selected_point"] = selected_point
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


def _embedded_iq(row):
    artifacts = _object(row.get("artifacts", {}), "Recorded artifacts")
    artifact = artifacts.get("iq_samples")
    if artifact is not None and not isinstance(artifact, str):
        raise ValueError("The recording's I/Q artifact must contain text.")
    return artifact


def _recorded_iq(client, run_id, row):
    index = row["index"]
    detail = client.call("get_point", {"id": run_id, "index": index})
    reference = detail.get("artifacts", {}).get("iq_samples")
    if reference is None:
        return None
    artifact = client.call("read_artifact", {"id": run_id, "index": index, "name": "iq_samples"})
    if artifact.get("encoding") == "download":
        content = client.download_artifact(run_id, "iq_samples", index, limit=_RECORDING_LIMIT)
    elif artifact.get("encoding") == "utf-8":
        content = artifact["text"].encode("utf-8")
    else:
        raise ValueError("The I/Q artifact must contain UTF-8 text.")
    if reference.get("revision") != sha256(content).hexdigest():
        raise ValueError("The I/Q artifact does not match its recorded revision.")
    return content.decode("utf-8")


def export_dataset(destination, *, client=None, run_id=None, recording=None, include_iq=False):
    """Write one immutable run as NetCDF without replacing an existing export."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    if recording is not None:
        run, rows, selection = read_recording(recording)
        reader = _embedded_iq
    elif client is not None and run_id is not None:
        run = client.call("get_run", {"id": run_id})
        rows = run.get("results")
        selection = None
        reader = (lambda row: _recorded_iq(client, run_id, row)) if include_iq else None
    else:
        raise ValueError("Choose a Pulse Lab run ID or a downloaded recording.")
    dataset = to_dataset(run, rows, selected_point=selection, iq_reader=reader)
    with tempfile.TemporaryDirectory(prefix=".pulse-dataset-", dir=destination.parent) as temporary:
        output = Path(temporary) / "run.nc"
        try:
            dataset.to_netcdf(output, engine="h5netcdf")
        except ImportError as error:
            raise ValueError("Install h5netcdf and h5py to write the NetCDF file.") from error
        os.link(output, destination)
    return {"path": str(destination), "run": run["id"], "points": dataset.sizes["point"]}
