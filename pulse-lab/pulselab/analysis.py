# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run analysis and locally versioned calibration proposals."""

import json
import math
import re
import time
import uuid
from pathlib import Path

from .agent import atomic_json


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _require_rabi_amplitude_axis(axis):
    names = {
        "amp",
        "amplitude",
        "driveamp",
        "driveamplitude",
        "drivegain",
        "rabiamplitude",
        "rabirate",
        "rabiratehz",
    }
    if axis and axis.get("type", "float") in {"float", "integer"}:
        if axis.get("analysis_role") == "drive_amplitude" or any(
            re.sub(r"[^a-z0-9]", "", axis.get(field, "").lower()) in names
            for field in ("name", "label")
        ):
            return
    raise ValueError("A Rabi fit requires a drive amplitude axis.")


def _fit_rabi(samples):
    # Solve offset and contrast exactly for each candidate pi amplitude and
    # then refine the scalar search around the best positive-contrast fit.
    if len(samples) < 5 or samples[0][0] < 0 or samples[-1][0] <= 0:
        raise ValueError("A Rabi fit needs at least five distinct nonnegative amplitudes")
    x_span = samples[-1][0] - samples[0][0]
    spacing = min(right[0] - left[0] for left, right in zip(samples, samples[1:], strict=False))
    # Resolving a pi rotation takes a point for each; look for up to 100.
    rotations = min(0.9 * (len(samples) - 1), 100)
    lower = max(x_span / max(rotations, 5), 1.1 * spacing)
    upper = 2 * samples[-1][0]

    def evaluate(pi_amplitude):
        wave = [math.sin(math.pi * x / (2 * pi_amplitude)) ** 2 for x, _ in samples]
        xs = sum(wave) / len(wave)
        ys = sum(y for _, y in samples) / len(samples)
        variance = sum((value - xs) ** 2 for value in wave)
        if variance <= 1e-12:
            return math.inf, 0, 0
        contrast = (
            sum(
                (value - xs) * (sample[1] - ys)
                for value, sample in zip(wave, samples, strict=False)
            )
            / variance
        )
        if contrast <= 0:
            return math.inf, 0, 0
        offset = ys - contrast * xs
        rss = sum(
            (sample[1] - (offset + contrast * value)) ** 2
            for value, sample in zip(wave, samples, strict=False)
        )
        return rss, offset, contrast

    bounds = (lower, upper)
    # The error has a minimum for each number of rotations that nearly fits,
    # all about as wide. Step evenly through them, at least four times per
    # rotation, then refine the best one.
    fewest, most = x_span / upper, x_span / lower
    tried = [x_span / (fewest + (most - fewest) * index / 400) for index in range(401)]
    index = min(range(401), key=lambda index: evaluate(tried[index])[0])
    lower, upper = tried[min(index + 2, 400)], tried[max(index - 2, 0)]
    for _ in range(3):
        step = (upper - lower) / 80
        best = min((evaluate(lower + index * step), lower + index * step) for index in range(81))
        fitted, value = best
        lower, upper = max(bounds[0], value - 2 * step), min(bounds[1], value + 2 * step)
    rss, offset, contrast = fitted
    if not math.isfinite(rss) or value <= bounds[0] + step or value >= bounds[1] - step:
        raise ValueError("The sweep does not resolve a Rabi pi amplitude")
    delta = max(step, value * 1e-4)
    curvature = (evaluate(value + delta)[0] + evaluate(value - delta)[0] - 2 * rss) / delta**2
    stderr = (
        math.sqrt(2 * rss / ((len(samples) - 3) * curvature))
        if curvature > 0 and math.isfinite(curvature)
        else None
    )
    fit = [
        {
            "x": x,
            "observed": y,
            "fitted": offset + contrast * math.sin(math.pi * x / (2 * value)) ** 2,
        }
        for x, y in samples
    ]
    return {
        "value": value,
        "stderr": stderr,
        "offset": offset,
        "contrast": contrast,
        "rmse": math.sqrt(rss / len(samples)),
        "samples": fit,
    }


def analyze_run(run, *, metric, axis, method, point_index=None, fixed=None):
    """Analyze recorded points, optionally within a set of fixed sweep coordinates."""
    if run.get("status") != "succeeded":
        raise ValueError("Select a completed run to analyze")
    if method not in {"peak", "rabi"}:
        raise ValueError("Analysis method must be peak or rabi")
    rows = run.get("results") or run.get("points") or []
    candidates = [
        (row.get("index", index), row)
        for index, row in enumerate(rows)
        if isinstance(row, dict) and _finite(row.get("metrics", {}).get(metric))
    ]
    if not candidates:
        raise ValueError(f"The run does not contain a numeric {metric!r} result")
    axes = {item["name"]: item for item in run["recipe"].get("axes", [])}
    if axis is None:
        axis = next(iter(axes), None)
    if axis is not None and axis not in axes:
        raise ValueError("Select an axis from the run")
    if method == "rabi":
        _require_rabi_amplitude_axis(axes.get(axis))
    if fixed is not None:
        if not isinstance(fixed, dict) or any(
            name not in axes
            or name == axis
            or (type(value) not in (str, bool) and not _finite(value))
            for name, value in fixed.items()
        ):
            raise ValueError(
                "A fixed sweep slice needs scalar values on axes other than the fit axis"
            )
        candidates = [
            (index, row)
            for index, row in candidates
            if all(
                row.get("display_point", row.get("point", {})).get(name) == value
                for name, value in fixed.items()
            )
        ]
        if not candidates:
            raise ValueError(
                f"The selected sweep slice does not contain a numeric {metric!r} result"
            )

    def peak(rows):
        return max(rows, key=lambda item: item[1]["metrics"][metric])

    best_index, best = peak(candidates)
    chosen = best
    if point_index is not None:
        chosen = next((row for index, row in candidates if index == point_index), None)
        if chosen is None:
            raise ValueError("The selected point has no result for this metric")
    fit = {}
    if method == "rabi":
        basis = chosen.get("display_point", chosen.get("point", {}))
        fixed = {name: value for name, value in basis.items() if name != axis}
        samples = {}
        for index, row in candidates:
            point = row.get("display_point", row.get("point", {}))
            if _finite(point.get(axis)) and all(
                point.get(name) == value for name, value in fixed.items()
            ):
                samples[point[axis]] = (index, row)
        fit = _fit_rabi(sorted((x, row["metrics"][metric]) for x, (_, row) in samples.items()))
        best_index, best = peak(samples.values())
    coordinates = best.get("display_point", best.get("point", {}))
    result = {
        "point_index": best_index,
        "point": coordinates,
        "metric": metric,
        "peak": best["metrics"][metric],
        "method": method,
        "axis": axis,
        "unit": axes.get(axis, {}).get("unit", ""),
        "value": coordinates.get(axis),
        "stderr": None,
        **fit,
    }
    if fixed or method == "rabi":
        result["fixed"] = fixed
    return result


class Calibrations:
    def __init__(self, directory, runner):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.runner = runner

    def list(self):
        records = [
            json.loads(path.read_text(encoding="utf-8")) for path in self.directory.glob("*.json")
        ]
        return sorted(records, key=lambda record: record["created_at"], reverse=True)

    def _latest(self, parameter, target, backend):
        records = [
            record
            for record in self.list()
            if record["parameter"] == parameter
            and record["target"] == target
            and record["backend"] == backend
            and record["status"] == "promoted"
        ]
        return max(records, key=lambda record: record["promoted_at"], default=None)

    def _path(self, id):
        if not isinstance(id, str) or not re.fullmatch(r"[0-9a-f]{32}", id):
            raise ValueError("Invalid calibration ID")
        return self.directory / f"{id}.json"

    def propose(self, run_id, parameter, analysis):
        if not isinstance(parameter, str) or not re.fullmatch(r"[A-Za-z][\w.-]{0,79}", parameter):
            raise ValueError("Choose a calibration parameter name such as q0.pi_amplitude")
        if not _finite(analysis.get("value")):
            raise ValueError("Choose a numeric sweep coordinate for calibration")
        run = self.runner.get(run_id)
        target, backend = run["recipe"]["target"], run["recipe"].get("backend", "simulator")
        previous = self._latest(parameter, target, backend)
        record = {
            "id": uuid.uuid4().hex,
            "parameter": parameter,
            "status": "proposed",
            "created_at": time.time(),
            "run_id": run_id,
            "recipe_revision": run["recipe_revision"],
            "analysis": analysis,
            "base_revision": previous["id"] if previous else None,
            "backend": backend,
            "target": target,
        }
        atomic_json(self._path(record["id"]), record)
        return record

    def promote(self, id):
        path = self._path(id)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError("Calibration proposal not found") from exc
        if record["status"] != "proposed":
            raise ValueError("This calibration proposal is already promoted")
        if record["analysis"]["method"] == "rabi":
            run = self.runner.get(record["run_id"])
            axis = next(
                (
                    axis
                    for axis in run["recipe"].get("axes", [])
                    if axis["name"] == record["analysis"]["axis"]
                ),
                None,
            )
            _require_rabi_amplitude_axis(axis)
        previous = self._latest(record["parameter"], record["target"], record["backend"])
        if record["base_revision"] != (previous["id"] if previous else None):
            raise ValueError(
                "This parameter has a newer revision. Prepare a fresh calibration proposal."
            )
        record["status"] = "promoted"
        record["promoted_at"] = time.time()
        atomic_json(path, record)
        return record
