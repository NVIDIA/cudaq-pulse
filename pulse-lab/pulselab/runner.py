# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable Lab job records and subprocess workers for registered routines."""

from __future__ import annotations

import fcntl
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from .browser_bundle import (
    export_browser_bundle,
    export_browser_motion_compile,
    export_browser_point,
)
from .python_sweep import ARTIFACT as PYTHON_SWEEP_ARTIFACT
from .python_sweep import export_python_sweep
from .toolchain import adapter_host_environment, python_command, worker_environment, worker_profile
from .workspace import (
    CAPTURE_LIMIT,
    PROJECT_FILE,
    TEXT_LIMIT,
    Workspace,
    WorkspaceError,
    atomic_write,
    content_revision,
    display_points,
    format_json,
    integer,
    json_object,
    mapping,
    read_verified_snapshot,
    resolved_points,
    routine_dependencies,
    safe_path,
    string,
    timestamp,
    write_snapshot,
)

APPLICATION_ROOT = Path(__file__).resolve().parent.parent
FINISHED = {"succeeded", "failed", "cancelled", "interrupted"}
OUTPUT_LIMIT = 64 * 1024 * 1024
PREVIEW_LIMIT = 4 * 1024 * 1024
DECODER_HISTORY_LIMIT = 12
DECODER_HISTORY_BYTES = 8 * 1024 * 1024
DECODER_ARTIFACT = re.compile(
    r"(?:^|[_.:/-])(?:qec|decode|decoder)[_.-](?:diagnostics|telemetry|health)(?:\.json)?$", re.I
)
DECODER_METRIC = re.compile(
    r"(?:^|[_.:/-])(?:qec|decode|decoder)[_.-]|^logical_(?:error|failure)_rate$", re.I
)
WORKER_TIMEOUT = 15 * 60
RECORDED_INPUT_FIELDS = (
    "recipe",
    "axes",
    "shape",
    "point_count",
    "execution",
    "recipe_path",
    "recipe_revision",
    "input_revision",
    "files",
    "source_revision",
    "git_revision",
    "captured_at",
)
VISUAL_INPUT_FIELDS = ("visual_source", "lowered_routine")


def recorded_plan_revision(plan: dict) -> str:
    fields = {
        key: plan[key] for key in (*RECORDED_INPUT_FIELDS, *VISUAL_INPUT_FIELDS) if key in plan
    }
    return content_revision(json.dumps(fields, sort_keys=True, allow_nan=False).encode("utf-8"))


def decoder_evidence_point(result: dict) -> int | None:
    """Find a point with recorded adapter telemetry without opening artifact files."""

    def has_diagnostics(value):
        return isinstance(value, dict) and any(DECODER_ARTIFACT.search(name) for name in value)

    points = result.get("results")
    if not isinstance(points, list):
        return None
    first = metric_point = None
    for point in points:
        if not isinstance(point, dict):
            continue
        index = point.get("index")
        if type(index) is not int or index < 0:
            continue
        if first is None:
            first = index
        if has_diagnostics(point.get("artifacts")):
            return index
        metrics = point.get("metrics")
        if (
            metric_point is None
            and isinstance(metrics, dict)
            and any(
                DECODER_METRIC.search(name)
                and type(value) in (int, float)
                and -sys.float_info.max <= value <= sys.float_info.max
                for name, value in metrics.items()
            )
        ):
            metric_point = index
    return first if has_diagnostics(result.get("artifacts")) else metric_point


def _population_identity(run: dict, point: dict) -> tuple | None:
    """Identify a simulated population from the inputs and the worker's recorded mode."""
    recipe = run.get("recipe", {})
    routine = run.get("lowered_routine", recipe.get("routine", {}))
    kind = routine.get("kind")
    if kind in (None, "command") or run.get("execution", {}).get("mode") == "hardware":
        # External workers define their own metrics.
        return ()
    target = recipe.get("target")
    if target is None:
        return None
    options = routine.get("options", {})
    if kind == "python":
        modes = point.get("simulation_modes", [])
        qudit = point.get("population_qudit", options.get("metric_qudit"))
        if qudit is None and modes:
            qudit = modes[0]
        if qudit is None or (modes and qudit not in modes):
            return None
        return target, "level", qudit, int(options.get("metric_level", 1))

    # Native workers index the full basis in register order.
    modes = options.get("modes", [])
    level = options.get("population_level", 1)
    if len(modes) == 1:
        return target, "level", modes[0], level
    counts = options.get("level_counts", [])
    if not modes or any(not 0 <= mode < len(counts) or counts[mode] < 1 for mode in modes):
        return None
    return target, "basis", level, [(mode, counts[mode]) for mode in modes]


class RunManager:
    """Capture the inputs for each job, then dispatch a single local worker at a time."""

    def __init__(
        self,
        workspace: Workspace,
        storage_dir: str | Path,
        native_worker: list[str] | str | Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.storage = Path(storage_dir).expanduser().resolve()
        self.storage.mkdir(parents=True, exist_ok=True)
        if native_worker is None:
            native_worker = APPLICATION_ROOT / "native" / "worker.py"
        if isinstance(native_worker, (str, Path)):
            native_worker = [sys.executable, str(native_worker)]
        self.native_worker = list(native_worker)
        self._lock = threading.RLock()
        self._queue = queue.Queue()
        self._active: dict[str, subprocess.Popen] = {}
        self._closed = False
        self._store_lock = (self.storage / ".pulse-lab.lock").open("a")
        try:
            fcntl.flock(self._store_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._store_lock.close()
            raise WorkspaceError(
                "This run store is open in another Lab process.", "store_busy"
            ) from exc
        for record in self.list():
            if record["status"] not in FINISHED:
                self._update(
                    record, "interrupted", error="The Lab service stopped before this job finished."
                )
        self._thread = threading.Thread(
            target=self._serve_queue, name="pulse-lab-worker", daemon=True
        )
        self._thread.start()

    def _directory(self, run_id: object) -> Path:
        run_id = string(run_id, "Run ID")
        if len(run_id) != 32 or any(character not in "0123456789abcdef" for character in run_id):
            raise WorkspaceError("Invalid run ID.", "not_found")
        return self.storage / run_id

    def _record(self, run_id: str) -> dict:
        path = self._directory(run_id) / "run.json"
        if not path.is_file():
            raise WorkspaceError(f"Run does not exist: {run_id}", "not_found")
        return json_object(path.read_text(encoding="utf-8"), "saved run")

    def _save(self, record: dict) -> None:
        path = self._directory(record["id"]) / "run.json"
        atomic_write(path, format_json(record).encode("utf-8"))

    def _update(self, record: dict, status: str, **values) -> dict:
        if status == "running":
            values["started_at"] = timestamp()
        elif status in FINISHED:
            record = self._progress(record)
            values["finished_at"] = timestamp()
        updated = {**record, **values, "status": status}
        self._save(updated)
        return updated

    def submit(
        self,
        recipe_path: str,
        action: str = "run",
        expected_revision: str | None = None,
        point_index: int | None = None,
        hardware_preflight: str | None = None,
        *,
        source_draft=None,
    ) -> dict:
        if action not in {"run", "compile", "describe"}:
            raise WorkspaceError("Choose run, compile, or describe.")
        if source_draft is not None and action != "compile":
            raise WorkspaceError("Editor drafts can only be compiled.", "unsupported_action")
        run_id = uuid.uuid4().hex
        directory = self._directory(run_id)
        with self._lock:
            if self._closed:
                raise WorkspaceError("The Lab service is stopping.", "service_unavailable")
            directory.mkdir()
            try:
                plan = self.workspace.snapshot(
                    recipe_path, directory / "input", expected_revision, source_draft=source_draft
                )
                if (
                    action == "run"
                    and plan["recipe"]["routine"].get("options", {}).get("compile_only") is True
                ):
                    raise WorkspaceError(
                        "This experiment is compile-only. Use Compile to inspect its schedule.",
                        "unsupported_action",
                    )
                if action == "run" and plan["execution"]["mode"] == "hardware":
                    if hardware_preflight is None:
                        raise WorkspaceError(
                            "Confirm a hardware preflight before submitting this run.",
                            "hardware_confirmation_required",
                        )
                    if hardware_preflight != plan["input_revision"]:
                        raise WorkspaceError(
                            "Project inputs changed after hardware preflight. Prepare a new plan.",
                            "conflict",
                        )
                    plan["execution"]["confirmed_at"] = timestamp()
                elif (
                    plan["execution"]["mode"] == "hardware"
                    and plan["recipe"]["routine"]["kind"] == "command"
                ):
                    raise WorkspaceError(
                        "Use a simulator recipe to compile or describe a command routine.",
                        "unsupported_action",
                    )
                return self._queue_run(run_id, plan, action, point_index)
            except Exception:
                shutil.rmtree(directory)
                raise

    def _queue_run(self, run_id: str, plan: dict, action: str, point_index: int | None) -> dict:
        index = integer(
            point_index if point_index is not None else 0, "Point index", 0, plan["point_count"] - 1
        )
        environment = {**plan["environment"]}
        if "variables" in environment:
            environment["variables"] = sorted(environment["variables"])
        record = {
            **plan,
            "environment": environment,
            "id": run_id,
            "action": action,
            "status": "queued",
            "created_at": timestamp(),
            "started_at": None,
            "finished_at": None,
            "point_count": plan["point_count"] if action == "run" else 1,
            "completed_points": 0,
            "point_index": index,
        }
        record["input_plan_revision"] = recorded_plan_revision(record)
        self._save(record)
        self._queue.put(run_id)
        return record

    def reproduce(self, run_id: str, input_revision: str) -> dict:
        expected = string(input_revision, "Recorded input revision")
        with self._lock:
            if self._closed:
                raise WorkspaceError("The Lab service is stopping.", "service_unavailable")
            original_directory = self._directory(run_id)
            if original_directory.is_symlink():
                raise WorkspaceError("The recorded run directory was modified.", "conflict")
            original = self._record(run_id)
            if original["action"] != "run":
                raise WorkspaceError(
                    (
                        "Only a recorded simulation run can be reproduced. This job ran compile "
                        "or describe."
                    ),
                    "unsupported_action",
                )
            if original.get("execution", {}).get("mode") != "simulator":
                raise WorkspaceError(
                    "Recorded hardware runs require a new current-hardware preflight.",
                    "unsupported_action",
                )
            if original["status"] not in FINISHED:
                raise WorkspaceError(
                    (
                        "Wait for the original simulation to finish or cancel it before "
                        "reproducing it."
                    ),
                    "run_in_progress",
                )
            if original.get("input_revision") != expected:
                raise WorkspaceError(
                    "The recorded input revision changed. Reload the run before reproducing it.",
                    "conflict",
                )
            captured = read_verified_snapshot(
                original_directory / "input", original.get("files"), expected
            )
            plan = self._recorded_plan(original, captured)
            new_id = uuid.uuid4().hex
            directory = self._directory(new_id)
            directory.mkdir()
            try:
                write_snapshot(directory / "input", captured)
                return self._queue_run(
                    new_id, {**plan, "reproduced_from": run_id}, "run", original["point_index"]
                )
            except Exception:
                shutil.rmtree(directory)
                raise

    def browser_bundle(
        self, run_id: str, input_revision: str, index: int | None = None, *, sweep: bool = False
    ) -> dict:
        expected = string(input_revision, "Recorded input revision")
        if type(sweep) is not bool:
            raise WorkspaceError("The browser sweep export choice must be true or false.")
        with self._lock:
            directory = self._directory(run_id)
            if directory.is_symlink():
                raise WorkspaceError("The recorded run directory was modified.", "conflict")
            record = self._record(run_id)
            is_compile = record["action"] == "compile"
            if (
                record["action"] not in ("run", "compile")
                or record.get("execution", {}).get("mode") != "simulator"
                or record["status"] != "succeeded"
            ):
                raise WorkspaceError(
                    "Choose a completed simulation or motion compile for browser export.",
                    "unsupported_action",
                )
            if record.get("input_revision") != expected:
                raise WorkspaceError(
                    "The recorded input revision changed. Reload the run before exporting it.",
                    "conflict",
                )
            captured = read_verified_snapshot(directory / "input", record["files"], expected)
            plan = self._recorded_plan(record, captured)
            if sweep and not is_compile:
                raise WorkspaceError(
                    "Compile a Python experiment to capture its symbolic sweep.",
                    "unsupported_action",
                )
            if index is None:
                if not is_compile:
                    return export_browser_bundle(plan, captured)
                index = record["point_index"]
            point = self.point(run_id, index)
            if is_compile:
                schedule = point.get("schedule")
                motion = schedule.get("motion_events") if isinstance(schedule, dict) else None
                truncated = not isinstance(schedule, dict) or schedule.get("truncated")
                has_motion = isinstance(motion, list) and bool(motion)
                routine = plan.get("lowered_routine", plan["recipe"]["routine"])
                if truncated or (not has_motion and (routine["kind"] != "python" or motion)):
                    raise WorkspaceError(
                        (
                            "Choose a stationary Python compile point or recorded motion for "
                            "browser export."
                        ),
                        "unsupported_action",
                    )
            source = self._browser_artifact_text(
                run_id, point, "scheduled_mlir", "scheduled Pulse MLIR"
            )
            if is_compile:
                if sweep:
                    if has_motion or PYTHON_SWEEP_ARTIFACT not in point["artifacts"]:
                        raise WorkspaceError(
                            (
                                "The Python compile did not capture a portable symbolic sweep. "
                                "Use the compiled point export."
                            ),
                            "unsupported_adapter",
                        )
                    symbolic = json_object(
                        self._browser_artifact_text(
                            run_id, point, PYTHON_SWEEP_ARTIFACT, "symbolic Python sweep"
                        ),
                        "symbolic Python sweep",
                    )
                    return export_python_sweep(
                        plan, captured, point, source, symbolic, record["source_revision"]
                    )
                export = export_browser_motion_compile if has_motion else export_browser_point
                return export(plan, captured, point, source)
            return export_browser_point(plan, captured, point, source)

    def _browser_artifact_text(self, run_id, point, name, label):
        artifact = self.artifact(run_id, name, index=point["index"])
        with artifact.open("rb") as stream:
            raw = stream.read(TEXT_LIMIT + 1)
        if len(raw) > TEXT_LIMIT:
            raise WorkspaceError(f"Browser {label} can contain at most 2 MiB.", "too_large")
        if content_revision(raw) != point["artifacts"][name]["revision"]:
            raise WorkspaceError(f"The recorded {label} was modified.", "conflict")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkspaceError(
                f"Browser point export requires UTF-8 {label}.", "invalid_encoding"
            ) from error

    def iq_recording(self, run_id: str, index: int, input_revision: str) -> dict:
        expected = string(input_revision, "Recorded input revision")
        with self._lock:
            record = self._record(run_id)
            if (
                record["status"] != "succeeded"
                or record["action"] != "run"
                or record["execution"].get("mode") != "simulator"
            ):
                raise WorkspaceError(
                    "Choose a completed SDK simulation point.", "unsupported_action"
                )
            if record["input_revision"] != expected:
                raise WorkspaceError("The recorded input revision changed.", "conflict")
            directory = self._directory(run_id)
            if directory.is_symlink():
                raise WorkspaceError("The recorded run directory was modified.", "conflict")
            captured = read_verified_snapshot(directory / "input", record["files"], expected)
            plan = self._recorded_plan(record, captured)
            recipe = plan["recipe"]
            routine = plan.get("lowered_routine", recipe["routine"])
            adapter = routine["kind"]
            if adapter != "python":
                raise WorkspaceError(
                    "Choose an I/Q recording from a Python SDK simulation.",
                    "unsupported_adapter",
                )
            point = self.point(run_id, index)
            artifact = self.artifact(run_id, "iq_samples", index=index)
            with artifact.open("rb") as stream:
                raw = stream.read(TEXT_LIMIT + 1)
            if len(raw) > TEXT_LIMIT:
                raise WorkspaceError(
                    "Browser I/Q recordings can contain at most 2 MiB of samples.", "too_large"
                )
            artifact_revision = content_revision(raw)
            if artifact_revision != point["artifacts"]["iq_samples"]["revision"]:
                raise WorkspaceError("The recorded I/Q samples were modified.", "conflict")
            text = raw.decode("utf-8")
            if json_object(text, "recorded I/Q samples").get("format") != "pulse-lab.readout-iq/1":
                raise WorkspaceError("Choose a supported SDK I/Q artifact.", "unsupported_adapter")
            metadata = format_json(
                {
                    "origin": {
                        "id": run_id,
                        "input_revision": expected,
                        "adapter": adapter,
                        "created_at": record["created_at"],
                        "name": recipe["name"],
                        "target": recipe["target"],
                    },
                    "point": {
                        key: point[key] for key in ("index", "point", "display_point", "metrics")
                    },
                    "artifact_revision": artifact_revision,
                }
            )
            if len(metadata.encode("utf-8")) > 128 * 1024:
                raise WorkspaceError("The I/Q recording metadata exceeds 128 KiB.", "too_large")
            return {
                "format": "cudaq-pulse.lab.iq-recording/1",
                "metadata": {
                    "text": metadata,
                    "revision": content_revision(metadata.encode("utf-8")),
                },
                "artifact": {"text": text, "revision": artifact_revision},
            }

    @staticmethod
    def _recorded_plan(record: dict, captured: dict[str, bytes]) -> dict:
        """Reuse the normalized recipe and generated routine from the original submission."""
        if "input_plan_revision" in record and record[
            "input_plan_revision"
        ] != recorded_plan_revision(record):
            raise WorkspaceError(
                "The recorded execution plan no longer matches its revision.", "conflict"
            )
        try:
            recipe_path = record["recipe_path"]
            recipe = record["recipe"]
            routine = recipe["routine"]
            original = json_object(captured[recipe_path].decode("utf-8"), "recorded recipe")
            config = json_object(captured[PROJECT_FILE].decode("utf-8"), "recorded environment")
            files = record["files"]
            if (
                original.get("backend", "simulator") != "simulator"
                or recipe.get("backend", "simulator") != "simulator"
            ):
                raise WorkspaceError(
                    "The recorded recipe does not select a simulator.", "unsupported_action"
                )
            derived = {"axes", "parameters"} if routine["kind"] == "visual" else {"axes"}
            if (
                {key: value for key, value in recipe.items() if key not in derived}
                != {key: value for key, value in original.items() if key not in derived}
                or files[recipe_path]["revision"] != record["recipe_revision"]
                or files[routine["source"]]["revision"] != record["source_revision"]
            ):
                raise WorkspaceError(
                    "The recorded recipe or source revision does not match its snapshot.",
                    "conflict",
                )
            selected = record.get("lowered_routine", routine)
            if routine["kind"] == "visual":
                visual_source = record["visual_source"]
                link = json_object(
                    captured[visual_source["link"]].decode("utf-8"), "recorded visual source map"
                )
                if (
                    selected["kind"] != routine["options"]["language"]
                    or selected["kind"] not in ("python", "mlir")
                    or selected["source"] != link["source"]
                    or files[selected["source"]]["revision"] != link["source_revision"]
                    or routine["source"] != link["path"]
                    or record["source_revision"] != link["revision"]
                ):
                    raise WorkspaceError(
                        "The generated routine does not match the recorded visual program.",
                        "conflict",
                    )
            elif "lowered_routine" in record:
                raise WorkspaceError(
                    "The recorded recipe has unexpected generated source.", "conflict"
                )
            if any(
                path not in captured
                for path in [selected["source"], *routine_dependencies(selected)]
            ):
                raise WorkspaceError(
                    "The recorded routine is missing captured dependencies.", "conflict"
                )
            plan = {key: record[key] for key in RECORDED_INPUT_FIELDS}
            plan.update((key, record[key]) for key in VISUAL_INPUT_FIELDS if key in record)
            return {**plan, "environment": config.get("environment", {})}
        except (KeyError, TypeError, UnicodeDecodeError) as exc:
            raise WorkspaceError(
                "The recorded simulation inputs are incomplete.", "conflict"
            ) from exc

    def list(self, decoder_discovery: bool = False) -> list[dict]:
        with self._lock:
            records = [
                self._progress(json_object(path.read_text(encoding="utf-8"), "saved run"))
                for path in self.storage.glob("*/run.json")
                if not path.parent.is_symlink()
            ]
            records.sort(key=lambda record: (record["created_at"], record["id"]), reverse=True)
        if decoder_discovery:
            self._legacy_decoder_discovery(records)
        return records

    def _legacy_decoder_discovery(self, records: list[dict]) -> None:
        """Search a bounded amount of older result data when opening Decoder Health."""
        remaining = DECODER_HISTORY_BYTES
        checked = 0
        for record in records:
            if record.get("action") != "run" or record.get("status") != "succeeded":
                continue
            if "decoder_point" not in record and checked < DECODER_HISTORY_LIMIT and remaining > 0:
                checked += 1
                path = self._directory(record["id"]) / "result.json"
                try:
                    if path.is_symlink() or path.stat().st_size > remaining:
                        continue
                    with path.open("rb") as stream:
                        raw = stream.read(remaining + 1)
                    remaining -= len(raw)
                    if remaining < 0:
                        break
                    result = json_object(raw.decode("utf-8"), "saved results")
                    record["decoder_point"] = decoder_evidence_point(result)
                except (OSError, ValueError):
                    continue
            if record.get("decoder_point") is not None:
                break

    def _result(self, run_id: str) -> dict:
        path = self._directory(run_id) / "result.json"
        return (
            json_object(path.read_text(encoding="utf-8"), "saved results") if path.exists() else {}
        )

    def get(self, run_id: str) -> dict:
        record = self._record(run_id)
        if record["status"] != "succeeded":
            snapshots = self._partial_results(record)
            progress = self._progress(record)
            return {**progress, "results": snapshots, "partial": True} if snapshots else progress
        result = self._result(run_id)
        if record.get("action") == "run" and "decoder_point" not in record:
            result["decoder_point"] = decoder_evidence_point(result)
        fields = (
            "index",
            "point",
            "display_point",
            "metrics",
            "population_qudit",
            "simulation_modes",
        )
        summaries = [
            {name: point[name] for name in fields if name in point}
            for point in result.get("results", [])
        ]
        return {**record, **result, "results": summaries}

    def _progress(self, record: dict) -> dict:
        if record["status"] != "running":
            return record
        path = self._directory(record["id"]) / "progress.json"
        try:
            with path.open("rb") as stream:
                raw = stream.read(1024)
            progress = json_object(raw.decode("utf-8"), "worker progress")
            completed = integer(
                progress.get("completed_points"), "Completed points", 0, record["point_count"]
            )
        except (OSError, ValueError):
            return record
        return {**record, "completed_points": completed}

    def _partial_results(self, record: dict) -> list[dict]:
        if record["action"] != "run" or record["status"] == "queued":
            return []
        path = self._directory(record["id"]) / "partial-results.jsonl"
        try:
            with path.open("rb") as stream:
                raw = stream.read(PREVIEW_LIMIT)
        except FileNotFoundError:
            return []
        if not raw:
            return []
        # A writer can be in the middle of appending. Only consume complete lines.
        rows = raw.split(b"\n")[:-1]
        recipe = record["recipe"]
        displayed, resolved = display_points(recipe), resolved_points(recipe)
        points = {}
        for row in rows:
            try:
                item = json_object(row.decode("utf-8"), "worker point preview")
                index = integer(item.get("index"), "Preview point index", 0, len(resolved) - 1)
                metrics = mapping(item.get("metrics", {}), "Worker preview metrics")
            except (UnicodeDecodeError, WorkspaceError):
                continue
            points[index] = {
                "index": index,
                "point": resolved[index],
                "display_point": displayed[index],
                "metrics": metrics,
            }
        return [points[index] for index in sorted(points)]

    def point(self, run_id: str, index: int) -> dict:
        record = self._record(run_id)
        complete = record["status"] == "succeeded"
        response = self._result(run_id) if complete else {"results": self._partial_results(record)}
        points = response.get("results", [])
        if not points:
            raise WorkspaceError("This run has no recorded results yet.", "not_found")
        actual = next((point for point in points if point["index"] == index), None)
        if type(index) is not int or actual is None:
            raise WorkspaceError("This run has no result at that index.", "not_found")
        first = index == points[0]["index"]
        return {
            **actual,
            **({"partial": True} if not complete else {}),
            "schedule": actual.get("schedule") or (response.get("schedule") if first else None),
            "artifacts": actual.get("artifacts")
            or (response.get("artifacts", {}) if first else {}),
            "run_id": run_id,
            "recipe_source": record["recipe"]["routine"]["source"],
            "source_revision": record["source_revision"],
        }

    def read_snapshot_file(self, run_id: str, path: str) -> dict:
        record = self._record(run_id)
        pinned = record["files"].get(path) if isinstance(path, str) else None
        if not pinned:
            raise WorkspaceError("That file was not captured for this run.", "not_found")
        file = safe_path(self._directory(run_id) / "input", path)
        if not file.is_file() or file.stat().st_size > TEXT_LIMIT:
            raise WorkspaceError("The captured file cannot be opened as source text.", "not_found")
        raw = file.read_bytes()
        if content_revision(raw) != pinned["revision"]:
            raise WorkspaceError(
                "The captured file no longer matches its recorded revision.", "conflict"
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(
                "The captured file is not UTF-8 text.", "invalid_encoding"
            ) from exc
        return {"path": path, "text": text, "revision": pinned["revision"]}

    def artifact(self, run_id: str, name: str, index: int | None = None) -> Path:
        record = self._record(run_id)
        if record["status"] != "succeeded":
            raise WorkspaceError("This run has no saved artifacts yet.", "not_found")
        references = (
            self._result(run_id).get("artifacts", {})
            if index is None
            else self.point(run_id, index)["artifacts"]
        )
        artifact = references.get(name) if isinstance(name, str) else None
        if artifact is None:
            raise WorkspaceError("That run artifact does not exist.", "not_found")
        path = safe_path(self._directory(run_id) / "artifacts", artifact["path"])
        if not path.is_file() or path.stat().st_size != artifact["size"]:
            raise WorkspaceError("The artifact is missing or was modified.", "conflict")
        if content_revision(path.read_bytes()) != artifact["revision"]:
            raise WorkspaceError("The artifact was modified.", "conflict")
        return path

    def compare(self, first_id: str, second_id: str) -> dict:
        first, second = self.get(first_id), self.get(second_id)
        if first["status"] != "succeeded" or second["status"] != "succeeded":
            raise WorkspaceError(
                "Both runs must have succeeded to compare results.", "run_not_ready"
            )
        indexed = {json.dumps(point["point"], sort_keys=True): point for point in second["results"]}
        pairs = []
        comparison = {"first": first, "second": second, "points": pairs}
        for point in first["results"]:
            other = indexed.get(json.dumps(point["point"], sort_keys=True))
            if other is None:
                continue
            deltas = {
                key: value - other["metrics"][key]
                for key, value in point["metrics"].items()
                if type(value) in {int, float} and type(other["metrics"].get(key)) in {int, float}
            }
            if "population" in deltas:
                identity = _population_identity(first, point)
                if identity is None or identity != _population_identity(second, other):
                    del deltas["population"]
                    comparison["population_warning"] = (
                        "Choose runs on the same target with the same recorded qudit level "
                        "or basis state to compare population."
                    )
            pairs.append(
                {"point": point["point"], "first": point, "second": other, "delta": deltas}
            )
        comparison["matched_points"] = len(pairs)
        return comparison

    def cancel(self, run_id: str) -> dict:
        with self._lock:
            record = self._record(run_id)
            if record["status"] in FINISHED:
                return record
            if run_id in self._active:
                process = self._active[run_id]
                if process.poll() is not None:
                    return record
                self._stop_process(process, graceful=self._is_hardware_run(record))
            return self._update(record, "cancelled", error="Cancelled by the operator.")

    def wait(self, run_id: str, timeout: float | None = None) -> dict:
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            record = self.get(run_id)
            if record["status"] in FINISHED:
                return record
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Run {run_id} is still {record['status']}.")
            time.sleep(0.05)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for record in self.list():
                if record["status"] not in FINISHED:
                    self._update(record, "interrupted", error="The Lab service stopped.")
            for run_id, process in self._active.items():
                self._stop_process(process, graceful=self._is_hardware_run(self._record(run_id)))
            self._queue.put(None)
        self._thread.join()
        self._store_lock.close()

    @staticmethod
    def _is_hardware_run(record: dict) -> bool:
        return record["action"] == "run" and record.get("execution", {}).get("mode") == "hardware"

    @staticmethod
    def _stop_process(process: subprocess.Popen, *, graceful: bool = False) -> None:
        try:
            if graceful:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                    return
                except subprocess.TimeoutExpired:
                    pass
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _serve_queue(self) -> None:
        while (run_id := self._queue.get()) is not None:
            try:
                self._execute(run_id)
            except Exception as exc:
                with self._lock:
                    record = self._record(run_id)
                    if record["status"] not in FINISHED:
                        self._update(record, "failed", error=str(exc))

    def _environment(self, input_root: Path) -> tuple[dict, dict]:
        config = json_object(
            (input_root / PROJECT_FILE).read_text(encoding="utf-8"), "saved project configuration"
        )
        return config, worker_environment(config.get("environment", {}))

    def _command(self, routine: dict, selected: dict, project: Path, artifacts: Path) -> list[str]:
        if routine["kind"] == "python":
            python = python_command(selected, self.workspace.root)
            return [python, str(APPLICATION_ROOT / "pulselab" / "python_worker.py")]
        if routine["kind"] == "command":
            return self._expand_command(routine["command"], routine, project, artifacts)
        return self.native_worker

    @staticmethod
    def _expand_command(
        argv: list[str], routine: dict, project: Path, artifacts: Path
    ) -> list[str]:
        substitutions = {
            "{source}": str(project / routine["source"]),
            "{entry}": routine["entry"],
            "{project_root}": str(project),
            "{artifacts_dir}": str(artifacts),
        }
        return [substitutions.get(arg, arg) for arg in argv]

    def _execute(self, run_id: str) -> None:
        with self._lock:
            record = self._record(run_id)
            if record["status"] != "queued":
                return
            self._update(record, "running")
        directory = self._directory(run_id)
        recipe = record["recipe"]
        routine = record.get("lowered_routine", recipe["routine"])
        resolved, displayed = resolved_points(recipe), display_points(recipe)
        indices = (
            list(range(len(resolved))) if record["action"] == "run" else [record["point_index"]]
        )
        artifacts = directory / "artifacts"
        artifacts.mkdir()
        with tempfile.TemporaryDirectory(prefix="pulse-lab-") as scratch:
            project = Path(scratch) / "project"
            hardware = self._is_hardware_run(record)
            if "reproduced_from" in record:
                if hardware or record["action"] != "run":
                    raise WorkspaceError(
                        "A reproduced job must run a simulation.", "unsupported_action"
                    )
                captured = read_verified_snapshot(
                    directory / "input", record.get("files"), record["input_revision"]
                )
                self._recorded_plan(record, captured)
                write_snapshot(project, captured)
                del captured
            else:
                shutil.copytree(directory / "input", project)
            config, environment = self._environment(project)
            selected = worker_profile(config.get("environment", {}), self.workspace.root)
            if hardware:
                adapter = config["hardware_backends"][record["execution"]["adapter"]]
                environment.update(adapter_host_environment(adapter.get("host_environment", [])))
                command = self._expand_command(adapter["command"], routine, project, artifacts)
                timeout = adapter.get("timeout_seconds", WORKER_TIMEOUT)
            else:
                command = self._command(routine, selected, project, artifacts)
                timeout = WORKER_TIMEOUT
            environment["PYTHONPATH"] = os.pathsep.join(
                [
                    str(APPLICATION_ROOT),
                    str(project),
                    *([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []),
                ],
            )
            worker_recipe = {
                **recipe,
                "routine": routine,
                "backend": recipe["backend"] if hardware else "simulator",
            }
            request = {
                "version": 1,
                "action": record["action"],
                "project_root": str(project),
                "routine": routine,
                "point": resolved[indices[0]],
                "points": [resolved[index] for index in indices],
                "target": recipe["target"],
                "calibration": recipe.get("calibration"),
                "shots": recipe.get("shots", 1),
                "environment": selected,
                "artifacts_dir": str(artifacts),
                "progress_path": str(directory / "progress.json"),
                "partial_results_path": str(directory / "partial-results.jsonl"),
                "backend": recipe["backend"] if hardware else "simulator",
                "recipe": worker_recipe,
            }
            if "lowered_routine" in record:
                request["visual_source"] = record["visual_source"]
            elif not hardware and routine["kind"] == "python" and "visual_source" in record:
                request["visual_schedule_source"] = record["visual_source"]
            response = self._run_process(
                run_id, command, project, environment, request, timeout, hardware
            )
        if response is None:
            return
        error = response.get("error") if response.get("ok") is not True else None
        with self._lock:
            current = self._record(run_id)
            if current["status"] in FINISHED:
                return
            if response.get("ok") is not True:
                if isinstance(error, dict):
                    error = error.get("message")
                self._update(
                    current,
                    "failed",
                    error=error or "The worker reported an error.",
                    diagnostics=response.get("diagnostics", []),
                )
                return
            result = self._normalized_result(
                record, response, resolved, displayed, indices, artifacts
            )
            atomic_write(directory / "result.json", format_json(result).encode("utf-8"))
            decoder = (
                {"decoder_point": decoder_evidence_point(result)}
                if record["action"] == "run"
                else {}
            )
            self._update(current, "succeeded", completed_points=len(indices), **decoder)

    def _run_process(
        self,
        run_id: str,
        command: list[str],
        project: Path,
        environment: dict,
        request: dict,
        timeout: int,
        hardware: bool,
    ) -> dict | None:
        directory = self._directory(run_id)
        with tempfile.TemporaryFile() as stdout, (directory / "worker.log").open("wb") as stderr:
            with self._lock:
                if self._record(run_id)["status"] in FINISHED:
                    return None
                process = subprocess.Popen(
                    command,
                    cwd=project,
                    env=environment,
                    stdin=subprocess.PIPE,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                )
                self._active[run_id] = process
            try:
                process.communicate(format_json(request).encode("utf-8"), timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                self._stop_process(process, graceful=hardware)
                process.communicate()
                raise WorkspaceError(
                    "The routine worker exceeded its time limit.", "worker_timeout"
                ) from exc
            finally:
                with self._lock:
                    self._active.pop(run_id, None)
            with self._lock:
                if self._record(run_id)["status"] in FINISHED:
                    return None
            stdout.seek(0)
            raw = stdout.read(OUTPUT_LIMIT + 1)
            if len(raw) > OUTPUT_LIMIT:
                raise WorkspaceError(
                    "The worker result exceeded the 64 MiB output limit.", "too_large"
                )
            try:
                response = json_object(raw.decode("utf-8"), "worker response")
            except (WorkspaceError, UnicodeDecodeError) as exc:
                with (directory / "worker.log").open("rb") as log:
                    log.seek(max(0, log.seek(0, os.SEEK_END) - 1800))
                    details = log.read().decode("utf-8", errors="replace").strip()
                raise WorkspaceError(
                    (
                        f"The worker exited with code {process.returncode} without a valid JSON "
                        f"response."
                    )
                    + (f"\n{details}" if details else ""),
                    "worker_protocol",
                ) from exc
            if response.get("version") != 1 or type(response.get("ok")) is not bool:
                raise WorkspaceError(
                    "Worker response must declare protocol version 1 and a boolean ok status.",
                    "worker_protocol",
                )
            if process.returncode and response["ok"]:
                raise WorkspaceError(
                    f"The worker reported success but exited with code {process.returncode}.",
                    "worker_protocol",
                )
            return response

    def _normalized_result(
        self,
        record: dict,
        response: dict,
        resolved: list,
        displayed: list,
        indices: list,
        artifacts: Path,
    ) -> dict:
        registered_artifacts = self._record_artifacts(response.get("artifacts", {}), artifacts)
        visual = record.get("visual_source")
        source_map = {}
        if visual:
            snapshot = self.read_snapshot_file(record["id"], visual["link"])
            source_map = mapping(
                json_object(snapshot["text"], "captured visual source link").get("source_map", {}),
                "visual source map",
            )
        results = response.get("results")
        if results is None and record["action"] != "run":
            results = [{}]
        if not isinstance(results, list) or len(results) != len(indices):
            raise WorkspaceError(
                f"Worker must return exactly {len(indices)} results in sweep order.",
                "worker_protocol",
            )
        points = []
        for index, result in zip(indices, results, strict=False):
            result = mapping(result, "Worker result")
            if "point" in result and result["point"] != resolved[index]:
                raise WorkspaceError(
                    f"Worker returned unexpected parameters for point {index}.", "worker_protocol"
                )
            metrics = mapping(result.get("metrics", {}), "Worker metrics")
            point_artifacts = self._record_artifacts(result.get("artifacts", {}), artifacts)
            schedule = self._link_visual_schedule(result.get("schedule"), visual, source_map)
            points.append(
                {
                    "index": index,
                    "point": resolved[index],
                    "display_point": displayed[index],
                    "metrics": metrics,
                    "schedule": self._annotate_controller(schedule, point_artifacts, artifacts),
                    "artifacts": point_artifacts,
                    **{
                        key: result[key]
                        for key in (
                            "diagnostics",
                            "populations",
                            "branch_count",
                            "record_count",
                            "measurements",
                            "branches",
                            "simulation_modes",
                            "population_qudit",
                        )
                        if key in result
                    },
                }
            )
        result = {
            name: response[name]
            for name in ("schedule", "diagnostics", "capabilities", "runtime")
            if name in response
        }
        if "schedule" in result:
            schedule = self._link_visual_schedule(result["schedule"], visual, source_map)
            result["schedule"] = self._annotate_controller(
                schedule, registered_artifacts, artifacts
            )
        return {**result, "results": points, "artifacts": registered_artifacts}

    @staticmethod
    def _annotate_controller(schedule, references, directory):
        reference = references.get("controller")
        if (
            not reference
            or reference["size"] > TEXT_LIMIT
            or not isinstance(schedule, dict)
            or not isinstance(schedule.get("events"), list)
        ):
            return schedule
        try:
            raw = safe_path(directory, reference["path"]).read_bytes()
            controller = json_object(raw.decode("utf-8"), "controller artifact")
        except (OSError, UnicodeDecodeError, WorkspaceError):
            return schedule
        if (
            content_revision(raw) != reference["revision"]
            or controller.get("format") != "cudaq-pulse.controller/1"
        ):
            return schedule

        def event_key(event, kind):
            key = tuple(
                event.get(field) for field in ("line", "qudit", "start_cycles", "duration_cycles")
            )
            if all(value is None or type(value) is int for value in key) and isinstance(kind, str):
                return kind, *key
            return None

        candidates = {}
        for event in controller.get("events", []):
            if isinstance(event, dict):
                key = event_key(event, event.get("kind"))
                if key is not None:
                    candidates.setdefault(key, []).append(event)
        annotated = []
        for event in schedule["events"]:
            possible = (
                candidates.get(event_key(event, event.get("operation")), [])
                if isinstance(event, dict)
                else []
            )
            if len(possible) == 1:
                matched = possible[0]
                frame = {
                    key: matched[key]
                    for key in ("phase_rad", "frequency_hz", "conditions")
                    if key in matched
                }
                waveform = matched.get("waveform")
                if isinstance(waveform, dict) and isinstance(waveform.get("shape"), str):
                    frame["shape"] = waveform["shape"]
                if frame:
                    event = {**event, "controller": frame}
            annotated.append(event)
        return {**schedule, "events": annotated}

    @staticmethod
    def _link_visual_schedule(schedule, visual, source_map):
        if (
            not visual
            or not source_map
            or not isinstance(schedule, dict)
            or not isinstance(schedule.get("events"), list)
        ):
            return schedule
        lines = {}
        for operation, span in source_map.items():
            if (
                not isinstance(span, dict)
                or type(span.get("start_line")) is not int
                or type(span.get("end_line")) is not int
            ):
                continue
            start, end = span["start_line"], span["end_line"]
            if not 1 <= start <= end <= 10000:
                continue
            for line in range(start, end + 1):
                lines.setdefault(line, []).append((end - start, operation))
        kind_counts = Counter(
            event["operation"]
            for event in schedule["events"]
            if isinstance(event, dict) and isinstance(event.get("operation"), str)
        )
        events = []
        for event in schedule["events"]:
            source = event.get("source", {}) if isinstance(event, dict) else {}
            if (
                isinstance(source, dict)
                and source.get("path") == visual["source"]
                and type(source.get("line")) is int
            ):
                kind = event.get("operation")
                source_kind = source.get("kind", "source_location")
                if source_kind == "unique-input-operation" and (
                    schedule.get("truncated") or not isinstance(kind, str) or kind_counts[kind] != 1
                ):
                    event = {key: value for key, value in event.items() if key != "source"}
                else:
                    candidates = sorted(lines.get(source["line"], []))
                    if candidates and (len(candidates) == 1 or candidates[0][0] < candidates[1][0]):
                        event = {
                            **event,
                            "operation_id": candidates[0][1],
                            "visual_source_kind": source_kind,
                        }
            events.append(event)
        return {**schedule, "events": events}

    @staticmethod
    def _record_artifacts(references: object, directory: Path) -> dict:
        registered = {}
        for name, reference in mapping(references, "Worker artifacts").items():
            string(name, "Artifact name")
            relative = reference.get("path") if isinstance(reference, dict) else reference
            path = safe_path(directory, relative)
            if not path.is_file() or path.stat().st_size > CAPTURE_LIMIT:
                raise WorkspaceError(
                    f"Worker artifact is missing or exceeds the size limit: {name}.",
                    "worker_protocol",
                )
            raw = path.read_bytes()
            registered[name] = {
                "path": relative,
                "size": len(raw),
                "revision": content_revision(raw),
            }
        return registered
