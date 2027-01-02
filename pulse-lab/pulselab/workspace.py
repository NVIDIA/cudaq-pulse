# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File revisions, experiment validation, and input capture for Pulse Lab."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

PROJECT_FILE = "pulse-lab.json"
ADAPTER_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
HOST_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TEXT_LIMIT = 2 * 1024 * 1024
CAPTURE_LIMIT = 128 * 1024 * 1024
MAX_POINTS = 10_000
IGNORED_DIRS = {"node_modules", "__pycache__", "target", "build", "dist", "venv"}
ROUTINE_KINDS = {"native", "python", "command", "mlir", "packed", "visual"}
FREQUENCY_IN_HZ = {"Hz": 1, "kHz": 1_000, "MHz": 1_000_000, "GHz": 1_000_000_000}
TIME_IN_NS = {"ns": 1, "us": 1_000, "µs": 1_000, "ms": 1_000_000, "s": 1_000_000_000}


class WorkspaceError(ValueError):
    """An error that can be presented as a Lab API response."""

    def __init__(self, message: str, code: str = "invalid_request") -> None:
        super().__init__(message)
        self.code = code


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def content_revision(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def format_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def snapshot_revision(files: dict) -> str:
    manifest = sorted((name, entry["revision"]) for name, entry in files.items())
    return content_revision(format_json(manifest).encode("utf-8"))


def write_snapshot(root: Path, captured: dict[str, bytes]) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for name, raw in captured.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def read_verified_snapshot(root: Path, files: dict, revision: str) -> dict[str, bytes]:
    """Read only the pinned inputs and confirm the manifest and file contents."""
    if (
        not isinstance(files, dict)
        or not files
        or any(
            not isinstance(entry, dict)
            or type(entry.get("size")) is not int
            or entry["size"] < 0
            or not isinstance(entry.get("revision"), str)
            for entry in files.values()
        )
    ):
        raise WorkspaceError("The recorded input manifest is incomplete.", "conflict")
    if snapshot_revision(files) != revision:
        raise WorkspaceError(
            "The recorded input manifest no longer matches its revision.", "conflict"
        )
    if sum(entry["size"] for entry in files.values()) > CAPTURE_LIMIT:
        raise WorkspaceError("Recorded inputs exceed the snapshot size limit.", "too_large")
    if root.is_symlink() or not root.is_dir():
        raise WorkspaceError("The recorded input directory is missing or was modified.", "conflict")
    captured = {}
    for name, entry in files.items():
        try:
            file = safe_path(root, name)
            if not file.is_file():
                raise FileNotFoundError(name)
            with file.open("rb") as stream:
                raw = stream.read(entry["size"] + 1)
        except (OSError, WorkspaceError) as exc:
            raise WorkspaceError(
                f"The recorded input {name!r} is missing or was modified.", "conflict"
            ) from exc
        if len(raw) != entry["size"] or content_revision(raw) != entry["revision"]:
            raise WorkspaceError(
                f"The recorded input {name!r} no longer matches its revision.", "conflict"
            )
        captured[name] = raw
    return captured


def atomic_write(path: Path, raw: bytes) -> None:
    """Replace a file atomically and retain ordinary permission bits."""

    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if path.exists():
                os.fchmod(stream.fileno(), path.stat().st_mode & 0o777)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def mapping(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise WorkspaceError(f"{label} must be a JSON object.")
    return value


def json_object(text: str, label: str) -> dict:
    def reject_constant(token: str) -> None:
        raise ValueError(f"{token} is not a JSON number.")

    try:
        value = json.loads(text, parse_constant=reject_constant)
    except (ValueError, RecursionError) as exc:
        raise WorkspaceError(f"Could not parse {label}. {exc}", "invalid_json") from exc
    return mapping(value, label)


def string(value: object, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or "\0" in value or (not allow_empty and not value.strip()):
        raise WorkspaceError(
            f"{label} must be a valid {'string' if allow_empty else 'nonempty string'}."
        )
    return value


def integer(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise WorkspaceError(f"{label} must be an integer between {minimum} and {maximum}.")
    return value


def number(value: object, label: str) -> float:
    if type(value) in {int, float}:
        try:
            result = float(value)
            if math.isfinite(result):
                return result
        except OverflowError:
            pass
    raise WorkspaceError(f"{label} must be a finite number.")


def strings(value: object, label: str) -> list[str]:
    if not isinstance(value, list):
        raise WorkspaceError(f"{label} must be a list.")
    return [string(item, label) for item in value]


def axis_scale(name: str, unit: str) -> int:
    if not unit or not name.endswith(("_hz", "_ns")):
        return 1
    units = FREQUENCY_IN_HZ if name.endswith("_hz") else TIME_IN_NS
    if unit not in units:
        supported = ", ".join(units)
        raise WorkspaceError(f"{name} uses unit {unit!r}. Choose one of {supported}.")
    return units[unit]


def axis_values(axis: dict) -> list[float]:
    if axis.get("spacing") == "values":
        return list(axis["values"])
    start, stop, count = axis["start"], axis["stop"], axis["count"]
    if count == 1:
        return [start]
    if axis.get("type") == "integer":
        step = (stop - start) // (count - 1)
        return [start + index * step for index in range(count)]
    if axis.get("spacing") == "log":
        low, high = math.log(start), math.log(stop)
        return [
            start,
            *(math.exp(low + (high - low) * index / (count - 1)) for index in range(1, count - 1)),
            stop,
        ]
    # Weighted endpoints avoid overflow on the subtraction of finite bounds.
    return [
        start * (1 - index / (count - 1)) + stop * (index / (count - 1)) for index in range(count)
    ]


def display_points(recipe: dict) -> list[dict]:
    axes = recipe["axes"]
    names = [axis["name"] for axis in axes]
    return [
        dict(zip(names, point, strict=False))
        for point in itertools.product(*(axis_values(axis) for axis in axes))
    ]


def resolved_points(recipe: dict) -> list[dict]:
    axes = {axis["name"]: axis for axis in recipe["axes"]}
    constants = recipe.get("parameters", {})
    return [
        {
            **constants,
            **{name: resolved_axis_value(axes[name], value) for name, value in point.items()},
        }
        for point in display_points(recipe)
    ]


def resolved_axis_value(axis: dict, value):
    name, type_name = axis["name"], axis.get("type", "float")
    if type_name == "integer":
        safe_limit = 2**53 - 1
        return integer(
            value * axis_scale(name, axis["unit"]),
            f"{name} resolved point",
            -safe_limit,
            safe_limit,
        )
    if type_name == "float":
        return number(value * axis_scale(name, axis["unit"]), f"{name} resolved point")
    return value


def normalize_axis_values(axis):
    name = axis["name"]
    spacing = axis.get("spacing", "linear")
    type_name = axis.get("type", "float")
    if spacing not in ("linear", "log", "values") or type_name not in (
        "float",
        "integer",
        "boolean",
        "string",
    ):
        raise WorkspaceError(f"{name} uses an unsupported sweep type or spacing.")

    def coerce(value, field):
        if type_name == "integer":
            return integer(value, field, -(2**53 - 1), 2**53 - 1)
        if type_name == "float":
            return number(value, field)
        if type_name == "boolean":
            if type(value) is not bool:
                raise WorkspaceError(f"{field} must be true or false.")
            return value
        return string(value, field, allow_empty=True)

    normalized = {**axis, "spacing": spacing, "type": type_name}
    if spacing == "values":
        values = axis.get("values")
        if not isinstance(values, list) or not 1 <= len(values) <= MAX_POINTS:
            raise WorkspaceError(f"{name} needs 1 to {MAX_POINTS:,} explicit values.")
        values = [coerce(value, f"{name} value {index + 1}") for index, value in enumerate(values)]
        if len(set(values)) != len(values):
            raise WorkspaceError(f"{name} contains duplicate values.")
        if type_name in ("boolean", "string") and axis["unit"]:
            raise WorkspaceError(f"{name} uses a categorical type and cannot have a physical unit.")
        normalized.update(values=values, start=values[0], stop=values[-1], count=len(values))
        for value in values:
            resolved_axis_value(normalized, value)
        return normalized
    if type_name in ("boolean", "string") or (type_name == "integer" and spacing == "log"):
        raise WorkspaceError(f"{name} needs explicit values for this type and spacing.")
    count = integer(axis.get("count"), f"{name} count", 1, MAX_POINTS)
    start = coerce(axis.get("start"), f"{name} start")
    stop = coerce(axis.get("stop"), f"{name} stop")
    if (count == 1 and start != stop) or (count > 1 and start == stop):
        raise WorkspaceError(
            f"{name} needs one point for equal bounds, or unequal bounds for a sweep."
        )
    if spacing == "log" and (start <= 0 or stop <= 0):
        raise WorkspaceError(f"{name} needs positive logarithmic bounds.")
    if type_name == "integer" and count > 1 and (stop - start) % (count - 1):
        raise WorkspaceError(
            f"{name} needs an integer step. Change the point count or provide explicit values."
        )
    normalized.update(start=start, stop=stop, count=count)
    resolved_axis_value(normalized, start)
    resolved_axis_value(normalized, stop)
    return normalized


def normalize_simulation_shots(recipe: dict, routine: dict) -> dict:
    if recipe.get("backend", "simulator") != "simulator" or routine["kind"] != "python":
        return recipe
    options = routine.get("options", {})
    if options.get("mode") == "protocol":
        return recipe
    simulation = mapping(options.get("simulation", {}), "Simulation options")
    nested = simulation.get("shots_count")
    if nested is None:
        return recipe
    shots = integer(nested, "simulation.shots_count", 1, 1_000_000)
    if "shots" in recipe:
        if recipe["shots"] != shots:
            raise WorkspaceError("Experiment shots and simulation.shots_count must agree.")
        return recipe
    return {**recipe, "shots": shots}


class Workspace:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise WorkspaceError(f"Project directory does not exist: {self.root}", "not_found")
        self.lock = threading.RLock()
        self._read_config()

    def _project_path(self, relative: object) -> Path:
        return safe_path(self.root, relative)

    def _read(self, relative: object, maximum: int) -> bytes:
        path = self._project_path(relative)
        if not path.is_file():
            raise WorkspaceError(f"Project file does not exist: {relative}", "not_found")
        with path.open("rb") as stream:
            raw = stream.read(maximum + 1)
        if len(raw) > maximum:
            raise WorkspaceError(
                f"Project file exceeds the {maximum:,}-byte limit: {relative}", "too_large"
            )
        return raw

    def _read_config(self) -> dict:
        config = json_object(self.read_file(PROJECT_FILE)["text"], PROJECT_FILE)
        return self._validate_config(config)

    def _validate_config(self, config: dict) -> dict:
        integer(config.get("version"), "Project schema version", 1, 1)
        string(config.get("name", self.root.name), "Project name")
        environment = mapping(config.get("environment", {}), "Project environment")
        for key in (
            "python",
            "qec_python",
            "capi_library",
        ):
            if key in environment:
                string(environment[key], f"Environment {key}")
        for key, value in mapping(
            environment.get("variables", {}), "Environment variables"
        ).items():
            string(key, "Environment variable name")
            if "=" in key:
                raise WorkspaceError("Environment variable names cannot contain '='.")
            string(value, f"Environment variable {key}", allow_empty=True)
        for name, raw in mapping(config.get("hardware_backends", {}), "Hardware adapters").items():
            if not isinstance(name, str) or not ADAPTER_NAME.fullmatch(name):
                raise WorkspaceError(
                    "Hardware adapter names must start with a letter and use letters, "
                    "digits, underscores or hyphens."
                )
            adapter = mapping(raw, f"Hardware adapter {name}")
            if not strings(adapter.get("command"), f"{name} command"):
                raise WorkspaceError(f"Hardware adapter {name} needs an executable.")
            points = integer(adapter.get("max_points"), f"{name} maximum points", 1, MAX_POINTS)
            shots = integer(
                adapter.get("max_shots"), f"{name} maximum shots per point", 1, 1_000_000
            )
            if "max_total_shots" in adapter:
                integer(
                    adapter["max_total_shots"], f"{name} maximum total shots", 1, points * shots
                )
            if not strings(adapter.get("targets"), f"{name} targets"):
                raise WorkspaceError(f"Hardware adapter {name} needs at least one target.")
            if "timeout_seconds" in adapter:
                integer(adapter["timeout_seconds"], f"{name} timeout (seconds)", 1, 3600)
            strings(adapter.get("dependencies", []), f"{name} dependencies")
            variables = strings(
                adapter.get("host_environment", []), f"{name} host environment variables"
            )
            if any(not HOST_ENV_NAME.fullmatch(variable) for variable in variables):
                raise WorkspaceError(
                    f"Hardware adapter {name} needs host environment variable names without values."
                )
        return config

    def describe(self) -> dict:
        config = self._read_config()
        environment = dict(config.get("environment", {}))
        if "variables" in environment:
            environment["variables"] = sorted(environment["variables"])
        hardware_backends = {}
        for name, adapter in config.get("hardware_backends", {}).items():
            summary = {
                key: adapter[key]
                for key in ("targets", "max_points", "max_shots", "max_total_shots")
                if key in adapter
            }
            if adapter.get("host_environment"):
                summary["host_environment"] = adapter["host_environment"]
            source = hardware_adapter_source(adapter)
            if source:
                summary["source"] = source
            hardware_backends[name] = summary
        return {
            "version": config["version"],
            "name": config.get("name", self.root.name),
            "root": str(self.root),
            "environment": environment,
            "hardware_backends": hardware_backends,
        }

    def list_files(self, *, include_source_maps: bool = False) -> list[dict]:
        files = []
        for directory, subdirectories, names in os.walk(self.root):
            parent = Path(directory)
            subdirectories[:] = sorted(
                name
                for name in subdirectories
                if not name.startswith(".")
                and name not in IGNORED_DIRS
                and not (parent / name).is_symlink()
            )
            for name in sorted(names):
                path = parent / name
                if (
                    name.startswith(".")
                    or (name.endswith(".pulsemap.json") and not include_source_maps)
                    or path.is_symlink()
                    or not path.is_file()
                ):
                    continue
                files.append(
                    {"path": path.relative_to(self.root).as_posix(), "size": path.stat().st_size}
                )
        return files

    def read_file(self, path: str) -> dict:
        try:
            raw = self._read(path, TEXT_LIMIT)
            value = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(
                f"{path} is not an editable UTF-8 file.", "invalid_encoding"
            ) from exc
        return {"path": path, "text": value, "revision": content_revision(raw)}

    def write_file(self, path: str, text: str, revision: str | None = None) -> dict:
        if not isinstance(text, str):
            raise WorkspaceError("File contents must be text.")
        raw = text.encode("utf-8")
        if len(raw) > TEXT_LIMIT:
            raise WorkspaceError(
                f"File contents exceed the {TEXT_LIMIT:,}-byte limit.", "too_large"
            )
        with self.lock:
            destination = self._project_path(path)
            actual = (
                content_revision(self._read(path, TEXT_LIMIT)) if destination.exists() else None
            )
            if actual != revision:
                raise WorkspaceError(
                    f"{path} has changed. Reload it before applying this edit.", "conflict"
                )
            if destination == self.root / PROJECT_FILE:
                self._validate_config(json_object(text, PROJECT_FILE))
            destination.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(destination, raw)
        return {"path": path, "text": text, "revision": content_revision(raw)}

    def create_file(self, path: str, text: str) -> dict:
        return self.write_file(path, text)

    def list_recipes(self) -> list[dict]:
        recipes = []
        for file in self.list_files():
            path = file["path"]
            if path.endswith(".lab.json"):
                try:
                    recipe = self.read_recipe(path)["recipe"]
                except WorkspaceError:
                    recipe = {}
                routine = recipe.get("routine")
                summary = {"path": path, "name": recipe.get("name", Path(path).stem)}
                if isinstance(routine, dict):
                    summary.update(
                        {
                            key: routine[key]
                            for key in ("source", "kind")
                            if isinstance(routine.get(key), str)
                        }
                    )
                recipes.append(summary)
        return recipes

    def read_recipe(self, path: str) -> dict:
        if not isinstance(path, str) or not path.endswith(".lab.json"):
            raise WorkspaceError("Experiment paths must end with .lab.json.")
        file = self.read_file(path)
        return {**file, "recipe": json_object(file["text"], path)}

    def write_recipe(self, path: str, recipe: dict, revision: str | None = None) -> dict:
        if not isinstance(path, str) or not path.endswith(".lab.json"):
            raise WorkspaceError("Experiment paths must end with .lab.json.")
        with self.lock:
            self.validate(recipe)
            file = self.write_file(path, format_json(recipe), revision)
        return {**file, "recipe": recipe}

    def validate(
        self, recipe_or_path: dict | str, *, project_config: dict | None = None, visual=None
    ) -> dict:
        recipe = (
            self.read_recipe(recipe_or_path)["recipe"]
            if isinstance(recipe_or_path, str)
            else recipe_or_path
        )
        recipe = mapping(recipe, "Experiment")
        integer(recipe.get("version"), "Experiment schema version", 1, 1)
        string(recipe.get("name"), "Experiment name")
        target = string(recipe.get("target"), "Target")
        backend = string(recipe.get("backend", "simulator"), "Backend")
        mode, separator, hardware_name = backend.partition(":")
        if backend != "simulator" and (mode != "hardware" or not separator or not hardware_name):
            raise WorkspaceError(
                "Choose simulator or a configured hardware:NAME adapter.", "unsupported_backend"
            )
        if recipe.get("calibration") is not None:
            string(recipe["calibration"], "Calibration revision")

        routine = mapping(recipe.get("routine"), "Routine")
        kind = string(routine.get("kind"), "Routine kind")
        if kind not in ROUTINE_KINDS:
            raise WorkspaceError(f"Unsupported routine kind: {kind}.")
        source = string(routine.get("source"), "Routine source")
        routine_options = mapping(routine.get("options", {}), "Routine options")
        if kind == "visual":
            from .visual_execution import lower_visual

            if visual is None:
                profile = self.visual_profile_path(routine)
                visual = lower_visual(
                    routine,
                    self._read(source, TEXT_LIMIT),
                    profile=self._read(profile, TEXT_LIMIT) if profile else None,
                )
        else:
            string(routine.get("entry"), "Routine entry")
        from .observations import simulation_observations

        recipe = normalize_simulation_shots(recipe, visual.routine if visual else routine)
        shots = integer(recipe.get("shots", 1), "Shots per point", 1, 1_000_000)
        observation_options = visual.routine["options"] if visual else routine_options
        adapter_kind = visual.routine["kind"] if visual else kind
        if "control_composition" in observation_options and (
            adapter_kind != "python" or observation_options.get("mode", "kernel") != "kernel"
        ):
            raise WorkspaceError(
                "An electronics composition needs a CUDA-Q Pulse Python kernel.",
                "unsupported_adapter",
            )
        try:
            observations = simulation_observations(observation_options, backend, shots)
            if observations and (
                kind == "command" or observation_options.get("mode") == "protocol"
            ):
                raise ValueError("Visual observations need a native Pulse kernel or MLIR program")
        except ValueError as exc:
            raise WorkspaceError(str(exc), "observation_simulation") from exc
        for dependency in [source, *routine_dependencies(visual.routine if visual else routine)]:
            if not self._project_path(dependency).is_file():
                raise WorkspaceError(f"Missing routine input: {dependency}", "not_found")
        if kind == "command":
            if not strings(routine.get("command"), "Routine command"):
                raise WorkspaceError("Routine command must include an executable.")

        constants = mapping(recipe.get("parameters", {}), "Fixed parameters")
        for name in constants:
            string(name, "Parameter name")

        axes = recipe.get("axes")
        if not isinstance(axes, list) or len(axes) > 12:
            raise WorkspaceError("Specify a sweep with zero to twelve axes.")
        used = set(constants)
        shape = []
        normalized_axes = []
        for index, raw in enumerate(axes):
            axis = mapping(raw, f"Axis {index + 1}")
            name = string(axis.get("name"), f"Axis {index + 1} name")
            if name in used:
                raise WorkspaceError(f"Parameter {name} is bound more than once.")
            used.add(name)
            label = string(axis.get("label", name), f"{name} label")
            unit = string(axis.get("unit", ""), f"{name} unit", allow_empty=True)
            normalized = normalize_axis_values({**axis, "name": name, "label": label, "unit": unit})
            shape.append(normalized["count"])
            normalized_axes.append(normalized)
        if visual:
            specs = {item["name"]: item for item in visual.parameters}
            unknown = used - specs.keys()
            if unknown:
                raise WorkspaceError(
                    "Bindings not used by this visual program: " + ", ".join(sorted(unknown))
                )
            defaults = {
                name: item["default"]
                for name, item in specs.items()
                if name not in used and "default" in item
            }
            missing = specs.keys() - used - defaults.keys()
            if missing:
                raise WorkspaceError("Bind visual parameters: " + ", ".join(sorted(missing)))
            bindings = {**defaults, **constants}
            for name, value in bindings.items():
                if specs[name]["type"] == "integer":
                    integer(value, f"Visual parameter {name}", -(2**53 - 1), 2**53 - 1)
                else:
                    number(value, f"Visual parameter {name}")
            for axis in normalized_axes:
                expected = specs[axis["name"]]["type"]
                compatible = ("integer",) if expected == "integer" else ("integer", "float")
                if axis["type"] not in compatible:
                    raise WorkspaceError(
                        f"Visual parameter {axis['name']} needs a {expected} sweep."
                    )
            recipe = {**recipe, "parameters": bindings}
        point_count = math.prod(shape)
        if point_count > MAX_POINTS:
            raise WorkspaceError(
                f"The sweep has {point_count:,} points. The limit is {MAX_POINTS:,}.", "too_large"
            )
        total_shots = shots * point_count
        execution = {
            "mode": mode,
            "backend": backend,
            "target": target,
            "shots": shots,
            "point_count": point_count,
            "total_shots": total_shots,
        }
        if mode == "hardware":
            config = project_config if project_config is not None else self._read_config()
            adapter = config.get("hardware_backends", {}).get(hardware_name)
            if adapter is None or target not in adapter["targets"]:
                raise WorkspaceError(
                    f"Hardware adapter {hardware_name} does not allow target {target}.",
                    "unsupported_backend",
                )
            shot_budget = adapter.get(
                "max_total_shots", adapter["max_points"] * adapter["max_shots"]
            )
            if (
                shots > adapter["max_shots"]
                or point_count > adapter["max_points"]
                or total_shots > shot_budget
            ):
                raise WorkspaceError(
                    f"{hardware_name} allows up to {adapter['max_points']} points, "
                    f"{adapter['max_shots']} shots per point, and {shot_budget} shots in total.",
                    "hardware_limits",
                )
            execution.update(
                adapter=hardware_name,
                limits={
                    "max_points": adapter["max_points"],
                    "max_shots": adapter["max_shots"],
                    "max_total_shots": shot_budget,
                },
            )
            if adapter.get("host_environment"):
                execution["host_environment"] = adapter["host_environment"]
        try:
            format_json(recipe)
        except (ValueError, TypeError, RecursionError) as exc:
            raise WorkspaceError(f"Experiment values must be valid JSON. {exc}") from exc
        return {
            "recipe": {**recipe, "axes": normalized_axes},
            "axes": normalized_axes,
            "shape": shape,
            "point_count": point_count,
            "execution": execution,
        }

    def points(self, recipe: dict) -> list[dict]:
        return resolved_points(self.validate(recipe)["recipe"])

    @staticmethod
    def visual_profile_path(routine):
        options = mapping(routine.get("options", {}), "Visual routine options")
        if options.get("language") == "mlir" and "target_profile" in options:
            return string(options["target_profile"], "Device target profile")
        return None

    def _capture_inputs(
        self, recipe_path: str, expected_revision: str | None, source_draft=None
    ) -> tuple[dict, dict[str, bytes]]:
        file = self.read_recipe(recipe_path)
        if expected_revision is not None and expected_revision != file["revision"]:
            raise WorkspaceError("The experiment has changed since it was prepared.", "conflict")
        config_file = self.read_file(PROJECT_FILE)
        config = self._validate_config(json_object(config_file["text"], PROJECT_FILE))
        recipe = file["recipe"]
        declared = recipe.get("routine")
        visual = None
        draft = False
        captured = {
            recipe_path: file["text"].encode("utf-8"),
            PROJECT_FILE: config_file["text"].encode("utf-8"),
        }
        if isinstance(declared, dict) and declared.get("kind") == "visual":
            from .visual_execution import lower_visual

            source = string(declared.get("source"), "Visual program source")
            raw = self._read(source, TEXT_LIMIT)
            if source_draft is not None:
                raw, draft = capture_draft(declared, raw, source_draft)
            captured[source] = raw
            profile = self.visual_profile_path(declared)
            if profile and profile not in captured:
                captured[profile] = self._read(profile, TEXT_LIMIT)
            visual = lower_visual(declared, raw, profile=captured.get(profile))
        plan = self.validate(recipe, project_config=config, visual=visual)
        routine = plan["recipe"]["routine"]
        source = routine["source"]
        dependencies = routine_dependencies(visual.routine if visual else routine)
        if plan["execution"]["mode"] == "hardware":
            adapter = config["hardware_backends"][plan["execution"]["adapter"]]
            dependencies.extend(adapter.get("dependencies", []))
            adapter_source = hardware_adapter_source(adapter)
            if adapter_source:
                dependencies.append(adapter_source)
        for name in dict.fromkeys([source, *dependencies]):
            if name not in captured:
                remaining = CAPTURE_LIMIT - sum(len(raw) for raw in captured.values())
                captured[name] = self._read(name, remaining)
        if source_draft is not None and visual is None:
            captured[source], draft = capture_draft(routine, captured[source], source_draft)
        if visual:
            if captured.keys() & visual.files.keys():
                raise WorkspaceError(
                    "A dependency conflicts with the generated visual source path."
                )
            captured.update(visual.files)
        if sum(map(len, captured.values())) > CAPTURE_LIMIT:
            raise WorkspaceError(
                "Captured inputs exceed the project snapshot size limit.", "too_large"
            )
        visual_source = visual.provenance if visual else self._capture_visual_link(source, captured)
        files = {
            name: {"revision": content_revision(raw), "size": len(raw)}
            for name, raw in captured.items()
        }
        return {
            **plan,
            "axes": [{**axis, "samples": axis_values(axis)} for axis in plan["axes"]],
            "recipe_path": recipe_path,
            "recipe_revision": file["revision"],
            "input_revision": snapshot_revision(files),
            "files": files,
            "source_revision": files[source]["revision"],
            "environment": config.get("environment", {}),
            **({"editor_draft": True} if draft else {}),
            **({"visual_source": visual_source} if visual_source else {}),
            **({"lowered_routine": visual.routine} if visual else {}),
        }, captured

    def _capture_visual_link(self, source, captured):
        from .visual_workspace import source_link_path

        if not source.endswith((".py", ".mlir")):
            return None
        link = source_link_path(source)
        try:
            raw = self._read(
                link, min(TEXT_LIMIT, CAPTURE_LIMIT - sum(len(item) for item in captured.values()))
            )
            metadata = json_object(raw.decode("utf-8"), "visual source link")
        except (WorkspaceError, UnicodeDecodeError):
            return None
        if metadata.get("source") != source or metadata.get("source_revision") != content_revision(
            captured[source]
        ):
            return None
        if (
            metadata.get("version") != 1
            or not isinstance(metadata.get("program"), dict)
            or not isinstance(metadata.get("path"), str)
            or not isinstance(metadata.get("revision"), str)
        ):
            return None
        captured[link] = raw
        return {
            "path": metadata["path"],
            "revision": metadata["revision"],
            "source": source,
            "link": link,
        }

    def preflight(self, path: str, expected_revision: str | None = None) -> dict:
        with self.lock:
            plan, _ = self._capture_inputs(path, expected_revision)
        return {key: value for key, value in plan.items() if key != "environment"}

    def snapshot(
        self,
        recipe_path: str,
        storage_path: str | Path,
        expected_revision: str | None = None,
        *,
        source_draft=None,
    ) -> dict:
        """Copy only the declared project files and record hashes before execution."""

        with self.lock:
            plan, captured = self._capture_inputs(recipe_path, expected_revision, source_draft)
            write_snapshot(Path(storage_path), captured)
            return {**plan, "git_revision": self._git_revision(), "captured_at": timestamp()}

    def _git_revision(self) -> str | None:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.root,
                capture_output=True,
                text=True,
                check=True,
                timeout=2,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()


def hardware_adapter_source(adapter: dict) -> str | None:
    """Find a Python script that the hardware command names in the project."""

    command = adapter["command"]
    if len(command) < 2:
        return None
    script = command[1]
    if not script.endswith(".py") or script.startswith("-") or Path(script).is_absolute():
        return None
    source = script.removeprefix("./")
    executable = Path(command[0]).name
    if source in adapter.get("dependencies", ()) or re.fullmatch(
        r"python(?:\d+(?:\.\d+)?)?t?d?(?:\.exe)?", executable
    ):
        return source
    return None


def routine_dependencies(routine: dict) -> list[str]:
    dependencies = strings(routine.get("dependencies", []), "Routine dependencies")
    options = routine.get("options", {})
    if routine["kind"] == "python" and options.get("system_file"):
        dependencies.append(string(options["system_file"], "Quantum system file"))
    if "target_profile" in options:
        dependencies.append(string(options["target_profile"], "Device target profile"))
    if "device_profile" in options:
        profile = string(options["device_profile"], "Physical device profile")
        if profile not in dependencies:
            dependencies.append(profile)
    if "control_composition" in options:
        composition = string(options["control_composition"], "Electronics composition")
        if not composition.endswith(".electronics.json"):
            raise WorkspaceError("Electronics compositions use the .electronics.json extension.")
        dependencies.append(composition)
    return dependencies


def capture_draft(routine: dict, saved: bytes, source_draft) -> tuple[bytes, bool]:
    path, revision, text = source_draft
    if path != routine["source"] or routine["kind"] not in {
        "python",
        "mlir",
        "native",
        "visual",
    }:
        raise WorkspaceError(
            "Choose a recipe for this editable pulse source.", "unsupported_action"
        )
    if revision != content_revision(saved):
        raise WorkspaceError(
            "The source file changed on disk. Reload it before compiling this draft.", "conflict"
        )
    try:
        raw = string(text, "Source text", allow_empty=True).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise WorkspaceError("Source text must be valid UTF-8.") from exc
    if len(raw) > TEXT_LIMIT:
        raise WorkspaceError("Source draft exceeds the input size limit.", "too_large")
    return raw, raw != saved


def safe_path(root: Path, relative: object, *, hidden: bool = False) -> Path:
    """Resolve a project-relative path without links that leave its file tree."""

    name = string(relative, "Project path")
    parsed = PurePosixPath(name)
    if (
        parsed.is_absolute()
        or "\\" in name
        or any(
            part in {"", ".", ".."} or (not hidden and part.startswith("."))
            for part in name.split("/")
        )
    ):
        raise WorkspaceError("Use a path relative to the project.", "invalid_path")
    candidate = root
    for part in parsed.parts:
        candidate /= part
        if candidate.is_symlink():
            raise WorkspaceError(
                f"Symbolic links are not supported in project paths: {name}", "invalid_path"
            )
    return candidate
