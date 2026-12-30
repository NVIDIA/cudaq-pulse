# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-request CUDA-Q Pulse C ABI worker. See native/README.md."""

import json
import math
import os
import re
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from capi import NativeError, PulseABI
from classical import ClassicalFeedback
from device_profile import FLOAT_FIELDS, profile_options
from measurement import ensemble, observations, register, shot_artifact

SCHEDULES = {"asap", "alap", "rcp", "alap_rcp"}
MAX_POINTS = 10_000
MAX_DENSITY_ARTIFACT_BYTES = 64 * 1024 * 1024


def capabilities(abi):
    return {
        "engine": "CUDA-Q Pulse native C ABI",
        "abi": ".".join(map(str, abi.version)),
        "build": abi.build_stamp,
        "inputs": ["pulse-mlir-assembly", "pulse-mlir-bytecode", "packed-json"],
        "simulation": "CPU density matrix; up to 81 total levels",
        "cpu_qudit_spectra": abi.version[1] >= abi.SPECTRA_MINOR,
        "measurement_feedback": abi.has_measurement_walk,
        "expectation_checkpoints": abi.has_expectation_stops,
        "classical_feedback": ClassicalFeedback.supported(abi),
        "motion_inspection": abi.has_site_tree,
        "max_points": MAX_POINTS,
        "artifacts": [
            "scheduled-mlir",
            "scheduled-bytecode",
            "schedule",
            "controller-v1",
            "density-matrix",
            *(["controller-v2"] if abi.has_controller_v2 else []),
            *(["acquisition-windows"] if abi.has_acquisition_windows else []),
        ],
        "hardware": False,
    }


def options_for(routine, root=None):
    configured = routine.get("options", {})
    derived = {}
    if configured.get("use_target_profile"):
        profile = resolve_source(root, configured["target_profile"])
        derived = profile_options(json.loads(profile.read_bytes()), configured)
    settings = {
        "clock_ghz": 2.0,
        "qudit_count": 1,
        "carriers": [0],
        "modes": [],
        "level_counts": [],
        "schedule": "asap",
        "readout_latency_cycles": 0,
        "switch_penalty_cycles": 0,
        "max_drives": -1,
        "max_readouts": -1,
        "dt_ns": 0.025,
        "population_level": 1,
        **{field: [] for field in FLOAT_FIELDS},
        **derived,
        **configured,
        "controller_profile_metadata": derived.get("controller_profile_metadata", False),
    }
    if settings["schedule"] not in SCHEDULES:
        raise ValueError(f"Schedule must be one of {', '.join(sorted(SCHEDULES))}")
    if not math.isfinite(settings["clock_ghz"]) or settings["clock_ghz"] <= 0:
        raise ValueError("clock_ghz must be finite and positive")
    if not math.isfinite(settings["dt_ns"]) or settings["dt_ns"] < 0:
        raise ValueError("dt_ns must be finite and nonnegative")
    controller_options = settings.get("controller")
    if controller_options is not None and not isinstance(controller_options, dict):
        raise ValueError("controller options must be an object")
    controller_options = controller_options or {}
    controller = controller_options.get("controller")
    if controller is not None and (type(controller) is not int or not 0 <= controller < 2**63):
        raise ValueError("controller.controller must be a nonnegative controller index")
    version = controller_options.get("version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("controller.version must be 1 or 2")
    rate = settings.get("sample_rate_ghz")
    if rate is None:
        rate = controller_options.get("sample_rate_ghz")
    if rate is not None and (
        type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0
    ):
        raise ValueError("sample_rate_ghz must be finite and positive")
    settings["controller"] = controller
    settings["controller_version"] = version
    settings["sample_rate_ghz"] = rate
    for key in (*FLOAT_FIELDS, "carriers", "modes", "level_counts"):
        if not isinstance(settings[key], list):
            raise ValueError(f"{key} must be an array")
    for field in FLOAT_FIELDS:
        if any(not math.isfinite(value) for value in settings[field]):
            raise ValueError(f"{field} must contain only finite numeric values")
    if not settings["carriers"] or min(settings["carriers"]) < 0:
        raise ValueError("carriers must contain nonnegative physical IDs")
    return settings


def resolve_source(project_root, relative_path):
    if Path(relative_path).is_absolute():
        raise ValueError("Native routine sources must be relative to the project")
    path = (project_root / relative_path).resolve(strict=True)
    if not path.is_relative_to(project_root):
        raise ValueError("Routine source escapes the captured workspace")
    if not path.is_file():
        raise ValueError("Routine source must be a file")
    return path


def locate_library(environment):
    value = environment.get("capi_library") or os.environ.get("CUDAQ_PULSE_CAPI_LIBRARY")
    if not value:
        raise ValueError(
            "Set environment.capi_library or CUDAQ_PULSE_CAPI_LIBRARY to the CUDA-Q Pulse C library"
        )
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("Set the Pulse C library to an absolute file path")
    return path.resolve(strict=True)


def point_values(point, settings):
    if not isinstance(point, dict):
        raise ValueError("Each point must map routine parameter names to values")
    return {**settings.get("bindings", {}), **point}


@contextmanager
def place_mlir_point(abi, module, entry, point, settings):
    """Bind a generic entry or specialize an already allocated scalar entry."""
    place = settings.get("place_qudits", True)
    with ExitStack() as stack:
        try:
            loaded, remaining = stack.enter_context(abi.load(module, entry, point, settings))
        except NativeError:
            if place or entry != "main":
                raise
            remaining = abi.argument_names(module)
            if (
                set(point) != {name for name, _ in remaining}
                or any(kind != 0 for _, kind in remaining)
                or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in point.values()
                )
            ):
                raise
            loaded = module
        if any(kind != 0 for _, kind in remaining):
            raise ValueError("Direct C ABI worker does not bind retained waveform parameters")
        floats = [float(point[name]) for name, _ in remaining]
        yield stack.enter_context(abi.schedule(loaded, floats, [], settings, place=place))


def mlir_source_hints(buffer, name):
    """Offer a source jump only when exactly one explicit occurrence is in the input."""
    try:
        lines = buffer.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return {}
    hits = {}
    for index, line in enumerate(lines, 1):
        code = line.split("//", 1)[0]
        for op in re.findall(r"(?<![\w.])pulse\.([a-z_][a-z_0-9]*)(?=[\s\"<(])", code):
            hits.setdefault(op, []).append(index)
    return {
        op: {"path": name, "line": records[0], "kind": "unique-input-operation"}
        for op, records in hits.items()
        if len(records) == 1
    }


def schedule_result(abi, module, settings, hints):
    schedule = abi.events(module, settings["clock_ghz"])
    for event in schedule["events"]:
        operation = event["operation"].removeprefix("pulse.")
        if operation in hints:
            event["source"] = hints[operation]
        event["channel"] = f"line {event['line']}" if event["line"] is not None else "program"
    if abi.has_site_tree:
        # The duration query rejects programs mixing motion and retained calls.
        motion, waits = (
            ([], [])
            if schedule["layout"] == "calls"
            else abi.motion_schedule(module, settings["clock_ghz"])
        )
        for event in (*motion, *waits):
            if event["operation"] in hints:
                event["source"] = hints[event["operation"]]
        schedule["motion_events"] = motion
        schedule["events"].extend(waits)
        schedule["root_end"] += len(waits)
    schedule["engine"] = "CUDA-Q Pulse"
    return schedule


def export_point(abi, module, schedule, settings, target, directory, prefix):
    if not directory:
        return {}, []
    paths = {
        "scheduled_mlir": f"{prefix}/schedule.mlir",
        "scheduled_bytecode": f"{prefix}/schedule.mlirbc",
        "schedule": f"{prefix}/schedule.json",
        "controller": f"{prefix}/controller.json",
    }
    (directory / prefix).mkdir(parents=True, exist_ok=True)
    (directory / paths["scheduled_mlir"]).write_bytes(abi.output("module_print", module, 0))
    (directory / paths["scheduled_bytecode"]).write_bytes(abi.output("module_serialize", module))
    (directory / paths["schedule"]).write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    diagnostics = []
    try:
        windows = abi.acquisition_windows(module)
    except ValueError as error:
        diagnostics.append(
            {
                "severity": "warning",
                "message": str(error),
                "operation": "module_acquisition_windows",
            }
        )
    else:
        if windows:
            paths["acquisition_windows"] = f"{prefix}/acquisition-windows.json"
            document = {
                "format": "pulse-lab.acquisition-windows/1",
                "clock_ghz": schedule["clock_ghz"],
                "windows": windows,
            }
            (directory / paths["acquisition_windows"]).write_text(
                json.dumps(document, separators=(",", ":")), encoding="utf-8"
            )
    if not settings.get("controller_export", True):
        del paths["controller"]
        return paths, diagnostics
    rate = settings.get("sample_rate_ghz")
    if rate is not None:
        durations = (event.get("duration_ns") or 0 for event in schedule["events"])
        if sum(durations) * rate > 200_000:
            settings = {**settings, "sample_rate_ghz": None}
            diagnostics.append(
                {"severity": "warning", "message": "Sample preview skipped above 200,000 samples."}
            )
    try:
        controller = abi.controller_bytes(module, settings, target, settings["controller"])
    except ValueError as error:
        del paths["controller"]
        diagnostics.append(
            {
                "severity": "warning",
                "message": str(error),
                "operation": getattr(error, "operation", "controller_export"),
            }
        )
    else:
        (directory / paths["controller"]).write_bytes(controller)
    return paths, diagnostics


def simulate_point(abi, module, settings, schedule, shots, backend):
    if schedule.get("motion_events"):
        raise ValueError(
            "Native simulation cannot evolve qudit motion. Compile to inspect the motion, "
            "or use a transport model."
        )
    if not abi.has_site_tree:
        assembly = abi.output("module_print", module, 0)
        if re.search(rb'(?m)^[ \t]*%[^=\n]+=[ \t]*(?:pulse\.move[ \t]|"pulse\.move"\()', assembly):
            raise ValueError(
                "This C ABI library cannot check qudit motion. Compile to inspect the "
                "motion, or use a transport model."
            )
    operations = {event["operation"] for event in schedule["events"]}
    kinds = {operation.rsplit(".", 1)[-1] for operation in operations}
    simulation = settings.get("simulation", {})
    if not isinstance(simulation, dict) or simulation.get("iq") or simulation.get("handlers"):
        raise ValueError("Use the Python worker for IQ readout and custom simulation callbacks.")
    record_density = simulation.get("record_density_matrix", False)
    if type(record_density) is not bool:
        raise ValueError("simulation.record_density_matrix must be a Boolean")
    has_calls = bool(settings.get("classical_handlers") or kinds & {"submit", "answer"})
    feedback = ClassicalFeedback(abi, settings) if has_calls else None
    declared = settings.get("visual_observations", [])
    requires_expectations = bool(declared) or "expectation" in kinds
    clock, stops = (
        abi.expectation_stops(module)
        if abi.has_expectation_stops or requires_expectations
        else (None, [])
    )
    checkpoints = []
    if requires_expectations or stops:
        if shots != 1 or simulation.get("shots_count") is not None:
            raise ValueError(
                "Native expectation checkpoints require exact simulation. Set Shots per point to 1."
            )
        if feedback is not None or simulation.get("branches", "all") != "all":
            raise ValueError(
                "Native expectation checkpoints require exact branches without classical callbacks."
            )
        if backend != "simulator" or simulation.get("backend", "cpu") != "cpu":
            raise ValueError("Native expectation checkpoints require the CPU simulator.")
        if declared:
            from pulselab.observations import simulation_observations

            declared = simulation_observations(settings, backend, shots)
        checkpoints = observations(clock, stops, declared)
        if not checkpoints:
            raise ValueError("The selected Pulse MLIR has no scheduled expectation checkpoints.")
    if not abi.has_measurement_walk and kinds & {"readout", "acquire", "measure"}:
        raise ValueError(
            "This C ABI library cannot walk measurement outcomes. Select a newer library or "
            "use the Python worker."
        )
    first = abi.next_measurement(module, ()) if abi.has_measurement_walk else None
    if first is not None or checkpoints or feedback is not None:
        if record_density and simulation.get("branches", "all") != "all":
            raise ValueError("Direct native C ABI density capture requires exact readout branches.")
        final_density = [] if record_density else None
        populations, measurements, branches, metrics, realized = ensemble(
            abi,
            module,
            settings,
            schedule["duration_ns"],
            first,
            checkpoints,
            feedback,
            final_density=final_density,
        )
        if feedback is not None:
            metrics["simulated_duration_ns"] = realized
        density = (
            None
            if final_density is None
            else density_matrix_artifact(
                ((entry.real, entry.imag) for entry in final_density),
                len(populations),
                settings,
                "exact-ensemble" if measurements else "direct",
            )
        )
        return populations, measurements, branches, metrics, density
    if not record_density:
        return abi.simulate(module, settings, schedule["duration_ns"]), [], [], {}, None
    state, dimension = abi.evolve(module, settings, schedule["duration_ns"])
    populations = [state[index * (dimension + 1)].real for index in range(dimension)]
    density = density_matrix_artifact(
        ((entry.real, entry.imaginary) for entry in state), dimension, settings, "direct"
    )
    return populations, [], [], {}, density


def density_matrix_artifact(entries, dimension, settings, source):
    result = {
        "format": "cudaq-pulse.lab.density-matrix/1",
        "dimension": dimension,
        "source": source,
        "row_major": list(entries),
    }
    try:
        modes, levels, expected_dimension = register(settings)
    except ValueError:
        return result
    if dimension == expected_dimension:
        result["modes_fastest_first"] = [
            {"carrier": carrier, "levels": count}
            for carrier, count in zip(modes, levels, strict=False)
        ]
    return result


def record_measurements(directory, prefix, row, measurements, branches, shots, seed):
    row.update(
        {"measurements": measurements, "branches": branches[:64], "branch_count": len(branches)}
    )
    if directory is None:
        return
    relative = f"{prefix}/measurement-branches.json"
    (directory / relative).write_text(
        json.dumps({"measurements": measurements, "branches": branches}, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    row["artifacts"]["measurement_branches"] = relative
    if measurements and shots > 1:
        relative = f"{prefix}/shots.json"
        shot_artifact(directory / relative, measurements, branches, shots, seed)
        row["artifacts"]["shot_records"] = relative
        row["record_count"] = shots


def run_points(request, abi, settings, point_context, hints):
    run = request["action"] == "run"
    if run and (reason := settings.get("unsupported_simulation")):
        raise ValueError(reason)
    points = request.get("points", []) if run else [request.get("point", {})]
    if not isinstance(points, list) or not 1 <= len(points) <= MAX_POINTS:
        raise ValueError(f"Native worker requires between 1 and {MAX_POINTS} ordered points")
    artifact_dir = request.get("artifacts_dir")
    artifacts = Path(artifact_dir).resolve() if artifact_dir else None
    progress = Path(request["progress_path"]) if request.get("progress_path") else None
    target = request.get("target") or "pulse-lab"
    shots = request.get("shots", 1)
    seed = settings.get("seed")
    rows = []
    remaining_density_bytes = MAX_DENSITY_ARTIFACT_BYTES
    for index, point in enumerate(points):
        try:
            with point_context(point_values(point, settings)) as native:
                schedule = schedule_result(abi, native, settings, hints)
                row = {"point": point, "schedule": schedule}
                measurements, branches = [], []
                density = None
                if run:
                    populations, measurements, branches, metrics, density = simulate_point(
                        abi,
                        native,
                        settings,
                        schedule,
                        shots,
                        request.get("backend", "simulator"),
                    )
                    level = settings["population_level"]
                    if not isinstance(level, int) or not 0 <= level < len(populations):
                        raise ValueError(
                            f"population_level is outside the simulated basis of "
                            f"{len(populations)} states"
                        )
                    row["metrics"] = {"population": populations[level], **metrics}
                    row["populations"] = populations
                    if settings["modes"]:
                        row["simulation_modes"] = settings["modes"]
                prefix = f"point-{index:05d}" if run else "compile"
                point_artifacts, diagnostics = export_point(
                    abi,
                    native,
                    schedule,
                    settings,
                    target,
                    artifacts,
                    prefix,
                )
                row["artifacts"] = point_artifacts
                if density is not None and artifacts is not None:
                    payload = json.dumps(density, allow_nan=False, separators=(",", ":")).encode(
                        "utf-8"
                    )
                    if len(payload) > remaining_density_bytes:
                        raise ValueError(
                            "The sweep exceeds the 64 MiB final density matrix artifact limit."
                        )
                    remaining_density_bytes -= len(payload)
                    filename = f"{prefix}/density-matrix.json"
                    (artifacts / filename).write_bytes(payload)
                    point_artifacts["density_matrix"] = filename
                if measurements or any(branch.get("calls") for branch in branches):
                    if type(shots) is not int or not 0 <= shots <= 1_000_000:
                        raise ValueError(
                            "Native shot count must be an integer from 0 to 1,000,000."
                        )
                    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
                        raise ValueError(
                            "Native simulator seed must be a nonnegative 64-bit integer."
                        )
                    record_measurements(
                        artifacts,
                        prefix,
                        row,
                        measurements,
                        branches,
                        shots,
                        None if seed is None else (seed + index) % 2**64,
                    )
                if diagnostics:
                    row["diagnostics"] = diagnostics
                rows.append(row)
                if run and (preview := request.get("partial_results_path")):
                    line = json.dumps({"index": index, "metrics": row["metrics"]}, allow_nan=False)
                    with Path(preview).open("a", encoding="utf-8") as stream:
                        stream.write(line + "\n")
                if run and progress:
                    pending = progress.with_name(f"{progress.name}.{os.getpid()}.tmp")
                    pending.write_text(
                        json.dumps({"completed_points": index + 1}), encoding="utf-8"
                    )
                    pending.replace(progress)
        except (NativeError, ValueError) as error:
            error.add_note(f"Point {index}: {json.dumps(point)}")
            raise
    if run:
        return {"results": rows, "schedule": rows[0]["schedule"], "artifacts": rows[0]["artifacts"]}
    return rows[0]


def dispatch(request):
    if request.get("version") != 1:
        raise ValueError("Expected Pulse Lab worker protocol version 1")
    action = request.get("action")
    if action not in {"describe", "compile", "run"}:
        raise ValueError("Expected worker action: describe, compile, or run")
    abi = PulseABI(locate_library(request.get("environment", {})))
    result = {"version": 1, "ok": True, "capabilities": capabilities(abi)}
    if action == "describe":
        return result
    root = Path(request["project_root"]).resolve(strict=True)
    routine = request["routine"]
    settings = options_for(routine, root)
    source = resolve_source(root, routine["source"])
    kind = routine.get("kind", "native")
    if kind == "native":
        kind = "packed" if source.suffix.lower() == ".json" else "mlir"
    if kind == "packed":
        document = json.loads(source.read_bytes())
        names = document.get("parameter_names", [])
        kinds = document.get("parameter_types", ["f64"] * len(names))
        document["words"] = [int(word) for word in document["words"]]
        if any(not -(2**63) <= word < 2**63 for word in document["words"]):
            raise ValueError("Packed words must be signed 64-bit integers")
        with abi.packed(document, settings) as module:

            def packed_point(point):
                if set(point) != set(names):
                    raise ValueError("Packed bindings must match its declared parameter names")
                floats = [
                    float(point[name])
                    for name, kind in zip(names, kinds, strict=False)
                    if kind == "f64"
                ]
                integers = [
                    point[name] for name, kind in zip(names, kinds, strict=False) if kind == "i64"
                ]
                if len(floats) + len(integers) != len(names):
                    raise ValueError(
                        "Packed JSON adapter supports f64 and i64 numerical parameters"
                    )
                return abi.schedule(
                    module, floats, integers, settings, place=bool(document.get("slot_count"))
                )

            result.update(run_points(request, abi, settings, packed_point, {}))
    elif kind == "mlir":
        entry = routine.get("entry") or "main"
        buffer = source.read_bytes()
        hints = mlir_source_hints(buffer, routine["source"])
        with abi.read(buffer, entry) as module:

            @contextmanager
            def mlir_point(point):
                if settings.get("concrete", False):
                    if point:
                        raise ValueError("A concrete Pulse MLIR artifact has no parameters to bind")
                    abi.call(
                        "module_check_program_limits", module, settings["readout_latency_cycles"]
                    )
                    yield module
                    return
                with place_mlir_point(abi, module, entry, point, settings) as scheduled:
                    yield scheduled

            result.update(run_points(request, abi, settings, mlir_point, hints))
    else:
        raise ValueError(f"Unknown native routine kind {kind}")
    return result


def main():
    try:
        request = json.load(sys.stdin)
        response = dispatch(request)
        output = json.dumps(response, allow_nan=False)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        IndexError,
    ) as error:
        response = {"version": 1, "ok": False, "error": str(error)}
        diagnostic = {"severity": "error", "message": str(error)}
        if isinstance(error, NativeError):
            diagnostic.update(operation=error.operation, code=error.code, status=error.status)
            if error.packed_word >= 0:
                diagnostic["packed_word"] = error.packed_word
        if getattr(error, "__notes__", None):
            diagnostic["notes"] = error.__notes__
        response["diagnostics"] = [diagnostic]
        output = json.dumps(response)
    print(output)


if __name__ == "__main__":
    main()
