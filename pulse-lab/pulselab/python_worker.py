# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connect a project's Python environment and CUDA-Q Pulse routines to Lab."""

import ast
import contextlib
import importlib
import importlib.util
import inspect
import itertools
import json
import math
import os
import sys
import traceback
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pulselab.observations import simulation_observations
from pulselab.python_sweep import ARTIFACT as SYMBOLIC_SWEEP
from pulselab.python_sweep import (
    eligible_device,
    eligible_schedule,
    lower_and_capture,
)
from pulselab.workspace import TEXT_LIMIT

MAX_DISPLAY_EVENTS = 20_000
MAX_DENSITY_ARTIFACT_BYTES = 64 * 1024 * 1024


def _contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing captured project file: {relative}")
    return path


def load_routine(root, routine):
    path = _contained(root, routine["source"])
    module_name = routine.get("options", {}).get("module")
    sys.path.insert(0, str(root))
    if module_name:
        spec = importlib.util.find_spec(module_name)
        if not spec or not spec.origin or Path(spec.origin).resolve() != path:
            raise ValueError("The registered Python module does not resolve to the captured source")
        module = importlib.import_module(module_name)
    else:
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location("_pulse_lab_routine", path)
        if not spec or not spec.loader:
            raise ValueError("Could not load the registered Python file")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    try:
        return getattr(module, routine["entry"])
    except AttributeError as exc:
        raise ValueError(f"No entry {routine['entry']!r} in {routine['source']}") from exc


def load_system_factory(root, pulse, options):
    """Use a project-defined system without dropping live hardware rules."""
    declaration = options["system_factory"]
    if not isinstance(declaration, str) or declaration.count(":") != 1:
        raise ValueError(
            "system_factory must be a captured module and callable in module:callable form"
        )
    module_name, callable_name = declaration.split(":")
    parts = module_name.split(".")
    if not all(part.isidentifier() for part in parts) or not callable_name.isidentifier():
        raise ValueError("system_factory must use a dotted module and a callable name")
    base = root.joinpath(*parts)
    candidates = (base.with_suffix(".py"), base / "__init__.py")
    local_files = {
        path.resolve()
        for path in candidates
        if path.is_file() and path.resolve().is_relative_to(root)
    }
    if not local_files:
        raise ValueError(
            f"Capture the source for system factory module {module_name!r} in routine.dependencies"
        )
    spec = importlib.util.find_spec(module_name)
    if not spec or not spec.origin or Path(spec.origin).resolve() not in local_files:
        raise ValueError("The system factory does not resolve to a captured project module")
    factory = getattr(importlib.import_module(module_name), callable_name, None)
    if not callable(factory):
        raise ValueError(f"System factory {declaration!r} is not callable")
    args = options.get("system_factory_args", [])
    kwargs = options.get("system_factory_kwargs", {})
    if not isinstance(args, list) or not isinstance(kwargs, dict):
        raise ValueError("System factory arguments must be a list and an object")
    system = factory(*args, **kwargs)
    if not isinstance(system, pulse.QuantumSystem):
        raise ValueError(f"System factory {declaration!r} must return a CUDA-Q Pulse QuantumSystem")
    return system


def resolve_quantum_system(root, pulse, options, target):
    """Load the selected device and apply the captured electronics composition."""
    if options.get("system_factory"):
        if options.get("system_file"):
            raise ValueError("Select a system_factory or system_file in the Python routine options")
        system = load_system_factory(root, pulse, options)
    elif options.get("system_file"):
        system = pulse.QuantumSystem.load(_contained(root, options["system_file"]))
    else:
        system = pulse.quantum_system(options.get("system", target))
    if composition := options.get("control_composition"):
        from pulselab.electronics import build_system

        path = _contained(root, composition)
        system = apply_control_composition(
            system, build_system(json.loads(path.read_text(encoding="utf-8")))
        )
    return system


def apply_control_composition(device, composition):
    """Bind derived electronics using the device's calibrated layout and definitions."""
    changes = {"control_system": composition.control_system}
    if definitions := device.mlir_definitions:
        changes["mlir_definitions"] = definitions
    return device.replace(**changes)


def visual_schedule_hints(root, routine, visual):
    """Find candidate lines for a captured graph's generated Python source map."""
    source = routine["source"]
    if not visual or visual.get("source") != source:
        return {}
    path = _contained(root, source)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeError):
        return {}
    entries = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == routine["entry"]
    ]
    if len(entries) != 1:
        return {}
    calls = {}
    for node in ast.walk(entries[0]):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.setdefault(node.func.id, []).append(node.lineno)
    # The runner checks the exact generated path, a unique scheduled event,
    # and a unique visual operation span before assigning an operation ID.
    return {
        name: {"path": source, "line": lines[0], "kind": "unique-input-operation"}
        for name, lines in calls.items()
        if len(lines) == 1
    }


def motion_rows(program, clock, *, legacy=False):
    """Read scheduled moves and move-line waits omitted by the pulse-event API."""
    if not getattr(program._module, "moves", legacy):
        return
    lines, nodes = program._concrete().site_tree()
    moving_lines = {index: row[1] for index, row in enumerate(lines) if row[0] == "move"}
    identifiers = itertools.count()

    def walk(segment, parents=()):
        for node in segment:
            operation = node[0]
            if operation == "for":
                if node[1] != 0:
                    yield from walk(node[2], (*parents, ("loop", node[1])))
                continue
            if operation == "if":
                yield from walk(node[1], (*parents, ("branch", "then")))
                yield from walk(node[2], (*parents, ("branch", "else")))
                continue
            if operation not in {"move", "wait"} or node[2] not in moving_lines:
                continue
            number, line, start, length, shifts = node[1], node[2], node[4], node[5], node[6]
            line = moving_lines[line]
            loops = tuple(value for kind, value in parents if kind == "loop")
            arms = tuple(value for kind, value in parents if kind == "branch")
            offsets = iter(shifts)
            context = [
                {"kind": kind, "trips": value, "shift_cycles": next(offsets, None)}
                if kind == "loop"
                else {"kind": kind, "arm": value}
                for kind, value in parents
            ]
            event = {
                "id": f"motion-{next(identifiers)}",
                "operation": operation,
                "channel": f"motion line {line}" if line is not None else "motion",
                "line": line,
                "qudit": None,
                "start_cycles": start,
                "duration_cycles": length,
                "start_ns": start / clock if start is not None else None,
                "duration_ns": length / clock if length is not None else None,
                "site": number,
                "loop_trips": loops,
                "branch_arms": arms,
                "shifts_cycles": shifts,
                "context": context,
            }
            if operation == "move":
                event["moves"] = [
                    {"carrier": qudit, "from": start_site, "to": end_site}
                    for qudit, start_site, end_site in zip(*node[8:11], strict=True)
                ]
            motion = {**event, "kind": "move"} if operation == "move" else None
            yield event, motion

    yield from walk(nodes)


def recorded_motion_rows(program, clock, events):
    if getattr(program._module, "moves", None) is not None or not any(
        row["operation"] == "move" for row in events
    ):
        return motion_rows(program, clock)
    try:
        # Some SDKs expose transport in their schedule before providing a move flag.
        moves = (
            (row, move)
            for row, move in motion_rows(program, clock, legacy=True)
            if move is not None
        )
        rows = list(itertools.islice(moves, MAX_DISPLAY_EVENTS + 1))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError):
        return ()
    if len(rows) > MAX_DISPLAY_EVENTS:
        return ()

    def key(row):
        return (row["line"], row["start_cycles"], row["duration_cycles"])

    replacements = Counter(key(move) for _, move in rows if move is not None)
    preserved = []
    for event in events:
        if event["operation"] == "move" and replacements[key(event)] > 0:
            replacements[key(event)] -= 1
        else:
            preserved.append(event)
    if any(replacements.values()):
        return ()
    events[:] = preserved
    return rows


def acquisition_events(program, clock):
    """Project detector windows that are anchored to a scheduled probe."""
    holds_probes = getattr(program._module, "holds_probes", None)
    if not callable(holds_probes) or not holds_probes():
        return
    for index, window in enumerate(program.detail().acquisitions):
        probe = window.probe
        start, duration = window.window_start_cycles, window.window_cycles
        event = {
            "id": f"acquisition-{index}",
            "operation": "acquire",
            "channel": f"acq.{probe.qudit}",
            "line": probe.line,
            "qudit": probe.qudit,
            "start_cycles": start,
            "duration_cycles": duration,
            "start_ns": start / clock if start is not None else None,
            "duration_ns": duration / clock if duration is not None else None,
            "probe_index": probe.index,
            "measurement_index": window.index,
            "offset_cycles": window.offset_cycles,
            "levels": window.levels,
            "iteration": probe.iteration,
            "conditions": probe.conditions,
            "weight_shape": window.weights.get("shape"),
        }
        yield event


def scheduled(program):
    clock = float(program.quantum_system.clock_ghz)
    events = []
    for index, event in enumerate(itertools.islice(program.schedule, MAX_DISPLAY_EVENTS + 1)):
        if index == MAX_DISPLAY_EVENTS:
            break
        start, length = event.start_cycles, event.duration_cycles
        if start is None or length is None:
            continue
        timed = {
            "id": f"op-{index}",
            "operation": event.kind,
            "channel": f"line.{event.line}",
            "line": event.line,
            "qudit": event.qudit,
            "start_cycles": start,
            "duration_cycles": length,
            "start_ns": start / clock,
            "duration_ns": length / clock,
        }
        events.append(timed)
    motion_rows_for_schedule = recorded_motion_rows(program, clock, events)
    available = MAX_DISPLAY_EVENTS - len(events)
    supplemental = itertools.chain(
        motion_rows_for_schedule,
        ((row, None) for row in acquisition_events(program, clock)),
    )
    windows = list(itertools.islice(supplemental, available + 1))
    events.extend(row for row, _ in windows[:available])
    motion = [move for _, move in windows[:available] if move is not None]
    duration = float(program.duration)
    return {
        "clock_ghz": clock,
        "layout": "flat",
        "duration_cycles": round(duration * clock),
        "duration_ns": duration,
        "events": events,
        "motion_events": motion,
        "truncated": len(program.schedule) > MAX_DISPLAY_EVENTS or len(windows) > available,
    }


def write_artifacts(program, schedule, directory, options, captured_mlir=None):
    artifacts = {}
    diagnostics = []
    directory.mkdir(parents=True, exist_ok=True)

    def write(name, extension, make_content):
        try:
            content = make_content()
            if not isinstance(content, str):
                content = json.dumps(content, indent=2, allow_nan=False)
            path = directory / f"{name}.{extension}"
            path.write_text(content + ("" if content.endswith("\n") else "\n"), encoding="utf-8")
            artifacts[name] = str(Path(directory.name) / path.name)
        except (ValueError, RuntimeError, TypeError) as exc:
            diagnostics.append({"level": "warning", "message": f"{name}: {exc}"})

    write("schedule", "json", lambda: schedule)
    if captured_mlir:
        write("captured_mlir", "mlir", lambda: captured_mlir)
    for level in options.get("ir_levels", ["pulse"]):
        if level not in {"pulse", "qop", "cudm", "llvm"}:
            raise ValueError(f"Unknown IR level {level!r}")
        write(
            "scheduled_mlir" if level == "pulse" else level,
            "mlir",
            lambda level=level: program.mlir(level),
        )
    if options.get("controller_export", True):
        controller = dict(options.get("controller", {}))
        if options.get("sample_rate_ghz") is not None:
            controller["sample_rate_ghz"] = options["sample_rate_ghz"]
        if (rate := controller.get("sample_rate_ghz")) is not None:
            if type(rate) not in (int, float) or not 0 < rate < float("inf"):
                raise ValueError("sample_rate_ghz must be finite and positive")
            if sum(event["duration_ns"] for event in schedule["events"]) * rate > 200_000:
                del controller["sample_rate_ghz"]
                diagnostics.append(
                    {"level": "warning", "message": "Sample preview skipped above 200,000 samples."}
                )
        write("controller", "json", lambda: program.export_to_controller(**controller))
    return artifacts, diagnostics


def simulated_classical_handlers(options):
    """Map authored deterministic wire handlers to the frontend callback API."""
    spec = options.get("classical_handlers", {})
    if not isinstance(spec, dict):
        raise ValueError("classical_handlers must map function names to handler definitions")

    def wire_handler(invert):
        def handle(value):
            if isinstance(value, (list, tuple)) and len(value) == 1 and value[0] in (0, 1):
                return bool(value[0]) != invert
            if not invert and type(value) in (float, int):
                return value
            raise ValueError(
                "The simulated handler expects a one-bit field or a scalar identity input"
            )

        return handle

    handlers = {}
    for name, definition in spec.items():
        kind = definition.get("kind") if isinstance(definition, dict) else None
        if kind not in ("identity", "not_bit"):
            raise ValueError(f"Unknown simulated classical handler for {name!r}")
        handlers[name] = wire_handler(kind == "not_bit")
    return handlers


def wire_value(value):
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    if isinstance(value, (list, tuple)):
        return [wire_value(item) for item in value]
    if hasattr(value, "tolist"):
        return wire_value(value.tolist())
    return value


IQ_SAMPLE_LIMIT = 32_768


def density_matrix_payload(result, source):
    dimension = math.prod(result.dims)
    if not 1 <= dimension <= 81:
        raise ValueError(
            "Final density capture requires a dense result with at most 81 basis states"
        )
    matrix = result.density_matrix
    if matrix.shape != (dimension, dimension):
        raise ValueError(
            "Final density capture requires a dense result with at most 81 basis states"
        )
    return json.dumps(
        {
            "format": "cudaq-pulse.lab.density-matrix/1",
            "dimension": dimension,
            "source": source,
            "row_major": [[float(value.real), float(value.imag)] for value in matrix.flat],
            "modes_fastest_first": [
                {"carrier": int(carrier), "levels": int(levels)}
                for carrier, levels in zip(result.qudits, result.dims, strict=True)
            ],
        },
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def write_readout_iq(simulation, measurements, artifact):
    records = simulation.records
    if len(records) * len(measurements) > IQ_SAMPLE_LIMIT:
        raise ValueError("Readout IQ supports at most 32,768 shot × measurement entries per point")
    iq = simulation.iq
    shots = [
        [
            None if level == -1 else [float(point.real), float(point.imag), int(level)]
            for point, level in zip(samples, levels, strict=True)
        ]
        for samples, levels in zip(iq, records, strict=True)
    ]
    document = {"format": "pulse-lab.readout-iq/1", "measurements": measurements, "shots": shots}
    artifact.write_text(
        json.dumps(document, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


def run(request):
    if request.get("version") != 1:
        raise ValueError("Pulse Lab worker protocol version 1 is required")
    root = Path(request["project_root"]).resolve()
    routine = request["routine"]
    options = routine.get("options", {})
    observations = simulation_observations(
        options, request.get("backend", "simulator"), request.get("shots", 1)
    )
    entry = load_routine(root, routine)
    if options.get("mode", "kernel") == "protocol":
        response = entry(request)
        if not isinstance(response, dict):
            raise ValueError("A Python protocol routine must return a JSON object")
        return {"version": 1, "ok": True, **response}

    import cudaq_pulse as pulse

    if not callable(getattr(entry, "lower", None)):
        raise ValueError("Register a CUDA-Q Pulse kernel or set routine.options.mode to protocol")
    system = resolve_quantum_system(root, pulse, options, request["target"])
    qudits = options.get("qudits", [0])
    if observations:
        layout = {physical: logical for logical, physical in enumerate(system.layout)}
        missing = [carrier for carrier in qudits if carrier not in layout]
        if missing:
            raise ValueError(f"Physical carrier {missing[0]} is missing from the system layout")
        qudits = [layout[carrier] for carrier in qudits]
    positional = [system.qudits[carrier] for carrier in qudits]
    positional += options.get("args", [])
    runtime = {"method": "python-nanobind", "python": sys.version.split()[0]}
    try:
        runtime["cudaq_pulse"] = getattr(pulse, "__version__", None) or version("cudaq-pulse")
    except PackageNotFoundError:
        runtime["cudaq_pulse"] = "source checkout"
    runtime["module_path"] = pulse.__file__
    if request["action"] == "describe":
        try:
            parameters = list(inspect.signature(entry).parameters)
        except (TypeError, ValueError):
            parameters = []
        return {
            "version": 1,
            "ok": True,
            "runtime": runtime,
            "capabilities": {
                "parameters": parameters,
                "schedule": True,
                "simulation": True,
                "controller_export": True,
            },
        }

    directory = Path(request["artifacts_dir"]).resolve()
    sim_options = dict(options.get("simulation", {}))
    record_density = sim_options.pop("record_density_matrix", False)
    if request["action"] == "run" and type(record_density) is not bool:
        raise ValueError("simulation.record_density_matrix must be a Boolean")
    sampled = sim_options.get("branches") == "sampled"
    if handlers := simulated_classical_handlers(options):
        if "handlers" in sim_options:
            raise ValueError(
                "Use routine.options.classical_handlers for named simulation callbacks"
            )
        sim_options["handlers"] = handlers
    keep_iq = request["action"] == "run" and sim_options.get("iq") is True
    if keep_iq and sim_options.get("backend", "cpu") != "cpu":
        raise ValueError("Readout IQ requires the CPU simulator")
    planned_shots = request.get("shots", 1)
    if sim_options.get("shots_count") is None and (keep_iq or sampled or planned_shots > 1):
        sim_options["shots_count"] = planned_shots
    if keep_iq:
        shots = sim_options["shots_count"]
        if type(shots) is not int or not 1 <= shots <= IQ_SAMPLE_LIMIT:
            raise ValueError("Readout IQ requires 1 to 32,768 shots per point")
    if sim_options.get("shots_count") is not None:
        sim_options.setdefault("seed", 0)
    metric_qudit = options.get("metric_qudit")
    metric_level = int(options.get("metric_level", 1))
    action = request["action"]
    if action not in {"compile", "run"}:
        raise ValueError(f"Unknown Python operation: {action}")
    visual = request.get("visual_source")
    sweep_axes = [axis["name"] for axis in request.get("recipe", {}).get("axes", [])]
    capture_sweep = False
    system_file = options.get("system_file")
    if (
        action == "compile"
        and sweep_axes
        and isinstance(system_file, str)
        and system_file.endswith(".json")
        and not visual
        and not options.get("system_factory")
        and not options.get("control_composition")
    ):
        profile = json.loads(_contained(root, system_file).read_text(encoding="utf-8"))
        capture_sweep = eligible_device(profile)
    results = []
    warnings = []
    remaining_density_bytes = MAX_DENSITY_ARTIFACT_BYTES
    visual_hints = visual_schedule_hints(
        root, routine, visual or request.get("visual_schedule_source")
    )
    capture_source = (
        {
            str(_contained(root, path)): path
            for path in (routine["source"], *routine.get("dependencies", []))
            if path.lower().endswith(".py")
        }
        if not visual
        else None
    )
    for index, point in enumerate(request.get("points", [request["point"]])):
        keyword = dict(options.get("kwargs", {})) | point
        keep_artifacts = index == 0 or options.get("artifacts_per_point", False)
        if capture_sweep or (capture_source and keep_artifacts):
            program, symbolic, captured_mlir = lower_and_capture(
                entry,
                positional,
                keyword,
                sweep_axes if capture_sweep else None,
                source=capture_source if keep_artifacts else None,
            )
        else:
            program, symbolic, captured_mlir = entry.lower(*positional, **keyword), None, None
        schedule = scheduled(program)
        if visual_hints:
            for event in itertools.chain(schedule["events"], schedule["motion_events"]):
                if hint := visual_hints.get(event["operation"]):
                    event["source"] = hint
        result = {"point": point, "schedule": schedule, "metrics": {}}
        if keep_artifacts:
            point_directory = directory / f"point-{index:05d}"
            result["artifacts"], diagnostics = write_artifacts(
                program, schedule, point_directory, options, captured_mlir
            )
            if symbolic is not None and eligible_schedule(schedule):
                encoded = json.dumps(symbolic, ensure_ascii=False, allow_nan=False).encode("utf-8")
                if len(encoded) <= TEXT_LIMIT:
                    artifact = point_directory / f"{SYMBOLIC_SWEEP}.json"
                    artifact.write_bytes(encoded)
                    result["artifacts"][SYMBOLIC_SWEEP] = str(
                        Path(point_directory.name) / artifact.name
                    )
            warnings.extend(diagnostics)
        if action == "run":
            simulation = pulse.simulate(program, **sim_options)
            qudits = tuple(simulation.qudits)
            qudit = metric_qudit if metric_qudit is not None else qudits[0] if qudits else None
            result["simulation_modes"] = [int(carrier) for carrier in qudits]
            if qudit is not None:
                result["population_qudit"] = int(qudit)
                result["metrics"]["population"] = float(
                    simulation.level_population(metric_level, qudit)
                )
            result["metrics"]["simulated_duration_ns"] = float(
                simulation.times_ns[1] - simulation.times_ns[0]
            )
            if observations:
                returned = simulation.returned
                if not isinstance(returned, tuple) or len(returned) != len(observations):
                    raise ValueError("The Python kernel did not return its declared observations")
                for observation, value in zip(observations, returned, strict=False):
                    name = observation["metric"]
                    mean = complex(value)
                    if (
                        not math.isfinite(mean.real)
                        or not math.isfinite(mean.imag)
                        or abs(mean.imag) > 1e-10
                    ):
                        raise ValueError(f"Observation {name!r} did not produce a finite real mean")
                    result["metrics"][name] = mean.real
            result["branch_count"] = len(simulation.branches)
            if record_density:
                source = (
                    "sampled-ensemble"
                    if sampled
                    else "exact-ensemble"
                    if simulation.measurements or len(simulation.branches) > 1
                    else "direct"
                )
                encoded = density_matrix_payload(simulation, source)
                if len(encoded) > remaining_density_bytes:
                    raise ValueError(
                        "The sweep exceeds the 64 MiB final density matrix artifact limit"
                    )
                remaining_density_bytes -= len(encoded)
                relative = Path(f"point-{index:05d}") / "density-matrix.json"
                artifact = directory / relative
                artifact.parent.mkdir(exist_ok=True)
                artifact.write_bytes(encoded)
                result.setdefault("artifacts", {})["density_matrix"] = relative.as_posix()
            if simulation.measurements or any(branch.calls for branch in simulation.branches):
                result["measurements"] = [
                    {
                        "readout": measurement.readout,
                        "iteration": measurement.iteration,
                        "qudit": measurement.qudit,
                        "start_ns": measurement.start_ns,
                        "end_ns": measurement.end_ns,
                    }
                    for measurement in simulation.measurements
                ]
                branches = [
                    {
                        "levels": branch.levels,
                        "probability": branch.probability,
                        **(
                            {
                                "calls": [
                                    {
                                        "function": call.function,
                                        "start_ns": call.start_ns,
                                        "inputs": wire_value(call.inputs),
                                        "answer": wire_value(call.answer),
                                        "in_time": call.in_time,
                                    }
                                    for call in branch.calls
                                ]
                            }
                            if branch.calls
                            else {}
                        ),
                    }
                    for branch in simulation.branches
                ]
                result["branches"] = branches[:64]
                relative = Path(f"point-{index:05d}") / "measurement-branches.json"
                artifact = directory / relative
                artifact.parent.mkdir(exist_ok=True)
                artifact.write_text(
                    json.dumps({"measurements": result["measurements"], "branches": branches})
                    + "\n",
                    encoding="utf-8",
                )
                result.setdefault("artifacts", {})["measurement_branches"] = relative.as_posix()
            if simulation.records is not None:
                result["record_count"] = len(simulation.records)
                relative = Path(f"point-{index:05d}") / "shots.json"
                artifact = directory / relative
                artifact.parent.mkdir(exist_ok=True)
                artifact.write_text(
                    json.dumps(simulation.records.tolist()) + "\n", encoding="utf-8"
                )
                result.setdefault("artifacts", {})["shot_records"] = relative.as_posix()
            if keep_iq and simulation.measurements:
                relative = Path(f"point-{index:05d}") / "iq-samples.json"
                write_readout_iq(simulation, result["measurements"], directory / relative)
                result["artifacts"]["iq_samples"] = relative.as_posix()
        results.append(result)
        if action == "run" and (path := request.get("partial_results_path")):
            line = json.dumps({"index": index, "metrics": result["metrics"]}, allow_nan=False)
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        if path := request.get("progress_path"):
            progress = Path(path)
            temporary = progress.with_name(f".{progress.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"completed_points": index + 1}), encoding="utf-8")
            os.replace(temporary, progress)
    return {
        "version": 1,
        "ok": True,
        "runtime": runtime,
        "schedule": results[0]["schedule"],
        "results": results,
        "artifacts": results[0].get("artifacts", {}),
        "diagnostics": warnings,
    }


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin)
        # Route file-descriptor writes from native extensions and user scripts to the worker log.
        with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as response_stream:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    response = run(request)
                    encoded = json.dumps(response, allow_nan=False)
                except Exception as error:
                    traceback.print_exc(file=sys.stderr)
                    encoded = json.dumps(
                        {"version": 1, "ok": False, "error": f"{type(error).__name__}: {error}"}
                    )
            response_stream.write(encoded + "\n")
    except ValueError as error:
        print(json.dumps({"version": 1, "ok": False, "error": str(error)}))
