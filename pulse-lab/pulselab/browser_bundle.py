# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export captured Pulse MLIR inputs for browser compilation and simulation."""

import math

from native.capi import CpuOptions, configure_couplings, native_number
from native.device_profile import FLOAT_FIELDS, profile_options

from .workspace import (
    FREQUENCY_IN_HZ,
    TEXT_LIMIT,
    TIME_IN_NS,
    WorkspaceError,
    axis_scale,
    axis_values,
    format_json,
    json_object,
)

WEB_OPTIONS = frozenset(
    (
        *FLOAT_FIELDS,
        "clock_ghz",
        "carriers",
        "modes",
        "level_counts",
        "qudit_count",
        "schedule",
        "max_drives",
        "max_readouts",
        "readout_latency_cycles",
        "switch_penalty_cycles",
        "place_qudits",
        "concrete",
        "compile_only",
        "bindings",
        "population_qudit",
        "population_level",
        "dt_ns",
        "sample_rate_ghz",
        "seed",
        "classical_handlers",
        "visual_observations",
        "target_profile",
        "controller_export",
        "max_duration_cycles",
    )
) - {"readout_depletion_ns"}
MODEL_OPTIONS = ("static_zz", "exchange_couplings", "flux_tunings", "two_photon_couplings")
BROWSER_MODEL_ARRAY_LIMIT = 4096
BROWSER_MAX_SAFE_INTEGER = 2**53 - 1
WEB_SCALES = {**FREQUENCY_IN_HZ, **TIME_IN_NS, "rad": 1, "cycles": 1}
CONCRETE_OPERATIONS = {
    "drive",
    "wait",
    "shift_frequency",
    "set_frequency",
    "shift_phase",
    "set_phase",
    "sync",
}
READOUT_OPERATIONS = {"readout", "probe", "acquire"}


def _browser_axes(axes):
    converted = []
    for axis in axes:
        name, label, unit = (axis[key] for key in ("name", "label", "unit"))
        if unit and WEB_SCALES.get(unit) != axis_scale(name, unit):
            label = f"{label} ({unit})"
            unit = ""
        values = axis_values(axis)
        if any(type(value) not in (float, int) for value in values):
            raise WorkspaceError(
                "Browser Pulse MLIR expects numeric sweep bindings.", "unsupported_adapter"
            )
        converted.append(
            {
                "name": name,
                "label": label,
                "unit": unit,
                "type": axis["type"],
                "spacing": "values",
                "values": values,
            }
        )
    return converted


def _source_text(captured, path):
    raw = captured[path]
    if len(raw) > TEXT_LIMIT:
        raise WorkspaceError("A browser experiment file can contain at most 2 MiB.", "too_large")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise WorkspaceError(
            "Browser export requires Pulse MLIR assembly encoded in UTF-8.", "invalid_encoding"
        ) from error


def _model_options(settings):
    model = {name: settings[name] for name in MODEL_OPTIONS if name in settings}

    def check_array(name, values):
        if not isinstance(values, list) or len(values) > BROWSER_MODEL_ARRAY_LIMIT:
            raise ValueError(
                f"{name} must be an array with at most {BROWSER_MODEL_ARRAY_LIMIT} entries"
            )

    try:
        if "qudit_spectra" in settings:
            spectra = settings["qudit_spectra"]
            check_array("qudit_spectra", spectra)
            model_spectra = [native_number(value, "qudit_spectra") for value in spectra]
        else:
            model_spectra = []
        for name, values in model.items():
            check_array(name, values)
        for index, tuning in enumerate(model.get("flux_tunings", ())):
            if isinstance(tuning, dict) and "points" in tuning:
                check_array(f"flux_tunings[{index}].points", tuning["points"])

        # Use the native worker's input schema before crossing the JSON boundary.
        configure_couplings(CpuOptions(), model)
        for name, values in model.items():
            for index, row in enumerate(values):
                indices = [row[key] for key in ("carrier", "storage", "buffer") if key in row]
                indices.extend(row.get("carriers", ()))
                indices.extend(row.get("levels") or ())
                if any(value > BROWSER_MAX_SAFE_INTEGER for value in indices):
                    raise ValueError(
                        f"{name}[{index}] has an index outside the browser's safe integer range"
                    )
    except ValueError as error:
        raise WorkspaceError(
            f"The browser cannot load these captured model settings. {error}", "unsupported_adapter"
        ) from error
    if model_spectra:
        model["qudit_spectra"] = model_spectra
    return model


def export_browser_bundle(plan, captured):
    recipe = plan["recipe"]
    routine = plan.get("lowered_routine", recipe["routine"])
    path = routine["source"]
    if routine["kind"] not in ("mlir", "native") or not path.lower().endswith(".mlir"):
        raise WorkspaceError(
            "Choose a simulator run with captured Pulse MLIR assembly.", "unsupported_adapter"
        )
    source = _source_text(captured, path)
    configured = routine.get("options", {})
    profile_path = configured.get("target_profile")
    target = _source_text(captured, profile_path) if profile_path else None
    derived = (
        profile_options(json_object(target, "captured device profile"), configured)
        if configured.get("use_target_profile")
        else {}
    )
    settings = {**derived, **configured}
    if reason := settings.get("unsupported_simulation"):
        raise WorkspaceError(reason, "unsupported_adapter")
    options = {key: settings[key] for key in sorted(WEB_OPTIONS) if key in settings}
    options.update(_model_options(settings))
    simulation = settings.get("simulation")
    if isinstance(simulation, dict) and simulation.get("record_density_matrix") is True:
        options["simulation"] = {"record_density_matrix": True}
    if options.get("dt_ns", 0.025) <= 0:
        raise WorkspaceError(
            "Browser simulation requires a positive simulation step.", "unsupported_adapter"
        )
    seed = options.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed <= BROWSER_MAX_SAFE_INTEGER):
        raise WorkspaceError(
            "The recorded seed exceeds the browser's safe integer range.", "unsupported_adapter"
        )
    if controller := settings.get("controller"):
        selection = {key: controller[key] for key in ("controller", "version") if key in controller}
        if selection:
            options["controller"] = selection
        if controller.get("version") == 2 and settings.get("readout_depletion_ns"):
            options["readout_depletion_ns"] = settings["readout_depletion_ns"]
        if options.get("sample_rate_ghz") is None and "sample_rate_ghz" in controller:
            options["sample_rate_ghz"] = controller["sample_rate_ghz"]
    if options.get("sample_rate_ghz") is None:
        options.pop("sample_rate_ghz", None)
    bundle = {
        "format": "cudaq-pulse.lab.experiment/1",
        "source": source,
        "recipe": {
            "version": 1,
            "name": recipe["name"],
            "target": recipe["target"],
            "backend": "simulator",
            "shots": plan["execution"]["shots"],
            "axes": _browser_axes(recipe["axes"]),
            "parameters": recipe.get("parameters", {}),
            "routine": {
                "kind": "mlir",
                "source": path,
                "entry": routine.get("entry") or "main",
                "options": options,
            },
        },
    }
    if target:
        bundle["target"] = target
    if len(format_json(bundle).encode("utf-8")) > 5 * 1024 * 1024:
        raise WorkspaceError(
            "The recorded inputs exceed the 5 MiB browser bundle limit.", "too_large"
        )
    return bundle


def export_browser_motion_compile(plan, captured, point, source):
    recipe = plan["recipe"]
    routine = plan.get("lowered_routine", recipe["routine"])
    configured = routine.get("options", {})
    clock = point["schedule"].get("clock_ghz")
    if (
        "@main()" not in source
        or type(clock) not in (int, float)
        or not math.isfinite(clock)
        or clock <= 0
    ):
        raise WorkspaceError(
            (
                "Browser inspection requires scheduled Pulse MLIR with a concrete main and a "
                "positive clock."
            ),
            "unsupported_adapter",
        )
    options = {
        "clock_ghz": clock,
        "concrete": True,
        "place_qudits": False,
        "compile_only": True,
        "bindings": {},
    }
    if "readout_latency_cycles" in configured:
        options["readout_latency_cycles"] = configured["readout_latency_cycles"]
    for field in ("target_profile", "system_file", "target_json"):
        profile = configured.get(field)
        if isinstance(profile, str) and profile.lower().endswith(".json") and profile in captured:
            json_object(_source_text(captured, profile), "captured device profile")
            options["target_profile"] = profile
            break
    path = "recorded-motion.mlir"
    inspection_recipe = {
        **recipe,
        "name": f"{recipe['name']} · Motion compile point {point['index'] + 1}",
        "axes": [],
        "parameters": {},
        "routine": {"kind": "mlir", "source": path, "entry": "main", "options": options},
    }
    return export_browser_bundle(
        {"recipe": inspection_recipe, "execution": {"shots": 0}},
        {**captured, path: source.encode("utf-8")},
    )


def _python_options(captured, configured, carriers, point):
    profile_path = configured.get("system_file")
    if not profile_path:
        raise WorkspaceError(
            "Browser point export requires a captured device profile.", "unsupported_adapter"
        )
    profile = json_object(_source_text(captured, profile_path), "captured device profile")
    simulation = configured.get("simulation", {})
    defaults = {
        "backend": "cpu",
        "integrator": "rk4",
        "dephasing": "t2_star",
        "readout": "ideal",
        "latency_branching": False,
        "branches": "all",
        "iq": False,
    }
    unsupported = set(simulation) - {
        *defaults,
        "levels",
        "dt_ns",
        "seed",
        "shots_count",
        "record_density_matrix",
    }
    if (
        configured.get("mode", "kernel") != "kernel"
        or unsupported
        or any(simulation.get(key, value) != value for key, value in defaults.items())
    ):
        raise WorkspaceError(
            (
                "Browser point export requires the Python CPU simulator's default state and "
                "ideal readout."
            ),
            "unsupported_adapter",
        )
    levels = simulation.get("levels")
    if type(levels) is not int or not 1 <= levels <= 81 or not simulation.get("dt_ns"):
        raise WorkspaceError(
            (
                "Set Python simulation.levels and simulation.dt_ns explicitly for browser point "
                "export."
            ),
            "unsupported_adapter",
        )
    modes = point.get("simulation_modes", carriers)
    if (
        not isinstance(modes, list)
        or any(type(mode) is not int for mode in modes)
        or sorted(modes) != carriers
    ):
        raise WorkspaceError(
            "The recorded Python simulation modes must match the scheduled physical carriers.",
            "unsupported_adapter",
        )
    configured_metric = configured.get("metric_qudit")
    metric = point.get("population_qudit", configured_metric)
    if metric is None and len(carriers) == 1:
        metric = carriers[0]
    if (
        type(metric) is not int
        or metric not in carriers
        or (configured_metric is not None and configured_metric != metric)
    ):
        raise WorkspaceError(
            "Set the Python metric qudit to a recorded physical carrier.", "unsupported_adapter"
        )
    qudits = {row["index"]: row for row in profile.get("qudits", [])}
    selected = [qudits.get(carrier, {}) for carrier in carriers]
    spectral = any(
        row.get("energies_hz") is not None or (row.get("drive") or {}).get("operator") is not None
        for row in selected
    )
    explicit_scales = all(
        type((row.get("drive") or {}).get("amplitude_scale_rad_per_ns")) in (int, float)
        for row in selected
    )
    model = profile.get("model")
    if (
        not isinstance(model, dict)
        or model.get("kind") != "transmon"
        or not (explicit_scales or spectral)
    ):
        raise WorkspaceError(
            "Browser point export requires a captured transmon with spectrum or drive calibration.",
            "unsupported_adapter",
        )
    if any(profile.get(key) for key in ("drift", "flux_tunings")):
        raise WorkspaceError(
            "Browser Python point export requires static transmon model settings.",
            "unsupported_adapter",
        )
    counts = [levels if carrier in carriers else 0 for carrier in range(max(carriers) + 1)]
    used = {**configured, "carriers": carriers, "modes": modes, "level_counts": counts}
    settings = profile_options(profile, used)
    if not settings.get("qudit_spectra"):
        # A ladder-only scheduled input retains the compiled reference frequency.
        settings.pop("qudit_frequency_hz", None)
    settings.update(
        (key, configured[key])
        for key in ("controller", "sample_rate_ghz", "controller_export")
        if key in configured
    )
    for carrier in carriers:
        settings["level_counts"][carrier] = levels
    return {
        **settings,
        "carriers": carriers,
        "modes": modes,
        "dt_ns": simulation["dt_ns"],
        "population_qudit": metric,
        "population_level": configured.get("metric_level", 1),
        "seed": simulation.get("seed"),
    }, profile_path


def export_browser_point(plan, captured, point, source):
    recipe = plan["recipe"]
    routine = plan.get("lowered_routine", recipe["routine"])
    configured = routine.get("options", {})
    if routine["kind"] != "python":
        raise WorkspaceError("Choose a recorded Python compiled point.", "unsupported_adapter")
    simulation = configured.get("simulation", {})
    if not isinstance(simulation, dict):
        raise WorkspaceError("Choose a recorded simulation settings object.", "unsupported_adapter")
    coverage = simulation.get("branches", "all")
    if coverage not in ("all", "sampled"):
        raise WorkspaceError("Choose all or sampled readout branches.", "unsupported_adapter")
    if coverage == "sampled":
        raise WorkspaceError(
            (
                "Python point export requires all readout branches. Run with exact branches to "
                "create a browser replay."
            ),
            "unsupported_adapter",
        )
    if simulation.get("iq") is True:
        raise WorkspaceError(
            "Use the recorded I/Q download to inspect these samples.",
            "unsupported_adapter",
        )
    if any(
        configured.get(key)
        for key in (
            *MODEL_OPTIONS,
            "control_composition",
            "classical_handlers",
            "visual_observations",
        )
    ):
        raise WorkspaceError(
            (
                "Browser point export requires independent model settings and built-in "
                "measurement feedback."
            ),
            "unsupported_adapter",
        )
    schedule = point.get("schedule") or {}
    events = schedule.get("events", [])
    carriers = sorted({event["qudit"] for event in events if type(event.get("qudit")) is int})
    operations = {
        str(event.get("operation", event.get("kind"))).rsplit(".", 1)[-1] for event in events
    }
    if (
        schedule.get("truncated")
        or schedule.get("motion_events")
        or not carriers
        or carriers[0] < 0
        or operations - CONCRETE_OPERATIONS - READOUT_OPERATIONS
        or "@main()" not in source
    ):
        raise WorkspaceError(
            "Browser point export supports resolved drive, wait, or ideal measurement schedules.",
            "unsupported_adapter",
        )
    measured = bool(operations & READOUT_OPERATIONS)
    measurements = point.get("measurements")
    if measured:
        if not measurements or any(row.get("qudit") not in carriers for row in measurements):
            raise WorkspaceError(
                (
                    "Browser readout export requires recorded ideal measurements on the "
                    "simulation register."
                ),
                "unsupported_adapter",
            )
        shots = plan.get("execution", {}).get("shots", 1)
        records = point.get("record_count") or 0
        if shots > 1 or records > 1:
            raise WorkspaceError(
                "Browser point export requires at most one recorded measurement shot.",
                "unsupported_adapter",
            )
    if bool(measurements) != measured or any(
        branch.get("calls") for branch in point.get("branches") or ()
    ):
        raise WorkspaceError(
            "Browser point export cannot replay external classical callbacks.",
            "unsupported_adapter",
        )
    settings, profile = _python_options(captured, configured, carriers, point)
    levels = settings.get("level_counts", [])
    if (
        not isinstance(levels, list)
        or any(
            carrier >= len(levels) or type(levels[carrier]) is not int or levels[carrier] <= 0
            for carrier in carriers
        )
        or math.prod(levels[carrier] for carrier in carriers) > 81
    ):
        raise WorkspaceError(
            "Set explicit level counts with at most 81 total states for browser replay.",
            "unsupported_adapter",
        )
    metric = settings["population_qudit"]
    level = settings.get("population_level", 1)
    if (
        type(metric) is not int
        or metric not in carriers
        or type(level) is not int
        or not 0 <= level < levels[metric]
    ):
        raise WorkspaceError(
            "Choose a recorded population carrier and level in the simulation register.",
            "unsupported_adapter",
        )
    if len(carriers) == 1:
        del settings["population_qudit"]
    if settings.get("clock_ghz") != schedule.get("clock_ghz"):
        raise WorkspaceError(
            "The recorded point clock must match the captured device.", "unsupported_adapter"
        )
    if simulation.get("record_density_matrix") is True:
        settings["simulation"] = {"record_density_matrix": True}
    recipe = {
        **recipe,
        "name": f"{recipe['name']} · Point {point['index'] + 1}",
        "axes": [],
        "parameters": {},
        "routine": {
            "kind": "mlir",
            "source": "recorded-point.mlir",
            "entry": "main",
            "options": {
                **settings,
                "target_profile": profile,
                "concrete": True,
                "place_qudits": False,
                "bindings": {},
            },
        },
    }
    point_plan = {"recipe": recipe, "execution": {"shots": 1}}
    return export_browser_bundle(
        point_plan,
        {**captured, "recorded-point.mlir": source.encode("utf-8")},
    )
