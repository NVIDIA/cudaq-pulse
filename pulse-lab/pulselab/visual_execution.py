# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan a visual routine from the exact graph bytes captured for a job."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from .visual_workspace import VisualWorkspace, parse_visual, source_link_path
from .workspace import (
    TEXT_LIMIT,
    WorkspaceError,
    content_revision,
    format_json,
    json_object,
    mapping,
    string,
)


@dataclass(frozen=True)
class VisualExecution:
    routine: dict
    files: dict[str, bytes]
    provenance: dict
    parameters: list[dict]


def calibrated_options(options: dict, profile: bytes | None) -> dict:
    if profile is None:
        return options
    try:
        document = json_object(profile.decode("utf-8"), "Device target profile")
    except UnicodeDecodeError as error:
        raise WorkspaceError("The target profile must be UTF-8.", "invalid_encoding") from error
    if document.get("format") not in (
        "cudaq-pulse.target/1",
        "cudaq-pulse.system/1",
        "cudaq-pulse.system/2",
        "cudaq-pulse.system/3",
    ):
        raise WorkspaceError("Attach a captured CUDA-Q Pulse target or system profile.")
    area_drives = {}
    qudits = document.get("qudits", [])
    if not isinstance(qudits, list):
        raise WorkspaceError("System profile qudits need physical carrier indices.")
    for qudit in qudits:
        if not isinstance(qudit, dict) or type(qudit.get("index")) is not int:
            raise WorkspaceError("System profile qudits need physical carrier indices.")
        drive = qudit.get("drive")
        if (
            isinstance(drive, dict)
            and drive.get("kind") in ("drive", "microwave")
            and drive.get("amplitude_scale_rad_per_ns") is not None
        ):
            area_drives[str(qudit["index"])] = {
                "rate_rad_per_ns": drive["amplitude_scale_rad_per_ns"],
                "anharmonicity_hz": qudit.get("anharmonicity_hz"),
            }
    frequencies = {}
    if qudits:
        from native.device_profile import profile_options

        derived = profile_options(document, options)
        frequencies = {
            key: derived[key] for key in ("drive_frequencies_hz", "readout_frequencies_hz")
        }
    elif document["format"] == "cudaq-pulse.target/1":
        for key, source in (
            ("drive_frequencies_hz", "qudit_frequencies_hz"),
            ("readout_frequencies_hz", "readout_frequencies_hz"),
        ):
            if isinstance(document.get(source), list):
                frequencies[key] = document[source]
    physical_frequencies = [row.get("frequency_hz") for row in qudits]
    own_carrier = document.get(
        "own_carrier", bool(qudits) and all(value is None for value in physical_frequencies)
    )
    frequency_frame = (
        "shared_reference"
        if any(isinstance(value, dict) for value in physical_frequencies)
        else None
    )
    for carrier, override in mapping(
        options.get("area_drives", {}), "Area drive calibrations"
    ).items():
        if (
            not isinstance(carrier, str)
            or not carrier.isascii()
            or not carrier.isdecimal()
            or (len(carrier) > 10 or str(int(carrier)) != carrier or int(carrier) > 2147483647)
        ):
            raise WorkspaceError("Area drive calibrations need physical carrier IDs.")
        area_drives[carrier] = {
            **area_drives.get(carrier, {}),
            **mapping(override, f"Drive calibration q{carrier}"),
        }
    return {
        "clock_ghz": document.get("clock_ghz"),
        **frequencies,
        **options,
        "area_drives": area_drives,
        "gate_calibrations": document.get("gate_calibrations"),
        "control_system": document.get("control_system"),
        "line_tones": document.get("line_tones"),
        "derived_numeric": document.get("derived_numeric"),
        "own_carrier": own_carrier,
        "frequency_frame": frequency_frame,
        "motion_frequencies": {
            "drive": document.get("qudit_frequencies_hz"),
            "readout": document.get("readout_frequencies_hz"),
        },
    }


def lower_visual(routine: dict, graph: bytes, *, profile: bytes | None = None) -> VisualExecution:
    source = string(routine.get("source"), "Visual program source")
    if not source.endswith(".pulse.json"):
        raise WorkspaceError("Choose a .pulse.json graph for a visual routine.")
    options = dict(mapping(routine.get("options", {}), "Visual routine options"))
    language = options.pop("language", None)
    options.pop("visual_observations", None)  # Checkpoint numbers belong to the captured graph.
    if language not in ("python", "rust", "mlir"):
        raise WorkspaceError("Choose python, rust, or mlir in Visual routine options.language.")
    if language == "mlir" and (
        options.get("concrete") or options.get("place_qudits", True) is False
    ):
        raise WorkspaceError(
            "A visual Pulse MLIR routine needs the compiler to place channels and schedule "
            "its operations."
        )
    try:
        emitted = VisualWorkspace.generate(
            language,
            parse_visual(graph.decode("utf-8")),
            target_options=calibrated_options(options, profile),
        )
    except UnicodeDecodeError as exc:
        raise WorkspaceError("The visual program must be UTF-8.", "invalid_encoding") from exc
    except ValueError as exc:
        if isinstance(exc, WorkspaceError):
            raise
        raise WorkspaceError(str(exc), "visual_compile") from exc

    key = content_revision(source.encode("utf-8"))[:16]
    filename = PurePosixPath(emitted["suggested_path"]).name
    generated = f"pulse-lab-generated/{key}/{filename}"
    raw = emitted["text"].encode("utf-8")
    link = source_link_path(generated)
    provenance = {
        "path": source,
        "revision": content_revision(graph),
        "source": generated,
        "link": link,
    }
    metadata = {
        "version": 1,
        "path": source,
        "revision": provenance["revision"],
        "source": generated,
        "source_revision": content_revision(raw),
        "language": language,
        "program": emitted["program"],
        "source_map": emitted["source_map"],
    }
    pinned = {generated: raw, link: format_json(metadata).encode("utf-8")}
    if any(len(data) > TEXT_LIMIT for data in pinned.values()):
        raise WorkspaceError(
            "Generated code or its source map exceeds the 2 MiB limit.", "too_large"
        )
    if language == "mlir" and "carriers" in options and options["carriers"] != emitted["carriers"]:
        raise WorkspaceError(
            "The graph's physical channels determine its Pulse MLIR carrier bindings."
        )
    worker_options = {**emitted["routine_options"], **options}
    if emitted["routine_options"].get("place_qudits") is False:
        worker_options["place_qudits"] = False
    worker = {
        **routine,
        "kind": language,
        "source": generated,
        "entry": emitted["entry"],
        "options": worker_options,
    }
    return VisualExecution(worker, pinned, provenance, emitted["parameters"])
