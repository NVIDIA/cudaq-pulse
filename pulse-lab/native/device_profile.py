# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve captured device profiles for Pulse MLIR execution."""

import math

FLOAT_FIELDS = (
    "drive_frequencies_hz",
    "readout_frequencies_hz",
    "qudit_frequency_hz",
    "anharmonicity_hz",
    "t1_ns",
    "t2_ns",
    "drive_scale_rad_per_ns",
    "thermal_populations",
    "readout_depletion_ns",
)


def profile_options(profile, configured):
    """Convert the captured profile's scalar device properties to C ABI settings."""
    name = profile.get("format")
    if name not in (
        "cudaq-pulse.system/1",
        "cudaq-pulse.system/2",
        "cudaq-pulse.system/3",
        "cudaq-pulse.target/1",
    ):
        raise ValueError(
            "Choose a captured CUDA-Q Pulse system or target profile for direct MLIR execution."
        )
    clock = profile.get("clock_ghz")
    if type(clock) not in (float, int) or not math.isfinite(clock) or clock <= 0:
        raise ValueError("The target profile must provide a positive clock_ghz.")
    if "clock_ghz" in configured and not math.isclose(
        configured["clock_ghz"], clock, rel_tol=1e-12
    ):
        raise ValueError(
            f"Set the experiment's pulse clock to {clock:g} GHz to use its attached target profile."
        )
    if name == "cudaq-pulse.target/1":
        ids = profile.get("carrier_ids", [])
        frequencies = profile.get("qudit_frequencies_hz", [])
        readout = profile.get("readout_frequencies_hz", [])
        if (
            not isinstance(ids, list)
            or not isinstance(frequencies, list)
            or not isinstance(readout, list)
        ):
            raise ValueError("The target profile must contain carrier and frequency arrays.")
        values = {
            "drive_frequencies_hz": frequencies,
            "qudit_frequency_hz": frequencies,
            "readout_frequencies_hz": readout or frequencies,
            "readout_depletion_ns": profile.get("readout_depletion_ns", []),
        }
        levels = {}
    else:
        qudits = profile.get("qudits")
        if not isinstance(qudits, list) or not all(isinstance(row, dict) for row in qudits):
            raise ValueError("The system profile must contain a qudits array.")
        ids = [row.get("index") for row in qudits]
        size = profile_extent(ids)
        values = {field: [0.0] * size for field in FLOAT_FIELDS}
        values["drive_scale_rad_per_ns"] = [1.0] * size
        levels = (profile.get("model") or {}).get("levels") or {}
        if not isinstance(levels, dict):
            raise ValueError("System profile level counts must be keyed by carrier ID.")
        for row in qudits:
            index = row["index"]
            frequency = row.get("frequency_hz", 0.0)
            given = {
                "drive_frequencies_hz": frequency,
                "qudit_frequency_hz": frequency,
                "readout_frequencies_hz": (row.get("readout") or {}).get("frequency_hz", frequency),
                "anharmonicity_hz": row.get("anharmonicity_hz") or 0.0,
                "t1_ns": (row.get("t1_us") or 0.0) * 1_000,
                "t2_ns": (row.get("t2_star_us") or 0.0) * 1_000,
                "thermal_populations": row.get("thermal_population") or 0.0,
            }
            scale = (row.get("drive") or {}).get("amplitude_scale_rad_per_ns")
            if scale is not None:
                given["drive_scale_rad_per_ns"] = scale
            for key, value in given.items():
                values[key][index] = value
        active = set(configured.get("modes") or configured.get("carriers") or ids)
        exchange = []
        for term in profile.get("couplings", []):
            carriers = term["qudits"]
            if set(carriers).issubset(active):
                strength = term.get("strength_hz")
                if strength is None:
                    raise ValueError(
                        f"Set a measured exchange strength for active carriers {carriers}."
                    )
                exchange.append({"carriers": carriers, "strength_hz": strength})
        zz = []
        for term in profile.get("residual_zz", []):
            if set(term["qudits"]).issubset(active):
                row = {"carriers": term["qudits"], "rate_hz": term["rate_hz"]}
                if term.get("levels") is not None:
                    row["levels"] = term["levels"]
                zz.append(row)
        values.update(exchange_couplings=exchange, static_zz=zz)
    extent = profile_extent(ids)
    required = set(configured.get("carriers", ())) | set(configured.get("modes", ()))
    if not required.issubset(ids):
        raise ValueError(
            "The graph uses a physical carrier absent from its attached target profile."
        )
    available = set(ids)
    values["level_counts"] = [
        levels.get(str(index), 2) if index in available else 0 for index in range(extent)
    ]
    control = profile.get("control_system") or {}
    if not isinstance(control, dict):
        raise ValueError("The device control system must be an object.")
    return {
        "clock_ghz": clock,
        **values,
        "controller_profile_metadata": bool(control.get("controllers") or control.get("links")),
    }


def profile_extent(ids):
    if (
        not ids
        or any(type(index) is not int or not 0 <= index <= 1_000_000 for index in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("Device profile carriers must have distinct, nonnegative physical IDs.")
    return max(ids) + 1
