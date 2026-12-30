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


def _packed_spectra(items, available):
    if not isinstance(items, list):
        raise ValueError("Target qudit_spectra must be an array of spectral records.")
    spectra = {}
    start = 0
    while start < len(items):
        qudit, levels = (items[start : start + 2] + [None, None])[:2]
        if (
            type(qudit) is not int
            or qudit not in available
            or qudit in spectra
            or type(levels) is not int
            or levels < 2
            or start + 2 * levels + 1 > len(items)
        ):
            raise ValueError(
                "Target qudit_spectra must give distinct carriers and complete levels."
            )
        offsets = items[start + 2 : start + levels + 2]
        adjacent = items[start + levels + 2 : start + 2 * levels + 1]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in offsets + adjacent):
            raise ValueError("Target qudit_spectra requires finite offsets and drive elements.")
        if offsets[:2] != [0.0, 0.0] or adjacent[0] != 1.0 or min(adjacent) < 0.0:
            raise ValueError("Target qudit_spectra must be normalized to the 0–1 transition.")
        spectra[qudit] = offsets, adjacent
        start += 2 * levels + 1
    return spectra


def _basis_element(operator, k, levels):
    """Adjacent magnitude from a real or complex serialized system matrix."""

    def entry(matrix):
        if (
            not isinstance(matrix, list)
            or len(matrix) < levels
            or not all(isinstance(row, list) and len(row) == len(matrix) for row in matrix)
        ):
            raise ValueError("The imported drive operator must cover the simulation levels.")
        value = matrix[k][k + 1]
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("The imported drive operator has a non-finite entry.")
        return value

    if isinstance(operator, dict) and operator.keys() == {"real", "imag"}:
        return math.hypot(entry(operator["real"]), entry(operator["imag"]))
    return abs(entry(operator))


def _system_spectrum(row, levels):
    energies = row.get("energies_hz")
    operator = (row.get("drive") or {}).get("operator")
    if energies is None and operator is None:
        return None
    if type(levels) is not int or levels < 2:
        raise ValueError("Imported spectrum levels must be integers of at least two.")
    if energies is not None:
        if (
            not isinstance(energies, list)
            or len(energies) < levels
            or any(type(e) not in (int, float) or not math.isfinite(e) for e in energies)
            or energies[0] != 0.0
            or any(b < a for a, b in zip(energies, energies[1:], strict=False))
            or type(row.get("frequency_hz")) not in (int, float)
            or not math.isclose(energies[1], row["frequency_hz"], rel_tol=1e-9, abs_tol=1e-3)
        ):
            raise ValueError("Explicit energies must cover the requested levels and match f01.")
        offsets = [e - k * energies[1] for k, e in enumerate(energies[:levels])]
    else:
        alpha = row.get("anharmonicity_hz")
        if levels > 2 and alpha is None and row.get("frequency_hz") is not None:
            raise ValueError("The imported ladder drive needs an anharmonicity for these levels.")
        alpha = alpha or 0.0
        offsets = [k * (k - 1) / 2 * alpha for k in range(levels)]
    if operator is None:
        adjacent = [math.sqrt(k) for k in range(1, levels)]
    else:
        adjacent = [_basis_element(operator, k, levels) for k in range(levels - 1)]
        if adjacent[0] == 0.0:
            raise ValueError("The imported drive operator does not drive the 0–1 transition.")
        adjacent = [value / adjacent[0] for value in adjacent]
    return offsets, adjacent


def _simulation_message(pairs, bad_spectra):
    reasons = []
    if pairs:
        reasons.append("operator couplings on " + ", ".join(f"{a}–{b}" for a, b in pairs))
    if bad_spectra:
        reasons.append("unsupported spectra on " + ", ".join(map(str, bad_spectra)))
    if reasons:
        return (
            f"Direct MLIR simulation cannot model {' or '.join(reasons)}. "
            "Use the native Python runner."
        )
    return ""


def _drive_scale(row):
    drive = row.get("drive")
    if drive is None:
        return 1.0
    if drive.get("kind") not in (None, "drive", "microwave"):
        raise ValueError("The imported drive type requires native Python.")
    explicit = drive.get("amplitude_scale_rad_per_ns")
    if explicit is not None:
        return explicit
    for gate in row.get("calibrations", []):
        if (
            gate.get("gate") == "x"
            and gate.get("transition", [0, 1]) == [0, 1]
            and gate.get("amplitude")
        ):
            duration, sigma = gate.get("duration_ns"), gate.get("sigma_ns")
            if any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                for v in (duration, sigma)
            ):
                raise ValueError("The imported X calibration needs positive duration and sigma.")
            area = (
                sigma
                * math.sqrt(2.0 * math.pi)
                * math.erf(duration / (2.0 * math.sqrt(2.0) * sigma))
            )
            return math.pi / (gate["amplitude"] * area)
    return 1.0


def profile_options(profile, configured):
    """Convert a captured device profile to C ABI settings and simulation limits."""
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
    target = name == "cudaq-pulse.target/1"
    active = set(configured.get("modes") or configured.get("carriers") or ())
    default_levels = 2
    if target:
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
        extent = profile_extent(ids)
        active = active or set(ids)
        spectra = _packed_spectra(profile.get("qudit_spectra", []), set(ids))
        levels = {str(index): len(row[0]) for index, row in spectra.items()}
        if "level_counts" in profile:
            counts = profile["level_counts"]
            if (
                not isinstance(counts, list)
                or len(counts) != extent
                or any(type(counts[i]) is not int or counts[i] < 2 for i in ids)
            ):
                raise ValueError("Target level counts must match the physical carrier extent.")
            levels = {str(index): counts[index] for index in ids}
        if spectra:
            for field in (
                "anharmonicity_hz",
                "drive_scale_rad_per_ns",
                "t1_ns",
                "t2_ns",
                "thermal_populations",
            ):
                defaults = [0.0] * extent if field != "drive_scale_rad_per_ns" else [1.0] * extent
                selected = profile.get(field, defaults)
                if (
                    not isinstance(selected, list)
                    or len(selected) != extent
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in selected)
                ):
                    raise ValueError(
                        f"Target {field} must contain finite values for every physical ID."
                    )
                values[field] = list(selected)
        fundamentals = profile.get("qudit_spectrum_frequencies_hz", {})
        if not isinstance(fundamentals, dict):
            raise ValueError("Target spectrum frequencies must be keyed by carrier ID.")
        if spectra:
            values["qudit_frequency_hz"] = frequencies + [0.0] * max(0, extent - len(frequencies))
            for index in ids:
                if str(index) in fundamentals:
                    f01 = fundamentals[str(index)]
                    if type(f01) not in (float, int) or not math.isfinite(f01):
                        raise ValueError("Target spectral frequencies must be finite Hz.")
                    values["qudit_frequency_hz"][index] = f01
        operator_pairs = profile.get("operator_couplings", [])
        unsupported = profile.get("unsupported_spectrum_qudits", [])
        for field in ("exchange_couplings", "static_zz"):
            if field in profile:
                values[field] = [term for term in profile[field] if set(term["carriers"]) <= active]
    else:
        qudits = profile.get("qudits")
        if not isinstance(qudits, list) or not all(isinstance(row, dict) for row in qudits):
            raise ValueError("The system profile must contain a qudits array.")
        ids = [row.get("index") for row in qudits]
        by_id = {row["index"]: row for row in qudits}
        active = active or set(ids)
        size = profile_extent(ids)
        values = {field: [0.0] * size for field in FLOAT_FIELDS}
        values["drive_scale_rad_per_ns"] = [1.0] * size
        model = profile.get("model") or {}
        levels = model.get("levels") or {}
        if not isinstance(levels, dict):
            raise ValueError("System profile level counts must be keyed by carrier ID.")
        spectral_register = any(
            row.get("energies_hz") is not None
            or (row.get("drive") or {}).get("operator") is not None
            for row in qudits
        )
        unsupported = []
        if spectral_register and (
            model.get("kind") != "transmon" or profile.get("calibration") or profile.get("drift")
        ):
            unsupported.extend(ids)
        if spectral_register and model.get("kind") == "transmon":
            default_levels = 3
        for row in qudits:
            index = row["index"]
            frequency = row.get("frequency_hz", 0.0)
            t1, t2 = row.get("t1_us") or 0.0, row.get("t2_star_us") or 0.0
            if spectral_register and (type(t1) not in (int, float) or type(t2) not in (int, float)):
                unsupported.append(index)
                t1, t2 = 0.0, 0.0
            given = {
                "drive_frequencies_hz": frequency,
                "qudit_frequency_hz": frequency,
                "readout_frequencies_hz": (row.get("readout") or {}).get("frequency_hz", frequency),
                "anharmonicity_hz": row.get("anharmonicity_hz") or 0.0,
                "t1_ns": t1 * 1_000,
                "t2_ns": t2 * 1_000,
                "thermal_populations": row.get("thermal_population") or 0.0,
            }
            scale = (row.get("drive") or {}).get("amplitude_scale_rad_per_ns")
            if spectral_register:
                try:
                    scale = _drive_scale(row)
                except ValueError:
                    unsupported.append(index)
            if scale is not None:
                given["drive_scale_rad_per_ns"] = scale
            for key, value in given.items():
                values[key][index] = value
        operator_pairs = []
        exchange = []
        for term in profile.get("couplings", []):
            carriers = term["qudits"]
            if term.get("operator") is not None:
                operator_pairs.append(carriers)
                continue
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
        levels.get(str(index), default_levels) if index in available else 0
        for index in range(extent)
    ]
    configured_levels = configured.get("level_counts") or values["level_counts"]
    packed = []
    for index in sorted(active):
        levels_here = configured_levels[index] if index < len(configured_levels) else 2
        if target:
            row_spectrum = spectra.get(index)
            if row_spectrum is None:
                continue
            if type(levels_here) is not int or not 2 <= levels_here <= len(row_spectrum[0]):
                raise ValueError(f"Carrier {index} has no spectrum for {levels_here} levels.")
        else:
            row = by_id[index]
            if (
                spectral_register
                and type(levels_here) is int
                and levels_here > 2
                and row.get("energies_hz") is None
                and row.get("anharmonicity_hz") is None
                and row.get("frequency_hz") is not None
            ):
                unsupported.append(index)
            try:
                row_spectrum = _system_spectrum(row, levels_here)
            except ValueError:
                unsupported.append(index)
                continue
        if row_spectrum is not None:
            offsets, adjacent = row_spectrum
            packed.extend(
                (index, levels_here, *offsets[:levels_here], *adjacent[: levels_here - 1])
            )
            values["anharmonicity_hz"][index] = 0.0
            if not target and row.get("energies_hz") is not None:
                values["qudit_frequency_hz"][index] = row["energies_hz"][1]

    if (
        not isinstance(operator_pairs, list)
        or any(
            not isinstance(pair, list) or len(pair) != 2 or any(type(q) is not int for q in pair)
            for pair in operator_pairs
        )
        or not isinstance(unsupported, list)
        or any(type(q) is not int for q in unsupported)
    ):
        raise ValueError("Target simulation limits must name physical carrier IDs.")
    limitation = _simulation_message(
        [pair for pair in operator_pairs if active.intersection(pair)],
        sorted(set(unsupported) & active),
    )
    if packed:
        values["qudit_spectra"] = packed
    if limitation:
        values["unsupported_simulation"] = limitation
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
