# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the internal compile target consumed by the Rust frontend."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from . import _clocks
from ._calibration_definitions import SYSTEM_FORMAT as SYSTEM_WITH_DEFINITIONS
from ._errors import InvalidTypeError, NotFoundError, PulseError, UnsupportedError
from ._system import BACKEND_SYSTEM_FORMAT, SYSTEM_FORMAT, Controller, _label, _model_operator
from .compiler import (
    CompileOptions,
    _control_controller_facts,
    _control_line_facts,
    _control_link_facts,
    _control_program_limit_facts,
    _dispatch_tables,
    _line_delays,
)
from .controller import _samples_per_own_cycle
from .kernel._coupling import line_grid as _coupling_grid
from .kernel._coupling import own_grid as _coupling_own_grid
from .kernel.packed_ir_builder import PackedIRBuilder
from .quantum_systems.base import (
    _PLAIN_JACOBI_LIMIT,
    _QUDIT_GATES,
    DragPulse,
    ReadoutPulse,
    VirtualZ,
    _group_of,
)

if TYPE_CHECKING:
    from ._device import QuantumSystem
    from ._system import ControlSystem, DriveLine, ReadoutLine
    from .compiler import _MachineModel

FORMAT = "cudaq-pulse.target/1"
WRITTEN_BY = "cudaq-pulse target/1"


def canonical_bytes(target: Mapping[str, Any]) -> bytes:
    """Encode the target using the shared Python/Rust canonical JSON form."""
    return json.dumps(
        target, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def _system_format(system: QuantumSystem) -> str:
    # Match the system's own writer without trying to serialize its model or
    # any backend callbacks.
    control = system.control_system
    if control is not None and any(
        c.backend is not None and not isinstance(c.backend, str) for c in control.controllers
    ):
        return BACKEND_SYSTEM_FORMAT
    return SYSTEM_WITH_DEFINITIONS if system.mlir_definitions else SYSTEM_FORMAT


def _lapack_carriers(system: QuantumSystem, carriers: Sequence[int]) -> set[int]:
    """Carriers whose dressed 0–1 frequency uses the large-group solver."""
    if system._dressed is None:
        return set()
    checked: set[int] = set()
    lapack: set[int] = set()
    for qudit in carriers:
        if qudit in checked:
            continue
        group = _group_of(system._description, qudit, hops=None)
        checked.update(group)
        if len(group) > _PLAIN_JACOBI_LIMIT:
            lapack.update(group)
    return lapack


def _frequency_data(system: QuantumSystem) -> dict[str, Any]:
    carriers = sorted(system.frequencies)
    count, qudit_hz, readout_hz = system._frequency_tables(max(carriers, default=-1) + 1)
    lapack = _lapack_carriers(system, carriers)
    readout_lapack = {
        q
        for q in lapack
        if (readout := system._description.qudits[q].readout) is None
        or readout.frequency_hz is None
    }
    rows: list[dict[str, Any]] = []
    derived_tones: list[dict[str, Any]] = []
    depleted = {q: system._description.qudits[q].depletion_ns for q in carriers}
    for qudit in carriers:
        for is_readout in (False, True):
            default, frequencies = system._line_tones(qudit, is_readout)
            tones = []
            for transition in sorted(frequencies):
                frequency = float(frequencies[transition])
                low, high = transition
                derived = (
                    qudit in readout_lapack
                    if is_readout
                    else (qudit in lapack or (system._dressed is not None and max(low, high) > 1))
                )
                tone = {"transition": list(transition), "frequency_hz": frequency}
                if derived:
                    derived_tones.append({"qudit": qudit, "is_readout": is_readout, **tone})
                    tone = {**tone, "frequency_hz": None}
                tones.append(tone)
            rows.append(
                {
                    "qudit": qudit,
                    "is_readout": is_readout,
                    "default_transition": list(default),
                    "tones": tones,
                }
            )
    return {
        "carrier_count": count,
        "carrier_ids": carriers,
        "qudit_frequencies_hz": [
            None if q in lapack else frequency for q, frequency in enumerate(qudit_hz or ())
        ],
        "readout_frequencies_hz": [
            None if q in readout_lapack else frequency
            for q, frequency in enumerate(readout_hz or ())
        ],
        **(
            {"readout_depletion_ns": [depleted.get(q, 0.0) for q in range(len(qudit_hz or ()))]}
            if any(depleted.values())
            else {}
        ),
        "line_tones": rows,
        "own_carrier": bool(system._description._own_carrier),
        "derived_numeric": {
            "qudit_frequencies_hz": [
                {"qudit": q, "frequency_hz": qudit_hz[q]} for q in sorted(lapack)
            ],
            "readout_frequencies_hz": [
                {"qudit": q, "frequency_hz": readout_hz[q]} for q in sorted(readout_lapack)
            ],
            "line_tones": derived_tones,
        },
    }


def _spectral_data(system: QuantumSystem) -> dict[str, Any]:
    """Optional CPU spectrum settings alongside the compile target."""
    from .quantum_systems.models import TransmonModel

    data: dict[str, Any] = {}
    model = system.model
    operators = [
        list(c.qudits)
        for c in system.couplings
        if c.operator is not None and not _model_operator(model, c)
    ]
    if operators:
        data["operator_couplings"] = operators
    spectral = [
        (index, qudit, getattr(qudit.drive, "operator", None))
        for index, qudit in sorted(system.physical_qudits.items())
        if qudit.energies_hz is not None or getattr(qudit.drive, "operator", None) is not None
    ]
    if not spectral:
        return data
    if not isinstance(model, TransmonModel):
        data["unsupported_spectrum_qudits"] = [index for index, _, _ in spectral]
        return data

    from .quantum_systems._spectrum import neighbour_elements

    qudits = system.physical_qudits
    size = max(qudits) + 1
    packed: list[int | float] = []
    fundamentals = {str(i): q._frame_hz for i, q in qudits.items()}
    unsupported = set()
    fields = {
        name: [0.0] * size for name in ("t1_ns", "t2_ns", "thermal_populations", "anharmonicity_hz")
    }
    fields["drive_scale_rad_per_ns"] = [1.0] * size
    level_counts = [0] * size
    for index, qudit in qudits.items():
        level_counts[index] = model.levels_of(index)
        fields["thermal_populations"][index] = qudit.thermal_population
        fields["anharmonicity_hz"][index] = qudit.anharmonicity_hz or 0.0
        t1, t2 = qudit.t1_us, qudit.t2_star_us
        if isinstance(t1, Mapping) or isinstance(t2, Mapping) or system._drift:
            unsupported.add(index)
        else:
            fields["t1_ns"][index], fields["t2_ns"][index] = t1 * 1e3, t2 * 1e3
        try:
            fields["drive_scale_rad_per_ns"][index] = system.drive_amplitude_scale(index)
        except PulseError:
            unsupported.add(index)
    for index, qudit, operator in spectral:
        levels = model.levels_of(index)
        try:
            energies = model.energies_hz(qudit, levels)
            adjacent = (
                neighbour_elements(operator, levels)
                if operator is not None
                else [math.sqrt(level) for level in range(1, levels)]
            )
        except PulseError:
            # A target remains useful to compilers even when a CPU runtime
            # cannot simulate its stored truncation or drive operator.
            unsupported.add(index)
            continue
        f01 = energies[1] - energies[0]
        offsets = [
            float(energy - energies[0] - level * f01) for level, energy in enumerate(energies)
        ]
        packed.extend((index, levels, *offsets, *adjacent))
        fundamentals[str(index)] = float(f01)
        fields["anharmonicity_hz"][index] = 0.0
    if packed:
        data.update(fields)
        data.update(
            level_counts=level_counts,
            qudit_spectra=packed,
            qudit_spectrum_frequencies_hz=fundamentals,
        )
        if system.residual_zz:
            data["static_zz"] = [
                {
                    "carriers": list(entry.qudits),
                    "rate_hz": entry.rate_hz,
                    **({"levels": list(entry.levels)} if entry.levels is not None else {}),
                }
                for entry in system.residual_zz
            ]
        plain = [c for c in system.couplings if c.operator is None]
        if plain:
            data["exchange_couplings"] = [
                {"carriers": list(c.qudits), "strength_hz": c.strength_hz} for c in plain
            ]
    if unsupported:
        data["unsupported_spectrum_qudits"] = sorted(unsupported)
    return data


def _link_data(machine: _MachineModel, control: ControlSystem | None) -> list[dict[str, Any]]:
    dispatch = _dispatch_tables(machine)
    result = []
    # A processor can also fix keys on a numeric link with default costs.
    link_ids = {machine.link_id(link) for link in machine.links}
    for link_id in sorted(link_ids | dispatch.keys()):
        link = machine.link(link_id)
        reached = None
        if control is not None and link.controllers is not None:
            reached = [control._index(c) for c in link.controllers]
        integer_costs = {
            name: cost
            for name in ("fixed_ns", "bytes_per_ns", "feedback_ns")
            if type(cost := getattr(link, name)) is int
        }
        result.append(
            {
                "id": link_id,
                "name": machine.link_name(link_id),
                "controllers": reached,
                "fixed_ns": float(link.fixed_ns),
                "bytes_per_ns": float(link.bytes_per_ns),
                "feedback_ns": float(link.feedback_ns),
                "slots": link.slots,
                "slot_bytes": link.slot_bytes,
                "per_controller": link.per_controller,
                "dispatch_keys": {
                    name: {"key": key, "source": source}
                    for name, (key, source) in dispatch.get(link_id, {}).items()
                },
                **({"export_integer_costs": integer_costs} if integer_costs else {}),
            }
        )
    return result


def _gate_calibrations(system: QuantumSystem, carriers: Sequence[int]) -> list[dict[str, Any]]:
    """The resolved line pulses, including gates derived from a published X."""
    rows = []
    for index in carriers:
        physical = system.physical_qudits[index]
        transitions = {(0, 1)}
        transitions.update(key[1] for key in physical._calibrations if isinstance(key, tuple))
        for gate in sorted(_QUDIT_GATES):
            for transition in sorted(transitions):
                try:
                    pulse = system._line_calibration(index, gate == "readout", gate, transition)
                except NotFoundError:
                    continue
                if isinstance(pulse, DragPulse):
                    phase = float(pulse.phase_rad)
                    amplitude = pulse.amplitude
                    assert amplitude is not None, "resolved DRAG calibration needs an amplitude"
                    data = {
                        "shape": "drag",
                        "duration_ns": float(pulse.duration_ns),
                        "sigma_ns": float(pulse.sigma_ns),
                        "amplitude": float(amplitude),
                        "beta_ns": float(pulse.beta_ns),
                        "phase_rad": phase,
                        "phase_rotation": [math.cos(phase), math.sin(phase)] if phase else None,
                    }
                elif isinstance(pulse, ReadoutPulse):
                    fields = ("duration_ns", "amplitude", "sigma_ns", "integration_ns")
                    data = {"shape": "readout"}
                    for field in fields:
                        value = getattr(pulse, field)
                        data[field] = None if value is None else float(value)
                elif isinstance(pulse, VirtualZ):
                    data = {"shape": "virtual_z", "phase_rad": float(pulse.phase_rad)}
                else:
                    raise UnsupportedError(
                        f"a compile target cannot describe {type(pulse).__name__}"
                    )
                rows.append(
                    {"qudit": index, "gate": gate, "transition": list(transition), "pulse": data}
                )
    return rows


def _controller_data(
    index: int,
    controller: Controller,
    clocks: _clocks.ClockPlan | None,
    program_ghz: float,
) -> dict[str, Any]:
    clock = None if clocks is None else clocks.controllers[index]
    limits = controller._as_limits()
    limits.pop("backend", None)
    persistent = limits.pop("persistent_frames", False)
    limits["waveform_memory"] = str(controller.waveform_memory)
    # Keep compile-facing line details where the basic limits omit them.
    drive_lines = cast("Sequence[DriveLine]", controller.drive_lines)
    readout_lines = cast("Sequence[ReadoutLine]", controller.readout_lines)
    limits["drive_lines"] = [line._data() for line in drive_lines]
    limits["readout_lines"] = [line._data() for line in readout_lines]
    limits["max_line_instructions"] = dict(controller.max_line_instructions)
    limits["max_condition_readouts"] = controller.max_condition_readouts
    limits["max_slew_per_ns"] = controller.max_slew_per_ns
    limits["max_frequency_offset_hz"] = controller.max_frequency_offset_hz
    if controller._analog:
        from ._line_limits import file_data

        file_data(controller, limits)

    duration = controller.max_program_duration
    return {
        "index": index,
        "name": _label(index, controller),
        "grid_cycles": 1 if clock is None else clock.grid,
        "clock_ratio": [1, 1] if clock is None else list(clock.ratio.as_integer_ratio()),
        "sample_rate": list(_clocks.sample_rate(controller, program_ghz) or (1, 1)),
        "samples_per_controller_cycle": list(_samples_per_own_cycle(controller, program_ghz)),
        "min_spacing_cycles": controller.instruction_cycles + controller.min_idle_cycles,
        "max_program_duration_cycles": (
            None if duration is None else max(1, math.floor(duration * program_ghz + 1e-9))
        ),
        "persistent_tone_state": persistent,
        "limits": limits,
    }


def _implicit_coupling_lines(system: QuantumSystem) -> list[dict[str, Any]]:
    from ._coupling_lines import reach_problem

    description = system._description
    candidates: set[tuple[int, ...]] = {(qudit,) for qudit in description.qudits}
    candidates.update(tuple(sorted(coupling.qudits)) for coupling in description.couplings)
    return [
        {
            "controller": None,
            "qudits": list(reached),
            "grid_cycles": 0,
            "sample_rate": [1, 1],
            "limits": {},
        }
        for reached in sorted(candidates)
        if reach_problem(reached, description) is None
    ]


def _line_definitions(
    controllers: Sequence[Controller],
    clocks: _clocks.ClockPlan | None,
    program_ghz: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from ._move_lines import MoveLine

    coupling = []
    moves: list[dict[str, Any]] = []
    for index, controller in enumerate(controllers):
        clock = None if clocks is None else clocks.controllers[index]
        sample_rate = _clocks.sample_rate(controller, program_ghz) or (1, 1)
        for line in controller.coupling_lines:
            if line.delay_ns:
                raise UnsupportedError("cudaq-pulse.target/1 cannot describe coupling line delays")
            own_rate = line.sample_rate_ghz
            coupling.append(
                {
                    "controller": index,
                    "qudits": list(line.qudits),
                    "grid_cycles": (
                        _coupling_grid(line, controller, clock, program_ghz)
                        if _coupling_own_grid(line)
                        else 0
                    ),
                    "sample_rate": list(
                        sample_rate if own_rate is None else _clocks.made_for(own_rate, program_ghz)
                    ),
                    "limits": dict(line._stated()),
                }
            )
        for move in controller.move_lines:
            moves.append(
                {
                    "index": len(moves),
                    "name": move.name,
                    "controller": index,
                    "requires_python_rules": type(move) is not MoveLine,
                }
            )
    return coupling, moves


def export(
    quantum_system: QuantumSystem,
    control_system: ControlSystem | Controller | None = None,
) -> dict[str, Any]:
    """Return the data compilation reads from a quantum and control system."""
    from ._device import QuantumSystem
    from .quantum_systems.neutral_atom import NeutralAtomModel

    if not isinstance(quantum_system, QuantumSystem):
        raise InvalidTypeError(
            f"target export needs a pulse.QuantumSystem, got {type(quantum_system).__name__}"
        )
    selected = quantum_system.control_system if control_system is None else control_system
    options = CompileOptions.make(control_system=selected)
    machine = options.machine

    clock = float(quantum_system.clock_ghz)
    builder = PackedIRBuilder(clock_ghz=clock)
    builder.machine = machine
    clocks = None if machine._plain else machine._clocked_builder(builder, quantum_system)
    grid = builder.line_grid
    rates = builder.sample_rate_of
    controllers = (
        (selected,)
        if isinstance(selected, Controller)
        else ()
        if selected is None
        else selected.controllers
    )
    control = selected if not isinstance(selected, Controller) else None
    owners = {} if control is None else control._line_owners
    coupling, moves = _line_definitions(controllers, clocks, clock)
    if selected is None:
        coupling = _implicit_coupling_lines(quantum_system)
    schedule = options.schedule_args()
    latency = machine.readout_latency_cycles
    if clocks is not None and clocks.readout_latency_cycles is not None:
        latency = clocks.readout_latency_cycles
    frequencies = _frequency_data(quantum_system)
    links = _link_data(machine, control)
    shifts, fine_delays = (
        _line_delays(machine, quantum_system, clocks) if machine._line_delays else ({}, None)
    )
    native_control = {
        "lines": _control_line_facts(machine, shifts, fine_delays, include_drive_fine=True),
        "controllers": _control_controller_facts(machine, clocks, clock),
        "program_limits": _control_program_limit_facts(machine),
        "links": _control_link_facts(machine, [link["id"] for link in links], clock),
    }
    return {
        "format": FORMAT,
        "written_by": WRITTEN_BY,
        "system_format": _system_format(quantum_system),
        **(
            {"simulation_model": "neutral_atom"}
            if isinstance(quantum_system.model, NeutralAtomModel)
            else {}
        ),
        "clock_ghz": clock,
        "clock_ratio": list(clock.as_integer_ratio()),
        "layout": list(quantum_system.layout),
        "sites": [list(position) for position in quantum_system._description.sites],
        "zones": {
            name: sorted(indices) for name, indices in quantum_system._description.zones.items()
        },
        **frequencies,
        **_spectral_data(quantum_system),
        "line_grids": [
            {
                "role": role,
                "qudit": qudit,
                "grid_cycles": 1 if grid is None else grid(role, qudit),
                "sample_rate": list(
                    (builder.sample_rate if rates is None else rates(role, qudit)) or (1, 1)
                ),
            }
            for role in ("drive", "readout")
            for qudit in frequencies["carrier_ids"]
        ],
        "control_system": {
            "drive_lanes": schedule[1],
            "readout_lanes": schedule[2],
            "max_concurrent_drives": machine.max_concurrent_drives,
            "max_concurrent_readouts": machine.max_concurrent_readouts,
            "readout_latency_cycles": latency,
            "line_switch_penalty_cycles": schedule[4],
            "reference_clock_ghz": machine.reference_clock_ghz,
            "controllers": [
                _controller_data(i, c, clocks, clock) for i, c in enumerate(controllers)
            ],
            "line_owners": [
                {"role": role, "qudit": qudit, "controller": index}
                for (role, qudit), index in sorted(owners.items())
            ],
            "links": links,
            **({"native": native_control} if any(native_control.values()) else {}),
        },
        "calibration_definitions": dict(quantum_system.mlir_definitions),
        "gate_calibrations": _gate_calibrations(quantum_system, frequencies["carrier_ids"]),
        "coupling_lines": coupling,
        "move_lines": moves,
    }


def main(argv: Sequence[str] | None = None) -> int:
    from pathlib import Path

    from ._device import QuantumSystem, quantum_system

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", metavar="NAME[:ARGS]", help="registered name or a system file")
    args = parser.parse_args(argv)
    try:
        path = Path(args.system)
        system = QuantumSystem.load(path) if path.is_file() else quantum_system(args.system)
        payload = canonical_bytes(export(system))
    except (OSError, PulseError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    sys.stdout.buffer.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
