# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The experimental format /2 writer used by the equivalence suite."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _clocks
from ._errors import InvalidValueError, UnsupportedError
from .classical.wire import _export as emulation
from .controller import (
    _check_at_export,
    _check_sample_rate,
    _check_scheduled,
    _computes_at_run_time,
    _controller_index,
    _native_frequencies,
    _on_timesteps,
    _refuse_unknown_tones,
    _structured_controller,
    _structured_symbols,
    _symbol_plan,
    _symbols,
    _tied,
)

if TYPE_CHECKING:
    from .compiler import ScheduledKernel


def export(
    lowered: ScheduledKernel,
    sample_rate_ghz: float | None = None,
    controller: int | None = None,
) -> dict[str, Any]:
    """Write a format /2 program through the native rolled controller walk."""
    _check_scheduled(lowered)
    if sample_rate_ghz is not None:
        _check_sample_rate(sample_rate_ghz)
    if lowered._module.holds_probes():
        raise UnsupportedError(
            "this program measures with pulse.probe and pulse.acquire, whose "
            "acquisition windows the controller export does not carry; a "
            "backend reads such a program through the walk (the program tree "
            "and Program.detail)"
        )
    machine = lowered.options.machine
    limits = machine.controller
    system = machine._system
    if system is not None and len(system.controllers) > 1:
        raise UnsupportedError(
            "format /2 is written for one controller; export version 1 for a control "
            "system of several"
        )
    if controller is not None:
        _controller_index(controller, 1)
    generic = lowered._generic
    clocks = (generic or lowered).clocks
    on_program_clock = clocks is None or (
        clocks.owners is None and clocks.controllers[0].ratio == 1
    )
    if not on_program_clock or (generic or lowered).fine_delays is not None:
        raise UnsupportedError(
            "format /2 is written for a controller on the program clock, without line "
            "delays; export version 1 for this machine"
        )
    if lowered.parameters:
        raise InvalidValueError(
            "the module has float parameters "
            f"({', '.join(lowered.parameters)}); give their values first, as in "
            "program.bind([0.5]), or lower the kernel with them"
        )
    role = lowered._role
    if role is not None and lowered._unbound():
        raise InvalidValueError("the module has runtime qudits; lower it with handles first")

    if limits is not None:
        _check_at_export(lowered, limits, clocks, None)
    own = None if clocks is None else clocks.controllers[0]
    clock = lowered.quantum_system.clock_ghz if own is None else own.clock_ghz
    own_rate = None if limits is None else limits.sample_rate_ghz
    rate = clock if own_rate is None else own_rate
    ratio = None
    if sample_rate_ghz is not None:
        if own_rate is not None and sample_rate_ghz != own_rate:
            raise InvalidValueError(
                f"sample_rate_ghz={sample_rate_ghz}; the controller samples at {own_rate} GHz"
            )
        ratio = _clocks.made_for(sample_rate_ghz, clock)
        rate = sample_rate_ghz
    base = emulation(lowered, False)
    metadata = {"quantum_system": lowered.quantum_system.name, "clock_ghz": clock}
    if clocks is not None:
        metadata.update(_clocks.clock_keys(clocks, clocks.controllers[0]))
    metadata.update(
        sample_rate_ghz=rate,
        schedule=lowered.options.schedule,
        qudits=list(lowered.qudits),
        segments=base["segments"],
        calls=base["calls"],
        links=base["links"],
        manifest=base["manifest"],
        controller=None if limits is None else _structured_controller(limits),
    )
    if generic is not None and generic.parameters:
        with lowered._lock:
            roles = generic._module.parameter_roles()
        metadata["parameters"] = {
            name: {"value": value, "reaches": reaches}
            for name, value, reaches in zip(
                generic.parameters, lowered.arguments, roles, strict=True
            )
        }
    module = lowered._concrete()
    tied = _tied(lowered)
    with lowered._lock:
        exported, slots, unknown = module.controller_export_v2(
            lowered.classical != (), metadata, ratio, role is not None, tied
        )
    program: dict[str, Any] = exported
    program["sample_rate_ghz"] = rate

    if own is not None and own.grid > 1 and _computes_at_run_time(lowered):
        _on_timesteps(own, program["lines"], program["events"])
    if role is not None:
        program["program_id"] = role.program_id
        program["symbols"] = _symbols(lowered, _symbol_plan(role, slots, program["lines"]))
        _structured_symbols(lowered, role, program["events"], slots)
        program["programs"] = program.pop("programs")
        program["bindings"] = program.pop("bindings")
    if system is not None:
        if system.controllers and unknown:
            bare = getattr(system._machine, "_bare", False)
            _refuse_unknown_tones(lowered, unknown, system.controllers[0], bare)
        if system._shares:
            program = system._shares.structured(program, system, lowered)
    elif limits is not None and unknown:
        _refuse_unknown_tones(lowered, unknown, limits, True)
    if role is None or role.slots == 0:
        _native_frequencies(program, lowered.quantum_system)
    return program
