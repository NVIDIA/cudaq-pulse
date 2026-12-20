# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The parts quantum systems are built from: qudits, couplings, decoherence,
calibrations and simulation models.

The shipped quantum systems are functions in ``cudaq_pulse.systems``
(``pulse.systems.transmon_surface17()``, ``pulse.systems.cat_chain(3)``, ...),
and names ``pulse.quantum_system`` takes (``"cat_chain:3"``).
"""

from typing import TYPE_CHECKING

from .._errors import _hide

# Loaded with the package, as before the shipped systems moved to
# cudaq_pulse.systems: the first transmon system built does not pay for it.
from . import transmon  # noqa: F401
from .base import (
    Amplifier,
    Coupling,
    DispersiveReadout,
    DragPulse,
    Drive,
    FluxCZ,
    MicrowaveDrive,
    Offset,
    PhysicalQudit,
    Readout,
    ReadoutCrosstalk,
    ReadoutPulse,
    ResidualZZ,
    VirtualZ,
)
from .calibration import Calibration
from .models import OscillatorModel, SimulationModel, TransmonModel

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = [
    "PhysicalQudit",
    "Offset",
    "Readout",
    "DispersiveReadout",
    "Amplifier",
    "Drive",
    "MicrowaveDrive",
    "Coupling",
    "ReadoutCrosstalk",
    "ResidualZZ",
    "DragPulse",
    "VirtualZ",
    "ReadoutPulse",
    "FluxCZ",
    "SimulationModel",
    "OscillatorModel",
    "TransmonModel",
    "Calibration",
]

# The shipped quantum systems and their registry are in cudaq_pulse.systems; a
# name looked up here says so. Called only for a name the module does not
# have, so it costs nothing on import or on any name it has. Type checkers do
# not see it, so that they report such a name as missing.
if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        moved = {
            "transmon_surface17": "pulse.systems.transmon_surface17() or "
            'pulse.quantum_system("transmon_surface17")',
            "transmon_lattice": "pulse.systems.transmon_lattice(N) or "
            'pulse.quantum_system("transmon_lattice:N")',
            "available_quantum_systems": "pulse.systems.available_quantum_systems()",
            "register_quantum_system": "pulse.systems.register_quantum_system(name, factory)",
            "UnknownQuantumSystemError": "pulse.systems.UnknownQuantumSystemError",
        }.get(name)
        if moved is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}: it holds the parts quantum "
            f"systems are built from; use {moved}"
        )
