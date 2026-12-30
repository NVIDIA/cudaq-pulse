# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import a Chip from Its Layout: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/transmons/tutorials/import_quantum_metal.html

Generated from docs/targets/transmons/tutorials/import_quantum_metal.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What a layout tool has to offer
import numpy as np

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import DispersiveReadout


class Table:
    """Levels and the matrix of one operator, as a circuit model gives them."""

    def __init__(self, energies, operator):
        self._energies, self._operator = np.asarray(energies), np.asarray(operator)

    def eigenvals(self, evals_count):
        return self._energies[:evals_count]

    def matrixelement_table(self, operator, evals_count):
        return self._operator[:evals_count, :evals_count]


class Term:
    def __init__(self, g, first, second):
        self.g_strength, self.operator_list = g, [first, second]


class Space:
    def __init__(self, subsystems, terms):
        self.subsystem_list, self.interaction_list = subsystems, terms


class LumpedModel:
    def add_interaction(self):
        transmon = Table(
            [0.0, 4.8738, 9.5186],
            [[0.0, 1.1544, 0.0], [1.1544, 0.0, 1.5946], [0.0, 1.5946, 0.0]],
        )
        a = np.diag(np.sqrt([1.0, 2.0]), 1)
        resonator = Table([0.0, 7.0, 14.0], a + a.T)
        return Space(
            [transmon, resonator], [Term(0.06, (0, "n_operator"), (1, "n_operator"))]
        )


system = pulse.QuantumSystem.from_spectrum(
    LumpedModel(), name="one", t1_us=80.0, t2_star_us=60.0
)
q = system.physical_qudits[0]
print(sorted(system.physical_qudits))  # [0]
print(f"{q.frequency_hz / 1e9:.4f} GHz")  # 4.8712 GHz
assert isinstance(q.readout, DispersiveReadout)
assert q.readout.dispersive_shift_hz is not None
print(f"{q.readout.dispersive_shift_hz / 1e6:.3f} MHz")  # -0.299 MHz


# %% Hand off a circuit file
from cudaq_pulse.quantum_systems.circuit import load_circuit, save_circuit

handoff = {
    "format": "cudaq-pulse.circuit/1",
    "name": "layout-handoff",
    "kind": "bare",
    "provenance": {"source": "synthetic capacitance example"},
    "bare": {
        "reference_ground": "ground",
        "terminals": ["q0", "r0"],
        "capacitance_f": [[80e-15, -2e-15], [-2e-15, 160e-15]],
        "inductance_h": [[10e-9, 0.0], [0.0, 3e-9]],
        "branches": [
            {"id": "Q0", "kind": "josephson", "terminals": ["q0", "ground"], "role": "qudit",
             "t1_us": 80.0, "t2_star_us": 60.0},
            {"id": "R0", "kind": "linear", "terminals": ["r0", "ground"], "role": "readout", "reads": "Q0"},
        ],
    },
}
save_circuit(handoff, "layout.circuit.json")
imported = load_circuit("layout.circuit.json")
assert imported.physical_qudits[0].readout is not None
print(f"Physical IDs: {list(imported.physical_qudits)}")

# Prints:
#   Physical IDs: [0]
