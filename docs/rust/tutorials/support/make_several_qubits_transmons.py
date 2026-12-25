# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the Python simulation inputs and results for the transmon tutorial tab."""

import contextlib
import io
import json
import runpy
from pathlib import Path

from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "docs/tutorials/scripts/several_qubits-transmons.py"
GOLDEN = ROOT / "docs/rust/targets/several_qubits_transmons.json"


def fixture():
    with contextlib.redirect_stdout(io.StringIO()):
        tutorial = runpy.run_path(str(SOURCE))
    system = tutorial["system"]
    description = system._description
    pulse = tutorial["pulse"]
    data = tutorial["data"]
    neighbour = tutorial["x2"]

    def physics(modes):
        qudits = {index: description.qudits[index] for index in modes}
        frequencies = layout_frequencies(description, modes)
        anharmonicities = layout_anharmonicities(description, modes, (3,) * len(modes))

        def per_carrier(value):
            return [value(qudits[i]) if i in qudits else 0.0 for i in range(max(modes) + 1)]

        return {
            "frame_hz": per_carrier(lambda q: frequencies.get(q.index, q._frame_hz)),
            "anharmonicity_hz": per_carrier(
                lambda q: anharmonicities.get(q.index, q.anharmonicity_hz)
            ),
            "t1_ns": per_carrier(lambda q: 1000.0 * q.t1_us),
            "t2_ns": per_carrier(lambda q: 1000.0 * q.t2_star_us),
            "thermal": per_carrier(lambda q: q.thermal_population),
        }

    result = pulse.simulate(tutorial["flip_all"], data)
    return {
        "register": physics(tuple(qudit.index for qudit in data)),
        "pair": physics((data[0].index, neighbour.index)),
        "register_excited": [float(result.level_populations(qudit)[1]) for qudit in data],
        "coupling_hz": tutorial["coupling"].strength_hz,
        "idle_zz_hz": tutorial["idle_zz_hz"],
        "ramsey_excited": [
            float(
                pulse.simulate(
                    tutorial["ramsey_next_to"], data[0], neighbour, excite, 10_000.0
                ).level_populations(data[0])[1]
            )
            for excite in (0, 1)
        ],
    }


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
