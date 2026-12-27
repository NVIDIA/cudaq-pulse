# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate seeded inline-system parity cases from the Python reference."""

import argparse
import json
from pathlib import Path

from cudaq_pulse import QuantumSystem
from cudaq_pulse._target import canonical_bytes, export
from hypothesis import given, seed, settings
from hypothesis import strategies as st

from .make_system_goldens import SYSTEMS, system_data


@st.composite
def inline_systems(draw):
    names = ("area-and-controls", "generic", "lattice-4-linear", "lattice-6-ring", "oscillator")
    source = json.loads((SYSTEMS / f"{draw(st.sampled_from(names))}.json").read_bytes())
    source.pop("written_by", None)
    for qudit in source["qudits"]:
        qudit["frequency_hz"] = float(
            qudit["frequency_hz"] + draw(st.integers(-5_000_000, 5_000_000))
        )
    for coupling in source.get("couplings", []):
        coupling["strength_hz"] = float(draw(st.integers(0, 15_000_000)))
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, default=80)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = []

    @seed(args.seed)
    @settings(max_examples=args.cases, deadline=None, database=None)
    @given(inline_systems())
    def generate(source):
        system = QuantumSystem.from_dict(source)
        records.append(
            {
                "input": json.dumps(source, ensure_ascii=True),
                "target": export(system),
                "system": system_data(system, source),
            }
        )

    generate()
    args.output.write_bytes(canonical_bytes(records))


if __name__ == "__main__":
    main()
