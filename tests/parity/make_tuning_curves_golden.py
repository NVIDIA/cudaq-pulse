# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python interpolation and phased exchange for the Rust tuning tests."""

import json
from pathlib import Path

from cudaq_pulse.quantum_systems.tuning import ExchangeControl, Table


def capture():
    amplitudes = [-1.0, 0.0, 0.5, 1.0]
    samples = [-2e6, 0.25, 2e6, 6e6]
    source = "room 'A'"
    unit = "volt"
    table = Table(amplitudes, samples, source=source)
    exchange = ExchangeControl(unit=unit, amplitudes=amplitudes, exchange_hz=samples, source=source)
    real = [
        [x, table(x), exchange.at(x).exchanges_hz[((0, 1), (1, 0))]]
        for x in [-1.0, -0.25, 0.0, 0.2, 0.5, 0.75, 1.0]
    ]
    phased = []
    for z in [0.3 + 0.4j, -0.25 + 0j, 0.8 - 0.6j, 0.6 + 0.8j]:
        value = exchange.at(z).exchange_hz
        assert table(z) == value
        phased.append([z.real, z.imag, value.real, value.imag])
    return {
        "amplitudes": amplitudes,
        "samples": samples,
        "source": source,
        "unit": unit,
        "display": [repr(table), repr(exchange)],
        "without_source": [
            repr(table.replace(source="")),
            repr(exchange.replace(source="")),
        ],
        "real": real,
        "phased": phased,
    }


if __name__ == "__main__":
    Path(__file__).with_name("tuning_curves.json").write_text(
        json.dumps(capture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
