# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A drive after the loop, scheduled over an early window, sees the phase of
# every round even when lowering skips the rounds after that window.

import math
import re

import cudaq_pulse as pulse
from cudaq_pulse import _native
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.runtime import simulate as simulate_module

PI_AMP = math.pi / 20


@pulse.kernel
def reset_rounds(q, rounds: int):
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(rounds):
        drive(d, square(40, PI_AMP / 2))
        sync(d, r)
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            drive(d, square(40, PI_AMP))
        shift_phase(d.tone, 0.2)
    wait(d, 100 * pulse.ns)
    drive(d, square(40, PI_AMP / 2))


qs = pulse.quantum_system(
    name="sim",
    qudits={
        0: PhysicalQudit(
            index=0,
            frequency_hz=5e9,
            anharmonicity_hz=-2e8,
            t1_us=30.0,
            t2_star_us=0.0,
        )
    },
)

captured = []
through = simulate_module._through_measurements


def capture(module, engine, *args, **kwargs):
    captured.append((module, engine))
    return through(module, engine, *args, **kwargs)


for rounds in (6, 7, 16):
    program = reset_rounds.lower(qs.qudits[0], rounds)
    captured.clear()
    simulate_module._through_measurements = capture
    try:
        pulse.simulate(
            program, levels=2, quantum_system=qs, branches="sampled", shots_count=1
        )._process_map()
    finally:
        simulate_module._through_measurements = through
    module, engine = captured[0]
    text = module.print()
    # Move the final probe to the start, as an independent line can be scheduled.
    final = re.search(
        r"%updated_line, %updated_tone = pulse\.drive .*?start_cycles = (\d+) : i64", text
    )
    assert final
    text = text[: final.start(1)] + "0" + text[final.end(1) :]
    parsed = _native.MLIRPipeline().parse_to_module(text)
    explicit = [[0, i, 0] for i in range(rounds)]
    compact = simulate_module._DensePath(tuple(tuple(e) for e in explicit), (rounds, -1, 0))
    for entries in (explicit, compact, explicit, compact):
        attributes = simulate_module._interval_attributes(entries, 0.0, 20.0, 1)
        parsed.set_attributes(engine.base, attributes)
        printed = parsed.print()
        assert attributes.split(", qop.t_start")[0][1:] in printed
        hamiltonian = parsed.operator_program(engine.arguments)[1]
        phases = sorted(round(term[3][7], 9) for term in hamiltonian if len(term[3]) > 7)
        expected = round(-0.2 * rounds, 9)
        assert phases == [expected, expected, 0.0, 0.0], (rounds, phases)
        encoding = "dense" if isinstance(entries, simulate_module._DensePath) else "explicit"
        print(rounds, encoding, phases)

# CHECK: 6 explicit [-1.2, -1.2, 0.0, 0.0]
# CHECK-NEXT: 6 dense [-1.2, -1.2, 0.0, 0.0]
# CHECK-NEXT: 6 explicit [-1.2, -1.2, 0.0, 0.0]
# CHECK-NEXT: 6 dense [-1.2, -1.2, 0.0, 0.0]
# CHECK-NEXT: 7 explicit [-1.4, -1.4, 0.0, 0.0]
# CHECK-NEXT: 7 dense [-1.4, -1.4, 0.0, 0.0]
# CHECK-NEXT: 7 explicit [-1.4, -1.4, 0.0, 0.0]
# CHECK-NEXT: 7 dense [-1.4, -1.4, 0.0, 0.0]
# CHECK-NEXT: 16 explicit [-3.2, -3.2, 0.0, 0.0]
# CHECK-NEXT: 16 dense [-3.2, -3.2, 0.0, 0.0]
# CHECK-NEXT: 16 explicit [-3.2, -3.2, 0.0, 0.0]
# CHECK-NEXT: 16 dense [-3.2, -3.2, 0.0, 0.0]
