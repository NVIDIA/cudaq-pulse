# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The 300 random programs on a pumped pair of
# tests/test_without_coupling_lines.py, each with its policy and loop
# threshold. A line per program it compiles says whether its module holds a
# pulse.coupling_tone, a pulse.followed, an scf.for and an scf.if: ten
# programs at least of each. Replaces, from that file, the module checks of:
#   test_random_programs_with_the_tone_of_a_coupling_line

import os
import random
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does, before the tests' modules are imported.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

from tests.runtime import test_pump_tone as pump  # noqa: E402
from tests.test_without_coupling_lines import (  # noqa: E402
    POLICIES,
    PUMP_SWEEP,
    _pump_kernel,
    _pump_op,
)

FACTS = ("pulse.coupling_tone", "pulse.followed", "scf.for", "scf.if")

system = pump._system()
found = {fact: [] for fact in FACTS}
for seed in range(PUMP_SWEEP):
    # As the pytest draws them.
    rng = random.Random(77_000 + seed)
    program = tuple(_pump_op(rng, 0) for _ in range(rng.randrange(2, 7)))
    policy = rng.choice(POLICIES)
    threshold = rng.choice([0, 10**6])
    kernel = _pump_kernel(program, rng.random() < 0.5)
    try:
        lowered = pulse.compile(
            kernel, quantum_system=system, schedule=policy, unroll_threshold=threshold
        ).lower(system.qudits[0], system.qudits[1], rng.choice([0.0, 0.4]))
        # The module with the call's values: a followed change made while a
        # pump that follows it plays (seed 80) is refused when it is made.
        text = lowered.mlir()
    except (pulse.CompilationError, pulse.UnsupportedError):
        continue
    for fact in FACTS:
        found[fact].append(f"{fact}: {'yes' if fact in text else 'no'}")

for fact in FACTS:
    print(f"// CASE: {fact.replace('.', '_')}")
    print("\n".join(found[fact]))

# CHECK-LABEL:   // CASE: pulse_coupling_tone{{$}}
# CHECK-COUNT-10: {{^}}pulse.coupling_tone: yes{{$}}
# CHECK-LABEL:   // CASE: pulse_followed{{$}}
# CHECK-COUNT-10: {{^}}pulse.followed: yes{{$}}
# CHECK-LABEL:   // CASE: scf_for{{$}}
# CHECK-COUNT-10: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:   // CASE: scf_if{{$}}
# CHECK-COUNT-10: {{^}}scf.if: yes{{$}}
