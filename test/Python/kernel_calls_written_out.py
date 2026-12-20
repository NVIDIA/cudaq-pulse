# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# Kernels that call a system's calibration definitions by name (the kernels
# of tests/test_kernel_calls.py), their calls written out: the stamp of the
# schedule that placed them, which the module keeps only while it is the
# module that schedule placed, and a kernel whose own schedule block calls a
# definition, with no call left in its program. Replaces, from that file,
# the module checks of:
#   test_a_pickle_states_the_schedule_of_its_calls_only_while_it_holds
#   test_a_schedule_block_that_calls_a_definition_is_placed_whole

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402
from tests.test_calibration_definitions import MR, MZ, X  # noqa: E402
from tests.test_kernel_calls import GAP, MIX, RZ, WIDE, gap_mix, x_block_alone  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

lengths = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": X, "mz": MZ, "mr": MR, "gap": GAP, "mix": MIX, "rz": RZ, "wide": WIDE}
)
STAMP = "pulse.written-calls="


def stamps(module) -> int:
    return sum(record.startswith(STAMP) for record in module.serialize()[3])


# The schedule a module of written-out calls was placed by is written with
# it while the module is the one that schedule placed: a pass on the module
# drops it.
module = pulse.compile(gap_mix).lower(lengths.qudits[2], lengths.qudits[10])._module
print("// CASE: the stamp of the schedule of written-out calls")
print(f"while placed: {stamps(module)}")
module.run_passes(["pulse-classical-check"])
print(f"after a pass: {stamps(module)}")
# CHECK-LABEL: // CASE: the stamp of the schedule of written-out calls
# CHECK-NEXT:  while placed: 1
# CHECK-NEXT:  after a pass: 0

# A kernel with its own schedule that only calls a definition: its program
# holds the call written out, and no call.
for policy in ("asap", "alap"):
    print(f"// CASE: a schedule block alone policy={policy}")
    print(pulse.compile(x_block_alone, schedule=policy).lower(lengths.qudits[2]).mlir())
    print("// END")
# CHECK-LABEL: // CASE: a schedule block alone policy=asap
# CHECK-NOT:   pulse.call
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.call
# CHECK:       // END
# CHECK-LABEL: // CASE: a schedule block alone policy=alap
# CHECK-NOT:   pulse.call
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.call
# CHECK:       // END
