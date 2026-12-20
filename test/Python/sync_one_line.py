# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# sync() of one line does nothing: the traced module, before any pass, has no
# pulse.sync, whether the line is passed alone, in a list or unpacked from a
# list of one qudit's line; a sync of each qudit's line keeps its sync for two
# qudits. The pytests are in tests/kernel/test_kernel_errors.py.

import os

import cudaq_pulse as pulse

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")
Q = pulse.quantum_system("transmon_surface17").qudits


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def alone(q):
    d = get_drive_line(q)
    drive(d, square(8, 0.1))
    sync(d)
    drive(d, square(8, 0.1))


@pulse.kernel
def in_a_list(q):
    d = get_drive_line(q)
    drive(d, square(8, 0.1))
    sync([d])
    drive(d, square(8, 0.1))


@pulse.kernel
def each(*qs):
    for q in qs:
        drive(get_drive_line(q), square(8, 0.1))
    sync(*[get_drive_line(q) for q in qs])
    for q in qs:
        drive(get_drive_line(q), square(8, 0.1))


case("alone", pulse.compile(alone, passes=()).lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: alone
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.sync
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.sync

case("in_a_list", pulse.compile(in_a_list, passes=()).lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: in_a_list
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.sync
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.sync

case("each_of_one", pulse.compile(each, passes=()).lower(Q[0]).mlir())
# CHECK-LABEL: // CASE: each_of_one
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.sync
# CHECK:       pulse.drive
# CHECK-NOT:   pulse.sync

case("each_of_two", pulse.compile(each, passes=()).lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: each_of_two
# CHECK:       pulse.sync {{%[^,]+}}, {{%[^ ]+}} :
print("// END")
# CHECK:       // END
