# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A pulse.sync of one line read into the compiler does nothing: written in
# the custom or the generic form, as text or as bytecode (which
# cudaq-pulse-opt writes with the sync kept), a loaded program schedules and
# exports as the one without it, and parse_to_module gives a module without
# it; so does one after a mention of a sync of two lines, which the scan for
# it passes over. tests/test_load_schedule.py loads the same from a traced kernel.

import os
import subprocess
import tempfile

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")
Q = pulse.quantum_system("transmon_surface17").qudits

DT = "!pulse.drive_line, !pulse.tone"
DRIVE = f"!pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}"


def module(sync: str) -> str:
    """Two drives on one line, *sync* (which defines %one from %d1) between."""
    return f"""module {{
  func.func @main(%q: !pulse.qudit) {{
    %n = arith.constant 8 : i64
    %a = arith.constant 0.1 : f64
    %b = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %w = pulse.square %n, %a, %zero : i64, f64, f64 -> !pulse.waveform
    %v = pulse.square %n, %b, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t : {DRIVE}
    {sync}
    %d2, %t2 = pulse.drive %one, %v, %t1 : {DRIVE}
    return
  }}
}}
"""


CUSTOM = module("%one = pulse.sync %d1 : !pulse.drive_line -> !pulse.drive_line")
GENERIC = module('%one = "pulse.sync"(%d1) : (!pulse.drive_line) -> !pulse.drive_line')
# The scan for a sync of one line passes over a mention of a sync of two
# lines and many a 'y' (frequency, delay) before it finds the one that is.
AFTER_OTHERS = module(
    "// pulse.sync %d1, %d1 : not a sync of one line; frequency, delay, phase only\n"
    "    %one = pulse.sync %d1 : !pulse.drive_line -> !pulse.drive_line"
)
# A mention of a sync of two lines with no ':' between it and the sync of
# one line, in a comment or in a string (a location's name): the scan reads
# the sync of one line too, though it comes before the mention's ':'.
COMMENT_NO_COLON = module(
    "// pulse.sync %d1, %d1 then frequency, delay\n"
    "    %one = pulse.sync %d1 : !pulse.drive_line -> !pulse.drive_line"
)
LOC_STRING = module(
    '%c = arith.constant 0 : i64 loc("pulse.sync %a, %b")\n'
    "    %one = pulse.sync %d1 : !pulse.drive_line -> !pulse.drive_line"
)


def bytecode(text: str) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "in.mlir")
        with open(source, "w") as f:
            f.write(text)
        written = subprocess.run(
            ["cudaq-pulse-opt", "--emit-bytecode", source], check=True, capture_output=True
        ).stdout
    assert written.startswith(b"ML\xefR")
    return written


def seen(name: str, form) -> None:
    for policy in ("asap", "alap", "rcp", "alap_rcp"):
        program = pulse.load(form, entry="main", qudits=[Q[0]], schedule=policy)
        starts = [event.start_cycles for event in program.schedule]
        exported = program.export_to_controller(version=2)
        syncs = sum(event["kind"] == "sync" for event in exported["events"])
        print(f"{name} {policy}: starts {starts}, syncs {syncs}")


print("// CASE: loaded")
for name, form in (
    ("custom", CUSTOM),
    ("generic", GENERIC),
    ("after_others", AFTER_OTHERS),
    ("comment_no_colon", COMMENT_NO_COLON),
    ("loc_string", LOC_STRING),
    ("custom_bytecode", bytecode(CUSTOM)),
    ("generic_bytecode", bytecode(GENERIC)),
):
    seen(name, form)
# CHECK-LABEL: // CASE: loaded
# CHECK-COUNT-28: : starts [0, 8], syncs 0

print("// CASE: parse_to_module")
for name, text in (
    ("custom", CUSTOM),
    ("generic", GENERIC),
    ("after_others", AFTER_OTHERS),
    ("comment_no_colon", COMMENT_NO_COLON),
    ("loc_string", LOC_STRING),
):
    print(f"// {name}")
    print(native.MLIRPipeline().parse_to_module(text).print())
# CHECK-LABEL: // CASE: parse_to_module
# CHECK:       // custom
# CHECK-NOT:   pulse.sync
# CHECK:       // generic
# CHECK-NOT:   pulse.sync
# CHECK:       // after_others
# CHECK-NOT:   pulse.sync
# CHECK:       // comment_no_colon
# CHECK-NOT:   pulse.sync
# CHECK:       // loc_string
# CHECK-NOT:   pulse.sync
print("// END")
# CHECK:       // END
