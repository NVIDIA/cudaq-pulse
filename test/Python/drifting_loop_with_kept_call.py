# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: env CUDAQ_PULSE_TEST_JUMP_CHECKS=1 CUDAQ_PULSE_TEST_COUNT_SKIPS=1 %python %s | FileCheck %s

# A drifting kept loop around a kept pulse.call is still walked: the jump has
# not been checked against the lanes a call's wrapper takes. It places what
# the written-out program places, with and without lane limits.

import re
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.ops import call, get_readout_line, readout, square

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_calibration_definitions import _ALIASES, X, block, with_block  # noqa: E402

BODY = """\
      {d0}, {t0} = pulse.call @x(%a, {x0}, {y0}) : (f64, !d, !t) -> (!d, !t)
      {d1}, {t1} = pulse.call @x(%a, {x1}, {y1}) : (f64, !d, !t) -> (!d, !t)
      {r}, {rt}, {m} = pulse.readout {xr}, %w, {yr}, iq : !r, !pulse.waveform, !t
          -> !r, !t, !pulse.measurement
"""
TYPES = "!d, !t, !d, !t, !r, !t"
START = ["%d0", "%t0", "%d1", "%t1", "%r1", "%rt1"]


def one_round(before, after, m):
    names = dict(zip(("x0", "y0", "x1", "y1", "xr", "yr"), before, strict=True))
    names.update(zip(("d0", "t0", "d1", "t1", "r", "rt"), after, strict=True))
    return BODY.format(m=m, **names)


def module(rounds, kept):
    if kept:
        args = ["%x0", "%y0", "%x1", "%y1", "%xr", "%yr"]
        out = ["%e0", "%f0", "%e1", "%f1", "%g", "%h"]
        carried = ", ".join(f"{a} = {s}" for a, s in zip(args, START, strict=True))
        body = (
            f"    %c0 = arith.constant 0 : index\n"
            f"    %c1 = arith.constant 1 : index\n"
            f"    %n = arith.constant {rounds} : index\n"
            f"    %o:6 = scf.for %i = %c0 to %n step %c1 iter_args({carried}) -> ({TYPES}) {{\n"
            f"{one_round(args, out, '%m')}"
            f"      scf.yield {', '.join(out)} : {TYPES}\n"
            f"    }}\n"
        )
    else:
        body, args = "", START
        for k in range(rounds):
            out = [f"%v{k}_{i}" for i in range(6)]
            body += one_round(args, out, f"%m{k}")
            args = out
    return (
        _ALIASES
        + f"""module {{
  func.func @k(%a: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %zero = arith.constant 0.0 : f64
    %len = arith.constant 150 : i64
    %w = pulse.square %len, %a, %zero : i64, f64, f64 -> !pulse.waveform
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
{body}    return
  }}
}}"""
    )


def scheduled(rounds, kept, policy):
    definitions = {"x": X}
    text = native.resolve_definitions(module(rounds, kept).encode(), definitions).decode()
    parsed = native.MLIRPipeline().parse_to_module(text)
    parsed.schedule(policy, **({"max_drives": 1, "max_readouts": 1} if "rcp" in policy else {}))
    printed = parsed.print()
    parsed.run_passes(["pulse-expand-calls"])
    return printed, sorted((e[0], e[3], e[4]) for e in parsed.events())


for policy in ("asap", "alap", "rcp", "alap_rcp"):
    for rounds in (97, 250):
        text, kept = scheduled(rounds, True, policy)
        _, flat = scheduled(rounds, False, policy)
        checks = re.search(r"pulse\.test_jump_checks = ([^>]*>)", text).group(1)
        skips = re.search(r"pulse\.test_skips = (\d+)", text)
        print(policy, rounds, "same", kept == flat, len(kept), checks, skips and skips.group(1))


# A schedule= block that holds a kept call is guarded too.
plain = pulse.quantum_system("transmon_surface17")
system = pulse.QuantumSystem.from_dict(with_block(plain, block()))
a, b = system.qudits[0], system.qudits[1]


@pulse.kernel(schedule="alap")
def holds_a_call(q):
    call("x", q, amp=0.25)


def lowered(rounds, policy, unroll_threshold):
    @pulse.kernel
    def loop(a, b):
        line = get_readout_line(b)
        for _ in range(rounds):
            readout(line, square(150, 0.05))
            holds_a_call(a)

    compiled = pulse.compile(
        loop, quantum_system=system, schedule=policy, unroll_threshold=unroll_threshold
    )
    return compiled.lower(a, b)


def events(program):
    return sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule)


for policy in ("asap", "alap"):
    kept = lowered(250, policy, 0)
    text = kept.mlir()
    checks = re.search(r"pulse\.test_jump_checks = ([^>]*>)", text).group(1)
    skips = re.search(r"pulse\.test_skips = (\d+)", text).group(1)
    print(
        "held", policy, "same", events(kept) == events(lowered(250, policy, 10**6)), checks, skips
    )

# CHECK: asap 97 same True 291 array<i64: 0, 0> 0
# CHECK-NEXT: asap 250 same True 750 array<i64: 0, 0> 0
# CHECK-NEXT: alap 97 same True 291 array<i64: 0, 0> 0
# CHECK-NEXT: alap 250 same True 750 array<i64: 0, 0> 0
# CHECK-NEXT: rcp 97 same True 291 array<i64: 0, 0> 0
# CHECK-NEXT: rcp 250 same True 750 array<i64: 0, 0> 0
# CHECK-NEXT: alap_rcp 97 same True 291 array<i64: 0, 0> 0
# CHECK-NEXT: alap_rcp 250 same True 750 array<i64: 0, 0> 0
# CHECK-NEXT: held asap same True array<i64: 0, 0> 0
# CHECK-NEXT: held alap same True array<i64: 0, 0> 0
