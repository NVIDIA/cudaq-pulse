#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cases of the deterministic performance gate (tools/perf-gate.py).

Each case is one operation of the compiler or the runtime on fixed inputs,
run ``reps`` times. ``tools/perf-gate.py`` runs this file in three modes:

- ``--structural``: natively, printing each case's program sizes (op count,
  packed program bytes, export bytes) as JSON, with the cases' own
  tolerances. The sizes are the same on every platform.
- ``--measure LIB [--state S]``: under Callgrind with instrumentation off,
  from starting state S (``starting_state``). Around each case's
  repetitions it calls the Callgrind client requests in LIB (built from
  ``marks.c``), which zero the counters, instrument the repetitions and
  dump the counts under the case's name. The gate runs it from several
  states and takes each case's median.
- ``--python-work``: natively, after the Callgrind runs, printing each
  case's Python-level work per repetition (``PYTHON_WORK``) as JSON. When
  the instructions move but this work does not, the cause is below Python:
  native code, or the layout of the interpreter's caches and memory.

Caches are handled the same way in every run: ``first_compile`` is the first
compile in the process (the MLIR context, lazy imports and the interpreter's
specializations are created in it), and ``first_idle_replacement``, measured
last, a small job's first idle replacement (the modules and classes it loads
and makes, its first traces of a fill); every other case runs its operation at
least ``STEADY_WARMUP`` times (and at least its ``warmup``) before it is
measured, so it measures the steady state: CPython 3.12 specializes an
instruction again only after 52 misses. So that a case's count does not
depend on the cases run before it, the package's counters are moved past
the small ints first (``_steady_counters``) and the free memory of both
allocators, glibc's and CPython's small-object allocator, is settled before
each case (``_settle_heap``).
The cyclic garbage collector is run before each case and is off while it is
measured, so where a collection falls does not move counts between cases.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import itertools
import json
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _pymalloc(library: str) -> Any:
    """The marks library (marks.c), loaded to call its pymalloc functions
    with the GIL held (ctypes.PyDLL), when this interpreter allocates small
    objects with pymalloc's 64-bit layout, not handing them to the system
    allocator under Valgrind (WITH_VALGRIND); None otherwise."""
    import ctypes
    import os
    import sysconfig

    config = sysconfig.get_config_var
    if (
        config("WITH_PYMALLOC") != 1
        or config("Py_GIL_DISABLED")
        or config("Py_DEBUG")
        or sys.maxsize < 2**32
        or config("WITH_VALGRIND")
        or os.environ.get("PYTHONMALLOC")
        or sys.flags.dev_mode
    ):
        return None
    pymalloc = ctypes.PyDLL(library)
    pymalloc.perf_gate_settle_pymalloc.restype = ctypes.c_int
    pymalloc.perf_gate_release_pymalloc.restype = None
    pymalloc.perf_gate_align_arenas.restype = None
    return pymalloc


def _align_arenas(library: str) -> None:
    """Has pymalloc map its arenas on 1 MiB boundaries from here on (marks.c,
    perf_gate_align_arenas), when it is in use (``_pymalloc``)."""
    pymalloc = _pymalloc(library)
    if pymalloc is not None:
        pymalloc.perf_gate_align_arenas()


if __name__ == "__main__" and "--measure" in sys.argv:
    _align_arenas(sys.argv[sys.argv.index("--measure") + 1])

# Starting states. Below Python, the instructions a case runs also depend on
# state its own code does not decide: CPython's method cache is indexed by a
# type's version tag (the next value of a process-wide counter when the type
# is first looked up; heap types and immutable C types count apart) and by the
# address of the attribute's name, and dictionaries, sets and MLIR's uniquing
# tables probe by addresses. Whatever ran before the case sets these, so a
# change anywhere in the package moved cases it did not touch (with the same
# Python work and output: export_to_emulator by 0.66%). As Stabilizer does
# (Curtsinger and Berger, ASPLOS 2013), the gate runs the cases from several
# starting states and compares each case's median: state S, before anything
# else is imported, moves both version-tag counters on by amounts of its own
# (a few probe types, each modified and looked up again, the same few in
# every state), and allocates blocks of its own, which moves the addresses
# of what is allocated after them. State 0 changes nothing.
STATE_HEAP_TAGS = 1229
STATE_IMMUTABLE_TAGS = 37
STATE_BLOCKS = 97
# Python 3.13 gives one type at most 1,000 version tags (3.12 has no such
# limit): the heap tags are taken by several probe types, each at most
# PROBE_TAGS times, so that every state moves the counter as far on 3.13
# as on 3.12.
PROBE_TAGS = 900
STATE_PROBES = -(-4095 // PROBE_TAGS)


def starting_state(state: int) -> list[bytearray]:
    """Puts the process in starting state *state*; returns the blocks it
    allocated, which must stay alive."""
    if state == 0:
        return []
    import array
    import ctypes

    modified = ctypes.pythonapi.PyType_Modified
    modified.argtypes = [ctypes.py_object]
    probes = [type(f"_StateProbe{i}", (), {"x": 0}) for i in range(STATE_PROBES)]
    for k in range(state * STATE_HEAP_TAGS % 4096):
        probe = probes[k // PROBE_TAGS]
        modified(probe)
        probe.x  # noqa: B018 - a lookup takes the next heap type tag
    for _ in range(state * STATE_IMMUTABLE_TAGS % 509):
        modified(array.array)
        array.array.append  # noqa: B018 - and the next immutable type tag
    return [bytearray(16 * (1 + i % 32)) for i in range(state * STATE_BLOCKS)]


_STATE = (
    starting_state(int(sys.argv[sys.argv.index("--state") + 1]))
    if __name__ == "__main__" and "--state" in sys.argv
    else []
)

import cudaq_pulse as pulse  # noqa: E402
from cudaq_pulse import Controller, ControlSystem  # noqa: E402
from cudaq_pulse.kernel import packed_ir_builder  # noqa: E402
from cudaq_pulse.quantum_systems import PhysicalQudit  # noqa: E402

Op = Callable[[int], object]


def _load(relative: str) -> Any:
    path = _ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


_workloads = _load("benchmarks/compiler/compile_time.py")
_calls = _load("benchmarks/classical/classical_calls.py")
_WORKLOADS = {name: (kernel, n) for name, kernel, n, _ in _workloads.WORKLOADS}

# Qudit i at 5 GHz + i * 100 MHz, as in tests/_handles.py.
_DEVICE = pulse.quantum_system(
    name="perf-gate",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
        for i in range(64)
    },
)
Q = _DEVICE.qudits


@dataclass(frozen=True)
class Case:
    name: str
    description: str
    # Builds the inputs (not measured) and returns the operation, called
    # with the repetition's index.
    setup: Callable[[], Op]
    reps: int
    warmup: int = 2
    # Program sizes of one run of the operation (see _structural).
    sizes: Callable[[object], dict[str, int]] | None = None
    # The fraction of its baseline's instructions above which the case
    # fails, if not the gate's default (tools/perf-gate.py, REGRESSION).
    # It must stay below 0.5%, the smallest regression the gate is there to
    # catch; the baseline records it, and taking a baseline copies it there.
    tolerance: float | None = None


def _compile(kernel: Any, args: tuple[Any, ...], **options: Any) -> Callable[[], Op]:
    # A fresh compiled kernel holds no specializations, so this compiles.
    return lambda: lambda i: pulse.compile(kernel, quantum_system=_DEVICE, **options).lower(*args)


def _op_count(lowered: object) -> dict[str, int]:
    return {"op_count": lowered.metrics.op_count}  # type: ignore[attr-defined]


def _json_bytes(program: object) -> dict[str, int]:
    text = json.dumps(program, sort_keys=True, separators=(",", ":"))
    return {"export_bytes": len(text.encode())}


def _event_count(program: Any) -> dict[str, int]:
    # Phases that are not whole numbers in binary can round differently in
    # their last bit from one platform to another and print with another
    # number of digits, so such a program is sized by its events.
    return {"export_events": len(program["events"])}


def _schedule_size(events: Any) -> dict[str, int]:
    end = max(e.start_cycles + e.duration_cycles for e in events)
    return {"schedule_events": len(events), "schedule_cycles": end}


def _mlir_bytes(text: object) -> dict[str, int]:
    return {"mlir_bytes": len(str(text).encode())}


def _call_size(result: object) -> dict[str, int]:
    return {
        "call_args": len(_SUBMIT.args),
        "call_results": len(_SUBMIT.results),
        "result_milli": round(1000 * float(result)),  # type: ignore[arg-type]
    }


def _simulation_size(result: Any) -> dict[str, int]:
    return {
        "time_points": len(result.times_ns),
        "density_matrix_entries": int(result.density_matrix.size),
    }


# ── Kernels the existing benchmarks and guards do not provide ──────────────


@pulse.kernel
def _wait_sweep(q, tau: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, 0.1))
    wait(d, tau)
    sync(d, r)
    readout(r, square(100, 0.05))


@pulse.kernel
def _amplitude(q, amp: float):
    d = get_drive_line(q)
    drive(d, gaussian(40, amp, 10.0))
    drive(d, gaussian(44, amp, 10.0))


@pulse.kernel
def _length_and_amplitude(q, tau: float, amp: float):
    d = get_drive_line(q)
    drive(d, gaussian(40, amp, 10.0))
    wait(d, tau * pulse.ns)
    drive(d, square(tau * pulse.ns, amp))


def _tone_list(iteration_count: int) -> Any:
    # tests/kernel/ir_corpus.py: tone_list_loop.
    @pulse.kernel
    def listed(qs):
        lines = [get_drive_line(q) for q in qs]
        for d, f in zip(lines, (5.0e9, 5.1e9), strict=True):
            set_frequency(d.tone, f)
        x = square(40, 0.047)
        for _ in range(iteration_count):
            for d in lines:
                drive(d, x)

    return listed


def _drifting_nest(outer: int, inner: int) -> Any:
    # A loop of loops whose drive keeps its own 10 cycles a round, held
    # 600 cycles first, until a readout's 40 a round, whose bit it waits
    # for, catch up with it: rounds that move their values apart, jumped
    # over to where they lock.
    @pulse.kernel
    def nest(q, r):
        b = get_drive_line(r)
        p = get_readout_line(q)
        for _ in range(outer):
            wait(b, 600)
            for _ in range(inner):
                m = readout(p, square(40, 0.05))
                if m:
                    drive(b, square(10, 0.1))

    return nest


def _surface(d: int) -> tuple[Any, int]:
    # tests/kernel/ir_corpus.py: surface_syndrome.
    data_count = d * d
    ancilla_count = (d - 1) * (d - 1) + 2 * (d - 1)
    total_count = data_count + ancilla_count

    @pulse.kernel
    def round_(qudits):
        lines = []
        tones = []
        for i in range(total_count):
            line = get_drive_line(qudits[i])
            lines.append(line)
            tones.append(line.tone)
        h = drag(40, 0.25, 10.0, 0.5)
        cr_p = gaussian(160, 0.12, 40.0)
        cr_m = gaussian(160, -0.12, 40.0)
        for a in range(ancilla_count):
            anc = data_count + a
            row = a // (d - 1) if a < (d - 1) * (d - 1) else -1
            col = a % (d - 1) if a < (d - 1) * (d - 1) else a - (d - 1) * (d - 1)
            drive(lines[anc], h, tone=tones[anc])
            for dr in range(2):
                for dc in range(2):
                    r = row + dr
                    c = col + dc
                    if 0 <= r and r < d and 0 <= c and c < d:
                        q = r * d + c
                        sync(lines[anc], lines[q])
                        drive(lines[anc], cr_p, tone=tones[q])
                        drive(lines[anc], cr_m, tone=tones[q])

    return round_, total_count


def _feedback_program(n: int) -> Any:
    # tests/test_perf_guard.py: the export scaling guard's program.
    limits = Controller(
        instruction_cycles=2,
        detectors={0: 0},
        max_frequencies_per_line=2,
        waveform_memory_samples=10**9,
        feedback_latency_cycles=1,
    )
    machine = ControlSystem(controllers=[limits])

    @pulse.kernel
    def program(q):
        line = get_drive_line(q)
        probe = get_readout_line(q)
        for i in range(n):
            drive(line, gaussian(16 + 0 * i, 0.1, 4.0))
            sync(line, probe)
            m = readout(probe, square(40, 0.05))
            sync(probe, line)
            if m:
                drive(line, square(8, 0.1))

    compiled = pulse.compile(
        program,
        quantum_system=_DEVICE,
        schedule="rcp",
        control_system=machine,
        unroll_threshold=100_000,
    )
    return compiled.lower(Q[0])


def _arm_first_fetches() -> Any:
    # Active reset of each qudit: its drive line is first fetched in the
    # arm of the if on its readout and used there only, so the fetch stays
    # in the arm, as the trace writes it (kernel/_arm_lines.py).
    @pulse.kernel
    def resets(qs):
        for q in qs:
            if readout(get_readout_line(q), square(64, 0.05)):
                drive(get_drive_line(q), square(16, 0.1))

    return resets


@pulse.classical(max_latency_ns=50)
def perf_gate_submit(
    bits: pulse.Length[pulse.Bits, 1], a: float, b: float, c: float, d: float, e: float
) -> float:
    return a + b + c + d + e + bits[0]


_SUBMIT = perf_gate_submit


# ── Setups ─────────────────────────────────────────────────────────────────


def _bell_args() -> tuple[Any, ...]:
    return (Q[0], Q[1])


def _first_compile() -> Op:
    kernel, _ = _WORKLOADS["bell"]
    return lambda i: pulse.compile(kernel, quantum_system=_DEVICE).lower(*_bell_args())


def _bind_new_value() -> Op:
    compiled = pulse.compile(_wait_sweep, quantum_system=_DEVICE)
    compiled.lower(Q[0], 1.0)
    return lambda i: compiled.lower(Q[0], float(4 * i + 5))


def _bind_cached() -> Op:
    compiled = pulse.compile(_wait_sweep, quantum_system=_DEVICE)
    compiled.lower(Q[0], 1.0)
    return lambda i: compiled.lower(Q[0], 1.0)


def _specialize_wait() -> Op:
    compiled = pulse.compile(_wait_sweep, quantum_system=_DEVICE)
    compiled.lower(Q[0], 1.0)
    # A new length retimes the module: its schedule specializes it.
    return lambda i: compiled.lower(Q[0], float(4 * i + 5)).schedule


def _specialize_amplitude() -> Op:
    compiled = pulse.compile(_amplitude, quantum_system=_DEVICE)
    compiled.lower(Q[0], 0.1)
    return lambda i: compiled.lower(Q[0], 0.01 * (i + 1)).mlir()


def _specialize_length_and_amplitude() -> Op:
    compiled = pulse.compile(_length_and_amplitude, quantum_system=_DEVICE)
    compiled.lower(Q[0], 8.0, 0.1)
    compiled.lower(Q[0], 12.0, 0.1)
    # Two lengths in turn, each call with a new amplitude: a call takes the
    # module kept for its lengths and puts its amplitude in.
    return lambda i: compiled.lower(Q[0], 8.0 + 4.0 * (i % 2), 0.01 * (i + 1)).mlir()


def _submit() -> Op:
    return lambda i: _SUBMIT.submit([1], 0.1, 0.2, 0.3, 0.4, 0.5).result()


def _export_to_controller() -> Op:
    lowered = _feedback_program(64)
    return lambda i: lowered.export_to_controller()


def _export_to_controller_sampled() -> Op:
    lowered = _feedback_program(16)
    rate = 2 * lowered.quantum_system.clock_ghz
    return lambda i: lowered.export_to_controller(rate)


def _export_to_controller_v2() -> Op:
    lowered = _feedback_program(64)
    return lambda i: lowered.export_to_controller(version=2)


def _export_to_controller_v2_sampled() -> Op:
    lowered = _feedback_program(16)
    rate = 2 * lowered.quantum_system.clock_ghz
    return lambda i: lowered.export_to_controller(rate, version=2)


def _export_to_controller_detuned() -> Op:
    # A tone moved off its qudit's frequency: every pulse after the change
    # carries a phase that the export works out at the pulse's time, where
    # the other export cases carry phase 0 throughout.
    @pulse.kernel
    def train(q):
        d = get_drive_line(q)
        shift_frequency(d.tone, 3.0e6)
        for _ in range(1000):
            drive(d, square(16, 0.1))
            shift_phase(d.tone, 0.37)

    lowered = pulse.compile(train, quantum_system=_DEVICE, unroll_threshold=10**6).lower(Q[0])
    return lambda i: lowered.export_to_controller()


def _export_to_emulator() -> Op:
    lowered = pulse.compile(
        _calls.many_calls(64, 4), quantum_system=_DEVICE, schedule="asap"
    ).lower(Q[0])
    return lambda i: lowered.export_to_emulator()


def _simulate_setup() -> Op:
    @pulse.kernel
    def pi_pulse(q):
        d = get_drive_line(q)
        drive(d, square(8, 0.1))

    lowered = pulse.compile(pi_pulse, quantum_system=_DEVICE).lower(Q[0])
    # Eight cycles at one step per cycle: the run is mostly its setup. The
    # seed keeps its generator from being seeded with the system's entropy,
    # different in every run.
    return lambda i: pulse.simulate(lowered, levels=2, dt_ns=0.5, seed=0)


# ── Loaded programs: Pulse MLIR another compiler wrote ─────────────────────

_D, _T, _R = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line"
_TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
_SQUARE = "i64, f64, f64 -> !pulse.waveform"
_DRIVE = f"{_D}, !pulse.waveform, {_T} -> {_D}, {_T}"

# A calibration database's gates, as a system file's "calibrations" block
# holds them (tests/test_calibration_definitions.py): each takes its length
# and its amplitude as values, as a database stores them, and is timed at
# the length it is written for; cx, which drives two lines at once, has a
# fixed length, so that under one drive at a time rcp can schedule it
# again (a function whose length is a value it cannot).
_CAL_X = f"""module {{
  func.func @x(%n: i64, %amp: f64, %q: !pulse.qudit) {_TIMED} {{
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})
    %w = pulse.square %n, %amp, %zero : {_SQUARE}
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
        : {_DRIVE}
    return
  }}
}}"""
_CAL_CX = f"""module {{
  func.func @cx(%amp: f64, %c: !pulse.qudit, %u: !pulse.qudit) {_TIMED} {{
    %n = arith.constant 96 : i64
    %zero = arith.constant 0.0 : f64
    %dc, %tc = pulse.get_drive_line %c : (!pulse.qudit) -> ({_D}, {_T})
    %du, %tu = pulse.get_drive_line %u : (!pulse.qudit) -> ({_D}, {_T})
    %w = pulse.square %n, %amp, %zero : {_SQUARE}
    %s:2 = pulse.sync %dc, %du : {_D}, {_D} -> {_D}, {_D}
    %dc1, %tc1 = pulse.drive %s#0, %w, %tc <{{duration_cycles = 96 : i64, start_cycles = 0 : i64}}>
        : {_DRIVE}
    %du1, %tu1 = pulse.drive %s#1, %w, %tu <{{duration_cycles = 96 : i64, start_cycles = 0 : i64}}>
        : {_DRIVE}
    %e:2 = pulse.sync %dc1, %du1 : {_D}, {_D} -> {_D}, {_D}
    return
  }}
}}"""
_CAL_MZ = f"""module {{
  func.func @mz(%amp: f64, %q: !pulse.qudit) -> !pulse.measurement {_TIMED} {{
    %n = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({_R}, {_T})
    %w = pulse.square %n, %amp, %zero : {_SQUARE}
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq
        <{{duration_cycles = 64 : i64, start_cycles = 0 : i64}}>
        : {_R}, !pulse.waveform, {_T} -> {_R}, {_T}, !pulse.measurement
    %e:2 = pulse.sync %d, %r1 : {_D}, {_R} -> {_D}, {_R}
    return %m : !pulse.measurement
  }}
}}"""
_SHOT_VALUES = {
    "x_length": 40,
    "x_amplitude": 0.25,
    "cx_amplitude": 0.2,
    "readout_amplitude": 0.1,
}


def _calibrated() -> Any:
    """The gate's quantum system with the calibration database above."""
    data = _DEVICE.as_dict() | {
        "format": "cudaq-pulse.system/2",
        "calibrations": {
            "format": "cudaq-pulse.calibrations/1",
            "definitions": {"x": _CAL_X, "cx": _CAL_CX, "mz": _CAL_MZ},
        },
    }
    return pulse.QuantumSystem.from_dict(data)


def _shot(qudits: int, rounds: int) -> str:
    """A shot of the database's gates on *qudits* qudits in a line: *rounds*
    rounds of x on every qudit and cx on each neighbouring pair, then mz on
    every qudit ((2 * qudits - 1) * rounds + qudits calls): calls of the
    definitions by name, not placed, with x's length and the amplitudes the
    shot's values."""
    lines = []
    drive = {}
    for i in range(qudits):
        lines.append(
            f"    %d{i}_0, %t{i}_0 = pulse.get_drive_line %q{i} : (!pulse.qudit) -> ({_D}, {_T})"
        )
        lines.append(
            f"    %r{i}_0, %rt{i}_0 = pulse.get_readout_line %q{i} : (!pulse.qudit) -> ({_R}, {_T})"
        )
        drive[i] = 0

    def at(i: int) -> str:
        return f"%d{i}_{drive[i]}, %t{i}_{drive[i]}"

    def step(i: int) -> str:
        drive[i] += 1
        return f"%d{i}_{drive[i]}, %t{i}_{drive[i]}"

    for _ in range(rounds):
        for i in range(qudits):
            given = at(i)
            lines.append(
                f"    {step(i)} = pulse.call @x(%xn, %xa, {given})\n"
                f"        : (i64, f64, {_D}, {_T}) -> ({_D}, {_T})"
            )
        for i in range(qudits - 1):
            given = f"{at(i)}, {at(i + 1)}"
            lines.append(
                f"    {step(i)}, {step(i + 1)} = pulse.call @cx(%ca, {given})\n"
                f"        : (f64, {_D}, {_T}, {_D}, {_T}) -> ({_D}, {_T}, {_D}, {_T})"
            )
    for i in range(qudits):
        given = f"{at(i)}, %r{i}_0, %rt{i}_0"
        lines.append(
            f"    {step(i)}, %r{i}_1, %rt{i}_1, %m{i} = pulse.call @mz(%ra, {given})\n"
            f"        : (f64, {_D}, {_T}, {_R}, {_T})\n"
            f"        -> ({_D}, {_T}, {_R}, {_T}, !pulse.measurement)"
        )
    names = ", ".join(f'"{name}"' for name in _SHOT_VALUES)
    qudit_args = ", ".join(f"%q{i}: !pulse.qudit" for i in range(qudits))
    body = "\n".join(lines)
    return (
        f"module attributes {{pulse.param_names = [{names}]}} {{\n"
        f"  func.func @shot(%xn: i64, %xa: f64, %ca: f64, %ra: f64, {qudit_args}) {{\n"
        f"{body}\n    return\n  }}\n}}"
    )


# 4 qudits, 4 rounds: 32 calls.
_SHOT_QUDITS, _SHOT_ROUNDS = 4, 4


def _load_calls(schedule: str, control_system: Any = None) -> Op:
    system = _calibrated()
    text = _shot(_SHOT_QUDITS, _SHOT_ROUNDS)
    qudits = system.qudits[:_SHOT_QUDITS]
    return lambda i: pulse.load(
        text,
        entry="shot",
        qudits=qudits,
        control_system=control_system,
        schedule=schedule,
        values=_SHOT_VALUES,
    )


def _load_calls_asap() -> Op:
    return _load_calls("asap")


def _load_calls_rcp() -> Op:
    # One drive at a time: rcp places the calls one after another, and runs
    # cx, which drives two lines at once, as its copy scheduled again under
    # the limit.
    machine = ControlSystem(
        controllers=[Controller(clock_ghz=_DEVICE.clock_ghz)], max_concurrent_drives=1
    )
    return _load_calls("rcp", machine)


# 4 qudits, 16 rounds: 116 calls, on lines of other delays.
_DELAYED_ROUNDS = 16


def _load_calls_delayed() -> Op:
    # The drive lines of qudits 1 and 3 play late, by other delays: a
    # call's footprint is as played on its own lines, measured once for each
    # definition and each delays of the lines a call is given.
    from cudaq_pulse.controller import DriveLine

    system = _calibrated()
    machine = ControlSystem(
        controllers=[
            Controller(
                clock_ghz=_DEVICE.clock_ghz,
                drive_lines=[0, DriveLine(1, delay_ns=2.0), 2, DriveLine(3, delay_ns=5.0)],
                readout_lines=[0, 1, 2, 3],
            )
        ]
    )
    text = _shot(_SHOT_QUDITS, _DELAYED_ROUNDS)
    qudits = system.qudits[:_SHOT_QUDITS]
    return lambda i: pulse.load(
        text,
        entry="shot",
        qudits=qudits,
        control_system=machine,
        schedule="asap",
        values=_SHOT_VALUES,
    )


def _kept_loop(trips: int) -> str:
    """A loop of *trips* rounds, kept as a loop: a drive on qudit 0, a
    readout of qudit 1 after it, and a drive on qudit 0 if the readout's
    record is set. Not scheduled; its amplitudes are values."""
    lines = f"{_D}, {_T}, {_R}, {_T}"
    return f"""module attributes {{pulse.param_names = ["amplitude", "readout_amplitude"]}} {{
  func.func @shot(%amp: f64, %ra: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %zero = arith.constant 0.0 : f64
    %n40 = arith.constant 40 : i64
    %n64 = arith.constant 64 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %trips = arith.constant {trips} : index
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})
    %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> ({_R}, {_T})
    %w = pulse.square %n40, %amp, %zero : {_SQUARE}
    %v = pulse.square %n64, %ra, %zero : {_SQUARE}
    %o:4 = scf.for %i = %c0 to %trips step %c1
        iter_args(%x = %d0, %y = %t0, %r = %r1, %rt = %rt1) -> ({lines}) {{
      %x1, %y1 = pulse.drive %x, %w, %y : {_DRIVE}
      %s:2 = pulse.sync %x1, %r : {_D}, {_R} -> {_D}, {_R}
      %r2, %rt2, %m = pulse.readout %s#1, %v, %rt, iq
          : {_R}, !pulse.waveform, {_T} -> {_R}, {_T}, !pulse.measurement
      %u:2 = pulse.sync %s#0, %r2 : {_D}, {_R} -> {_D}, {_R}
      %bit = pulse.is_set %m : !pulse.measurement -> i1
      %k:2 = scf.if %bit -> ({_D}, {_T}) {{
        %z0, %z1 = pulse.drive %u#0, %w, %y1 : {_DRIVE}
        scf.yield %z0, %z1 : {_D}, {_T}
      }} else {{
        scf.yield %u#0, %y1 : {_D}, {_T}
      }}
      scf.yield %k#0, %k#1, %u#1, %rt2 : {lines}
    }}
    return
  }}
}}"""


def _load_kept_loop() -> Op:
    text = _kept_loop(1000)
    qudits = (Q[0], Q[1])
    values = {"amplitude": 0.25, "readout_amplitude": 0.1}
    return lambda i: pulse.load(text, entry="shot", qudits=qudits, schedule="asap", values=values)


# 300 rounds of a drive on one qudit and a wait and a drive on another,
# written out: 900 events.
_BYTECODE_ROUNDS = 300


def _load_bytecode() -> Op:
    # A compiled program's module as the package writes it in bytecode (a
    # pickled program's): bytecode can hold an attribute, type or location
    # nested to any depth without recursion, so all of a bytecode module's
    # are measured as it loads.
    from cudaq_pulse._native import _cudaq_pulse_native as native

    @pulse.kernel
    def rounds(a: pulse.Qudit, b: pulse.Qudit):
        for _ in range(_BYTECODE_ROUNDS):
            drive(get_drive_line(a), gaussian(32, 0.1, 8.0))
            wait(get_drive_line(b), 16)
            drive(get_drive_line(b), gaussian(32, 0.2, 8.0))

    compiled = pulse.compile(rounds, quantum_system=_DEVICE, unroll_threshold=100_000)
    text = compiled.lower(Q[0], Q[1]).generic.mlir()
    bytecode = native.MLIRPipeline().parse_to_module(text).serialize()[0]
    qudits = (Q[0], Q[1])
    return lambda i: pulse.load(bytecode, entry="main", qudits=qudits)


def _rebind_amplitude() -> Op:
    program = _load_calls_asap()(0)
    # A new amplitude in every repetition: nothing is scheduled again.
    return lambda i: program.rebind({"x_amplitude": 0.001 * (i + 1)})


class _Walker:
    """A backend as the walk's tree takes it: one that plays no coupling or
    move line."""

    name = "perf-gate-walker"


def _tree_nodes(tree: Any) -> dict[str, int]:
    def count(nodes: Any) -> int:
        total = 0
        for node in nodes:
            total += 1
            if node[0] == "for":
                total += count(node[2])
            elif node[0] == "if":
                total += count(node[1]) + count(node[2])
        return total

    return {"tree_nodes": count(tree[1])}


def _walk_tree_tone_changes() -> Op:
    # 64 qudits, 40 rounds each written out of a drive, a frequency shift
    # computed from a bound value and a phase shift by one: the tree reads
    # each change's amount (2 * 2,560 of them).
    @pulse.kernel
    def rounds(qs, detuning: float, phase: float):
        for q in qs:
            d = get_drive_line(q)
            for k in range(40):
                drive(d, square(16, 0.1))
                shift_frequency(d.tone, detuning * 0.5 + k)
                shift_phase(d.tone, phase)
                wait(d, 8)

    from cudaq_pulse import backends

    lowered = pulse.compile(rounds, quantum_system=_DEVICE).lower(Q[0:64], 1.0e6, 0.1)
    walker = _Walker()
    return lambda i: backends._program_tree(walker, lowered)


def _cx(shape: float, cycles: int = 96) -> str:
    """cx of the database with the square pulse's third number *shape*,
    which changes what it plays and not when, and of *cycles*."""
    return _CAL_CX.replace("arith.constant 0.0 : f64", f"arith.constant {shape!r} : f64").replace(
        "96 : i64", f"{cycles} : i64"
    )


def _rebind_definitions_same_timing() -> Op:
    program = _load_calls_asap()(0)
    # A new cx in every repetition, of cx's timing: every call stays where
    # it is, and the calls are written out again.
    return lambda i: program.rebind_definitions({"cx": _cx(0.001 * (i + 1))})


def _rebind_definitions_length() -> Op:
    program = _load_calls_asap()(0)
    # A new cx in every repetition, 8 or 16 cycles longer: the shot is
    # scheduled again from the read of its module.
    return lambda i: program.rebind_definitions({"cx": _cx(0.001 * (i + 1), 104 + 8 * (i % 2))})


def _without_coupling_lines(unroll_threshold: int = 10**6) -> Op:
    # A shot of 32 flux CZs, as cz of tests/test_load_coupling_definitions
    # plays one: a pulse on the coupler of qudits 0 and 1 and one on qudit
    # 0's own tuning line, each qudit's phase correction, and an x on each
    # side. The case reads it as a backend that plays coupling lines does:
    # the program without them, for its export. Built here, after every
    # other case has run: the first coupling line of the process registers
    # their ops in every context.
    from cudaq_pulse import backends
    from cudaq_pulse.controller import CouplingLine
    from cudaq_pulse.quantum_systems import Coupling
    from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

    control = ControlSystem(
        controllers=[
            Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines(
                [CouplingLine((0, 1), delay_ns=1.5), CouplingLine(0), CouplingLine(1)]
            )
        ]
    )
    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    system = pulse.quantum_system(
        name="perf-gate-flux",
        qudits={
            i: PhysicalQudit(i, f, 40.0, 20.0, anharmonicity_hz=-2e8, tuning=tuning)
            for i, f in ((0, 4.6e9), (1, 4.4e9))
        },
        couplings=[Coupling((0, 1), 4.0e6, control=exchange)],
        control_system=control,
    )

    @pulse.kernel
    def flux_czs(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        cab, ca = get_coupling_line(a, b), get_coupling_line(a)
        for _ in range(32):
            drive(da, square(16, 0.1))
            sync(da, db, cab, ca)
            drive(cab, square(24, 0.3))
            drive(ca, square(24, -0.2))
            shift_phase(da.tone, -0.1)
            shift_phase(db.tone, -0.2)
            wait(da, 24)
            wait(db, 24)
            drive(db, square(16, 0.1))

    program = pulse.compile(
        flux_czs, quantum_system=system, control_system=control, unroll_threshold=unroll_threshold
    ).lower(*system.qudits)
    return lambda i: backends._without_coupling_lines(program)


def _without_coupling_lines_rolled() -> Op:
    # The same 32 rounds kept as a loop: the erase rebuilds its scf.for.
    return _without_coupling_lines(0)


def _twin_size(program: Any) -> dict[str, int]:
    events = program.schedule
    return {
        "schedule_events": len(events),
        "schedule_cycles": max(e.start_cycles + e.duration_cycles for e in events),
        "lines": len(program.lines),
    }


def _workload(name: str) -> Callable[[], Op]:
    kernel, n = _WORKLOADS[name]
    return _compile(kernel, tuple(Q[i] for i in range(n)))


def _surface_d5() -> Op:
    kernel, n = _surface(5)
    return _compile(kernel, (Q[0:n],))()


def _kept_requests() -> Op:
    # 100 rounds kept as a loop: a readout, then in one arm 7 requests on
    # the readouts of an inner loop, in the other one request, each answer
    # driving or not. On a link of 2 slots the requests of one round wait
    # on those of the round before. Everything is made here, not at module
    # level, so that the other cases run from the same state as without it.
    from cudaq_pulse.classical import Link

    two_slots = ControlSystem(links={"service": Link(fixed_ns=4, slots=2)})

    def same(bits: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
        return [bits[0]]

    ask = pulse.classical(same, name="perf_gate_ask", max_latency_ns=10, link="service")

    @pulse.kernel
    def kept(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(100):
            if readout(r, square(8, 0.05)):
                for _ in range(7):
                    if ask.submit([readout(r, square(16, 0.05))]).result()[0]:
                        drive(d, square(20, 0.1))
            elif ask.submit([readout(r, square(16, 0.05))]).result()[0]:
                drive(d, square(8, 0.2))

    return _compile(kept, (Q[0],), schedule="alap", control_system=two_slots)()


def _constant_tone_chains() -> Op:
    # 100 drives written out, each after 8 constant phase shifts of its
    # tone: placing the tone changes of a program none of whose changes
    # waits for a measured value. Made here, as _kept_requests is.
    @pulse.kernel(unroll_threshold=10**6)
    def chains(q):
        d = get_drive_line(q)
        for _ in range(100):
            for _ in range(8):
                shift_phase(d.tone, 0.1)
            drive(d, square(16, 0.1))

    return _compile(chains, (Q[0],), schedule="asap")()


def _kept_retunes() -> Op:
    # A kept loop of 3 rounds, each 40 blocks of a phase shift, a frequency
    # shift and a measured if that drives the shifted tone: placing
    # frequency changes as the rounds written out make them. Made here, as
    # _kept_requests is.
    @pulse.kernel(unroll_threshold=0)
    def retunes(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(3):
            for _ in range(40):
                shift_phase(d.tone, 0.1)
                shift_frequency(d.tone, 1e5)
                if readout(r, square(24, 0.05)):
                    drive(d, square(16, 0.1))

    return _compile(retunes, (Q[0],), schedule="asap")()


def _kept_rounds(name: str, round_body: str, schedule: str) -> Op:
    # A kept loop of 3 rounds of `round_body`, its statements written out in
    # the round (a loop in the kernel would be kept too).
    return _kept_body(name, "    for _ in range(3):\n" + round_body, schedule)


def _kept_body(name: str, body: str, schedule: str) -> Op:
    # A kernel of `body`, its loops kept.
    source = f"def {name}(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n" + body
    scope = dict(globals())
    exec(source, scope)
    kernel = pulse.kernel(unroll_threshold=0)(scope[name])
    return _compile(kernel, (Q[0],), schedule=schedule)()


def _kept_retune_chain() -> Op:
    # Each round 200 phase and frequency shifts in a row, then a readout and
    # a drive: a run of changes that hand the tone on.
    pair = "        shift_phase(d.tone, 0.1)\n        shift_frequency(d.tone, 1e5)\n"
    tail = "        readout(r, square(24, 0.05))\n        drive(d, square(16, 0.1))\n"
    return _kept_rounds("retune_chain", pair * 200 + tail, "asap")


def _kept_phases_then_retune() -> Op:
    # Each round 10 blocks of 40 phase shifts, a frequency shift and a
    # drive: retunes after runs of virtual Zs (ALAP).
    block = (
        "        shift_phase(d.tone, 0.1)\n" * 40
        + "        shift_frequency(d.tone, 1e5)\n        drive(d, square(16, 0.1))\n"
    )
    return _kept_rounds("phases_then_retune", block * 10, "alap")


def _kept_retune_loops() -> Op:
    # 40 kept loops in a row, each of 3 rounds that retune, read out and
    # drive: each loop's first round is given the tone where the loop before
    # it left it.
    loop = (
        "    for _ in range(3):\n"
        "        shift_frequency(d.tone, 1e5)\n"
        "        readout(r, square(24, 0.05))\n"
        "        readout(r, square(16, 0.07))\n"
        "        drive(d, square(16, 0.1))\n"
        "        drive(d, square(8, 0.2))\n"
    )
    return _kept_body("retune_loops", loop * 40, "asap")


def _kept_phase_loops() -> Op:
    # Each round 200 loops of 2 phase shifts, then a frequency shift and a
    # drive: a retune after phase shifts handed on through loops.
    inner = "        for _ in range(2):\n            shift_phase(d.tone, 0.1)\n"
    tail = "        shift_frequency(d.tone, 1e5)\n        drive(d, square(16, 0.1))\n        drive(d, square(8, 0.2))\n"
    return _kept_rounds("phase_loops", inner * 200 + tail, "asap")


def _replace_definition_kernels() -> Op:
    # QuantumSystem.replace(mlir_definitions=...) of three kernels, as a
    # recalibration that keeps its gates as kernels does each time: an x
    # and a readout of float values, and an x of an int length the call
    # gives. Made here, as _kept_requests is.
    @pulse.kernel
    def square_x(amplitude: float, q: pulse.Qudit):
        drive(get_drive_line(q), square(40, amplitude))

    @pulse.kernel
    def square_mz(amplitude: float, q: pulse.Qudit):
        return readout(get_readout_line(q), square(64, amplitude))

    @pulse.kernel
    def square_wide(amplitude: float, q: pulse.Qudit, width: int = 40):
        drive(get_drive_line(q), square(width, amplitude))

    kernels = {"x": square_x, "mz": square_mz, "x_wide": square_wide}
    system = pulse.quantum_system("transmon_surface17")
    return lambda i: system.replace(mlir_definitions=kernels)


def _first_idle_replacement() -> Op:
    # A small job as a script runs it once, in the process's first idle
    # replacement: a two-qudit system with a calibrated X, a kernel that
    # holds both qudits idle, compiled with a fill of X gates, lowered and
    # exported. Everything is made in the operation, which is never warmed:
    # it counts what the first such job loads and makes (the idle
    # replacement's and the gates' modules, its options and windows) and
    # its first traces of a fill. Measured last, so that it changes nothing
    # the other cases see; what they loaded before it (the controller
    # export's modules) it finds loaded.
    from cudaq_pulse.quantum_systems import DragPulse

    def job(i: int) -> object:
        x = DragPulse(duration_ns=32.0, sigma_ns=8.0, beta_ns=0.0)
        system = pulse.quantum_system(
            name="perf-gate-idle",
            qudits={
                k: PhysicalQudit(k, 5.0e9 + 1.0e8 * k, 50.0, 30.0, calibrations={"x": x})
                for k in range(2)
            },
        )

        @pulse.kernel
        def held(a, b, cycles: int):
            da = get_drive_line(a)
            db = get_drive_line(b)
            r = get_readout_line(a)
            sync(da, db, r)
            wait(r, cycles)
            sync(da, db, r)

        length = round(x.duration_ns * system.clock_ghz)

        @pulse.kernel
        def flips(qudit, window: int):
            line = get_drive_line(qudit)
            flip = line.get_calibration(pulse.gates.X)
            gap = (window - 4 * length) // 4
            wait(line, gap // 2)
            for _ in range(3):
                drive(line, flip)
                wait(line, gap)
            drive(line, flip)
            wait(line, window - 4 * length - 3 * gap - gap // 2)

        rule = pulse.IdleReplacement(flips, threshold=8 * length, leading=True, trailing=True)
        compiled = pulse.compile(held, quantum_system=system).replace_idle(rule)
        return compiled.lower(system.qudits[0], system.qudits[1], 4000).export_to_controller()

    return job


# The order is the order of measurement: first_compile must stay first, and
# first_idle_replacement last.
CASES: tuple[Case, ...] = (
    Case(
        "first_compile",
        "the first compile in the process (bell)",
        _first_compile,
        1,
        0,
        sizes=_op_count,
    ),
    *(
        Case(f"compile_{name}", f"compile {name}", _workload(name), reps, sizes=_op_count)
        for name, reps in (
            ("bell", 10),
            ("cnot_cr", 10),
            ("qaoa4", 5),
            ("syndrome", 5),
            ("dd_cpmg8", 10),
            ("vqe_hea", 5),
        )
    ),
    Case(
        "compile_tone_list",
        "compile a kernel over a list of qudits, tones kept in a list (loop of 64)",
        _compile(_tone_list(64), (Q[0:2],)),
        5,
        sizes=_op_count,
    ),
    Case(
        "compile_drifting_nest",
        "compile a loop of 10 loops of 1000 rounds whose drive drifts, then locks to a readout",
        _compile(_drifting_nest(10, 1000), (Q[0], Q[1]), schedule="asap"),
        5,
        sizes=_op_count,
    ),
    Case(
        "compile_surface_d5",
        "compile a distance-5 surface-code syndrome round (49 qudits, large)",
        _surface_d5,
        1,
        1,
        sizes=_op_count,
    ),
    Case(
        "compile_calls_small",
        "compile active reset with a decoder call",
        _compile(_calls.decoded_reset, (Q[0],)),
        5,
        sizes=_op_count,
    ),
    Case(
        "compile_calls_large",
        "compile 256 classical calls on 4 links",
        _compile(_calls.many_calls(256, 4), (Q[0],), schedule="asap"),
        1,
        1,
        sizes=_op_count,
    ),
    Case(
        "compile_arm_first_fetches",
        "compile active reset of 64 qudits, each drive line first fetched in its if's arm",
        _compile(_arm_first_fetches(), (Q[0:64],)),
        5,
        sizes=_op_count,
    ),
    Case("bind_cached", "lower() of a cached call", _bind_cached, 200, sizes=_op_count),
    Case(
        "bind_new_value",
        "lower() with a new wait length (no compile)",
        _bind_new_value,
        200,
        sizes=_op_count,
    ),
    Case(
        "specialize_wait",
        "a new wait length's schedule (specializes the module)",
        _specialize_wait,
        20,
        sizes=_schedule_size,
    ),
    Case(
        "specialize_amplitude",
        "a new amplitude's MLIR text (specializes the module)",
        _specialize_amplitude,
        20,
        sizes=_mlir_bytes,
    ),
    Case(
        "specialize_length_and_amplitude",
        "a call's MLIR text with a kept length and a new amplitude (two lengths in turn)",
        _specialize_length_and_amplitude,
        20,
        sizes=_mlir_bytes,
    ),
    Case(
        "submit",
        "a classical function's submit().result() outside a kernel (1 bit + 5 floats)",
        _submit,
        500,
        sizes=_call_size,
    ),
    Case(
        "export_to_controller",
        "controller program of 64 readouts with feedback",
        _export_to_controller,
        3,
        sizes=_json_bytes,
    ),
    Case(
        "export_to_controller_sampled",
        "controller program of 16 readouts with feedback, with envelope samples",
        _export_to_controller_sampled,
        3,
        sizes=_json_bytes,
    ),
    Case(
        "export_to_controller_detuned",
        "controller program of 1000 pulses on a tone moved 3 MHz off its qudit",
        _export_to_controller_detuned,
        3,
        sizes=_event_count,
    ),
    Case(
        "export_to_emulator",
        "emulator program of 64 classical calls on 4 links",
        _export_to_emulator,
        3,
        sizes=_json_bytes,
    ),
    Case(
        "simulate_setup",
        "simulate() of an 8-cycle drive (mostly setup)",
        _simulate_setup,
        3,
        sizes=_simulation_size,
        # The one case whose Callgrind runs from the same starting state
        # have differed: by up to 0.0098% (169 instructions per repetition)
        # on CI, where every other case repeated exactly. Its limit is the
        # default 0.4% plus four times that difference.
        tolerance=0.0045,
    ),
    Case(
        "load_calls_asap",
        "load a calibration database's shot of 32 calls with values= (asap)",
        _load_calls_asap,
        3,
        sizes=_op_count,
    ),
    Case(
        "load_calls_rcp",
        "load the same shot under one drive at a time (rcp)",
        _load_calls_rcp,
        3,
        sizes=_op_count,
    ),
    Case(
        "load_calls_delayed",
        "load a shot of 116 calls on drive lines of other delays (asap)",
        _load_calls_delayed,
        3,
        sizes=_op_count,
    ),
    Case(
        "load_kept_loop",
        "load a loop of 1000 rounds kept as a loop, with a measured if (asap)",
        _load_kept_loop,
        3,
        sizes=_op_count,
    ),
    Case(
        "load_bytecode",
        "load a compiled program of 300 rounds written out, given as bytecode",
        _load_bytecode,
        3,
        sizes=_op_count,
    ),
    Case(
        "rebind_amplitude",
        "rebind() of an amplitude on the loaded shot (nothing scheduled again)",
        _rebind_amplitude,
        200,
        sizes=_op_count,
    ),
    Case(
        "walk_tree_tone_changes",
        "the walk's tree of 64 qudits x 40 rounds, two bound tone changes a round",
        _walk_tree_tone_changes,
        3,
        sizes=_tree_nodes,
    ),
    Case(
        "first_idle_replacement",
        "the first idle replacement in the process: a small job's system, kernels, "
        "compile with a fill of calibrated X gates, lower and export",
        _first_idle_replacement,
        1,
        0,
        sizes=_event_count,
    ),
    Case(
        "rebind_definitions_same_timing",
        "rebind_definitions() of cx with another shape on the loaded shot (no schedule)",
        _rebind_definitions_same_timing,
        10,
        sizes=_op_count,
    ),
    Case(
        "rebind_definitions_length",
        "rebind_definitions() of a longer cx on the loaded shot (scheduled again)",
        _rebind_definitions_length,
        5,
        sizes=_op_count,
    ),
    # The first cases with a coupling line (_without_coupling_lines): after
    # every case without one but the last two.
    Case(
        "without_coupling_lines",
        "backends._without_coupling_lines() of 32 flux CZs (a copy without their coupling lines)",
        _without_coupling_lines,
        20,
        sizes=_twin_size,
    ),
    Case(
        "without_coupling_lines_rolled",
        "backends._without_coupling_lines() of 32 flux CZs kept as a loop of 32 rounds",
        _without_coupling_lines_rolled,
        20,
        sizes=_twin_size,
    ),
    # Last, so that every case before them runs as it did without them. Both
    # are small (100 rounds): each runs STEADY_WARMUP times under Valgrind
    # before it is measured, and at 500 and 1000 rounds the two took the
    # gate from 5 to 23 minutes.
    Case(
        "compile_kept_requests",
        "compile 100 rounds kept as a loop of requests on a link of 2 slots (alap)",
        _kept_requests,
        1,
        1,
        sizes=_op_count,
    ),
    Case(
        "compile_constant_tone_chains",
        "compile 100 drives written out, each after 8 constant phase shifts of its tone",
        _constant_tone_chains,
        5,
        sizes=_op_count,
    ),
    Case(
        "replace_definition_kernels",
        "QuantumSystem.replace(mlir_definitions=...) of three kernels, one with an int length",
        _replace_definition_kernels,
        10,
    ),
    Case(
        "compile_kept_retunes",
        "compile a kept loop of 3 rounds of 40 phase and frequency shifts, each before a measured if",
        _kept_retunes,
        5,
        sizes=_op_count,
    ),
    Case(
        "compile_kept_retune_chain",
        "compile a kept loop of 3 rounds of 200 phase and frequency shifts in a row, then a readout and a drive, written out in the round",
        _kept_retune_chain,
        5,
        sizes=_op_count,
    ),
    Case(
        "compile_kept_phases_then_retune",
        "compile a kept loop of 3 rounds of 10 blocks of 40 phase shifts, a frequency shift and a drive (alap)",
        _kept_phases_then_retune,
        5,
        sizes=_op_count,
    ),
    Case(
        "compile_kept_retune_loops",
        "compile 40 kept loops in a row, each of 3 rounds that retune, read out and drive",
        _kept_retune_loops,
        5,
        sizes=_op_count,
    ),
    Case(
        "compile_kept_phase_loops",
        "compile a kept loop of 3 rounds of 200 loops of 2 phase shifts, then a frequency shift and a drive",
        _kept_phase_loops,
        5,
        sizes=_op_count,
    ),
    Case(
        "export_to_controller_v2",
        "controller /2 program of 64 readouts with feedback",
        _export_to_controller_v2,
        3,
        sizes=_json_bytes,
    ),
    Case(
        "export_to_controller_v2_sampled",
        "controller /2 program of 16 readouts with feedback, with envelope samples",
        _export_to_controller_v2_sampled,
        3,
        sizes=_json_bytes,
    ),
)


def _structural() -> dict[str, dict[str, int]]:
    """Each case's program sizes: those its ``sizes`` reads from one run's
    result, and ``packed_bytes``, the packed programs the run traced."""
    traced: list[int] = []
    get_buffer = packed_ir_builder.PackedIRBuilder.get_buffer

    def counting(self: Any) -> Any:
        buffer = get_buffer(self)
        traced.append(len(buffer) * buffer.itemsize)
        return buffer

    packed_ir_builder.PackedIRBuilder.get_buffer = counting  # type: ignore[method-assign]
    try:
        out = {}
        for case in CASES:
            op = case.setup()
            traced.clear()
            result = op(0)
            sizes = dict(case.sizes(result)) if case.sizes else {}
            if traced:
                sizes["packed_bytes"] = sum(traced)
            out[case.name] = sizes
        return out
    finally:
        packed_ir_builder.PackedIRBuilder.get_buffer = get_buffer  # type: ignore[method-assign]


# Runs of a warmed case before it is measured: an instruction run once per
# operation is specialized again only after 52 misses. With 60, the medians
# of 11 states were within 0.31% of those with 120 (two medians differ that
# much), where the cases' own warmups left bind_cached 0.6% from 60's.
STEADY_WARMUP = 60

# The interpreter keeps one int object for each of -5 to 256 and makes a new
# one for any other: a process-wide counter (an itertools.count, such as the
# compile cache's ticks) that has passed 256 makes and frees an int on every
# next(). Every counter of the package is moved past them before the cases,
# as in a process that has run a while, so that a case does not measure
# whether the cases before it moved a counter that far.
SMALL_INTS = 257


# What the earlier cases freed stays in the allocator, and a case's
# allocations then take, merge and sort it (malloc_consolidate walked 1,630
# free chunks in simulate_setup after the other cases, 108 alone: 5% of its
# count); and glibc raises its mmap and trim thresholds when a mapped chunk
# is freed, so whether a large block is mapped depends on what was freed
# before. Before each case is measured, _settle_heap sets both thresholds to
# glibc's defaults, fixed; empties its cache of small chunks (it takes as
# many of each cached size as the cache keeps, and frees them after the
# case); merges the free chunks and gives back what it can (malloc_trim);
# and has them sorted into their bins (one request larger than any cached
# size), so that the case does not pay for what the cases before it freed.
# CPython's small-object allocator (pymalloc) is settled after it, in the
# measuring mode: every size class starts in one pool with one block in use
# and the others free in address order, its other pools full (marks.c,
# perf_gate_settle_pymalloc); and from before the package is imported, its
# arenas are mapped on 1 MiB boundaries (perf_gate_align_arenas), so that a
# free costs the same wherever its arena was mapped. Without them, a module
# change that did no work in first_idle_replacement moved it by 0.3%:
# _PyObject_Free and _PyObject_Realloc, called as often, cost about 4
# instructions more per call from 9 of the 11 starting states, against 3.
HEAP_CACHED_SIZES = 64  # glibc's tcache: chunks of 32 to 1040 bytes
HEAP_CACHED_COUNT = 7  # its default count per size
HEAP_SORT_REQUEST = 64 << 10  # above the cache, below the mmap threshold
M_TRIM_THRESHOLD, M_MMAP_THRESHOLD = -1, -3  # mallopt's parameters
HEAP_THRESHOLD = 128 << 10  # glibc's default for both


def _settle_heap(pymalloc: Any = None) -> Callable[[], None]:
    """Settles glibc's heap and then, given the marks library (``_pymalloc``),
    CPython's small-object allocator (marks.c), last, so that nothing the
    settling allocates in Python is left in it. Returns what frees the
    blocks they took, to call after the case."""
    import ctypes

    libc = ctypes.CDLL(None)
    trim = getattr(libc, "malloc_trim", None)
    held = []
    if trim is not None:
        libc.malloc.restype = ctypes.c_void_p
        libc.malloc.argtypes = [ctypes.c_size_t]
        libc.free.argtypes = [ctypes.c_void_p]
        libc.mallopt(M_TRIM_THRESHOLD, HEAP_THRESHOLD)
        libc.mallopt(M_MMAP_THRESHOLD, HEAP_THRESHOLD)
        # A request of 16 k + 8 bytes takes a chunk of 16 k + 16, cache size k.
        held = [
            libc.malloc(16 * k + 8)
            for k in range(1, HEAP_CACHED_SIZES + 1)
            for _ in range(HEAP_CACHED_COUNT)
        ]
        trim(0)
        libc.free(libc.malloc(HEAP_SORT_REQUEST))

    def release() -> None:
        if pymalloc is not None:
            pymalloc.perf_gate_release_pymalloc()
        for pointer in held:
            libc.free(pointer)

    if pymalloc is not None:
        status = pymalloc.perf_gate_settle_pymalloc()
        if status:
            raise RuntimeError(f"perf_gate_settle_pymalloc failed ({status}): see marks.c")
    return release


def _steady_counters() -> None:
    for name, module in list(sys.modules.items()):
        if name == "cudaq_pulse" or name.startswith("cudaq_pulse."):
            for value in list(vars(module).values()):
                if isinstance(value, itertools.count):
                    for _ in range(SMALL_INTS):
                        next(value)


def _ready(case: Case, warmup: int) -> Op:
    """*case*'s operation, set up and warmed as both measuring modes run it:
    run at least *warmup* times (and at least its own warmup), with indices
    past the measured ones, so that a case of new values sees new ones.
    A case of warmup 0 (first_compile, first_idle_replacement), which
    measures a first time, is never warmed."""
    op = case.setup()
    for i in range(max(case.warmup, warmup) if case.warmup else 0):
        op(case.reps + i)
    return op


def _measured(case: Case, op: Op, pymalloc: Any, start: Any, stop: Any) -> None:
    """Counts *case*'s repetitions between *start* and *stop* (marks.c),
    from settled allocators. Between the end of the settling and *start*,
    nothing is allocated or freed in the small-object allocator: the blocks
    the settling of the case before took are freed (by its ``release``,
    which goes with this call) before this one settles, and *start* is
    bound before."""
    gc.collect()
    release = _settle_heap(pymalloc)
    gc.disable()
    start()
    for i in range(case.reps):
        op(i)
    stop(case.name.encode())
    gc.enable()
    release()


def _measure(library: str, only: set[str] | None, warmup: int = STEADY_WARMUP) -> dict[str, int]:
    import ctypes

    marks = ctypes.CDLL(library)
    marks.perf_gate_stop.argtypes = [ctypes.c_char_p]
    start, stop = marks.perf_gate_start, marks.perf_gate_stop
    pymalloc = _pymalloc(library)
    _steady_counters()
    reps = {}
    for case in CASES:
        if only is not None and case.name not in only and case.name != "first_compile":
            continue
        op = _ready(case, warmup)
        _measured(case, op, pymalloc, start, stop)
        reps[case.name] = case.reps
    return reps


# The Python-level work of a case, counted by sys.monitoring (3.12+):
# bytecodes executed, Python functions started, and calls from Python code
# to anything else (C functions and methods, types, other callables).
PYTHON_WORK = ("bytecodes", "python_calls", "c_calls")


def _python_work(only: set[str] | None, warmup: int = STEADY_WARMUP) -> dict[str, dict[str, float]]:
    """Each case's Python-level work per repetition, to a thousandth, run
    as ``_measure`` runs the cases (natively: the callbacks would weigh on
    Callgrind's counts), or nothing before Python 3.12."""
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        return {}
    tool = monitoring.PROFILER_ID
    events = monitoring.events
    counts = [0, 0, 0]
    python = (types.FunctionType, types.MethodType)

    def on_instruction(code: object, offset: int) -> None:
        counts[0] += 1

    def on_start(code: object, offset: int) -> None:
        counts[1] += 1

    def on_call(code: object, offset: int, callable: object, arg0: object) -> None:
        if not isinstance(callable, python):
            counts[2] += 1

    monitoring.use_tool_id(tool, "perf gate")
    monitoring.register_callback(tool, events.INSTRUCTION, on_instruction)
    monitoring.register_callback(tool, events.PY_START, on_start)
    monitoring.register_callback(tool, events.CALL, on_call)
    counted = events.INSTRUCTION | events.PY_START | events.CALL
    work = {}
    _steady_counters()
    try:
        for case in CASES:
            if only is not None and case.name not in only and case.name != "first_compile":
                continue
            op = _ready(case, warmup)
            gc.collect()
            release = _settle_heap()
            gc.disable()
            counts[:] = [0, 0, 0]
            monitoring.set_events(tool, counted)
            for i in range(case.reps):
                op(i)
            monitoring.set_events(tool, 0)
            gc.enable()
            release()
            work[case.name] = {
                k: round(n / case.reps, 3) for k, n in zip(PYTHON_WORK, counts, strict=True)
            }
    finally:
        monitoring.set_events(tool, 0)
        monitoring.free_tool_id(tool)
    return work


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--structural", action="store_true", help="print program sizes and tolerances as JSON"
    )
    mode.add_argument("--measure", metavar="LIB", help="run under Callgrind with these marks")
    mode.add_argument(
        "--python-work",
        action="store_true",
        help="print each case's bytecodes, Python calls and C calls per repetition as JSON",
    )
    mode.add_argument("--list", action="store_true", help="print the cases")
    parser.add_argument("--only", nargs="+", help="measure only these cases")
    parser.add_argument(
        "--warmup",
        type=int,
        default=STEADY_WARMUP,
        help="run each warmed case at least this many times before it is measured",
    )
    parser.add_argument(
        "--state",
        type=int,
        default=0,
        help="the starting state to measure from (applied as the file is loaded)",
    )
    args = parser.parse_args()
    if args.list:
        for case in CASES:
            print(f"{case.name:28s} x{case.reps:<4d} {case.description}")
        return 0
    if args.structural:
        tolerances = {case.name: case.tolerance for case in CASES if case.tolerance is not None}
        out = {"sizes": _structural(), "tolerances": tolerances}
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    only = set(args.only) if args.only else None
    if args.python_work:
        print(json.dumps(_python_work(only, args.warmup)))
        return 0
    print(json.dumps(_measure(args.measure, only, args.warmup)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
