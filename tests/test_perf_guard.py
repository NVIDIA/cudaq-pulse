# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile-time and simulation-memory regression guard.

Skipped unless ``--run-benchmarks`` is given. Each case is timed best-of-N
and divided by a pure-Python calibration loop timed in the same process, so
the checked-in ratios transfer between machines and CI runners. A case fails
only if it is several times slower, relative to the calibration, than the
baseline in ``benchmarks/baselines/frontend_perf.json``. Refresh that file
with ``--update-perf-baseline`` after an intentional change.

Tests marked ``scaling`` compare two sizes of one program in one process
(the work counted, time or peak memory), so they hold on any machine; CI
fails on them. The Python work of each size is counted, and must be the same
or in proportion to the size; the times, which also take in native code, are
the best of many and are bounded loosely enough that a loaded runner cannot
fail them, while a cost that grows with the size still does.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse._native._cudaq_pulse_native import PulseModule
from cudaq_pulse.kernel._bytecode_normalize import _decode
from cudaq_pulse.kernel._emitter import PulseIREmitter
from cudaq_pulse.kernel._unroll import DEFAULT_UNROLL_THRESHOLD
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.ir_builder import Parameter
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

from tests._handles import Q, ladder_target
from tests._ir import python_ir
from tests._tools import missing
from tests._work import (
    bytecodes,
    cpu_seconds_each,
    native_seconds_each,
    native_shares_each,
    python_work,
    seconds_each,
)
from tests.kernel.ir_corpus import (
    bicycle_syndrome,
    dd_loop,
    parametric,
    surface_syndrome,
    tone_list_loop,
)

_guard = importlib.import_module("cudaq_pulse.kernel._guard")

pytestmark = pytest.mark.benchmark

_ROOT = Path(__file__).resolve().parents[1]
BASELINE = _ROOT / "benchmarks" / "baselines" / "frontend_perf.json"
TOLERANCE = 3.0
# A rolled loop's cost must not grow with its trip count: loops of ROLLED_TRIPS
# trips, a hundred thousand times apart, do the same Python work and take
# times within FLAT_LOOP_LIMIT of each other. Native code that went over the
# trips at a nanosecond each would add 10 ms, over 30 times a compile.
ROLLED_TRIPS = (100, 10**7)
FLAT_LOOP_LIMIT = 10.0
# A build tree stages the package in build/<dir>/python and cudaq-pulse-opt
# in build/<dir>/bin.
_BUILD_BIN = Path(pulse.__file__).parent.parent.parent / "bin"


def _best(
    fn: Callable[[], object],
    min_reps: int = 5,
    budget_s: float = 0.25,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    fn()
    best = float("inf")
    reps = 0
    deadline = time.perf_counter() + budget_s
    while reps < min_reps or (time.perf_counter() < deadline and reps < 2000):
        t0 = clock()
        fn()
        best = min(best, clock() - t0)
        reps += 1
    return best


def _assert_flat(
    what: str,
    runs: dict[int, Callable[[], object]],
    clock: Callable[[], float] = time.process_time,
) -> None:
    """The run of each size in *runs* does the same Python work, and the
    largest takes less than FLAT_LOOP_LIMIT times the smallest's time on
    *clock*, CPU time unless a run is shorter than a tick of it."""
    small, large = min(runs), max(runs)
    work = {n: python_work(runs[n]) for n in (small, large)}
    seconds = seconds_each({n: runs[n] for n in (small, large)}, clock, 20, run_s=0.125)
    assert work[large] == work[small], (what, work)
    assert seconds[large] < seconds[small] * FLAT_LOOP_LIMIT, (what, seconds)


def _assert_linear(what: str, runs: dict[int, Callable[[], object]], limit: float) -> None:
    """The run of each size in *runs* does Python work in at most proportion
    to its size, and the largest takes less than *limit* times the smallest's
    CPU time; a cost quadratic in the size takes the ratio of sizes squared.
    The runs take milliseconds, long enough for a loaded machine to stretch
    their wall-clock times unevenly; the sizes are timed in turn, so that a
    slow spell stretches both."""
    small, large = min(runs), max(runs)
    work = {n: python_work(runs[n]) for n in (small, large)}
    seconds = cpu_seconds_each({n: runs[n] for n in (small, large)}, run_s=0.25)
    for count in work[small]:
        assert work[large][count] <= work[small][count] * large / small, (what, work)
    assert seconds[large] < seconds[small] * limit, (what, seconds)


def _calibration() -> None:
    table: dict[int, float] = {}
    acc = 0.0
    for i in range(2000):
        table[i % 64] = table.get(i % 64, 0.0) + i * 0.5
        acc += len(str(i)) + table[i % 64] % 7
    assert acc > 0


def _compile_time_workloads():
    spec = importlib.util.spec_from_file_location(
        "compile_time", _ROOT / "benchmarks" / "compiler" / "compile_time.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return {name: (k, n, f) for name, k, n, f in module.WORKLOADS}


def _kernel_ir(kernel, qudit_count: int) -> Callable[[], object]:
    return lambda: python_ir(kernel, *[Q[i] for i in range(qudit_count)])


# A fresh compiled kernel holds no specializations, so these compile.
def _compile(kernel, qudit_count: int) -> Callable[[], object]:
    return lambda: pulse.compile(kernel).lower(*[Q[i] for i in range(qudit_count)])


def _fused(kernel, n: int) -> Callable[[], object]:
    return lambda: pulse.compile(kernel, passes=()).lower(Q[0:n])


def _packed_trace(kernel, n: int) -> Callable[[], object]:
    freq = {i: 5e9 for i in range(n)}
    fn = kernel.__wrapped__

    def run():
        builder = PackedIRBuilder(name="k", clock_ghz=2.0, qudit_freq_hz=freq)
        _trace_kernel_with_builder(fn, builder, [Q[0:n]])

    return run


def _cases() -> dict[str, Callable[[], object]]:
    workloads = _compile_time_workloads()
    cases = {}
    for name in ("bell", "qaoa4", "dd_cpmg8", "vqe_hea"):
        kernel, qudit_count, _ = workloads[name]
        cases[f"tier1_{name}_trace"] = _kernel_ir(kernel, qudit_count)
        cases[f"tier1_{name}_compile"] = _compile(kernel, qudit_count)
    for n in (8, 512):
        cases[f"dd_loop_n{n}"] = _kernel_ir(dd_loop(n), 1)
        cases[f"dd_loop_n{n}_compile"] = _compile(dd_loop(n), 1)
        cases[f"tone_list_loop_n{n}_compile"] = _fused(tone_list_loop(n), 2)
    surface5, n5 = surface_syndrome(5)
    surface9, n9 = surface_syndrome(9)
    bicycle, nb = bicycle_syndrome(6, 6)
    cases["surface_d5_compile"] = _fused(surface5, n5)
    cases["surface_d9_trace"] = _packed_trace(surface9, n9)
    cases["bicycle_6x6_compile"] = _fused(bicycle, nb)
    cases["parametric_compile"] = lambda: pulse.compile(parametric).lower(Q[0], 0.5, 2)
    cases["parametric_trace"] = lambda: _trace_kernel_with_builder(
        parametric.__wrapped__,
        PackedIRBuilder(name="p", clock_ghz=2.0, qudit_freq_hz={0: 5e9}),
        [Q[0], Parameter("amp", 0, "f64"), Parameter("n", 1, "i64")],
    )
    return cases


@pytest.fixture(scope="module")
def ratios() -> dict[str, float]:
    calib = _best(_calibration, min_reps=20)
    return {name: _best(run) / calib for name, run in _cases().items()}


def test_compile_time_within_baseline(ratios, request):
    if request.config.getoption("--update-perf-baseline"):
        BASELINE.write_text(
            json.dumps({k: round(v, 3) for k, v in sorted(ratios.items())}, indent=2) + "\n"
        )
    baseline = json.loads(BASELINE.read_text())
    assert sorted(baseline) == sorted(ratios)
    slow = {
        name: f"{ratio:.2f} vs baseline {baseline[name]:.2f}"
        for name, ratio in ratios.items()
        if ratio > baseline[name] * TOLERANCE
    }
    assert not slow, f"slower than {TOLERANCE}x the baseline ratio: {slow}"


def test_building_the_module_costs_less_than_tracing_the_kernel():
    kernel, qudit_count, _ = _compile_time_workloads()["bell"]
    best = {"trace_ms": float("inf"), "ffi_ms": float("inf")}
    for _ in range(50):
        metrics = _compile(kernel, qudit_count)().metrics
        for stage in best:
            best[stage] = min(best[stage], getattr(metrics, stage))
    assert best["ffi_ms"] < best["trace_ms"], best


def _compile_work(kernel, n: int, args, **options) -> dict[str, object]:
    """What compiling *kernel* does, counted: the calls the tracer
    dispatched, the ops and packed bytes it traced, and the scheduled
    module, with the trip count *n* written as ``N``."""
    work = {"calls": 0, "packed_bytes": 0}
    dispatch, get_buffer = PulseIREmitter._dispatch_call, PackedIRBuilder.get_buffer

    def counted_dispatch(self, *a, **k):
        work["calls"] += 1
        return dispatch(self, *a, **k)

    def counted_buffer(self):
        buffer = get_buffer(self)
        work["packed_bytes"] += len(buffer) * buffer.itemsize
        return buffer

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PulseIREmitter, "_dispatch_call", counted_dispatch)
        patch.setattr(PackedIRBuilder, "get_buffer", counted_buffer)
        lowered = pulse.compile(kernel, **options).lower(*args)
    work["traced_ops"] = lowered.metrics.op_count
    work["module"] = re.sub(rf"(?<!\d){n}(?!\d)", "N", lowered.mlir())
    return work


@pytest.mark.scaling
def test_retained_loop_compile_work_is_flat():
    # A loop over the unroll threshold is kept: compiling it does the same
    # work at any trip count, and no more than the unrolled loop at the
    # threshold does.
    for make, args, options in (
        (dd_loop, (Q[0],), {}),
        (tone_list_loop, (Q[0:2],), {"passes": ()}),
    ):
        retained = [_compile_work(make(n), n, args, **options) for n in (512, 4096)]
        assert retained[0] == retained[1], make.__name__
        n = DEFAULT_UNROLL_THRESHOLD
        unrolled = _compile_work(make(n), n, args, **options)
        for count in ("calls", "packed_bytes", "traced_ops"):
            assert retained[0][count] <= unrolled[count], (make.__name__, count)


def _half_unused(qudit_count: int):
    @pulse.kernel
    def kernel(qudits):
        for q in range(qudit_count):
            line = get_drive_line(qudits[q])
            if q % 2 == 0:
                drive(line, square(20, 0.1))

    return kernel


@pytest.mark.scaling
def test_verify_does_constant_work_per_unused_line(tmp_path):
    # Each unused line is one warning that names its qubit. A warning that
    # attached its op would print it, and printing an op numbers every value
    # of its function: the whole program per unused line. cudaq-pulse-opt
    # shows the warnings that compiles from Python drop.
    opt = shutil.which("cudaq-pulse-opt", path=str(_BUILD_BIN)) or shutil.which("cudaq-pulse-opt")
    if opt is None:
        missing("cudaq-pulse-opt", "cudaq-pulse-opt is not built or on PATH")
    wide = ladder_target(2000).qudits
    for n in (500, 2000):
        module = tmp_path / f"half_unused_{n}.mlir"
        module.write_text(pulse.compile(_half_unused(n), passes=()).lower(wide[0:n]).mlir())
        stderr = subprocess.run(
            [opt, "--pulse-verify", str(module), "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        ).stderr
        warnings = re.findall(r"^\S+: warning: (.*)$", stderr, re.M)
        assert warnings == [
            f"drive line allocated but never used (qudit {q})" for q in range(1, n, 2)
        ]
        # The message, the source line and its caret: nothing attached.
        assert stderr.count("\n") == 3 * len(warnings), stderr[:2000]


def _scaled_chain(n: int) -> str:
    """Pulse MLIR of *n* drives on one line, each on the waveform before it
    scaled once more: the waveform of drive i is i scales deep."""
    lines = [
        "func.func @main() {",
        "  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit",
        "  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)",
        "  %c40 = arith.constant 40 : i64",
        "  %amp = arith.constant 0.1 : f64",
        "  %zero = arith.constant 0.0 : f64",
        "  %half = arith.constant 0.5 : f64",
        "  %w0 = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !pulse.waveform",
    ]
    for i in range(1, n + 1):
        lines.append(
            f"  %w{i} = pulse.scale %w{i - 1}, %half : !pulse.waveform, f64 -> !pulse.waveform"
        )
        lines.append(
            f"  %d{i}, %t{i} = pulse.drive %d{i - 1}, %w{i}, %t{i - 1} : !pulse.drive_line, "
            "!pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone"
        )
    lines += ["  return", "}", ""]
    return "\n".join(lines)


@pytest.mark.scaling
@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_drives_on_waveforms_scaled_from_each_other_are_scheduled_in_linear_time(
    schedule, tmp_path
):
    # A scaled waveform lasts what the one it scales lasts. Following the
    # scales back for every drive, each time a pass asks, is the square of
    # the drives: 64 times the time for 8 times the drives. CPU time on one
    # thread: the wall-clock time of a pool of threads on a loaded machine
    # stretched 8 times the drives to 27 times the time.
    opt = shutil.which("cudaq-pulse-opt", path=str(_BUILD_BIN)) or shutil.which("cudaq-pulse-opt")
    if opt is None:
        missing("cudaq-pulse-opt", "cudaq-pulse-opt is not built or on PATH")
    seconds = {}
    for n in (2000, 16000):
        module = tmp_path / f"scaled_chain_{n}.mlir"
        module.write_text(_scaled_chain(n))
        out = tmp_path / f"scheduled_{n}.mlir"
        command = [opt, "--mlir-disable-threading", f"--pulse-schedule-{schedule}"]
        # The starts: test/Python/perf_guard_scaled_chain.py.
        seconds[n] = _child_cpu_seconds([*command, str(module), "-o", str(out)])
    assert seconds[16000] < seconds[2000] * 8 * TOLERANCE, seconds


@pytest.mark.scaling
def test_compiling_a_kernel_that_reads_a_dict_is_flat_in_its_size():
    def program(n: int):
        table = dict.fromkeys(map("entry{}".format, range(n)), [0.1, 40])
        namespace = {"table": table}
        exec(
            "def kernel(q):\n"
            "    line = get_drive_line(q)\n"
            "    entry = table['entry7']\n"
            "    drive(line, square(entry[1], entry[0]))\n",
            namespace,
        )
        kernel = pulse.kernel(namespace["kernel"])
        compiled = pulse.compile(kernel)
        # Past the call that upgrades the guard: a call measures the steady state.
        for _ in range(1 + _guard.UPGRADE_AFTER):
            compiled.lower(Q[0])
        return lambda: pulse.compile(kernel).lower(Q[0]), lambda: compiled.lower(Q[0])

    # Copying a million entries, or hashing them, takes some 10 ms.
    programs = {n: program(n) for n in (16, 10**6)}
    _assert_flat("compile", {n: runs[0] for n, runs in programs.items()})
    # A cached call takes under a microsecond, so it is timed a hundred at a
    # time: the first of each hundred finds the caches cold from the other size.
    calls = {n: lambda call=runs[1]: [call() for _ in range(100)] for n, runs in programs.items()}
    _assert_flat("call", calls)


@pytest.mark.scaling
def test_a_wide_sync_traces_in_linear_time():
    wide = ladder_target(4000).qudits

    def program(n: int):
        @pulse.kernel
        def kernel(qudits):
            lines = [get_drive_line(q) for q in qudits]
            sync(*lines)
            for line in lines:
                drive(line, square(8, 0.1))

        return lambda: pulse.compile(kernel).lower(wide[0:n])

    # Eight times the lines: about 8x the time when linear, 64x when not.
    _assert_linear("trace", {n: program(n) for n in (500, 4000)}, 16)


@pytest.mark.scaling
def test_building_a_transmon_lattice_is_linear_in_its_size():
    # The dressed frequencies wait for their first read: building one is
    # flat per qudit, as atom_array and cat_chain are, not a dense n x n solve.
    # Each build is a system of its own name, so no table is reused.
    names = iter(range(10**9))

    def build(n: int):
        lattice = pulse.systems.transmon_lattice(n)
        return lambda: lattice.replace(name=f"lattice-{next(names)}").qudits

    # Eight times the qudits: about 8x the time when linear, 512x for the solve.
    _assert_linear("build", {n: build(n) for n in (200, 1600)}, 16)


@pytest.mark.scaling
def test_augmented_assignments_are_decoded_in_linear_time():
    def decoding(n: int):
        scope = {}
        exec("def f(x):\n" + "    x += 1\n" * n + "    return x\n", scope)
        code = scope["f"].__code__
        return lambda: _decode(code)

    # Eight times the assignments: about 8x the time when linear, 64x when
    # the instruction after each is looked for from the first.
    _assert_linear("decode", {n: decoding(n) for n in (1000, 8000)}, 16)


@pytest.mark.scaling
def test_comprehensions_are_decoded_in_linear_time():
    def decoding(n: int):
        scope = {}
        exec("def f(x):\n" + "    y = [x + j for j in range(2)]\n" * n + "    return y\n", scope)
        code = scope["f"].__code__
        return lambda: _decode(code)

    # An inlined comprehension has an exception-table entry (Python 3.12 to
    # 3.15), and this code has no try or with block. Eight times the
    # comprehensions: 8x the instructions when linear, 17x when every entry
    # is looked for among all of them, which ran on one line and so showed
    # in neither the lines nor the calls.
    runs = {n: decoding(n) for n in (100, 800)}
    steps = {n: bytecodes(run) for n, run in runs.items()}
    assert steps[800] <= steps[100] * 8, steps
    _assert_linear("decode", runs, 16)


@pytest.mark.scaling
def test_a_method_of_an_object_that_reaches_many_is_traced_in_linear_time():
    class Link:
        def __init__(self, following):
            self.following = following

        def amplitude(self):
            return 0.1 if self.following is None else 0.2

    def program(n: int):
        head = Link(None)
        for _ in range(n - 1):
            head = Link(head)

        @pulse.kernel
        def kernel(qudits):
            line = get_drive_line(qudits[0])
            drive(line, square(8, head.amplitude()))

        return _packed_trace(kernel, 1)

    # Whether the method is a pulse helper is looked for in every object
    # its own reaches. Eight times the objects: 8x the work when linear,
    # 64x when each is compared with those before it.
    _assert_linear("trace", {n: program(n) for n in (500, 4000)}, 16)


@pytest.mark.scaling
def test_an_if_costs_what_its_arms_change_not_the_lines_held_in_lists():
    # A readout and a measurement-conditioned if per qudit, with every line
    # held in a list: each if puts back the list slots its arms wrote, not
    # every list the kernel holds.
    wide = ladder_target(1600).qudits

    def program(n: int):
        @pulse.kernel
        def kernel(qudits):
            lines = [get_drive_line(q) for q in qudits]
            reads = [get_readout_line(q) for q in qudits]
            for i in range(len(lines)):
                sync(reads[i], lines[i])
                m = readout(reads[i], square(40, 0.05))
                if m:
                    drive(lines[i], square(8, 0.1))

        return lambda: pulse.compile(kernel).lower(wide[0:n])

    # Eight times the ifs and lines: about 8x the time when linear, 64x when not.
    _assert_linear("trace", {n: program(n) for n in (200, 1600)}, 16)


@pulse.kernel
def _reset_one(lines, reads, i):
    m = readout(reads[i], square(40, 0.05))
    if m:
        drive(lines[i], square(8, 0.1))


@pytest.mark.scaling
def test_an_if_in_a_called_kernel_costs_what_its_arms_change():
    # As above, with each if in a kernel the round calls: the trace's first
    # if is then inside a call, and the ifs after it still put back only
    # what their arms wrote.
    wide = ladder_target(1600).qudits

    def program(n: int):
        @pulse.kernel
        def kernel(qudits):
            lines = [get_drive_line(q) for q in qudits]
            reads = [get_readout_line(q) for q in qudits]
            for i in range(len(lines)):
                _reset_one(lines, reads, i)

        return lambda: pulse.compile(kernel).lower(wide[0:n])

    _assert_linear("trace", {n: program(n) for n in (200, 1600)}, 16)


@pytest.mark.scaling
def test_a_further_name_of_a_list_of_lines_costs_an_if_what_one_of_a_list_of_numbers_does():
    # Measurement-conditioned ifs over a list of lines that further names
    # hold: each if keeps one record of the list and puts it back once, so a
    # further name of it costs an if what a further name of a list of
    # numbers does (the if still looks at each name once). With a record for
    # each name, it cost over three times that.
    def program(n: int, held: str):
        source = (
            "def k(q, r):\n"
            "    lines = [get_drive_line(r)]\n"
            "    numbers = [0.1, 0.2]\n"
            "    probe = get_readout_line(q)\n"
            + "".join(f"    n{i} = {held}\n" for i in range(n))
            + "    for _ in range(24):\n"
            "        if readout(probe, square(40, 0.05)):\n"
            "            drive(lines[0], square(8, numbers[0]))\n"
            "        else:\n"
            "            drive(lines[0], square(8, numbers[1]))\n"
        )
        scope = dict(vars(pulse))
        exec(compile(source, f"<{n} names of {held}>", "exec"), scope)
        kernel = pulse.kernel(scope["k"], unroll_threshold=10_000)
        return lambda: pulse.compile(kernel).lower(Q[0], Q[1])

    # What 240 further names add to the Python work of the 24 ifs.
    added = {}
    for held in ("lines", "numbers"):
        work = {n: python_work(program(n, held)) for n in (16, 256)}
        added[held] = {count: work[256][count] - work[16][count] for count in work[16]}
    for count in ("lines", "calls"):
        assert added["lines"][count] <= added["numbers"][count] * 1.5, (count, added)


def _called_long_line(n: int) -> str:
    """Pulse MLIR of a function of *n* 8-cycle drives on one line, scheduled
    one after the other, and a kernel that calls it once."""
    types = "!pulse.drive_line, !pulse.tone"
    lines = [
        "module {",
        f"  func.func private @long(%d0: !pulse.drive_line, %t0: !pulse.tone) -> ({types})"
        f" attributes {{pulse.length_cycles = {8 * n} : i64,"
        " pulse.schedule_state = #pulse.schedule_state<timed>} {",
        "    %c8 = arith.constant 8 : i64",
        "    %amp = arith.constant 0.1 : f64",
        "    %zero = arith.constant 0.0 : f64",
        "    %w = pulse.square %c8, %amp, %zero : i64, f64, f64 -> !pulse.waveform",
    ]
    lines += [
        f"    %d{i}, %t{i} = pulse.drive %d{i - 1}, %w, %t{i - 1} <{{duration_cycles = 8 : i64,"
        f" start_cycles = {8 * (i - 1)} : i64}}> : !pulse.drive_line, !pulse.waveform,"
        f" !pulse.tone -> {types}"
        for i in range(1, n + 1)
    ]
    lines += [
        f"    return %d{n}, %t{n} : {types}",
        "  }",
        "  func.func @kernel(%q: !pulse.qudit) {",
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({types})",
        f"    %x:2 = pulse.call @long(%a, %at) : ({types}) -> ({types})",
        "    return",
        "  }",
        "}",
        "",
    ]
    return "\n".join(lines)


@pytest.mark.scaling
def test_the_events_of_a_called_function_with_a_long_line_are_listed_in_linear_time():
    # The tree of a module with calls numbers the line of each operation of
    # a called function by the argument its line comes from. Following the
    # line back to the argument for every operation is the square of the
    # operations on the line: 10,000 times the time for 100 times the
    # operations.
    from cudaq_pulse._native import _cudaq_pulse_native as native

    def module(n: int):
        scheduled = native.MLIRPipeline().parse_to_module(_called_long_line(n))
        scheduled.schedule("asap")
        nodes, definitions, qudits = scheduled.event_tree(0)
        assert len(nodes) == 1 and nodes[0][0] == "call" and len(qudits) == 1
        assert len(definitions["long"]) == n
        assert {node[1] for node in definitions["long"]} == {0}
        return scheduled

    runs = {n: lambda m=module(n): m.event_tree(0) for n in (1000, 100_000)}  # noqa: B008
    _assert_linear("event_tree", runs, 100 * TOLERANCE)


@pytest.mark.scaling
def test_the_events_of_a_long_line_are_listed_in_linear_time():
    def program(n: int):
        @pulse.kernel
        def kernel(q):
            line = get_drive_line(q)
            for i in range(n):
                drive(line, square(8 + 0 * i, 0.1))

        # Without fuse_pulses, every drive is an event of its own.
        return pulse.compile(kernel, passes=("verify",), unroll_threshold=100_000).lower(Q[0])

    # Eight times the drives: about 10x the time when linear, 64x when not.
    runs = {n: lambda m=program(n): m.schedule for n in (2000, 16000)}  # noqa: B008
    _assert_linear("schedule", runs, 8 * TOLERANCE)


@pytest.mark.scaling
def test_a_rolled_round_with_branches_is_not_scheduled_pair_by_pair_of_lines():
    from cudaq_pulse.controller import ReadoutLine
    from cudaq_pulse.quantum_systems import PhysicalQudit

    def scheduled(n: int) -> float:
        # A round of n qudits on controllers of seven, kept as a loop: one
        # sync joins every line, neighbours are synced in pairs, and every
        # second qudit is read out and driven again where its result is set.
        groups = [list(range(k, min(n, k + 7))) for k in range(0, n, 7)]
        controllers = [
            Controller(
                clock_ghz=2.0,
                drive_lines=g,
                readout_lines=[ReadoutLine(g, max_concurrent_tones=len(g))],
                supports=["play", "readout", "wait", "sync", "branch", "loop"],
                feedback_latency_cycles=400,
                peer_latency_cycles=400,
            )
            for g in groups
        ]
        system = pulse.quantum_system(
            name=f"round{n}",
            qudits={i: PhysicalQudit(i, 4.5e9 + 1.0e3 * i, 37.7, 9.2) for i in range(n)},
            control_system=ControlSystem(controllers=controllers, reference_clock_ghz=2.0),
        )

        def kernel():
            # Made anew for each compile: a kernel keeps what it compiled.
            @pulse.kernel
            def rounds(qudits):
                for _ in range(1000):
                    lines = [get_drive_line(q) for q in qudits]
                    for line in lines:
                        drive(line, square(48, 0.25))
                    sync(*lines, *[get_readout_line(q) for q in qudits])
                    for first in (0, 1):
                        for i in range(first, n - 1, 2):
                            sync(get_drive_line(qudits[i]), get_drive_line(qudits[i + 1]))
                            drive(get_drive_line(qudits[i]), square(48, 0.25))
                    for i in range(0, n, 2):
                        line = get_drive_line(qudits[i])
                        answer = get_readout_line(qudits[i])
                        sync(line, answer)
                        if readout(answer, square(1000, 0.05)):
                            drive(line, square(48, 0.25))

            return rounds

        return min(
            pulse.compile(kernel(), quantum_system=system)
            .lower(system.qudits[0:n])
            .metrics.schedule_ms
            for _ in range(3)
        )

    # Four times the qudits: the conditions are four times as many and each
    # reads four times the lines. Pairing the lines of every condition with
    # the lines it decides takes 64 times as long; the stage as a whole has
    # parts that take 16.
    small, large = scheduled(100), scheduled(400)
    assert large < small * 8 * TOLERANCE, (small, large)


@pytest.mark.scaling
def test_a_round_on_many_controllers_is_checked_in_linear_time():
    from cudaq_pulse.controller import ReadoutLine, _compile_check
    from cudaq_pulse.quantum_systems import PhysicalQudit

    def program(n: int):
        # A round of n qudits on controllers of seven, kept as a loop: a
        # drive on every qudit, one sync of every line, and every second
        # qudit read out and driven again where its result is set.
        groups = [list(range(k, min(n, k + 7))) for k in range(0, n, 7)]
        controllers = [
            Controller(
                clock_ghz=2.0,
                drive_lines=g,
                readout_lines=[ReadoutLine(g, max_concurrent_tones=len(g))],
                supports=["play", "readout", "wait", "sync", "branch", "loop"],
                feedback_latency_cycles=400,
                peer_latency_cycles=400,
            )
            for g in groups
        ]
        system = pulse.quantum_system(
            name=f"checked{n}",
            qudits={i: PhysicalQudit(i, 4.5e9 + 1.0e3 * i, 37.7, 9.2) for i in range(n)},
            control_system=ControlSystem(controllers=controllers, reference_clock_ghz=2.0),
        )

        @pulse.kernel
        def rounds(qudits):
            for _ in range(1000):
                lines = [get_drive_line(q) for q in qudits]
                for line in lines:
                    drive(line, square(48, 0.25))
                sync(*lines, *[get_readout_line(q) for q in qudits])
                for i in range(0, n, 2):
                    line = get_drive_line(qudits[i])
                    answer = get_readout_line(qudits[i])
                    sync(line, answer)
                    if readout(answer, square(1000, 0.05)):
                        drive(line, square(48, 0.25))

        lowered = pulse.compile(rounds, quantum_system=system).lower(system.qudits[0:n])
        machine = lowered.options.machine
        # The check compiling makes of the program against its control system.
        return lambda: _compile_check(lowered, machine.controller, machine._system)

    # Eight times the qudits and the controllers: about 8x the time when
    # each controller is checked on its own pulses, 64x when each is checked
    # on a copy of every controller's.
    _assert_linear("a round's check", {n: program(n) for n in (70, 560)}, 8 * TOLERANCE)


@pytest.mark.scaling
def test_rounds_around_repeats_of_a_call_cost_the_same_at_any_count_of_either():
    @pulse.classical(max_latency_ns=60)
    def decide(bits: pulse.Bits) -> bool:
        return True

    def program(repeats: int):
        times = repeats // 20

        @pulse.kernel
        def rounds(q):
            d = get_drive_line(q)
            r = get_readout_line(q)
            for _ in range(times):
                if decide.submit([readout(r, square(32, 0.05))]).result():
                    drive(d, square(24, 0.1))
                for _ in range(repeats):
                    if decide.submit([readout(r, square(32, 0.05))]).result():
                        drive(d, square(40, 0.1))

        # A fresh compiled kernel holds no specializations, so this compiles.
        return lambda: pulse.compile(rounds).lower(Q[0])

    # Both loops are kept as loops, and the classical check takes each call
    # as one run over both: 100 rounds of 2,000 repeats and 800 rounds of
    # 16,000 are the same work. With one of the two loops walked, eight
    # times its trips took eight times as long, or 64.
    _assert_flat("rounds of repeats", {n: program(n) for n in (2_000, 16_000)})


@pytest.mark.scaling
def test_a_loop_of_many_calls_is_counted_in_flight_in_linear_time():
    from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline

    from tests.classical.test_check_in_flight import _loop

    def program(calls: int, last: int):
        # One loop of 100 iterations with *calls* calls in its body, one
        # after the other, each held past the next two; the last of them
        # for *last* cycles more.
        held = [50] * (calls - 1) + [50 + last]
        text = _loop(100, 20 * calls, [(20 * i, held[i]) for i in range(calls)])

        def run():
            module = MLIRPipeline().parse_to_module(text)
            try:
                module.run_passes(["pulse-classical-check"])
            except RuntimeError:
                pass

        return run

    # Eight times the calls: about 8x the time when the runs of the loop
    # are taken in order, 64x when each is compared with every other. The
    # same with the last call held into the loop's next period, so that the
    # ends lie in two periods.
    for what, last in (("calls in flight", 0), ("a call held over", 100)):
        runs = {n: program(n, last) for n in (1_000, 8_000)}
        _assert_linear(what, runs, 8 * TOLERANCE)


@pytest.mark.scaling
def test_calls_with_branches_on_their_answers_are_timed_in_linear_time():
    from cudaq_pulse.quantum_systems import PhysicalQudit

    @pulse.classical(max_latency_ns=60)
    def decide(bits: pulse.Bits) -> bool:
        return True

    controllers = [Controller(clock_ghz=2.0, drive_lines=[i], readout_lines=[i]) for i in range(2)]
    system = pulse.quantum_system(
        name="calls",
        qudits={i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2) for i in range(2)},
        control_system=ControlSystem(controllers=controllers, reference_clock_ghz=2.0),
        clock_ghz=2.0,
    )

    def program(n: int):
        @pulse.kernel
        def kernel(qudits):
            line = get_drive_line(qudits[0])
            answer = get_readout_line(qudits[0])
            for i in range(n):
                if decide.submit([readout(answer, square(32 + 0 * i, 0.05))]).result():
                    drive(line, square(40, 0.1))

        # A fresh compiled kernel holds no specializations, so this compiles.
        return lambda: pulse.compile(kernel, quantum_system=system, unroll_threshold=100_000).lower(
            system.qudits[0:2]
        )

    # On several controllers a call's budget takes the controllers that play
    # what uses its answer: the line a branch on it drives, through every
    # branch after it. Eight times the calls: about 8x the time when the
    # branches are followed once for all calls, 64x when once per call.
    _assert_linear("calls", {n: program(n) for n in (250, 2000)}, 8 * TOLERANCE)


@pytest.mark.scaling
def test_answers_in_nested_rounds_are_followed_once_per_loop_body():
    from cudaq_pulse.classical import Link
    from cudaq_pulse.quantum_systems import PhysicalQudit

    @pulse.classical(max_latency_ns=90, link="decoder")
    def flagged(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
        return [m[0]]

    n, depth, rounds = 64, 2, 40
    half = n // 2
    # Two loops of forty rounds, kept, around a readout, a call and a branch
    # on its answer per qudit; the drive lines of each half of the qudits
    # are synced in a chain, so a line reaches the next one a round later.
    asked = "flagged.submit([readout(r[{0}], square(20, 0.05))]).result()[0]"
    lines = ["def nested(qudits):"]
    lines += ["    d = [get_drive_line(q) for q in qudits]"]
    lines += ["    r = [get_readout_line(q) for q in qudits]"]
    pad = "    "
    for _ in range(depth):
        lines.append(f"{pad}for _ in range({rounds}):")
        pad += "    "
    for q in range(n):
        lines.append(f"{pad}if {asked.format(q)}:")
        lines.append(f"{pad}    drive(d[{q}], square(16, 0.1))")
    for low in (0, half):
        lines += [f"{pad}sync(d[{q}], d[{q + 1}])" for q in range(low + half - 2, low - 1, -1)]
    source = compile("\n".join(lines), "<nested rounds>", "exec")

    def program(controllers: int):
        each = n // controllers
        system = pulse.quantum_system(
            name=f"nested{controllers}",
            qudits={i: PhysicalQudit(i, 5.0e9 + 1.0e6 * i, 50.0, 30.0) for i in range(n)},
            control_system=ControlSystem(
                controllers=[
                    Controller(
                        drive_lines=range(k * each, (k + 1) * each),
                        readout_lines=range(k * each, (k + 1) * each),
                    )
                    for k in range(controllers)
                ],
                links={"decoder": Link(fixed_ns=10, per_controller=True)},
                reference_clock_ghz=0.25,
            ),
        )

        def run():
            # Made anew for each compile: a kernel keeps what it compiled.
            scope = dict(vars(pulse), flagged=flagged)
            exec(source, scope)
            kernel = pulse.kernel(unroll_threshold=0)(scope["nested"])
            compiled = pulse.compile(kernel, quantum_system=system, schedule="asap")
            return compiled.lower(system.qudits[0:n])

        return run

    # On two controllers each call runs on the controller its answer is used
    # on, found by following the answer's line through the syncs and the
    # rounds of the loops, 1,600 in all. With each loop's body walked once
    # that is a small part of the scheduling, which one controller does
    # without it; walked once per round of both loops it is several times
    # that scheduling.
    seconds = native_seconds_each({k: program(k) for k in (1, 2)}, repeats=3)
    assert seconds[2] < seconds[1] * TOLERANCE, seconds


@pytest.mark.scaling
def test_the_pulses_at_once_are_counted_in_linear_time():
    from cudaq_pulse._concurrency import violations
    from cudaq_pulse.quantum_systems import PhysicalQudit

    @pulse.kernel
    def together(qudits):
        for q in qudits:
            drive(get_drive_line(q), square(40, 0.1))

    def program(n: int):
        # Every drive is in flight at once, and the limit lets them be.
        control = ControlSystem(
            controllers=[Controller(drive_lines=range(n), readout_lines=range(n))],
            max_concurrent_drives=n,
        )
        qudits = {i: PhysicalQudit(i, 5.0e9 + 1.0e3 * i, 50.0, 30.0) for i in range(n)}
        system = pulse.quantum_system(name=f"wide{n}", qudits=qudits, control_system=control)
        lowered = pulse.compile(together, quantum_system=system, schedule="asap").lower(
            system.qudits[0:n]
        )
        return lambda: violations(lowered)

    # Eight times the drives: about 8x the time when linear, 64x when each
    # drive is counted against every other in flight.
    _assert_linear("at once", {n: program(n) for n in (500, 4000)}, 8 * TOLERANCE)


@pytest.mark.scaling
def test_the_pulses_of_a_round_kept_as_a_loop_are_bounded_in_linear_time():
    from cudaq_pulse._concurrency import violations
    from cudaq_pulse.quantum_systems import PhysicalQudit

    @pulse.kernel
    def rounds(qudits):
        for _ in range(1000):
            for q in qudits:
                drive(get_drive_line(q), square(40, 0.1))

    def program(n: int):
        # Every drive of a round is in flight at once, and the limit lets
        # them be: the bound on what a round plays settles it.
        control = ControlSystem(
            controllers=[Controller(drive_lines=range(n), readout_lines=range(n))],
            max_concurrent_drives=n,
        )
        qudits = {i: PhysicalQudit(i, 5.0e9 + 1.0e3 * i, 50.0, 30.0) for i in range(n)}
        system = pulse.quantum_system(name=f"round{n}", qudits=qudits, control_system=control)
        lowered = pulse.compile(rounds, quantum_system=system, schedule="asap").lower(
            system.qudits[0:n]
        )
        return lambda: violations(lowered)

    # Eight times the drives: about 8x the time when linear, 64x when each
    # drive is summed with every other in flight.
    _assert_linear("a round's bound", {n: program(n) for n in (500, 4000)}, 8 * TOLERANCE)


@pytest.mark.scaling
def test_the_values_of_a_long_list_are_bound_in_linear_time():
    @pulse.kernel
    def stream(q, amplitudes: list[float], count: int):
        line = get_drive_line(q)
        for i in range(count):
            drive(line, square(20, amplitudes[i]))

    compiled = pulse.compile(stream)
    turn = [0]

    def bind(count: int):
        def run():
            # Other values each time: a call's module is kept by its values.
            turn[0] += 1
            values = [float((i + turn[0]) % 7) / 8 for i in range(count)]
            return compiled.lower(Q[0], values, count).mlir()

        return run

    # Eight times the values: about 10x the time when linear, 64x when what
    # the values reach is gathered once per value.
    _assert_linear("bind", {n: bind(n) for n in (1000, 8000)}, 8 * TOLERANCE)


def _doubled(first: str, line: str, last: str, times: int, **names: object) -> Callable[[], object]:
    """A compile, traced afresh at every call, of a kernel that sets a value
    with *first*, runs *line* on it *times* times and uses it with *last*."""
    turn = [0]

    def run():
        turn[0] += 1
        source = (
            f"def k(q, x: float):\n    d = get_drive_line(q)\n    unused = {turn[0]}\n"
            f"    {first}\n" + f"    {line}\n" * times + last
        )
        scope = dict(vars(pulse))
        scope.update(names)
        exec(compile(source, f"<doubled {times}>", "exec"), scope)
        return pulse.compile(pulse.kernel(scope["k"])).lower(Q[0], 2.0**-times)

    return run


@pytest.mark.scaling
def test_a_wait_length_that_doubles_a_term_is_traced_in_linear_time():
    # v = v + v uses the line before it twice: written out, six more lines
    # are 64 times the terms. Each walk of the value visited them all. The
    # sizes are small so that this fails and does not hang.
    runs = {
        n: _doubled("v = x * 1.0", "v = v + v", "    wait(d, v, bounds=(0, 4000))\n", n)
        for n in (6, 12)
    }
    _assert_linear("trace", runs, 2 * TOLERANCE)
    # The error for the length names each line once: a megabyte written out.
    with pytest.raises(ValueError) as raised:
        pulse.compile(pulse.kernel(_doubled_kernel(16))).lower(Q[0], 1.0)
    assert len(str(raised.value)) < 1000


def _doubled_kernel(times: int):
    source = (
        "def k(q, x: float):\n    d = get_drive_line(q)\n    v = x * 1.0\n"
        + "    v = v + v\n" * times
        + "    wait(d, v, bounds=(0, 4000))\n"
    )
    scope = dict(vars(pulse))
    exec(compile(source, f"<doubled {times}>", "exec"), scope)
    return scope["k"]


@pytest.mark.scaling
@pytest.mark.parametrize(
    ("line", "sizes"), [("c = c & c", (6, 12)), ("c = (c | c) & (c | e)", (4, 8))]
)
def test_a_condition_that_doubles_a_condition_is_traced_in_linear_time(line, sizes):
    @pulse.classical(max_latency_ns=50, name="perf_doubled_flag")
    def flag(x: float) -> bool:
        return x > 1.0

    first = "c = flag.submit(x).result(); e = flag.submit(x + 1.0).result(); c = c & e"
    last = "    if c:\n        drive(d, square(40, 0.1))\n"
    # The second line uses the one before it three times: 81 times the
    # terms for four more lines.
    runs = {n: _doubled(first, line, last, n, flag=flag) for n in sizes}
    _assert_linear("trace", runs, 2 * TOLERANCE)


@pytest.mark.scaling
def test_the_uses_of_a_line_in_the_arms_of_nested_ifs_are_checked_in_linear_time():
    # Each leaf of a tree of ifs nested `depth` deep reads out on one line:
    # 2**depth uses of it, no two on one path, which verify checks.
    def program(depth: int):
        source = ["def kernel(qs):", "    rm = get_readout_line(qs[1])"]
        source += ["    r = get_readout_line(qs[0])"]
        source += [f"    m{d} = readout(rm, square(40, 0.05))" for d in range(depth)]
        source.append("    sync(rm, r)")

        def tree(d: int, indent: str) -> None:
            if d == depth:
                source.append(f"{indent}readout(r, square(400, 0.05))")
                return
            source.append(f"{indent}if m{d}:")
            tree(d + 1, indent + "    ")
            source.append(f"{indent}else:")
            tree(d + 1, indent + "    ")

        tree(0, "    ")
        namespace: dict[str, object] = {}
        exec("\n".join(source) + "\n", namespace)
        kernel = pulse.kernel(namespace["kernel"])
        device = ladder_target(2)
        return lambda: pulse.compile(kernel, quantum_system=device, passes=("verify",)).lower(
            device.qudits[0:2]
        )

    # Eight times the uses: about 8x the time when linear, 64x when every two
    # of them are compared.
    seconds = native_seconds_each({d: program(d) for d in (7, 10)}, ("run_passes",))
    assert seconds[10] < seconds[7] * 8 * TOLERANCE, seconds


@pytest.mark.scaling
def test_the_values_measured_ifs_choose_are_lowered_in_linear_time():
    # Each step drives at the amplitude an if on a readout chose: a select,
    # whose drive is copied into the arms of an if on the readout.
    def program(steps: int):
        source = ["def kernel(q):", "    d = get_drive_line(q)", "    r = get_readout_line(q)"]
        source += [
            "    if readout(r, square(100, 0.05)):",
            "        amp = 0.3",
            "    else:",
            "        amp = 0.1",
            "    sync(d, r)",
            "    drive(d, square(40, amp))",
        ] * steps
        namespace: dict[str, object] = {}
        exec("\n".join(source) + "\n", namespace)
        kernel = pulse.kernel(namespace["kernel"])
        return lambda: pulse.compile(kernel).lower(Q[0])

    # Eight times the steps: about 8x the time when linear, 64x when each
    # select lowered looks over all those lowered before it.
    seconds = native_seconds_each({n: program(n) for n in (500, 4000)}, ("lower_selects",))
    assert seconds[4000] < seconds[500] * 8 * TOLERANCE, seconds


@pytest.mark.scaling
def test_rcp_takes_a_lane_in_logarithmic_time():
    def program(lanes: int):
        machine = ControlSystem(max_concurrent_drives=lanes)

        @pulse.kernel
        def kernel(qudits):
            for q in qudits:
                line = get_drive_line(q)
                for i in range(400):
                    drive(line, square(8 + 0 * i, 0.1))

        return lambda: pulse.compile(
            kernel,
            schedule="rcp",
            control_system=machine,
            passes=("verify",),
            unroll_threshold=100_000,
        ).lower(Q[0:16])

    # 128 times the lanes, of which the 16 lines never take more than 16:
    # about the same time when a pulse takes a lane in logarithmic time,
    # several times more when it compares every lane.
    seconds = native_seconds_each({lanes: program(lanes) for lanes in (64, 8192)})
    assert seconds[8192] < seconds[64] * 2.5, seconds


@pytest.mark.scaling
def test_a_long_program_is_exported_and_checked_in_linear_time():
    limits = Controller(
        instruction_cycles=2,
        detectors={0: 0},
        max_frequencies_per_line=2,
        waveform_memory_samples=10**9,
        feedback_latency_cycles=1,
    )
    machine = ControlSystem(controllers=[limits])

    def program(n: int):
        @pulse.kernel
        def kernel(q):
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
            kernel, schedule="rcp", control_system=machine, unroll_threshold=100_000
        )
        return compiled.lower(Q[0])

    # Eight times the events: about 8x the time when linear, 64x when not.
    runs = {n: program(n).export_to_controller for n in (500, 4000)}
    _assert_linear("export", runs, 8 * TOLERANCE)


@pytest.mark.scaling
def test_every_qudits_dressed_level_2_is_found_in_linear_time():
    from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
    from cudaq_pulse.quantum_systems.base import dressed_frequencies, dressed_level_energy

    # Chains of eight qudits side by side: each qudit's level 2 is worked
    # out among its own chain, so eight times the qudits is eight times the
    # work, unless finding a qudit's group reads every coupling.
    def systems(n: int):
        qudits = {
            q: PhysicalQudit(q, 5.0e9 + 60e6 * (q % 8), 30.0, 20.0, anharmonicity_hz=-250e6)
            for q in range(n)
        }
        couplings = [Coupling((q, q + 1), 5e6) for q in range(n - 1) if q % 8 != 7]
        made = []
        # One for python_work's first call, one for the call it counts: a
        # system of its own each, whose 0-1 table is made beforehand.
        for k in range(2):
            qs = pulse.quantum_system(name=f"chains-{n}-{k}", qudits=qudits, couplings=couplings)
            assert dressed_frequencies(qs._description) is not None
            made.append(qs._description)

        def run() -> None:
            description = made.pop(0)
            for q in range(n):
                dressed_level_energy(description, q, 2)

        return run

    small, large = 64, 512
    work = {n: python_work(systems(n)) for n in (small, large)}
    for count in work[small]:
        assert work[large][count] <= work[small][count] * large / small, work


def _sweep(compiled, sweep: list[float], monkeypatch) -> None:
    """Lower *compiled* at each length of *sweep*: after the first, none may
    trace the kernel or build a native module, and each shares the first's.

    These count what a compile does rather than time it, so a loaded runner
    can't fail them. What binding a new value costs is measured by
    tools/perf-gate.py (bind_new_value)."""
    from cudaq_pulse import compiler
    from cudaq_pulse.kernel import bytecode_bridge

    first = compiled.lower(Q[0], sweep[0])
    work = {"traces": 0, "modules": 0}
    trace, builder = bytecode_bridge._trace_kernel_with_builder, compiler.PulseModuleBuilder

    def counted_trace(*args, **kwargs):
        work["traces"] += 1
        return trace(*args, **kwargs)

    def counted_builder():
        work["modules"] += 1
        return builder()

    monkeypatch.setattr(bytecode_bridge, "_trace_kernel_with_builder", counted_trace)
    monkeypatch.setattr(compiler, "PulseModuleBuilder", counted_builder)
    lowered = [compiled.lower(Q[0], tau) for tau in sweep[1:]]
    monkeypatch.undo()

    assert work == {"traces": 0, "modules": 0}
    assert compiled.cache_info().compiled == 1
    assert all(low._module is first._module for low in lowered)
    assert [low.arguments for low in lowered] == [(tau,) for tau in sweep[1:]]


@pytest.mark.scaling
def test_a_rolled_loop_is_checked_and_exported_rolled_in_constant_time():
    limits = Controller(
        instruction_cycles=2,
        detectors={0: 0},
        max_frequencies_per_line=2,
        waveform_memory_samples=10**9,
    )
    machine = ControlSystem(controllers=[limits])

    def program(n: int):
        @pulse.kernel
        def kernel(q):
            line = get_drive_line(q)
            probe = get_readout_line(q)
            for _ in range(n):
                drive(line, gaussian(16, 0.1, 4.0))
                shift_phase(line.tone, 0.1)
                sync(line, probe)
                readout(probe, square(40, 0.05))
                sync(probe, line)

        return kernel

    compiles, exports, size = {}, {}, {}
    for n in ROLLED_TRIPS:
        kernel = program(n)
        compiles[n] = lambda k=kernel: pulse.compile(k, control_system=machine).lower(Q[0])
        lowered = compiles[n]()
        exports[n] = lambda m=lowered: m.export_to_controller(version=2)
        size[n] = len(json.dumps(lowered.export_to_controller(version=2)))
    # The same cost at any trip count when the loop stays rolled.
    _assert_flat("compile", compiles)
    _assert_flat("export", exports)
    small, large = ROLLED_TRIPS
    assert size[large] < size[small] + 64, size


@pytest.mark.scaling
@pytest.mark.parametrize("runs_loops", [True, False], ids=["runs_loops", "unrolls_loops"])
def test_a_kept_loop_is_counted_against_max_instructions_in_constant_time(runs_loops):
    # A thousand rounds and ten million: the instructions a controller
    # holds are counted from the walk that keeps the loop rolled, its body
    # once or times its rounds, as max_pulses counts drives and readouts.
    supports = (
        None if runs_loops else [c for c in pulse.Capability if c is not pulse.Capability.LOOP]
    )
    most = 100 if runs_loops else 10**8
    machine = ControlSystem(controllers=[Controller(max_instructions=most, supports=supports)])

    def program(n: int):
        @pulse.kernel
        def kernel(q):
            line = get_drive_line(q)
            for _ in range(n):
                drive(line, square(16, 0.1))
                wait(line, 8)

        return kernel

    compiles = {}
    for n in (1_000, 10_000_000):
        kernel = program(n)
        compiles[n] = lambda k=kernel: pulse.compile(k, control_system=machine).lower(Q[0])
        compiles[n]()
    _assert_flat("compile", compiles)


@pytest.mark.scaling
def test_the_segments_of_a_rolled_loop_that_opens_none_are_found_in_constant_time():
    @pulse.classical(max_latency_ns=20, link=0)
    def tune(x: float) -> float:
        return x

    @pulse.classical(max_latency_ns=20, latency_mode="blocking", link=0)
    def hold(x: float) -> float:
        return x

    def program(n: int, call: Any):
        @pulse.kernel
        def kernel(q):
            line = get_drive_line(q)
            for _ in range(n):
                drive(line, square(8, 0.1))
                wait(line, 16)
            drive(line, square(8, call.submit(0.1).result()))

        return kernel

    # A call after the loop, whose answer opens no segment or one: the loop
    # opens none, and its iterations are not walked to find that.
    for call, segments in ((tune, 1), (hold, 2)):
        runs = {}
        for n in ROLLED_TRIPS:
            lowered = pulse.compile(program(n, call), schedule="asap", unroll_threshold=0).lower(
                Q[0]
            )
            assert len(lowered.segments()) == segments
            runs[n] = lowered.segments
        _assert_flat(f"segments, {segments}", runs)

    def inside(n: int):
        @pulse.kernel
        def kernel(q):
            line = get_drive_line(q)
            for _ in range(3):
                for _ in range(n):
                    drive(line, square(8, 0.1))
                    wait(line, 16)
                drive(line, square(8, hold.submit(0.1).result()))

        return kernel

    # A loop that opens none inside one that opens a segment in every
    # iteration: the outer loop is walked, the inner one passed over each time.
    runs = {}
    for n in ROLLED_TRIPS:
        lowered = pulse.compile(inside(n), schedule="asap", unroll_threshold=0).lower(Q[0])
        assert len(lowered.segments()) == 4
        runs[n] = lowered.segments
    _assert_flat("segments, inside", runs)


@pytest.mark.scaling
def test_duration_budgets_of_a_rolled_loop_are_checked_in_constant_time():
    @pulse.kernel(schedule="asap", max_duration_cycles=1000)
    def cycle(q):
        line = get_drive_line(q)
        probe = get_readout_line(q)
        drive(line, gaussian(16, 0.1, 4.0))
        sync(line, probe)
        readout(probe, square(40, 0.05))

    def program(n: int):
        @pulse.kernel(max_duration_cycles=10**9)
        def kernel(q):
            for _ in range(n):
                cycle(q)

        return kernel

    runs = {n: lambda k=program(n): pulse.compile(k).lower(Q[0]) for n in ROLLED_TRIPS}  # noqa: B008
    _assert_flat("compile", runs)


@pytest.mark.scaling
def test_a_waveform_memory_of_a_rolled_loop_is_checked_in_constant_time():
    from cudaq_pulse.controller import check

    limits = Controller(waveform_memory_samples=4096, waveform_memory="shared")

    def program(n: int):
        @pulse.kernel
        def kernel(q):
            line = get_drive_line(q)
            for _ in range(n):
                drive(line, gaussian(16, 0.1, 4.0))
                drive(line, square(8, 0.2))
                shift_phase(line.tone, 0.1)

        return kernel

    runs = {}
    for n in ROLLED_TRIPS:
        lowered = pulse.compile(program(n)).lower(Q[0])
        assert check(lowered, limits) == []
        runs[n] = lambda m=lowered: check(m, limits)
    _assert_flat("check", runs)


@pytest.mark.scaling
def test_a_wait_length_sweep_compiles_once(monkeypatch):
    @pulse.kernel
    def t1(q, tau: float):
        d = get_drive_line(q)
        r = get_readout_line(q)
        drive(d, square(40, 0.1))
        wait(d, tau)
        sync(d, r)
        readout(r, square(100, 0.05))

    _sweep(pulse.compile(t1), [float(4 * i + 1) for i in range(1000)], monkeypatch)


@pytest.mark.scaling
def test_exporting_a_call_again_does_not_specialize_again(monkeypatch):
    @pulse.kernel
    def pulses(q, amp: float):
        d = get_drive_line(q)
        for _ in range(16):
            drive(d, gaussian(40, amp, 10.0))
            shift_phase(d.tone, 0.1)

    # Every specialization goes through PulseModule.specialize (or
    # specialize_placed), which keeps the module it builds once the same
    # values come a second time and returns that module from then on. A
    # module it returns that no earlier call returned is one it built: the
    # modules are counted rather than the exports timed, so a loaded runner
    # can't fail this.
    compiled = pulse.compile(pulses, unroll_threshold=100_000)
    returned: list[object] = []

    def kept(method: Callable[..., object]) -> Callable[..., object]:
        def call(*args: object, **kwargs: object) -> object:
            module = method(*args, **kwargs)
            returned.append(module)
            return module

        return call

    def built(amp: float) -> int:
        before = len(returned)
        compiled.lower(Q[0], amp).export_to_controller()
        made = 0
        for i in range(before, len(returned)):
            made += all(returned[i] is not earlier for earlier in returned[:i])
        return made

    for name in ("specialize", "specialize_placed"):
        monkeypatch.setattr(PulseModule, name, kept(getattr(PulseModule, name)))
    exports = {"new": [built(0.1), built(0.2)], "again": [built(0.5) for _ in range(4)]}
    monkeypatch.undo()

    # Each export of new values specializes once, which shows the count sees
    # it; once 0.5 has come twice its module is kept, and its later exports
    # build none.
    assert exports["new"] == [1, 1], exports
    assert exports["again"][2:] == [0, 0], exports
    assert compiled.lower(Q[0], 0.5)._concrete() is compiled.lower(Q[0], 0.5)._concrete()


@pytest.mark.scaling
def test_a_sweep_of_a_wait_from_an_answer_and_a_float_compiles_once(monkeypatch):

    @pulse.classical(max_latency_ns=50, name="perf_offset")
    def offset(x: float) -> float:
        return x

    @pulse.kernel
    def t1(q, tau: float):
        d = get_drive_line(q)
        r = get_readout_line(q)
        drive(d, square(40, 0.1))
        wait(d, offset.submit(8.0).result() + tau, bounds=(0, 8000))
        sync(d, r)
        readout(r, square(100, 0.05))

    _sweep(pulse.compile(t1), [float(4 * i + 1) for i in range(1000)], monkeypatch)


@pytest.mark.scaling
def test_a_loop_that_hands_each_answer_to_the_next_call_compiles_in_linear_time():

    @pulse.classical(max_latency_ns=50, name="perf_next_tau")
    def next_tau(x: float) -> float:
        return 2.0 * x

    def program(n: int):
        @pulse.kernel
        def adaptive(q, tau0: float):
            d = get_drive_line(q)
            tau = tau0
            for _ in range(n):
                tau = next_tau.submit(tau).result()
                drive(d, square(40, 0.1))
                wait(d, tau, bounds=(16, 4000))

        return lambda: pulse.compile(adaptive).lower(Q[0], 10.0)

    # Twice the rounds: about 2x the time when linear. The scheduler asks for
    # each wait's length; a walk from it through the calls behind it, by each
    # call's link and by its argument, took 2^10 times the time for ten more
    # rounds. The sizes are small so that this fails and does not hang.
    _assert_linear("compile", {n: program(n) for n in (10, 20)}, 2 * TOLERANCE)


# Peak memory a simulation of two qutrits may add: their 9 x 9 density matrix
# and operators are tiny, so this only fails if the space grows with the
# qudits' indices (3^14 states for qudits 13 and 3).
SIMULATE_MEMORY_LIMIT_MB = 64

_SIMULATE_PAIRS = """
import json, resource, sys
import cudaq_pulse as pulse

q = pulse.quantum_system("transmon_surface17").qudits


@pulse.kernel
def pair(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, gaussian(40, 0.08, 10.0))
    drive(db, gaussian(40, 0.03, 10.0))


scale = 1 if sys.platform == "darwin" else 1024
growth = {}
for a, b in json.loads(sys.argv[1]):
    lowered = pair.lower(q[a], q[b])
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = pulse.simulate(lowered, levels=3, t_end=2.0)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    growth[f"{a},{b}"] = [list(result.dims), (after - before) * scale / 2**20]
print(json.dumps(growth))
"""


@pytest.mark.scaling
def test_simulating_a_high_index_pair_takes_little_memory(tmp_path):
    script = tmp_path / "simulate_pairs.py"
    script.write_text(_SIMULATE_PAIRS)
    pairs = [(13, 3), (16, 8), (9, 1)]
    out = subprocess.run(
        [sys.executable, str(script), json.dumps(pairs)],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    growth = json.loads(out.stdout)
    assert {k: dims for k, (dims, _) in growth.items()} == {f"{a},{b}": [3, 3] for a, b in pairs}
    assert all(mb < SIMULATE_MEMORY_LIMIT_MB for _, mb in growth.values()), growth


# ── Classical calls ──────────────────────────────────────────────────────────


def _classical_benchmarks():
    spec = importlib.util.spec_from_file_location(
        "classical_calls", _ROOT / "benchmarks" / "classical" / "classical_calls.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.scaling
def test_calls_compile_schedule_and_report_in_linear_time():
    bench = _classical_benchmarks()
    q = bench._device().qudits[0]
    compiles, reports = {}, {}
    for n in (1000, 8000):
        kernel = bench.many_calls(n, 4)
        compiles[n] = lambda k=kernel: pulse.compile(k, schedule="asap").lower(q)
        lowered = compiles[n]()
        reports[n] = lowered.classical_report
        assert len(lowered.classical_report()) == n
    # 8x the calls: linear is 8x, quadratic 64x.
    _assert_linear("compile", compiles, 16)
    _assert_linear("report", reports, 16)
    seconds = seconds_each(
        {"events": lambda m=lowered: m.schedule, "report": lowered.classical_report},
        time.process_time,
        run_s=0.125,
    )
    assert seconds["events"] < seconds["report"] * 4, seconds


def test_a_cached_kernel_that_calls_lowers_in_microseconds():
    bench = _classical_benchmarks()
    dev = bench._device()
    q = dev.qudits[0]
    compiled = pulse.compile(bench.decoded_reset, quantum_system=dev)
    compiled.lower(q)
    per_call = _best(lambda: [compiled.lower(q) for _ in range(100)], 5) / 100
    assert compiled.cache_info().compiled == 1
    assert per_call < 100e-6, per_call


def test_a_call_adds_little_to_simulation_on_the_same_timeline():
    bench = _classical_benchmarks()
    dev = bench._device(t1_us=20.0)
    q = dev.qudits[0]
    plain = pulse.compile(bench.waiting_reset, quantum_system=dev).lower(q)
    called = pulse.compile(bench.decoded_reset, quantum_system=dev).lower(q)
    plus = [2**-0.5, 2**-0.5]
    seconds = seconds_each(
        {
            "plain": lambda: pulse.simulate(plain, initial_state=plus, levels=2, dt_ns=0.5),
            "called": lambda: pulse.simulate(called, initial_state=plus, levels=2, dt_ns=0.5),
        },
        time.perf_counter,
        repeats=3,
        run_s=0,
    )
    a, b = seconds["plain"], seconds["called"]
    # Both take well under a millisecond, so allow the call's own binding and
    # rescheduling (about 0.3 ms) on top.
    assert b < 1.25 * a + 2e-3, (a, b)


@pytest.mark.scaling
def test_a_readout_beside_calls_weighs_each_outcome_once(monkeypatch):
    from cudaq_pulse.runtime import simulate as simulation

    @pulse.classical(max_latency_ns=200, name="perf_weighed_gain")
    def gain(bits: pulse.Bits) -> float:
        return 0.1 * bits[0]

    def program(n: int):
        source = "def kernel(q):\n    line = get_drive_line(q)\n    probe = get_readout_line(q)\n"
        source += (
            "    drive(line, square(8, 0.07))\n"
            "    sync(line, probe)\n"
            "    m = readout(probe, square(16, 0.05))\n"
            "    sync(probe, line)\n"
            "    drive(line, square(8, gain.submit([m]).result()))\n"
        ) * n
        scope = dict(vars(pulse), gain=gain)
        exec(compile(source, f"<{n} readouts>", "exec"), scope)
        return pulse.compile(pulse.kernel(scope["kernel"])).lower(Q[0])

    weight = simulation._Backend.weight
    weighed = dict.fromkeys((1, 4), 0)
    for n in weighed:
        lowered = program(n)

        def counted(state: object, n: int = n) -> float:
            weighed[n] += 1
            return weight(state)

        monkeypatch.setattr(simulation._Backend, "weight", staticmethod(counted))
        pulse.simulate(lowered, levels=2, dt_ns=0.5, shots_count=1, seed=3, branches="sampled")
        monkeypatch.undo()
    # One shot follows one path: each further readout projects the state on
    # its two levels and takes the weight of each once. Taking them again
    # for the probabilities and for the outcome followed made it five.
    assert weighed[4] - weighed[1] == 3 * 2, weighed


@pytest.mark.scaling
def test_compiling_calls_takes_little_memory_per_call():
    import tracemalloc

    bench = _classical_benchmarks()
    q = bench._device().qudits[0]
    peaks = {}
    for n in (500, 4000):
        kernel = bench.many_calls(n, 1)
        pulse.compile(kernel, schedule="asap").lower(q)
        tracemalloc.start()
        pulse.compile(kernel, schedule="asap").lower(q)
        peaks[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    per_call = (peaks[4000] - peaks[500]) / 3500
    assert per_call < 2048, per_call


@pytest.mark.scaling
def test_a_segment_costs_the_emulator_export_one_call():
    from cudaq_pulse.classical import wire
    from cudaq_pulse.compiler import Segment

    @pulse.kernel
    def kernel(q):
        drive(get_drive_line(q), square(8, 0.1))

    lowered = pulse.compile(kernel).lower(Q[0])

    def exporting(n: int):
        segments = [Segment(0, "start", -1, 0, 0, 0)]
        segments += [Segment(k, "wait", 0, 100 * k, 0, None) for k in range(1, n)]
        program = ((segments, [None, *range(n - 1)]), ())
        return lambda: wire._export(lowered, False, None, program)

    # The segments alone, with no events and no calls: each further one
    # costs the export one call, where copying it field by field with
    # dataclasses.asdict took about 30.
    runs = {n: exporting(n) for n in (100, 800)}
    work = {n: python_work(run) for n, run in runs.items()}
    assert work[800]["calls"] - work[100]["calls"] <= 700, work
    assert len(runs[800]()["segments"]) == 800
    _assert_linear("segments", runs, 16)


def _if_chain(n):
    src = (
        "def k(a, b):\n    da = get_drive_line(a)\n    db = get_drive_line(b)\n"
        "    m = readout(get_readout_line(b), square(40, 0.05))\n"
        + "    if m:\n        shift_phase(da.tone, 0.1)\n    else:\n        wait(db, 8)\n" * n
        + "    drive(da, square(40, 0.1))\n"
    )
    scope = dict(vars(pulse))
    exec(compile(src, f"<{n} ifs>", "exec"), scope)
    return pulse.kernel(scope["k"], unroll_threshold=0)


@pytest.mark.scaling
def test_tracing_measured_ifs_takes_little_memory_per_if():
    # Each if's arms stop where they join: that end was written into a new
    # copy of the whole function's instructions, kept for every if, so a
    # function of n ifs held n copies of n ifs' instructions.
    import tracemalloc

    peaks = {}
    for n in (300, 2400):
        kernel = _if_chain(n)
        pulse.compile(kernel).lower(Q[0], Q[1])
        tracemalloc.start()
        pulse.compile(_if_chain(n)).lower(Q[0], Q[1])
        peaks[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    # About 12 KB an if (the if's own IR); 300 KB an if at 2,400 ifs when
    # each kept its copy.
    per_if = (peaks[2400] - peaks[300]) / 2100
    assert per_if < 65536, per_if


def _measured_line(n):
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for i in range(n):
            drive(d, square(8 + 0 * i, 0.1))
            shift_phase(d.tone, 0.1)
            sync(d, r)
            readout(r, square(40, 0.05))
            sync(d, r)

    return pulse.compile(k, unroll_threshold=100_000).lower(Q[0])


def test_walking_a_long_program_along_a_path_is_linear():
    # Every drive's frame comes from its tone, threaded through every op on
    # the line before it: following that chain back from each drive was
    # quadratic in the program's length.
    walks, exports = {}, {}
    for n in (500, 4000):
        lowered = _measured_line(n)
        module = lowered._concrete().simulation_module(*lowered.options.schedule_args())
        walks[n] = lambda m=module: m.next_measurement([])
        exports[n] = lowered.export_to_controller
    # 8x the ops: linear is 8x, quadratic 64x.
    _assert_linear("walk", walks, 16)
    _assert_linear("export", exports, 16)


def test_a_long_idle_simulates_in_constant_time():
    @pulse.kernel
    def idle(q, wait_cycles: int):
        d = get_drive_line(q)
        drive(d, square(40, 0.157))
        wait(d, wait_cycles)

    dev = ladder_target(1)
    compiled = pulse.compile(idle, quantum_system=dev)
    q = dev.qudits[0]
    short, long = compiled.lower(q, 2_000), compiled.lower(q, 400_000)
    times = seconds_each(
        {"1 us": lambda: pulse.simulate(short), "200 us": lambda: pulse.simulate(long)},
        time.perf_counter,
        repeats=3,
        run_s=0,
    )
    assert times["200 us"] < 3 * times["1 us"] + 0.01, times


@pytest.mark.scaling
def test_drives_apart_from_each_other_simulate_in_linear_time():
    def train(n: int):
        @pulse.kernel
        def kernel(q):
            line = get_drive_line(q)
            for _ in range(n):
                drive(line, square(8, 0.1))
                wait(line, 16)

        return kernel

    runs = {}
    for n in (32, 256):
        lowered = pulse.compile(train(n), schedule="asap", unroll_threshold=10**6).lower(Q[0])
        runs[n] = lambda m=lowered: pulse.simulate(m, levels=2, backend="cpu", dt_ns=0.5, seed=0)
    # 8x the drives, each stepped with its own terms: linear is 8x; asking
    # every term at every drive is 64x.
    _assert_linear("simulate", runs, 16)


def test_an_adaptive_loop_of_fifty_rounds_simulates_one_path_per_shot():
    from cudaq_pulse.classical import Link

    @pulse.classical(max_latency_ns=200, link="controller")
    def next_wait(bit: pulse.Bits, w: float) -> float:
        return min(max(w * (1.5 if bit[0] else 0.75), 40.0), 200_000.0)

    @pulse.kernel
    def rounds(q, n: int):
        d = get_drive_line(q)
        r = get_readout_line(q)
        w = 20_000.0
        drive(d, square(40, 0.157))
        wait(d, 20_000)
        for _ in range(n):
            sync(d, r)
            m = readout(r, square(200, 0.05))
            w = next_wait.submit([m], w).result()
            sync(d, r)
            if m:
                drive(d, square(40, 0.157))
            drive(d, square(40, 0.157))
            wait(d, w, bounds=(40, 200_000))

    machine = ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8)})
    dev = ladder_target(1)
    lowered = pulse.compile(rounds, quantum_system=dev, control_system=machine).lower(
        dev.qudits[0], 50
    )
    seconds = _best(
        lambda: pulse.simulate(lowered, shots_count=1, seed=1, branches="sampled", dt_ns=0.125),
        2,
        0,
    )
    # Following all 2^50 paths is out of reach; one path takes about 0.1 s.
    assert seconds < 2.0, seconds


def _coupled_rounds(pumped: bool):
    """Rounds of drives, a sync and two Zs beside a coupling line, unrolled:
    at baseband, or with the line played at its tone, which follows the Zs."""
    from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit
    from cudaq_pulse.quantum_systems.tuning import Table

    if pumped:
        qs = pulse.quantum_system(
            name="pumped_pair",
            qudits={
                0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
                1: PhysicalQudit(1, 8.0e9, 0.0, 0.0, anharmonicity_hz=None),
            },
            couplings=[Coupling((0, 1), 0.0, operator=_two_photon, control=_linear_pump)],
            model=OscillatorModel(levels={0: 4, 1: 3}),
        )
    else:
        qs = pulse.quantum_system(
            name="tuned_pair",
            qudits={
                0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
                1: PhysicalQudit(1, 5.3e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
            },
            couplings=[Coupling((0, 1), 3.0e6, control=Table((-1.0, 0.0, 1.0), (2e6, 3e6, 4e6)))],
        )

    @pulse.kernel
    def rounds(a, b, n: int, toned: int):
        d0 = get_drive_line(a)
        d1 = get_drive_line(b)
        c = get_coupling_line(a, b)
        for i in range(n):
            drive(d0, square(16, 0.01 * (i * i % 7)))
            sync(d0, d1, c)
            shift_phase(d0.tone, 0.1)
            shift_phase(d1.tone, 0.2)
            if toned:
                drive(c, square(16, 0.1), tone=c.tone)
            else:
                drive(c, square(16, 0.1))
            drive(d1, square(16, 0.1))

    def program(n: int) -> Callable[[], object]:
        # Compiled anew at each run: a lowered program is kept for its
        # arguments.
        return lambda: (
            pulse.compile(rounds, quantum_system=qs, unroll_threshold=1_000_000)
            .lower(qs.qudits[0], qs.qudits[1], n, int(pumped))
            .mlir()
        )

    return program


def _two_photon(a, b):
    return a @ a @ b.conj().T


def _linear_pump(amplitude):
    return 2.0e6 * amplitude


@pytest.mark.scaling
@pytest.mark.parametrize("pumped", [False, True])
def test_phase_changes_beside_a_coupling_line_compile_in_linear_time(pumped):
    # Each Z beside a coupling line asks whether a coupling line's tone
    # follows its tone: a walk of the module for each is the square of the
    # Zs, 64 times the time for 8 times the rounds.
    program = _coupled_rounds(pumped)
    _assert_linear("coupled rounds", {n: program(n) for n in (200, 1600)}, 16)


@pytest.mark.scaling
def test_a_pump_tone_compiles_in_the_time_of_a_baseband_coupling_line():
    # The checks of a drive at a coupling line's tone find where its line
    # and tone were acquired: walked back once for each value, the rounds
    # compile in about the time of the same rounds at baseband; walked back
    # from each pulse, in twice it at 1,600 rounds and three times it at
    # 3,200, the walks growing with the square of the rounds. They are native
    # code: the Python work is counted, the CPU time the best of several,
    # the two programs taken in turn. At 1,600 rounds and under 1.3 times,
    # a shared macOS runner once measured 1.39.
    runs = {pumped: _coupled_rounds(pumped)(3200) for pumped in (False, True)}
    work = {pumped: python_work(runs[pumped]) for pumped in runs}
    for count in work[False]:
        assert work[True][count] <= work[False][count] * 1.5, (count, work)
    seconds = cpu_seconds_each(runs, run_s=0.25)
    assert seconds[True] < 2 * seconds[False], seconds


def _pumped_kept_loops(synced: bool, loops: int, inner: int = 0):
    """A program of *loops* kept loops in a row after a pump, each round a
    storage drive, a Z on the storage and a pump; with *synced*, a sync of
    the three lines between the drive and the Z (one period on every line),
    else rounds of other lengths on the storage and the pump; with *inner*,
    each round is an inner kept loop of that many rounds that also drives
    the buffer. Returns a run for a number of rounds."""
    from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

    qs = pulse.quantum_system(
        name="pumped_pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, 8.0e9, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=_two_photon, control=_linear_pump)],
        model=OscillatorModel(levels={0: 4, 1: 3}),
    )
    body = ["drive(d0, square(16, 0.1))"]
    body += ["drive(d1, square(48, 0.02))"] if inner else []
    body += ["sync(d0, d1, c)"] if synced else []
    body += ["shift_phase(d0.tone, 0.1)", "drive(c, square(40 if inner else 48, 0.1), tone=c.tone)"]
    if inner:
        body = [f"for _ in range({inner}):"] + ["    " + line for line in body]
    lines = [
        "def loops(a, b, rounds: int):",
        "    d0 = get_drive_line(a)",
        "    d1 = get_drive_line(b)",
        "    c = get_coupling_line(a, b)",
        "    drive(c, square(16, 0.1), tone=c.tone)",
    ]
    for _ in range(loops):
        lines += ["    for _ in range(rounds):"] + ["        " + line for line in body]
    scope: dict[str, Any] = {}
    exec("from cudaq_pulse.ops import *\n" + "\n".join(lines), scope)
    kernel = pulse.kernel(scope["loops"], unroll_threshold=0)

    def program(rounds: int) -> Callable[[], object]:
        def run() -> object:
            text = (
                pulse.compile(kernel, quantum_system=qs)
                .lower(qs.qudits[0], qs.qudits[1], rounds)
                .mlir()
            )
            assert text.count("scf.for") == loops * (2 if inner else 1)
            assert "pulse.unplaced" not in text
            return text

        return run

    return program


_NESTED_PUMPED = """
import json, resource, sys
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit


def two_photon(a, b):
    return a @ a @ b.conj().T


qs = pulse.quantum_system(
    name="pumped_pair",
    qudits={
        0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
        1: PhysicalQudit(1, 8.0e9, 0.0, 0.0, anharmonicity_hz=None),
    },
    couplings=[Coupling((0, 1), 0.0, operator=two_photon, control=lambda x: 2.0e6 * x)],
    model=OscillatorModel(levels={0: 4, 1: 3}),
)


@pulse.kernel
def nested(a, b, rounds: int, inner: int):
    ds = get_drive_line(a)
    db = get_drive_line(b)
    p = get_coupling_line(a, b)
    t = p.tone
    drive(p, square(16, 0.1), tone=t)
    for _ in range(rounds):
        for _ in range(inner):
            drive(ds, square(16, 0.1))
            drive(db, square(48, 0.02))
            shift_phase(ds.tone, 0.1)
            drive(p, square(40, 0.1), tone=t)


def run(rounds):
    text = (
        pulse.compile(nested, quantum_system=qs, unroll_threshold=0)
        .lower(qs.qudits[0], qs.qudits[1], rounds, int(sys.argv[3]))
        .mlir()
    )
    assert text.count("scf.for") == 2 and "pulse.unplaced" not in text


scale = 1 if sys.platform == "darwin" else 1024
run(int(sys.argv[1]))
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
run(int(sys.argv[2]))
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps((after - before) * scale / 2**20))
"""


@pytest.mark.scaling
@pytest.mark.parametrize("inner", [2, 4097])
def test_a_pumped_kept_loop_around_another_is_checked_in_memory_flat_in_its_rounds(tmp_path, inner):
    # An outer kept loop whose lines move by other periods each round (16,
    # 48 and 40 cycles a round of the inner loop) is checked once its
    # values move by one step a round, not round by round: a million outer
    # rounds around 2 took 4 s and 550 MB found round by round, and around
    # 4,097, 34 s and 3.9 GB.
    script = tmp_path / "nested_pumped.py"
    script.write_text(_NESTED_PUMPED)
    out = subprocess.run(
        [sys.executable, str(script), "1000", "1000000", str(inner)],
        capture_output=True,
        text=True,
        check=True,
    )
    grown = json.loads(out.stdout.strip().splitlines()[-1])
    assert grown < 32, grown


@pytest.mark.scaling
@pytest.mark.parametrize("inner", [2, 4097])
def test_a_pumped_kept_loop_around_another_is_checked_in_time_flat_in_its_rounds(inner):
    program = _pumped_kept_loops(False, 1, inner=inner)
    _assert_flat("pumped kept loop around another", {n: program(n) for n in (1_000, 1_000_000)})


def _pumped_pair():
    from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

    return pulse.quantum_system(
        name="pumped_pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, 8.0e9, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=_two_photon, control=_linear_pump)],
        model=OscillatorModel(levels={0: 4, 1: 3}),
    )


def _outer_rounds(
    body: list[str], schedule: str, waited: bool = True
) -> Callable[[int], Callable[[], object]]:
    """A run, for a number of rounds, of a kept loop of that many rounds
    around `body` (source lines, the loop's own body), after a pump (and,
    with *waited*, a long wait on the pump's line before it)."""
    qs = _pumped_pair()
    lines = [
        "def program(a, b, x: float, y: float, rounds: int):",
        "    ds = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    p = get_coupling_line(a, b)",
        "    t = p.tone",
        "    wait(p, 60000)",
        "    drive(p, square(16, 0.1), tone=t)",
        "    for _ in range(rounds):",
    ] + ["        " + line for line in body]
    if not waited:
        lines.remove("    wait(p, 60000)")
    scope: dict[str, Any] = {}
    exec("from cudaq_pulse.ops import *\n" + "\n".join(lines), scope)
    kernel = pulse.kernel(scope["program"])

    def program(rounds: int) -> Callable[[], object]:
        def run() -> object:
            return (
                pulse.compile(kernel, quantum_system=qs, schedule=schedule, unroll_threshold=0)
                .lower(qs.qudits[0], qs.qudits[1], 0.3, -0.25, rounds)
                .mlir()
            )

        return run

    return program


def _inside(rounds: tuple[int, ...], body: list[str]) -> list[str]:
    lines, pad = [], ""
    for count in rounds:
        lines.append(f"{pad}for _ in range({count}):")
        pad += "    "
    return lines + [pad + line for line in body]


_STORAGE_ZS_AND_PUMPS = [
    "shift_phase(ds.tone, x)",
    "shift_phase(ds.tone, y)",
    "drive(p, square(60, 1.0), tone=t)",
    "drive(p, square(20, 0.5), tone=t)",
]

# A Z on the storage before inner rounds that wait on the buffer and pump:
# under alap, what the outer loop carries does not move by one step a round
# (a random program's shape).
_ROUNDS_OF_OTHER_STEPS = [
    "shift_phase(ds.tone, x)",
    "shift_phase(db.tone, 0.2)",
    "for _ in range(3):",
    "    wait(db, 40)",
    "    drive(p, square(40, 0.5), tone=t)",
    "    for _ in range(3):",
    "        drive(p, square(16, 1.0), tone=t)",
    "        wait(db, 40)",
    "        shift_phase(db.tone, 0.1)",
    "    wait(p, 20)",
    "    drive(ds, square(16, 0.05))",
    "drive(p, square(96, 0.5), tone=t)",
]


@pytest.mark.scaling
@pytest.mark.parametrize(
    ("body", "schedule"),
    [
        (_inside((64, 65), _STORAGE_ZS_AND_PUMPS), "asap"),
        (_inside((64, 65), _STORAGE_ZS_AND_PUMPS), "alap"),
        (_inside((5000, 5000), _STORAGE_ZS_AND_PUMPS), "asap"),
        (_inside((65, 64, 70), _STORAGE_ZS_AND_PUMPS), "asap"),
        (_ROUNDS_OF_OTHER_STEPS, "alap"),
    ],
    ids=["64x65", "64x65-alap", "5000x5000", "65x64x70", "other-steps-alap"],
)
def test_the_rounds_of_a_kept_loop_around_others_are_checked_in_flat_time(body, schedule):
    # Each Z a pump follows is checked over every round of the loops around
    # it at once, as a set of rounds where the rounds written out would
    # place it elsewhere: the time depends on the program, not on its
    # rounds. Found round by round, 10,000 to 100,000 outer rounds took 18
    # to 44 s and 1.2 to 2.7 GB in these shapes.
    program = _outer_rounds(body, schedule)
    _assert_flat("kept loop around others", {n: program(n) for n in (1_000, 1_000_000)})


# The issue's pumped round (a storage drive, a sync of the three lines, a
# Z on the storage, a pump) at the bottom of a chain of kept loops of 2
# rounds each.
_SYNCED_PUMPED_ROUND = [
    "drive(ds, square(16, 0.1))",
    "sync(ds, db, p)",
    "shift_phase(ds.tone, 0.1)",
    "drive(p, square(16, 0.1), tone=t)",
]


@pytest.mark.scaling
@pytest.mark.parametrize("depth", [8, 12])
def test_a_pumped_round_deep_in_kept_loops_is_checked_in_flat_time(depth):
    # The buffer line, carried only through the syncs, is free where each
    # level's first round leaves it: kept as one time per level, not one
    # per way of reaching it. 8 loops deep, a thousand outer rounds took
    # 2.3 s and 290 MB checked round by round, and a million did not end.
    program = _outer_rounds(_inside((2,) * (depth - 1), _SYNCED_PUMPED_ROUND), "asap", waited=False)
    _assert_flat("pumped round deep in kept loops", {n: program(n) for n in (1_000, 1_000_000)})


@pytest.mark.scaling
@pytest.mark.parametrize("synced", [True, False])
def test_a_pumped_kept_loop_is_checked_in_time_flat_in_its_rounds(synced):
    # Each Z a pump follows in a kept loop is checked against where the
    # rounds written out place it. Found round by round, a million rounds
    # took 10 to 20 s; found until the values move by one step a round,
    # then at the rounds where two of them cross, they take no longer than
    # a thousand.
    program = _pumped_kept_loops(synced, 2)
    _assert_flat("pumped kept loops", {n: program(n) for n in (1_000, 1_000_000)})


@pytest.mark.scaling
@pytest.mark.parametrize("synced", [True, False])
def test_pumped_kept_loops_in_a_row_are_checked_in_linear_time(synced):
    # The second loop's first round finds its line where the first loop's
    # last round leaves it: found once for each loop, not walked back
    # through every loop before it.
    runs = {n: _pumped_kept_loops(synced, n)(1_000_000) for n in (100, 800)}
    _assert_linear("pumped kept loops in a row", runs, 16)


@pytest.mark.scaling
def test_a_function_that_holds_a_coupling_line_loads_in_linear_time():
    # Each pulse on a coupling line asks where its line and its tone were
    # made, and both thread back through every pulse before it: followed
    # back from each pulse anew, the square of the pulses, 64 times the time
    # for 8 times the rounds. Loaded as written on a control system whose
    # coupling and drive lines are delayed, so that the delays are applied.
    from cudaq_pulse.ops import shift_phase

    from tests.test_load_coupling_lines import as_written, control_system, quantum_system

    @pulse.kernel
    def rounds(a, b, n: int):
        da = get_drive_line(a)
        c = get_coupling_line(a, b)
        t = c.tone
        for _ in range(n):
            drive(da, square(16, 0.5))
            sync(da, c)
            shift_phase(da.tone, 0.1)
            drive(c, square(16, 0.4), tone=t)
            drive(c, square(16, 0.2))
            sync(da, c)

    delayed = control_system(coupling_ns=1.5, drive_ns=0.5)

    def loading(n: int) -> Callable[[], object]:
        undelayed = control_system()
        system = quantum_system(undelayed)
        text, qudits = as_written(
            pulse.compile(
                rounds, quantum_system=system, control_system=undelayed, unroll_threshold=10**9
            ).lower(*system.qudits, n)
        )
        return lambda: pulse.load(text, entry="main", qudits=qudits, control_system=delayed)

    _assert_linear("load of coupling rounds", {n: loading(n) for n in (250, 2000)}, 16)


def _calls_on_two_lines(calls: int, callees: int = 10) -> str:
    """A function of two qudits that makes *calls* calls of *callees*
    timed definitions, each on a line and its tone, by turns on qudit 0's
    drive line and on qudit 1's."""
    line = "!pulse.drive_line, !pulse.tone"
    definitions = "".join(
        f"  func.func private @f{i}(%d: !pulse.drive_line, %t: !pulse.tone) -> ({line})"
        f" attributes {{pulse.length_cycles = {40 + i} : i64,"
        f" pulse.schedule_state = #pulse.schedule_state<timed>}} {{\n"
        f"    %n = arith.constant {40 + i} : i64\n"
        f"    %amp = arith.constant 0.1 : f64\n"
        f"    %zero = arith.constant 0.0 : f64\n"
        f"    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform\n"
        f"    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = {40 + i} : i64,"
        f" start_cycles = 0 : i64}}> : !pulse.drive_line, !pulse.waveform, !pulse.tone"
        f" -> {line}\n"
        f"    return %d1, %t1 : {line}\n  }}\n"
        for i in range(callees)
    )
    calling = []
    for k in range(calls):
        side, n = "ab"[k % 2], k // 2
        calling.append(
            f"    %{side}d{n + 1}, %{side}t{n + 1} = pulse.call @f{k % callees}"
            f"(%{side}d{n}, %{side}t{n}) : ({line}) -> ({line})\n"
        )
    body = "".join(calling)
    return (
        "module {\n" + definitions + "  func.func @main(%qa: !pulse.qudit, %qb: !pulse.qudit) {\n"
        f"    %ad0, %at0 = pulse.get_drive_line %qa : (!pulse.qudit) -> ({line})\n"
        f"    %bd0, %bt0 = pulse.get_drive_line %qb : (!pulse.qudit) -> ({line})\n"
        + body
        + "    return\n  }\n}\n"
    )


@pytest.mark.scaling
def test_many_calls_load_on_delayed_lines_as_on_undelayed_ones():
    # A call's footprint is as played on its own lines, so it is measured
    # again for each delays of the lines a call is given, once: here twice
    # per definition, on qudit 0's delayed line and on qudit 1's. Measured
    # at every call whenever any line had a delay, the calls loaded many
    # times slower on a delayed control system than on one without, and
    # the more so the more calls.
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    def system(drive_ns: float, readout_ns: float) -> ControlSystem:
        box = Controller(
            drive_lines=[DriveLine(0, delay_ns=drive_ns), 1, 2, 3],
            readout_lines=[0, 1, 2, ReadoutLine(3, delay_ns=readout_ns)],
        )
        return ControlSystem(controllers=[box])

    text = _calls_on_two_lines(3200)

    def loading(drive_ns: float, readout_ns: float) -> Callable[[], Any]:
        machine = system(drive_ns, readout_ns)
        return lambda: pulse.load(
            text, entry="main", qudits=[Q[0], Q[1]], schedule="asap", control_system=machine
        )

    loads = {
        "undelayed": loading(0.0, 0.0),
        "a called line delayed": loading(3.5, 0.0),
        "an unused line delayed": loading(0.0, 2.5),
    }
    seconds = cpu_seconds_each(loads, run_s=0.25)
    for name in ("a called line delayed", "an unused line delayed"):
        assert seconds[name] < seconds["undelayed"] * TOLERANCE, (name, seconds)


@pytest.mark.scaling
@pytest.mark.parametrize("program", ["line_tone", "own_tone", "coupling_line", "kept_loops"])
def test_changes_of_a_tone_no_drive_plays_with_are_scheduled_in_linear_time(program):
    # Each round changes the phase of a tone no drive plays with: a line's,
    # a tone of its own, or a line's beside a coupling line; or each of n
    # kept loops in a row changes a tone of its own, driven only after the
    # last. Placing each change looked down the rest of the tone's changes
    # for a drive, and back up them for where they start or the drive
    # before: the square of the rounds.
    from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
    from cudaq_pulse.quantum_systems.tuning import Table

    if program == "coupling_line":
        tuning = Table((-1.0, 0.0, 1.0), (-1e7, 0.0, 1e7))
        control = Table((-1.0, 0.0, 1.0), (2e6, 3e6, 4e6))
        system = pulse.quantum_system(
            name="tuned_pair",
            qudits={
                0: PhysicalQudit(0, 5e9, 0, 0, anharmonicity_hz=-2e8, tuning=tuning),
                1: PhysicalQudit(1, 5.3e9, 0, 0, anharmonicity_hz=-2e8),
            },
            couplings=[Coupling((0, 1), 3e6, control=control)],
        )

        @pulse.kernel
        def rounds(s, b, n: int):
            ds = get_drive_line(s)
            db = get_drive_line(b)
            p = get_coupling_line(s, b)
            for i in range(n):
                drive(ds, square(16, 0.01 * (i * i % 7)))
                sync(ds, db, p)
                shift_phase(ds.tone, 0.1)
                shift_phase(db.tone, 0.2)
                drive(p, square(16, 0.1))
                sync(ds, db, p)

    else:
        system = pulse.quantum_system(
            name="pair",
            qudits={
                i: PhysicalQudit(i, 5e9 + 3e8 * i, 50.0, 30.0, anharmonicity_hz=-2e8)
                for i in range(2)
            },
            couplings=[Coupling((0, 1), 3e6)],
        )

    if program == "line_tone":

        @pulse.kernel
        def rounds(s, b, n: int):
            ds = get_drive_line(s)
            db = get_drive_line(b)
            for i in range(n):
                drive(ds, square(16, 0.01 * (i * i % 7)))
                sync(ds, db)
                shift_phase(ds.tone, 0.1)
                shift_phase(db.tone, 0.2)
                drive(ds, square(16, 0.1))
                sync(ds, db)

    elif program == "own_tone":

        @pulse.kernel
        def rounds(s, b, n: int):
            ds = get_drive_line(s)
            db = get_drive_line(b)
            t = ds.tones[(1, 2)]
            for i in range(n):
                drive(ds, square(16, 0.01 * (i * i % 7)))
                sync(ds, db)
                shift_phase(t, 0.2)
                drive(db, square(16, 0.1))
                sync(ds, db)

    def compiling(n: int):
        if program != "kept_loops":
            return lambda: pulse.compile(rounds, quantum_system=system).lower(
                system.qudits[0], system.qudits[1], n
            )
        lines = [
            "def loops(s, b):",
            "    ds = get_drive_line(s)",
            "    db = get_drive_line(b)",
            "    t = ds.tones[(1, 2)]",
            "    drive(ds, square(4, 0.1), tone=t)",
        ]
        for _ in range(n):
            lines += [
                "    for _ in range(3):",
                "        shift_phase(t, 0.1)",
                "        drive(ds, square(4, 0.1))",
            ]
        lines.append("    drive(db, square(4, 0.1), tone=t)")
        scope: dict[str, Any] = {}
        exec("from cudaq_pulse.ops import *\n" + "\n".join(lines), scope)
        kernel = pulse.kernel(scope["loops"], unroll_threshold=0)
        return lambda: pulse.compile(kernel, quantum_system=system).lower(
            system.qudits[0], system.qudits[1]
        )

    # Eight times the rounds, then four times: about 8x and 4x the time when
    # linear, 64x and 16x when not.
    if program != "kept_loops":
        _assert_linear("schedule", {n: compiling(n) for n in (200, 1600)}, 16)
    _assert_linear("schedule", {n: compiling(n) for n in (1600, 6400)}, 8)


_MANY_CHANGES = """
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit

system = pulse.quantum_system(
    name="pair",
    qudits={
        i: PhysicalQudit(i, 5e9 + 3e8 * i, 50.0, 30.0, anharmonicity_hz=-2e8)
        for i in range(2)
    },
    couplings=[Coupling((0, 1), 3e6)],
)


@pulse.kernel
def line_tone(s, b, n: int):
    ds = get_drive_line(s)
    db = get_drive_line(b)
    drive(ds, square(16, 0.1))
    for i in range(n):
        shift_phase(db.tone, 0.1 + 0.01 * (i % 7))
    drive(ds, square(16, 0.1))


@pulse.kernel
def own_tone(s, b, n: int):
    ds = get_drive_line(s)
    t = ds.tones[(1, 2)]
    drive(ds, square(16, 0.1))
    for i in range(n):
        shift_phase(t, 0.1 + 0.01 * (i % 7))
    drive(ds, square(16, 0.1))


def changes(kernel, n):
    return pulse.compile(kernel, quantum_system=system).lower(
        system.qudits[0], system.qudits[1], n
    ).mlir()
"""

_MANY_CHANGES_ONCE = """
import sys

n = int(sys.argv[2])
assert changes(globals()[sys.argv[1]], n).count("pulse.shift_phase") == n, n
"""


@pytest.mark.level2
@pytest.mark.scaling
@pytest.mark.parametrize("program", ["line_tone", "own_tone"])
def test_a_tone_changed_200000_times_compiles_on_the_default_stack_in_linear_time(
    program, tmp_path
):
    # Each round's phase differs, so the loop is written out. Placing a
    # change follows the tone's changes after it to the next drive.
    # Followed by a call for each change, 200,000 changes took more
    # than the 8 MB stack a program's main thread gets by default: the
    # compile crashed. The walks keep their own stack.
    import resource

    script = tmp_path / "many_changes.py"
    script.write_text(_MANY_CHANGES + _MANY_CHANGES_ONCE)
    eight_mb = 8 * 2**20

    def default_stack():
        _, hard = resource.getrlimit(resource.RLIMIT_STACK)
        if hard == resource.RLIM_INFINITY or hard >= eight_mb:
            resource.setrlimit(resource.RLIMIT_STACK, (eight_mb, hard))

    out = subprocess.run(
        [sys.executable, str(script), program, "200000"],
        capture_output=True,
        text=True,
        timeout=1800,
        preexec_fn=default_stack,
    )
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])

    # Eight times the changes: at most eight times the Python work, and
    # about 8x the CPU time when linear, 64x when not. The sizes are timed
    # in turn, the best of several each (_assert_linear). One timing of each
    # size at 25,000 and 200,000 changes, the larger after the smaller, was
    # 7.7 to 9.3 times on a macOS runner, and once 19 times (0.21 s and
    # 4.07 s, each beyond the range of the runs that measured it).
    scope: dict[str, Any] = {}
    exec(_MANY_CHANGES, scope)
    kernel, changes = scope[program], scope["changes"]
    runs = {n: (lambda n=n: changes(kernel, n)) for n in (2_500, 20_000)}
    _assert_linear("tone changes", runs, 16)


_TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"


def _definition(i: int, private: bool = False) -> str:
    """A gate of one drive of 40 + *i* cycles: each *i* its own function."""
    n = 40 + i
    return (
        f"func.func {'private ' if private else ''}@g{i}(%amp: f64, %q: !pulse.qudit) {_TIMED} {{\n"
        f"  %n = arith.constant {n} : i64\n"
        "  %zero = arith.constant 0.0 : f64\n"
        "  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)\n"
        "  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform\n"
        "  %d1, %t1 = pulse.drive %d, %w, %t"
        f" <{{duration_cycles = {n} : i64, start_cycles = 0 : i64}}>"
        " : !pulse.drive_line, !pulse.waveform, !pulse.tone"
        " -> !pulse.drive_line, !pulse.tone\n"
        "  return\n}\n"
    )


def _child_cpu_seconds(command: list[str], repeats: int = 3) -> float:
    """The least CPU time a run of *command* takes, of *repeats*."""
    import resource

    best = float("inf")
    for _ in range(repeats):
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        subprocess.run(command, capture_output=True, check=True, timeout=300)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        best = min(best, after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime)
    return best


@pytest.mark.scaling
def test_callees_of_many_definitions_are_made_in_linear_time(tmp_path):
    # Each callee is looked up and added in one table of the module: a
    # lookup that walked the module for each would take the square of the
    # definitions. The time the pass adds to reading and printing the module,
    # on one thread, is compared at 2,000 and at 32,000 definitions: 16 times
    # the definitions, 17 to 35 times the time in one table (35 on shared CI
    # runners), and hundreds of times with a walk for each lookup. On one
    # thread, so that the CPU time of a pool of threads, which grows with the
    # machine and its load, does not hide it.
    opt = shutil.which("cudaq-pulse-opt", path=str(_BUILD_BIN)) or shutil.which("cudaq-pulse-opt")
    if opt is None:
        missing("cudaq-pulse-opt", "cudaq-pulse-opt is not built or on PATH")
    added = {}
    for n in (2000, 32000):
        module = tmp_path / f"definitions_{n}.mlir"
        module.write_text("module {\n" + "".join(_definition(i, True) for i in range(n)) + "}\n")
        out = tmp_path / f"callees_{n}.mlir"
        one = [opt, "--mlir-disable-threading", str(module)]
        made = _child_cpu_seconds([*one, "--pulse-make-callees", "-o", str(out)])
        read = _child_cpu_seconds([*one, "-o", str(tmp_path / f"read_{n}.mlir")])
        added[n] = max(made - read, 0.0)
    assert added[32000] < max(added[2000], 0.01) * 16 * TOLERANCE, added


def _loop_counting_bits(rounds: int, branch: bool = False, after: bool = False) -> str:
    """A loop of *rounds* rounds that drives, reads out and carries the
    count of the bits read, which nothing else reads; with *branch*, it
    drives only when the count of the rounds before is odd. With *after*,
    the count starts from a bit read out before the loop, and after the
    loop a drive is played only when the count is odd."""
    if branch:
        drive = """%par = arith.andi %c, %one_i : i64
    %odd = arith.cmpi ne, %par, %none : i64
    %d2, %t2 = scf.if %odd -> (!d, !t) {
      %d3, %t3 = pulse.drive %d, %x, %t : !d, !w, !t -> !d, !t
      scf.yield %d3, %t3 : !d, !t
    } else {
      scf.yield %d, %t : !d, !t
    }"""
    else:
        drive = "%d2, %t2 = pulse.drive %d, %x, %t : !d, !w, !t -> !d, !t"
    before = after_loop = ""
    start, line, tone = "%none", "%r0", "%tr0"
    if after:
        before = """%rb, %trb, %mb = pulse.readout %r0, %ro, %tr0, discriminated
      : !r, !w, !t -> !r, !t, !m
  %bb = pulse.is_set %mb : !m -> i1
  %cb = arith.extui %bb : i1 to i64"""
        start, line, tone = "%cb", "%rb", "%trb"
        after_loop = """%pa = arith.andi %res#2, %one_i : i64
  %oa = arith.cmpi ne, %pa, %none : i64
  %da, %ta = scf.if %oa -> (!d, !t) {
    %da2, %ta2 = pulse.drive %res#0, %x, %res#1 : !d, !w, !t -> !d, !t
    scf.yield %da2, %ta2 : !d, !t
  } else {
    scf.yield %res#0, %res#1 : !d, !t
  }"""
    return f"""!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
func.func @main() {{
  %q0 = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
  %q1 = pulse.qudit_alloc {{qudit = 1 : i64}} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %r0, %tr0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %none = arith.constant 0 : i64
  %one_i = arith.constant 1 : i64
  %c64 = arith.constant 64 : i64
  %c40 = arith.constant 40 : i64
  %lb = arith.constant 0 : index
  %ub = arith.constant {rounds} : index
  %step = arith.constant 1 : index
  %ro = pulse.square %c64, %amp, %zero : i64, f64, f64 -> !w
  %x = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !w
  {before}
  %res:5 = scf.for %i = %lb to %ub step %step
      iter_args(%d = %d0, %t = %t0, %c = {start}, %r = {line}, %tr = {tone})
      -> (!d, !t, i64, !r, !t) {{
    {drive}
    %r2, %tr2, %m = pulse.readout %r, %ro, %tr, discriminated : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %one = arith.extui %bit : i1 to i64
    %c2 = arith.addi %c, %one : i64
    scf.yield %d2, %t2, %c2, %r2, %tr2 : !d, !t, i64, !r, !t
  }}
  {after_loop}
  return
}}
"""


@pytest.mark.scaling
@pytest.mark.parametrize("policy", ["asap", "alap", "rcp"])
def test_a_loop_carrying_a_count_of_measured_bits_is_scheduled_in_constant_time(tmp_path, policy):
    # The count is computed from a measurement but only adds up to itself:
    # no branch and no other op reads it, so nothing waits for it and the
    # schedule skips the rounds after the second, as for a loop that
    # carries nothing. Gone through round by round, 10**8 rounds take
    # minutes against milliseconds for 100.
    opt = shutil.which("cudaq-pulse-opt", path=str(_BUILD_BIN)) or shutil.which("cudaq-pulse-opt")
    if opt is None:
        missing("cudaq-pulse-opt", "cudaq-pulse-opt is not built or on PATH")
    seconds = {}
    for rounds in (100, 10**8):
        module = tmp_path / f"count_{rounds}.mlir"
        module.write_text(_loop_counting_bits(rounds))
        out = tmp_path / f"scheduled_{rounds}.mlir"
        one = [opt, "--mlir-disable-threading", f"--pulse-schedule-{policy}", str(module)]
        seconds[rounds] = _child_cpu_seconds([*one, "-o", str(out)])
    assert seconds[10**8] < max(seconds[100], 0.01) * FLAT_LOOP_LIMIT, seconds


@pytest.mark.scaling
@pytest.mark.parametrize("policy", ["asap", "alap", "rcp"])
def test_a_loop_branching_on_a_count_of_measured_bits_is_scheduled_in_constant_time(
    tmp_path, policy
):
    # Each round drives when the count of the bits read before is odd, so
    # it waits for the readout of the round before. Backward, the count is
    # due by the drive, so it moves with the drive's lines and not with
    # the readout's: alap skips the rounds after the second too, where it
    # went through 10**8 rounds one by one in minutes.
    opt = shutil.which("cudaq-pulse-opt", path=str(_BUILD_BIN)) or shutil.which("cudaq-pulse-opt")
    if opt is None:
        missing("cudaq-pulse-opt", "cudaq-pulse-opt is not built or on PATH")
    seconds = {}
    for rounds in (100, 10**8):
        module = tmp_path / f"branch_{rounds}.mlir"
        module.write_text(_loop_counting_bits(rounds, branch=True))
        out = tmp_path / f"scheduled_{rounds}.mlir"
        one = [opt, "--mlir-disable-threading", f"--pulse-schedule-{policy}", str(module)]
        seconds[rounds] = _child_cpu_seconds([*one, "-o", str(out)])
    assert seconds[10**8] < max(seconds[100], 0.01) * FLAT_LOOP_LIMIT, seconds


@pytest.mark.scaling
@pytest.mark.parametrize("policy", ["asap", "alap", "rcp", "rcp=alap=true"])
def test_a_loop_counting_bits_a_branch_after_it_reads_is_scheduled_in_constant_time(
    tmp_path, policy
):
    # A branch after the loop waits for the count's last readout. The
    # count starts from a readout before the loop, which it is ready with
    # for the first rounds, so the rounds are skipped only once it moves
    # with the loop's readouts; then 10**8 rounds take as long as 100, where
    # they went one by one in seconds.
    opt = shutil.which("cudaq-pulse-opt", path=str(_BUILD_BIN)) or shutil.which("cudaq-pulse-opt")
    if opt is None:
        missing("cudaq-pulse-opt", "cudaq-pulse-opt is not built or on PATH")
    seconds = {}
    for rounds in (100, 10**8):
        module = tmp_path / f"after_{rounds}.mlir"
        module.write_text(_loop_counting_bits(rounds, after=True))
        out = tmp_path / f"scheduled_{rounds}.mlir"
        one = [opt, "--mlir-disable-threading", f"--pulse-schedule-{policy}", str(module)]
        seconds[rounds] = _child_cpu_seconds([*one, "-o", str(out)])
    assert seconds[10**8] < max(seconds[100], 0.01) * FLAT_LOOP_LIMIT, seconds


# A loop, reduced from a generated program, that carries bits and counts
# computed from a readout before it, branches on them through chains of ifs,
# and has readouts of 1000 cycles in arms of branches it never takes. Timed
# from when the ops they come through end, rather than from the readouts
# they come from, its rounds came out apart from the first one's, and the
# loop was peeled one round at a time: minutes for a few hundred rounds,
# where main took milliseconds. Its branches form chains, so alap walks
# its rounds one by one, once each.
_LOOP_BRANCHING_ON_CARRIED_READOUTS = """!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
func.func @main() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
  %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
  %q4 = pulse.qudit_alloc {qudit = 4 : i64} : !pulse.qudit
  %R0, %S0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %R1, %S1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
  %D0, %T0 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %D1, %T1 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
  %D2, %T2 = pulse.get_drive_line %q4 : (!pulse.qudit) -> (!d, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %zi = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  %true = arith.constant true
  %false = arith.constant false
  %lb = arith.constant 0 : index
  %x1 = arith.constant 1 : index
  %u1 = arith.constant 1 : index
  %u2 = arith.constant 2 : index
  %u3 = arith.constant 3 : index
  %ub = arith.constant ROUNDS : index
  %k16 = arith.constant 16 : i64
  %w16 = pulse.square %k16, %amp, %zero : i64, f64, f64 -> !w
  %k64 = arith.constant 64 : i64
  %w64 = pulse.square %k64, %amp, %zero : i64, f64, f64 -> !w
  %k1000 = arith.constant 1000 : i64
  %w1000 = pulse.square %k1000, %amp, %zero : i64, f64, f64 -> !w
  %l1, %t2, %m3 = pulse.readout %R1, %w16, %S1, discriminated : !r, !w, !t -> !r, !t, !m
  %b4 = pulse.is_set %m3 : !m -> i1
  %e9 = arith.extui %b4 : i1 to i64
  %res24, %res25, %res26, %res27, %res28, %res29, %res30, %res31, %res32, %res33, %res34,
      %res35, %res36 = scf.for %i10 = %lb to %ub step %u1 iter_args(%a11 = %R0, %a12 = %S0, %a13
      = %l1, %a14 = %t2, %a15 = %D0, %a16 = %T0, %a17 = %D1, %a18 = %T1, %a19 = %D2, %a20 = %T2,
      %c21 = %b4, %c22 = %zi, %c23 = %e9) -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64,
      i64) {
    %l92, %t93, %l94, %t95, %l96, %t97, %l98, %t99, %y100, %y101, %y102, %y103 = scf.if %c21 ->
        (!r, !t, !r, !t, !d, !t, !d, !t, i64, i64, i64, i1) {
      scf.yield %a11, %a12, %a13, %a14, %a17, %a18, %a19, %a20, %c22, %c23, %c22, %b4 : !r, !t,
          !r, !t, !d, !t, !d, !t, i64, i64, i64, i1
    } else {
      scf.yield %a11, %a12, %a13, %a14, %a17, %a18, %a19, %a20, %c22, %c23, %c22, %b4 : !r, !t,
          !r, !t, !d, !t, !d, !t, i64, i64, i64, i1
    }
    %a106 = arith.andi %y100, %one : i64
    %c107 = arith.cmpi ne, %a106, %zi : i64
    %l165, %t166, %l167, %t168, %l169, %t170, %y171, %y172 = scf.if %c107 -> (!r, !t, !r, !t,
        !d, !t, i64, i64) {
      scf.yield %l92, %t93, %l94, %t95, %l96, %t97, %y100, %y101 : !r, !t, !r, !t, !d, !t, i64,
          i64
    } else {
      %l156, %t157, %l158, %t159, %l160, %t161, %y162, %y163, %y164 = scf.if %false -> (!r, !t,
          !r, !t, !d, !t, i64, i64, i64) {
        %l120, %t121, %y122 = scf.if %false -> (!r, !t, i64) {
          %e118 = arith.extui %false : i1 to i64
          %u117 = arith.xori %y101, %e118 : i64
          scf.yield %l94, %t95, %u117 : !r, !t, i64
        } else {
          %mx119 = arith.xori %y101, %y100 : i64
          scf.yield %l94, %t95, %mx119 : !r, !t, i64
        }
        %e128 = arith.extui %false : i1 to i64
        %u127 = arith.xori %y100, %e128 : i64
        scf.yield %l92, %t93, %l94, %t95, %l96, %t97, %u127, %y101, %zi : !r, !t, !r, !t, !d,
            !t, i64, i64, i64
      } else {
        %a129 = arith.andi %c22, %one : i64
        %c130 = arith.cmpi ne, %a129, %zi : i64
        %s131 = arith.select %y103, %false, %true : i1
        %x132 = arith.andi %c130, %s131 : i1
        %l145, %t146, %y147, %y148, %y149 = scf.if %x132 -> (!r, !t, i64, i64, i64) {
          scf.yield %l92, %t93, %y100, %y101, %y101 : !r, !t, i64, i64, i64
        } else {
          scf.yield %l92, %t93, %y100, %y101, %y101 : !r, !t, i64, i64, i64
        }
        scf.yield %l92, %t146, %l94, %t95, %l96, %t97, %y147, %y101, %zi : !r, !t, !r, !t, !d,
            !t, i64, i64, i64
      }
      scf.yield %l92, %t157, %l94, %t95, %l96, %t97, %y100, %y101 : !r, !t, !r, !t, !d, !t, i64,
          i64
    }
    %l313, %t314, %l315, %t316, %l317, %t318, %l319, %t320, %l321, %t322, %y323, %y324, %y325,
        %y326 = scf.if %false -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64, i64) {
      %u178 = arith.xori %c21, %false : i1
      scf.yield %l165, %t166, %l167, %t168, %a15, %a16, %l169, %t170, %l98, %t99, %u178, %y171,
          %y172, %c22 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64, i64
    } else {
      %l220, %t221, %l222, %t223, %l224, %t225, %l226, %t227, %l228, %t229, %y230, %y231, %y232
          = scf.if %false -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1) {
        %l182, %t183, %m184 = pulse.readout %l165, %w64, %t166, discriminated : !r, !w, !t ->
            !r, !t, !m
        %b185 = pulse.is_set %m184 : !m -> i1
        %u186 = arith.xori %c21, %b185 : i1
        %res201, %res202, %res203, %res204, %res205, %res206, %res207, %res208, %res209,
            %res210, %res211, %res212, %res213 = scf.for %i187 = %lb to %u3 step %u1
            iter_args(%a188 = %l182, %a189 = %t183, %a190 = %l167, %a191 = %t168, %a192 = %a15,
            %a193 = %a16, %a194 = %l169, %a195 = %t170, %a196 = %l98, %a197 = %t99, %c198 =
            %u186, %c199 = %y171, %c200 = %y172) -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1,
            i64, i64) {
          %l214, %t215, %m216 = pulse.readout %a190, %w1000, %a191, discriminated : !r, !w, !t
              -> !r, !t, !m
          %b217 = pulse.is_set %m216 : !m -> i1
          %p219 = arith.addi %c199, %one : i64
          %u218 = arith.select %b217, %p219, %c199 : i64
          scf.yield %a188, %a189, %l214, %t215, %a192, %a193, %a194, %a195, %a196, %a197, %c198,
              %u218, %c200 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64
        }
        scf.yield %l165, %t166, %l167, %t168, %a15, %a16, %l169, %t170, %l98, %t99, %res211,
            %res212, %b4 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1
      } else {
        scf.yield %l165, %t166, %l167, %t168, %a15, %a16, %l169, %t170, %l98, %t99, %c21, %y171,
            %b4 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i1
      }
      scf.yield %l165, %t166, %l167, %t168, %a15, %a16, %l169, %t170, %l98, %t99, %y230, %y231,
          %y172, %c22 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64, i64
    }
    %x327 = arith.index_cast %y172 : i64 to index
    %a328 = arith.remui %x327, %u2 : index
    %c329 = arith.cmpi eq, %a328, %x1 : index
    %l478, %t479, %l480, %t481, %l482, %t483, %l484, %t485, %l486, %t487, %y488, %y489, %y490 =
        scf.if %c329 -> (!r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64) {
      scf.yield %l313, %t314, %l315, %t316, %l317, %t318, %l319, %t320, %l321, %t322, %y323,
          %y324, %y325 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64
    } else {
      %l470, %t471, %l472, %t473, %l474, %t475, %y476, %y477 = scf.if %false -> (!r, !t, !d, !t,
          !d, !t, i64, i64) {
        scf.yield %l315, %t316, %l317, %t318, %l319, %t320, %y324, %y325 : !r, !t, !d, !t, !d,
            !t, i64, i64
      } else {
        %l463, %t464, %l465, %t466, %l467, %t468, %y469 = scf.if %false -> (!r, !t, !d, !t, !d,
            !t, i64) {
          %l453, %t454, %m455 = pulse.readout %l315, %w1000, %t316, discriminated : !r, !w, !t
              -> !r, !t, !m
          scf.yield %l315, %t454, %l317, %t318, %l319, %t320, %y324 : !r, !t, !d, !t, !d, !t,
              i64
        } else {
          %l461, %t462 = pulse.drive %l319, %w16, %t320 : !d, !w, !t -> !d, !t
          scf.yield %l315, %t316, %l317, %t318, %l319, %t462, %y324 : !r, !t, !d, !t, !d, !t,
              i64
        }
        scf.yield %l315, %t464, %l317, %t318, %l319, %t320, %y324, %y325 : !r, !t, !d, !t, !d,
            !t, i64, i64
      }
      scf.yield %l313, %t314, %l315, %t471, %l317, %t318, %l319, %t320, %l321, %t322, %y323,
          %y324, %y325 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64
    }
    scf.yield %l478, %t479, %l480, %t481, %l482, %t483, %l484, %t485, %l486, %t487, %y488,
        %y489, %y490 : !r, !t, !r, !t, !d, !t, !d, !t, !d, !t, i1, i64, i64
  }
  scf.if %false {
  } else {
  }
  return
}
"""


@pytest.mark.scaling
@pytest.mark.parametrize("policy", ["asap", "alap", "rcp"])
def test_a_loop_branching_on_values_carried_from_readouts_is_scheduled_in_linear_time(
    tmp_path, policy
):
    opt = shutil.which("cudaq-pulse-opt", path=str(_BUILD_BIN)) or shutil.which("cudaq-pulse-opt")
    if opt is None:
        missing("cudaq-pulse-opt", "cudaq-pulse-opt is not built or on PATH")
    # Eight times the rounds: at most about 8x the time when each round is
    # walked once (asap and rcp skip them), 64x when the loop is peeled one
    # round at a time.
    seconds = {}
    for rounds in (1000, 8000):
        module = tmp_path / f"carried_{rounds}.mlir"
        module.write_text(_LOOP_BRANCHING_ON_CARRIED_READOUTS.replace("ROUNDS", str(rounds)))
        out = tmp_path / f"scheduled_{rounds}.mlir"
        one = [opt, "--mlir-disable-threading", f"--pulse-schedule-{policy}", str(module)]
        seconds[rounds] = _child_cpu_seconds([*one, "-o", str(out)])
    assert seconds[8000] < max(seconds[1000], 0.01) * 16, seconds


def _calls_of_functions(n: int) -> str:
    """A function that calls *n* scheduled functions in a row, each once."""
    line = "!pulse.drive_line, !pulse.tone"
    functions = "".join(
        f"  func.func private @f{i}(%d: !pulse.drive_line, %t: !pulse.tone) -> ({line})"
        f" attributes {{pulse.length_cycles = {40 + i} : i64,"
        " pulse.schedule_state = #pulse.schedule_state<timed>} {\n"
        f"    %n = arith.constant {40 + i} : i64\n"
        "    %amp = arith.constant 0.1 : f64\n"
        "    %zero = arith.constant 0.0 : f64\n"
        "    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform\n"
        "    %d1, %t1 = pulse.drive %d, %w, %t"
        f" <{{duration_cycles = {40 + i} : i64, start_cycles = 0 : i64}}>"
        f" : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {line}\n"
        f"    return %d1, %t1 : {line}\n  }}\n"
        for i in range(n)
    )
    calls = "".join(
        f"    %d{i + 1}, %t{i + 1} = pulse.call @f{i}(%d{i}, %t{i}) : ({line}) -> ({line})\n"
        for i in range(n)
    )
    return (
        "module {\n" + functions + "  func.func @main(%q: !pulse.qudit) {\n"
        f"    %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> ({line})\n"
        + calls
        + "    return\n  }\n}\n"
    )


@pytest.mark.scaling
def test_a_function_that_calls_many_functions_loads_in_linear_time():
    # A load looks each function its calls run up in one table of the
    # module, to keep it, place the calls and write them out, and counts the
    # uses of every function in one walk before it takes them out: a lookup
    # or a walk of the module for each call or function takes the square of
    # the functions, 64 times the time for 8 times the functions.
    from cudaq_pulse.systems import transmon_lattice

    qudit = transmon_lattice(1).qudits[0]

    def loading(n: int) -> Callable[[], object]:
        text = _calls_of_functions(n)
        return lambda: pulse.load(text, entry="main", qudits=[qudit], schedule="asap")

    _assert_linear("load of calls", {n: loading(n) for n in (250, 2000)}, 16)


def _calls_of_definitions(n: int) -> tuple[str, Any]:
    """A shot that calls *n* definitions, each once, and the quantum system
    whose file holds them."""
    calls = [
        f"    %d{i + 1}, %t{i + 1} = pulse.call @g{i}(%a, %d{i}, %t{i}) : (f64, "
        "!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)\n"
        for i in range(n)
    ]
    shot = (
        'module attributes {pulse.param_names = ["a"]} {\n'
        "  func.func @shot(%a: f64, %q: !pulse.qudit) {\n"
        "    %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> "
        "(!pulse.drive_line, !pulse.tone)\n" + "".join(calls) + "    return\n  }\n}\n"
    )
    plain = pulse.quantum_system("transmon_surface17")
    system = pulse.QuantumSystem.from_dict(
        plain.as_dict()
        | {
            "format": "cudaq-pulse.system/2",
            "calibrations": {
                "format": "cudaq-pulse.calibrations/1",
                "definitions": {f"g{i}": "module {\n" + _definition(i) + "}" for i in range(n)},
            },
        }
    )
    return shot, system


@pytest.mark.scaling
def test_the_definitions_a_shot_calls_are_resolved_in_linear_time():
    # pulse.load makes the callee of each definition a shot calls, as it
    # reads the module (read_module), with the lines the control system
    # lists for each qudit, which it finds by following each line back to its
    # qudit: in the time of the definitions, not of their square. (The rest
    # of a load of a shot of thousands of distinct callees is timed with the
    # schedule passes, not here.)
    from cudaq_pulse._calibration_definitions import lines_of
    from cudaq_pulse._native import _cudaq_pulse_native as native
    from cudaq_pulse.compiler import CompileOptions

    # A control system that lists the qudit's lines, so that they are looked up.
    listed = ControlSystem(controllers=[Controller(drive_lines=[0], readout_lines=[0])])
    machine = CompileOptions.make(control_system=listed).machine

    def run(n: int) -> Callable[[], object]:
        shot, system = _calls_of_definitions(n)
        text = shot.encode()
        definitions = dict(system.mlir_definitions)
        lines = lines_of((0,), machine)

        out = native.resolve_definitions(text, definitions, "shot", lines)
        assert out.count(b"func.func private @g") == n

        def resolved() -> object:
            builder = native.PulseModuleBuilder()
            builder.read_module(text, definitions, "shot", lines)
            return builder

        return resolved

    _assert_linear("the definitions a shot calls", {n: run(n) for n in (2000, 8000)}, 6)


@pytest.mark.scaling
def test_many_short_kept_loops_in_a_row_are_scheduled_in_linear_time():
    # n kept loops of three rounds in a row. Writing the timing of each op,
    # and the forward start of each op the backward pass placed, looked
    # through what was extrapolated of every loop for that of the loops
    # around the op: the ops times the loops. The schedule's time is taken
    # as a share of the passes' time over the same module, which grows in
    # proportion to it: a loaded machine, or the colder caches of the larger
    # program, stretch both alike. Sixty-four times the loops: the share
    # about the same when linear (0.9 to 1.1 times), 3.5 times when not.
    from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit

    system = pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(i, 5e9 + 3e8 * i, 50.0, 30.0, anharmonicity_hz=-2e8) for i in range(2)
        },
        couplings=[Coupling((0, 1), 3e6)],
    )

    def compiling(n: int) -> Callable[[], object]:
        lines = ["def loops(s, b):", "    ds = get_drive_line(s)"]
        for _ in range(n):
            lines += ["    for _ in range(3):", "        drive(ds, square(4, 0.1))"]
        scope: dict[str, Any] = {}
        exec("from cudaq_pulse.ops import *\n" + "\n".join(lines), scope)
        kernel = pulse.kernel(scope["loops"], unroll_threshold=0)
        return lambda: pulse.compile(kernel, quantum_system=system).lower(
            system.qudits[0], system.qudits[1]
        )

    shares = native_shares_each({n: compiling(n) for n in (400, 25600)}, repeats=3)
    assert shares[25600] < shares[400] * 2, shares


def _loop_on_grids(steps, form: str, policy: str, uncertainty: tuple[int, ...] = ()):
    """Schedules a loop of *steps* on three controllers whose lines start
    operations every 4, 3 and 5 cycles, and whose starts are each known to
    *uncertainty* cycles (exactly by default), its gates as calls (*form*
    ``"kept"``) or written in place, for each number of rounds."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    from tests._calls_kept_programs import Machine, Program

    machine = Machine((4, 3, 5), (0, 1, 2, 0), uncertainty)
    limits = {"max_drives": 2, "max_readouts": 1} if "rcp" in policy else {}

    def program(rounds: int):
        text = Program(3, [(rounds, steps)]).text(form, machine)
        return lambda: native.MLIRPipeline().parse_to_module(text).schedule(policy, **limits)

    return program


_LINES_APART = [("y", (1,), 0), ("cx", (0, 2), 0), ("y", (2,), 0)]
_TWO_GRIDS = [("y", (1,), 0), ("cx", (0, 1), 0), ("y", (0,), 0)]


@pytest.mark.scaling
@pytest.mark.parametrize("form", ("kept", "in_place"))
@pytest.mark.parametrize(
    ("steps", "policy"),
    [(_LINES_APART, policy) for policy in ("asap", "alap", "alap_rcp")]
    + [(_TWO_GRIDS, policy) for policy in ("asap", "alap", "rcp", "alap_rcp")],
    ids=lambda value: (
        value if isinstance(value, str) else "lines_apart" if value is _LINES_APART else "two_grids"
    ),
)
def test_a_loop_on_grids_its_rounds_are_not_whole_steps_of_is_scheduled_in_constant_time(
    steps, policy, form
):
    # The rounds move the lines on one grid by 66 cycles and those on the
    # others by 180 (lines_apart; under rcp its lanes keep the rounds
    # together), or every line by a period that is whole steps of the
    # loop's grids, 4 and 3, but not of the three controllers' 60
    # (two_grids); backward, under resource limits, the two drive lanes
    # swap at each round. Each repeats from the second round: the schedule
    # skips the rounds after it, so the Python instructions are the same at
    # every size and the native schedule takes as long for 10**8 rounds as
    # for 100. Gone through round by round, 10**5 rounds take over 50 times
    # as long.
    program = _loop_on_grids(steps, form, policy)
    for large in (10**5, 10**8):
        runs = {100: program(100), large: program(large)}
        assert bytecodes(runs[large]) == bytecodes(runs[100]), large
        seconds = native_seconds_each(runs)
        assert seconds[large] < seconds[100] * FLAT_LOOP_LIMIT, (large, seconds)


_CX_THEN_Y = [("cx", (0, 1), 0), ("y", (2,), 0)]
_H_THEN_X = [("h", (0,), 0), ("x", (1,), 0)]
# Starts known to 1, 2 and 3 cycles (a clock skew), or each to a cycle of
# its own (no shared reference clock).
_SKEWED, _UNCLOCKED = (1, 2, 3), (1, 1, 1)
_LOOPS_ON_UNCERTAIN_STARTS = {
    "lines_apart-alap_rcp-skewed": (_LINES_APART, "alap_rcp", _SKEWED),
    "lines_apart-alap_rcp-unclocked": (_LINES_APART, "alap_rcp", _UNCLOCKED),
    "cx_then_y-rcp-skewed": (_CX_THEN_Y, "rcp", _SKEWED),
    "cx_then_y-rcp-unclocked": (_CX_THEN_Y, "rcp", _UNCLOCKED),
    "cx_then_y-alap_rcp-skewed": (_CX_THEN_Y, "alap_rcp", _SKEWED),
    "cx_then_y-alap_rcp-unclocked": (_CX_THEN_Y, "alap_rcp", _UNCLOCKED),
    "h_then_x-rcp-skewed": (_H_THEN_X, "rcp", _SKEWED),
    "h_then_x-alap_rcp-skewed": (_H_THEN_X, "alap_rcp", _SKEWED),
}


@pytest.mark.scaling
@pytest.mark.parametrize("form", ("kept", "in_place"))
@pytest.mark.parametrize(
    ("steps", "policy", "uncertainty"),
    list(_LOOPS_ON_UNCERTAIN_STARTS.values()),
    ids=list(_LOOPS_ON_UNCERTAIN_STARTS),
)
def test_on_controllers_whose_starts_differ_a_loop_whose_lanes_swap_is_scheduled_in_constant_time(
    steps, policy, uncertainty, form
):
    # Where the controllers' starts may differ, a lane another controller
    # held last is free only as long after as the two starts may be apart,
    # so the lanes are compared with their owners. The rounds move every line
    # by one period (cx_then_y and h_then_x as the pass regroups them, five
    # and four rounds at a time), but the two drive lanes swap at each: they
    # repeat, owners and all, every second round. The schedule skips the
    # rounds after that, so the Python instructions are the same at every
    # size and the native schedule takes as long for 10**8 rounds as for
    # 100. Gone through round by round, 10**5 rounds take over 50 times as
    # long.
    program = _loop_on_grids(steps, form, policy, uncertainty)
    for large in (10**5, 10**8):
        runs = {100: program(100), large: program(large)}
        assert bytecodes(runs[large]) == bytecodes(runs[100]), large
        seconds = native_seconds_each(runs)
        assert seconds[large] < seconds[100] * FLAT_LOOP_LIMIT, (large, seconds)


def _three_loops_carrying_a_phase(rounds: int, outcome: bool) -> str:
    """Three kept loops in a row on controllers of grids 4, 3 and 5 whose
    starts may be off, each running ``h`` and ``x`` as calls and carrying an
    f64 phase that it adds to every round and turns a drive tone by; the
    first reads a qudit out. The middle loop runs *rounds* rounds; with
    *outcome* it also reads a qudit out and adds the outcome to the phase."""
    from tests._calls_kept_programs import GATES

    d, r, t = "!pulse.drive_line", "!pulse.readout_line", "!pulse.tone"
    system = (
        "#pulse.control_system<clock_period_fs = 1000000, lines = ["
        "#pulse.line<drive, qudits = [0], controller = 0>, "
        "#pulse.line<readout, qudits = [0], controller = 0, delay_cycles = 3>, "
        "#pulse.line<drive, qudits = [1], controller = 1>, "
        "#pulse.line<readout, qudits = [1], controller = 1, delay_cycles = 1>, "
        "#pulse.line<drive, qudits = [2], controller = 2>, "
        "#pulse.line<readout, qudits = [2], controller = 2, delay_cycles = 7>], controllers = ["
        "#pulse.controller<grid_cycles = 4, start_uncertainty_cycles = 2>, "
        "#pulse.controller<grid_cycles = 3, start_uncertainty_cycles = 1,"
        " peer_latency_cycles = 45>, "
        "#pulse.controller<grid_cycles = 5, start_uncertainty_cycles = 2>]>"
    )
    body = [
        "%c0 = arith.constant 0 : index",
        "%c1 = arith.constant 1 : index",
        "%phase = arith.constant 0.0 : f64",
    ]
    held = {"phase": "%phase"}
    for q in range(3):
        body += [
            f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit",
            f"%d{q}, %dt{q} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({d}, {t})",
        ]
        held[f"d{q}"], held[f"dt{q}"] = f"%d{q}", f"%dt{q}"
    body.append(f"%r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> ({r}, {t})")
    held["r1"], held["rt1"] = "%r1", "%rt1"
    # (rounds, phase step, the qudit whose tone the phase turns and that h
    # drives, the qudit x drives, whether qudit 1 is read out, whether its
    # outcome is added to the phase)
    loops = (
        (600, 0.319, 2, 1, True, False),
        (rounds, 0.085, 1, 2, outcome, outcome),
        (200, 0.092, 1, 2, False, False),
    )
    for k, (count, step, turned, other, read, adds) in enumerate(loops):
        carried = [f"d{turned}", f"dt{turned}", f"d{other}", f"dt{other}"]
        kinds = [d, t, d, t]
        if read:
            carried += ["r1", "rt1"]
            kinds += [r, t]
        carried.append("phase")
        types = ", ".join([*kinds, "f64"])
        given = ", ".join(f"%{name}_{k} = {held[name]}" for name in carried)
        a = {name: f"%{name}_{k}" for name in carried}
        body += [
            f"%n{k} = arith.constant {count} : index",
            f"%o{k}:{len(carried)} = scf.for %i{k} = %c0 to %n{k} step %c1 iter_args({given})"
            f" -> ({types}) {{",
            f"  %s{k} = pulse.shift_phase {a[f'dt{turned}']}, {a['phase']} : {t}, f64 -> {t}",
            f"  %step{k} = arith.constant {step} : f64",
            f"  %next{k} = arith.addf {a['phase']}, %step{k} : f64",
            f"  %ha{k} = arith.constant {GATES['h'].amplitude} : f64",
            f"  %h{k}:2 = pulse.call @h(%ha{k}, {a[f'd{turned}']}, %s{k})"
            f" : (f64, {d}, {t}) -> ({d}, {t})",
            f"  %xa{k} = arith.constant {GATES['x'].amplitude} : f64",
            f"  %x{k}:2 = pulse.call @x(%xa{k}, {a[f'd{other}']}, {a[f'dt{other}']})"
            f" : (f64, {d}, {t}) -> ({d}, {t})",
        ]
        yielded = [f"%h{k}#0", f"%h{k}#1", f"%x{k}#0", f"%x{k}#1"]
        phase = f"%next{k}"
        if read:
            body += [
                f"  %len{k} = arith.constant 40 : i64",
                f"  %amp{k} = arith.constant 0.229 : f64",
                f"  %zero{k} = arith.constant 0.0 : f64",
                f"  %wave{k} = pulse.square %len{k}, %amp{k}, %zero{k}"
                " : i64, f64, f64 -> !pulse.waveform",
                f"  %rd{k}, %rdt{k}, %m{k} = pulse.readout {a['r1']}, %wave{k}, {a['rt1']}, iq"
                f" : {r}, !pulse.waveform, {t} -> {r}, {t}, !pulse.measurement",
            ]
            yielded += [f"%rd{k}", f"%rdt{k}"]
        if adds:
            body += [
                f"  %bit{k} = pulse.is_set %m{k} : !pulse.measurement -> i1",
                f"  %bf{k} = arith.uitofp %bit{k} : i1 to f64",
                f"  %acc{k} = arith.addf %next{k}, %bf{k} : f64",
            ]
            phase = f"%acc{k}"
        body += [f"  scf.yield {', '.join(yielded)}, {phase} : {types}", "}"]
        for i, name in enumerate(carried):
            held[name] = f"%o{k}#{i}"
    gates = "\n".join(GATES[g].function() for g in ("h", "x"))
    kernel = "\n".join("    " + line for line in body)
    return (
        f"module attributes {{pulse.control_system = {system}}} {{\n{gates}\n"
        f"  func.func @kernel() {{\n{kernel}\n    return\n  }}\n}}\n"
    )


@pytest.mark.scaling
@pytest.mark.parametrize(
    ("outcome", "small"), ((False, 10**3), (True, 250)), ids=("fixed_step", "measured_outcome")
)
def test_kept_loops_in_a_row_carrying_a_phase_are_scheduled_in_linear_time(outcome, small):
    # Under alap_rcp the middle of three kept loops is written out round by
    # round, and each round adds a fixed step (fixed_step), or that and a
    # measured outcome (measured_outcome), to the phase it carries. Placing
    # the phase change of a round looked for the readouts it depends on, and
    # when their outcomes are in, back through the additions of every
    # earlier round: the rounds squared. Twenty times the rounds take about
    # twenty times as long when linear, and some hundreds of times when the
    # cost grows with their square. The rounds of measured_outcome are
    # fewer, as each round costs more there, so a regression fails in
    # seconds.
    from cudaq_pulse._native import _cudaq_pulse_native as native

    def program(rounds: int) -> Callable[[], object]:
        text = _three_loops_carrying_a_phase(rounds, outcome)
        return lambda: (
            native.MLIRPipeline().parse_to_module(text).schedule("alap_rcp", max_drives=3)
        )

    large = 20 * small
    seconds = native_seconds_each({n: program(n) for n in (small, large)}, repeats=3)
    assert seconds[large] < seconds[small] * 60, seconds
