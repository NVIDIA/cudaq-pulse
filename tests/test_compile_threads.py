# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every shared compile context runs its passes on one bounded pool of threads.

A pass manager's first run in a context copies its nested passes once for
each thread of the context's pool. The pool is the process's, of at most 4
threads, so the copies stay the same in number on a machine of any size and
across the contexts that replace each other.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import warnings

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from cudaq_pulse.ops import expectation

from tests._handles import Q

MAX_THREADS = 4
MODULES = "CUDAQ_PULSE_CONTEXT_MAX_MODULES"


@pulse.kernel
def _pulse(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(16, 0.1))


def _number(a):
    return a.conj().T @ a


@pulse.kernel
def _expected(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(16, 0.1))
    return expectation(q0, _number)


def _compile():
    # Every call builds a module: a cached specialization would not.
    _pulse.cache_clear()
    return _pulse.lower(Q[0])


def _compile_expected():
    # A program that takes an expectation is built in the other shared
    # context, the one with the simulation dialect.
    _expected.cache_clear()
    return _expected.lower(Q[0])


def _on_the_pool() -> int:
    """The pool's threads, once both shared contexts are checked to run on
    it with that many threads."""
    pool, shared, simulation = native._compile_threads()
    assert shared == (pool, True)
    assert simulation == (pool, True)
    return pool


def _functions(count: int) -> str:
    """A module of `count` functions of two drives each, unscheduled."""
    line = "!pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone"
    body = """func.func @f{i}() {{
  %q = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c40 = arith.constant 40 : i64
  %c60 = arith.constant 60 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %x = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %y = pulse.square %c60, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d0, %x, %t0 : {line}
  %d2, %t2 = pulse.drive %d1, %y, %t1 : {line}
  return
}}
"""
    return "".join(body.format(i=i, line=line) for i in range(count))


def _scheduled(count: int) -> str:
    module = MLIRPipeline().parse_to_module(_functions(count))
    module.schedule("asap")
    return module.print()


def _usable_cpus() -> int | None:
    """The hardware threads this process may run on, as LLVM counts them,
    where it counts them so (Linux: the affinity mask)."""
    if sys.platform.startswith("linux") and hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return None


def test_the_shared_contexts_run_on_the_bounded_pool():
    # MLIR locks a context's attribute and type tables only while threading
    # is on, and Python threads compile in these contexts at once.
    _compile()
    _compile_expected()
    pool = _on_the_pool()
    assert 1 <= pool <= MAX_THREADS
    cpus = _usable_cpus()
    if cpus is not None:
        assert pool == min(MAX_THREADS, cpus)


@pytest.mark.skipif(_usable_cpus() is None, reason="needs the Linux affinity mask")
def test_the_pool_follows_the_affinity_up_to_its_bound():
    # A process allowed one CPU has one thread; one allowed them all has as
    # many as the bound lets it, however many the machine has.
    code = (
        "import os, sys; os.sched_setaffinity(0, {cpus}); "
        "from cudaq_pulse._native import _cudaq_pulse_native as native; "
        "print(native._compile_threads()[0])"
    )
    allowed = sorted(os.sched_getaffinity(0))
    for cpus, expected in (
        (allowed[:1], 1),
        (allowed, min(MAX_THREADS, len(allowed))),
    ):
        out = subprocess.run(
            [sys.executable, "-c", code.format(cpus=set(cpus))],
            capture_output=True,
            text=True,
            check=True,
        )
        assert int(out.stdout) == expected


def test_a_module_of_many_functions_schedules_each_of_them():
    text = _scheduled(3 * MAX_THREADS + 1)
    assert text.count("func.func @f") == 3 * MAX_THREADS + 1
    # Each function's second drive starts after its first.
    assert text.count("start_cycles = 40 : i64") == 3 * MAX_THREADS + 1
    assert _scheduled(3 * MAX_THREADS + 1) == text


def test_replaced_contexts_run_on_the_same_pool(monkeypatch):
    monkeypatch.setenv(MODULES, "2")
    _compile()
    _compile_expected()
    before = native.shared_context_stats()[0]
    kept = []
    for _ in range(6):
        kept.append(_compile())
        _on_the_pool()
    assert native.shared_context_stats()[0] - before == 3
    # The contexts of programs that take expectations retire at the same
    # limit.
    for _ in range(6):
        kept.append(_compile_expected())
        _on_the_pool()
    # Modules built in a retired context stay usable.
    assert all("pulse.drive" in compiled.mlir() for compiled in kept)


def test_threads_compiling_at_once_share_the_pool():
    expected = _scheduled(2 * MAX_THREADS)
    results: list[str] = []
    errors: list[BaseException] = []

    def work():
        try:
            for _ in range(4):
                results.append(_scheduled(2 * MAX_THREADS))
                _compile()
        except BaseException as error:  # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(2 * MAX_THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads)
    assert not errors
    assert results == [expected] * len(results) and len(results) == 8 * MAX_THREADS


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_schedules_on_threads_of_its_own():
    # The parent's pool has started threads; the child has none of them, so
    # a context made before the fork and one made after must both run on
    # threads the child starts.
    parsed = MLIRPipeline().parse_to_module(_functions(2 * MAX_THREADS))
    expected = _scheduled(2 * MAX_THREADS)
    _compile()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        status = 1
        try:
            parsed.schedule("asap")
            same = parsed.print() == expected and _scheduled(2 * MAX_THREADS) == expected
            _compile()
            status = 0 if same else 2
        finally:
            os._exit(status)
    deadline = time.monotonic() + 60
    while (done := os.waitpid(pid, os.WNOHANG))[0] == 0:
        if time.monotonic() > deadline:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            pytest.fail("the forked child hung")
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(done[1]) == 0
