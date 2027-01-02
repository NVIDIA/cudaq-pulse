#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic performance gate: instruction counts and program sizes.

Runs the cases of ``benchmarks/perf_gate/cases.py`` and compares them with
``benchmarks/baselines/perf_gate.json``:

- program sizes (op count, packed program bytes, export bytes), measured
  natively; any difference fails.
- instructions executed per repetition (Callgrind's ``Ir``), measured under
  Valgrind on Linux x86-64; more than ``REGRESSION`` above the baseline
  fails (a case of ``cases.py`` may declare its own ``tolerance``, which
  the baseline records); more than ``IMPROVEMENT`` below it is a gain,
  reported and passing: the baseline taken from main's CI after the merge
  keeps it (``tools/perf-gate-main-baseline.py``). Callgrind's
  cache simulation, with a fixed cache geometry, also gives an estimate of
  cycles (``L1 hits + 5 x LL hits + 35 x memory accesses``); it is
  reported, not gated.
- Python-level work per repetition (bytecodes executed, Python calls, C
  calls), counted with ``sys.monitoring`` in two native runs after the
  Callgrind runs, so it does not touch their counts. It does not gate: it
  says what kind of failure a case's instructions are (``failure_kind``).
  With the same work as the baseline's (or, for a slower row compared
  with its base, as the base's) and a change within ``LAYOUT_SHIFT``
  either way, it is ``layout only``: the count moved
  below Python, as when one new type at import renumbers the interpreter's
  type version tags and so its method cache's collisions; the case still
  fails, to be judged before re-baselining, unless its own change moved
  it by layout (below). Otherwise it is a
  ``regression`` or a ``gain`` (which passes), with
  each counter's change if the work changed, or a note that the change is
  in native code if it did not. A baseline without the work (format 1)
  labels only regressions and gains.

A row is *layout only* when, against its base built in this job, it ran
the same Python work (bytecodes, Python calls and C calls per repetition)
and called every named function as many times as the base did, apart from
the functions whose call counts follow the heap's shape rather than the
code (``LAYOUT_CLASSES``): libc's allocator and its internal steps
(``malloc``, ``free``, ``_int_malloc``, ``malloc_consolidate``,
``unlink_chunk`` and the like), C++'s ``operator new`` and ``delete`` and
LLVM's buffer allocation; libc's memory copies and compares (``memcpy``,
``memmove``, ``memset``, ``memcmp``); the equality and comparison
callbacks of hash tables and ordered containers; the interpreter's own
functions, whose type version tags, method cache and dict probes follow
addresses (what Python runs is compared on its own, as its work); and code
Callgrind cannot attribute to a mapped object. Its base is the commit the
change is applied to (``--base-commit``): for a pull request, the first
parent of its merge commit; for a push, the previous tip of its branch;
for a run dispatched on a branch, the merge base of the branch and main.
A row that fails against the stored baseline and is layout only against
its base is judged against that base instead: it fails when its count is
more than its tolerance (``REGRESSION``, 0.4%, unless the case declares
its own) above the base's, and its failure names the layout classes that
carried the shift and the functions whose cost per call moved most, to
bring to the owner, whose to accept it is; a lower count passes, is
reported, and is not a gain to keep. A row within the baseline's limits
is not judged against its base. A row with any other difference (in
Python work, or in the calls of a function outside those classes) is
judged against the stored baseline, as before. A run with no base (a
change to the gate, its cases, the job or the toolchain pin,
``NATIVE_BASE_REFUSED``; a base that fails to build or measures other
Python work; a baseline run) judges every row against the stored baseline
and says why there was no base. Equal
call counts are evidence of layout, not proof: work added inside a
function, with no new calls, keeps every count; the 0.4% limit against
the base is what catches that. How the base is measured: ``--help``,
"base comparison" and "native base comparison".

A case's count also depends, below Python, on state its own code does not
decide: the version tags CPython gives types (by which its method cache is
indexed), the addresses of names and objects, and what the earlier cases
left. So that a change elsewhere does not move it, every case is counted in
STATES Callgrind runs, run k starting from state k (``cases.py``,
``starting_state``: the type tag counters moved on, blocks allocated, before
the package is imported, as Stabilizer does), and its count is their
median; the base is measured the same way. Every case but first_compile
and first_idle_replacement (which count a first time, never warmed) runs
at least ``STEADY_WARMUP`` times before it is counted, so that the
interpreter's specializations have settled; every case starts from a glibc
heap whose free memory is merged, sorted and not cached, and from a
small-object allocator (pymalloc) whose size classes each start in one pool
of their own and whose arenas are mapped on 1 MiB boundaries (``cases.py``,
``_settle_heap``), so that what earlier code allocated, freed and mapped
does not move it.
The evidence that judges a row against its base (the calls, the
address-keyed functions, what carried a shift) is compared run by run, each
run against the base's run from the same state, and decided on most runs or
their median, never on one run.

The instruction counts repeat exactly only in the environment they were
measured in, so a baseline is versioned by it: the baseline holds the
environment CI measured in (``environment``: the MLIR toolchain, Python,
compiler, libc, Valgrind and the number of CPUs the run sees) and the run it
was taken from (``source``).
Counts measured in another environment fail the gate even when they are
within the limits, so a change of pin is followed by a new baseline, taken
on its pull request's branch (``--help``, "taking a baseline"); ``git log
benchmarks/baselines/perf_gate.json`` lists the earlier ones, and
``--baseline`` compares with any of them.

The visible CPU count (``visible_cpus``: the CPUs the process may run on,
``os.sched_getaffinity``) moves the counts by itself: the compile context
is threaded, so its first compile copies the pass pipeline once per CPU it
sees (first_compile measured +2.3% with 128 CPUs against a baseline taken
with CI's 4). A run that would gate its counts against a baseline taken
with another count is refused before it measures anything, with exit
status 1, the status of every other environment mismatch
(``cpu_refusal``). The CI run that takes a baseline (in GitHub Actions,
without ``--strict``) is not refused: it measures, fails on the
environment like any other change of pin, and its measurements, with the
new count, are the new baseline. Pin the CPUs to match: ``docker run --cpuset-cpus=0-3``
or ``taskset -c 0-3``; ``docker run --cpus`` limits CPU time and does not
change the count. A baseline taken before the gate recorded the count is
compared without it, with a warning that names this run's count.

A baseline with ``"bootstrap": true`` and no instruction counts is in
bootstrap mode: the counts are measured and reported but do not fail the
run (sizes still do). Its measurements, taken as the baseline, drop the
field; the field next to any count is an error, so the gate cannot stay in
bootstrap mode once it has counts.

A case that the baseline does not have yet (a case added since it was
taken) is ``new``: its program sizes and counts are measured and reported,
and it passes, so that a pull request that adds a case need not take a
baseline; the first baseline taken from main's CI after it merges
includes the case, which is gated from then on.

In every mode, the gate fails if the counts cannot be right: a case without
one, a count of zero or one too small for its case, or a heavier case not
measuring well above a lighter one (``implausible``). Such counts are never
written as a baseline; ``--dumps DIR`` keeps the dumps for inspection.

Without Valgrind, or on another platform than Linux x86-64, only the
program sizes are compared; where ``setarch -R`` is refused the counts are
measured with address randomization on; and bootstrap mode passes without
gating a count. Each is right for a run at a desk and wrong for a run that
a merge waits for, which would pass having gated nothing. ``--strict``,
which CI passes on every run but the one that takes a baseline, fails such
a run: unless instruction counts were measured, with address randomization
off, against a measured baseline (``strict_errors``).

Usage:
    python tools/perf-gate.py                 # compare with the baseline
    python tools/perf-gate.py --update        # rewrite the baseline from this run
    python tools/perf-gate.py --processes 3   # fewer starting states: quicker, noisier
    python tools/perf-gate.py --base-commit SHA   # in CI: compare with the base
    python tools/perf-gate.py --strict        # in CI: fail unless counts were gated

``--out FILE`` writes this run's measurements in the baseline's format;
CI uploads it, so a baseline can be taken from a CI run (CONTRIBUTING.md).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmarks" / "perf_gate" / "cases.py"
MARKS = ROOT / "benchmarks" / "perf_gate" / "marks.c"
BASELINE = ROOT / "benchmarks" / "baselines" / "perf_gate.json"
# Format 2 adds each case's python_work; a format 1 baseline reads as one
# without it.
FORMAT = 2
READABLE_FORMATS = (1, 2)
# A case's keys in the baseline that are not program sizes.
NOT_SIZES = ("instructions", "estimated_cycles", "python_work", "tolerance", "address_keyed")

LAYOUT_ONLY = (
    "instructions moved with identical Python work, likely layout only (for example "
    "type version tags or allocation layout); judge before re-baselining"
)
# The largest change, either way, that identical Python work labels as
# layout only: the shifts seen were up to 0.5% (one new metaclass at import
# moved specialize_amplitude by +0.44%). Beyond it the change is in native
# code, as when a compile's passes do less (-19% for compile_surface_d5).
LAYOUT_SHIFT = 0.02
NATIVE_ONLY = (
    "instructions moved with identical Python work, by more than layout shifts do: "
    "the change is below Python, in native code"
)

# Fractions of the baseline's instructions per repetition.
REGRESSION = 0.004
# Callgrind runs, each from its own starting state (cases.py, starting_state),
# whose median is a case's count: with 11, a no-op change of the package (381
# more classes at import, or 40 more C types looked up) moved no case by more
# than 0.12%.
STATES = 11
# The spread between the starting states above which a case is reported: its
# count then depends on more than the state the gate varies. The largest
# spread measured on main's cases is 2.0% (bind_new_value, some 20,000
# instructions per repetition, where a few hundred make a percent).
SPREAD_WARNING = 0.03
IMPROVEMENT = 0.01
# The most a case may be above its anchor (--anchor: the lower of the
# committed baseline, taken by a perf_baseline run, and the baseline this run
# compares with): the baseline refreshes from main's own runs, each of which
# may be up to its tolerance above the last, and the anchor bounds what they
# add up to; a gain lowers it, so a gain is not room to creep back.
ANCHOR_DRIFT = 0.01

# The paths a change may touch and keep its base's measured code: the
# package's Python sources, and files the perf-gate job never reads. Any
# other path (native code, build files, pins, the job in ci.yml, the gate
# and its cases, data files) is measured code. Fails closed.
PYTHON_OR_TEXT = (
    "core/frontend/*.py",
    "core/frontend/*.pyi",
    "tests/*",
    "docs/*",
    "examples/*",
    "*.md",
    "LICENSE",
    "LICENSES/*",
    "NOTICE",
    "THIRD_PARTY_NOTICES",
    "REUSE.toml",
    "CITATION.cff",
    ".github/ISSUE_TEMPLATE/*",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/CODEOWNERS",
    "test/*",
    ".github/workflows/*",
    ".pre-commit-config.yaml",
    "pyrightconfig.json",
    ".clang-format",
    "tools/check-*.py",
    "tools/ci-*.py",
    "tools/stubtest-allowlist.txt",
    "tools/tutorial-scripts.py",
    "tools/release-notes.py",
    "benchmarks/baselines/*",
    "challenges/*",
)
# Read by the perf-gate job, but only through the parts build_inputs() takes.
BUILD_FILES = ("pyproject.toml", "uv.lock")
# The package's sources, which the build stages as links to them.
FRONTEND = "core/frontend"
AS_BASE = (
    "the change keeps its base's measured code; on its base's Python sources, measured on "
    "this build, the case ran the same Python work and the same calls outside the layout "
    "classes, so it is judged against its base: reported, not failed, and not a gain to keep"
)
AS_KEYED = (
    "its count less the change in cost per call of the address-keyed functions (ADDRESS_KEYED: "
    "MLIR lookups whose cost per call follows where a key lands in a hash table), judged against "
    "the baseline's records of them or else its base, is no more than its tolerance above the "
    "stored baseline, and what was taken out is at most 2% of the baseline's count, so it is "
    "reported, not failed, and not a gain to keep"
)
AS_NATIVE_BASE = (
    "the change touches native code; on its base, built in this job, the case ran the same "
    "Python work and the same calls of every named function outside the layout classes, so "
    "it is judged against its base: reported, not failed, and not a gain to keep"
)
# What a change may touch and still be judged against a base this job builds
# (native code and its build files may differ): not the gate, its cases, the
# job or the toolchain pin, which would measure the base differently.
NATIVE_BASE_REFUSED = (
    "tools/perf-gate.py",
    "benchmarks/perf_gate/*",
    ".github/workflows/ci.yml",
    "tools/mlir-toolchain.lock.json",
    "tools/fetch-mlir-toolchain.py",
    "pyproject.toml",
    "uv.lock",
)
# How the job builds the tree, and so the base: the package only, with the
# extension's symbols kept so that its functions have names in the dumps (its
# code is the same; strip only drops the names).
GATE_CMAKE_ARGS = (
    "-G",
    "Ninja",
    "-DCUDAQ_PULSE_BUILD_TESTS=OFF",
    "-DCUDAQ_PULSE_KEEP_SYMBOLS=ON",
)
# A native function whose number of calls may change with layout alone, by
# kind, as (class, object pattern, function pattern); either pattern may be
# None. Builds of identical native code, on the box and on CI's runner, ran
# different numbers of calls only in these kinds of functions (the evidence:
# the call counts of 20 cases on three pairs, and a CI run of a comment-only
# change).
LAYOUT_CLASSES = (
    # A hash table calls its equality callback once per probe, and an ordered
    # container its comparison once per step down its tree: both follow the
    # addresses of the keys, hashed or compared. MLIR's uniquer (types and
    # attributes; FloatAttr's callback compares floats), any DenseMapInfo's
    # isEqual, and the comparisons of std::map and std::set.
    (
        "container probes",
        None,
        r"function_ref<bool \(mlir::StorageUniquer::BaseStorage const\*\)>::callback_fn<"
        r"|^llvm::detail::IEEEFloat::bitwiseIsEqual\("
        r"|::isEqual\("
        r"|^std::common_comparison_category<.*std::operator<=>",
    ),
    # The interpreter's dict and set probes, type version tags and method
    # caches follow addresses and hashes too; what Python runs (bytecodes,
    # Python and C calls) is compared on its own.
    ("interpreter", r"^(python3(\.\d+)?|libpython3[.\d]*\.so.*)$", None),
    # When memory is taken and given back follows when a container grows,
    # which follows its probes: libc's allocator (and its own steps, among
    # them growing the heap and trimming it), C++'s new and delete, and
    # LLVM's buffers under its containers.
    (
        "allocation",
        r"^libc\.so",
        r"^(malloc|free|cfree|calloc|realloc|posix_memalign|aligned_alloc|memalign|valloc"
        r"|brk|sbrk|__default_morecore|__glibc_morecore|sysmalloc|systrim|_int_\w+"
        r"|\w*_chunk\w*|_mid_memalign\w*"
        r"|malloc_\w+|alloc_\w+|tcache_\w+|arena_\w+)(\.\w+)*$",
    ),
    (
        "allocation",
        None,
        r"^operator (new|delete)(\[\])?\(|^llvm::(allocate|deallocate)_buffer\(",
    ),
    # A container that grows copies its blocks, and a probe may compare keys
    # byte by byte: how often follows the same growth and probes. libc's own
    # memcpy, memmove, memset and memcmp (by their CPU-specific names).
    ("memory copies", r"^libc\.so", r"^_*(memcpy|memmove|memset|memcmp|bcmp)\w*$"),
    # A libc that does not name its functions (the box's) leaves them as
    # addresses: there they were its allocator's steps and its memory copies,
    # by their call counts against a libc that names them. Named so, as it
    # cannot tell which.
    ("libc, unnamed (allocator or memory copies)", r"^libc\.so", r"^0x[0-9a-f]+$"),
    # Code Callgrind finds in no mapped object ("???"): on the box the code
    # libc enters the kernel through, on CI's runner also the interpreter's
    # own functions. Named so, as it cannot tell which.
    ("unmapped (interpreter or kernel)", r"^\?\?\?$", None),
)

# Functions of the pinned MLIR toolchain whose own instructions per call
# follow where a key lands in a hash table: entered as often, they do the
# same work. A row that fails as a regression against the stored baseline,
# and whose base the job measured, is judged on its count less the change of
# those it entered exactly as often as its base, against the stored baseline
# (apply_address_keyed). Every entry is an anchored
# pattern for one function of MLIR or LLVM, never of this repository or the
# interpreter, with what it keys on and the CI runs that showed it entered
# as often on both sides with its cost per call moved. An entry is added in
# a pull request of its own that changes only this list and its test, and
# the owner approves it.
ADDRESS_KEYED = (
    # Keys on: the storage's TypeID (a DenseMap of TypeID to its parametric
    # uniquer), then the instance's hash in that uniquer's shard.
    # Evidence: CI runs 45638819498 (main) and 45685405489 (a branch): first_compile 984
    # entries each way, 544.6 -> 590.5 instructions per call; specialize_amplitude 740 each
    # way, 190.7 -> 272.0.
    r"^mlir::StorageUniquer::getParametricStorageTypeImpl\(",
    # Keys on: the attribute's TypeID in the context's map of abstract attributes.
    # Evidence: CI runs 45638819498 and 45685405489: first_compile 688 entries each way,
    # 35.4 -> 124.9 instructions per call.
    r"^mlir::detail::AttributeUniquer::initializeAttributeStorage\(",
    # Keys on: the operation's TypeID and name in the context's maps of registered
    # operations.
    # Evidence: CI runs 45638819498 and 45685405489: first_compile 443 entries each way,
    # 911.2 -> 831.0 instructions per call (lower).
    r"^mlir::RegisteredOperationName::insert\(",
)

# Callgrind's cache model, fixed so the estimate does not depend on the
# runner's CPU: 32 KiB 8-way L1 instruction and data caches, 8 MiB 16-way
# last level, 64-byte lines.
CACHES = ("--I1=32768,8,64", "--D1=32768,8,64", "--LL=8388608,16,64")
CACHE_EVENTS = ("Ir", "Dr", "Dw", "I1mr", "D1mr", "D1mw", "ILmr", "DLmr", "DLmw")


@dataclass
class Measured:
    # One count per run, run k from starting state k.
    instructions: list[float] = field(default_factory=list)
    estimated_cycles: list[float] = field(default_factory=list)
    # The case's repetitions in each run, as cases.py reports them.
    reps: int = 0


# The environment's key for the number of CPUs the run sees.
VISIBLE_CPUS = "visible_cpus"


def _environment(python: str) -> dict[str, Any]:
    """What the instruction counts depend on besides the code."""
    probe = (
        "import json, platform; print(json.dumps({'python': platform.python_version(), "
        "'machine': platform.machine(), 'libc': ' '.join(platform.libc_ver())}))"
    )
    env = json.loads(subprocess.check_output([python, "-c", probe], text=True))
    compiler = shutil.which("c++") or shutil.which("cc")
    if compiler:
        out = subprocess.run([compiler, "--version"], capture_output=True, text=True)
        env["compiler"] = out.stdout.splitlines()[0] if out.stdout else ""
    if shutil.which("valgrind"):
        env["valgrind"] = subprocess.check_output(["valgrind", "--version"], text=True).strip()
    lock = json.loads((ROOT / "tools" / "mlir-toolchain.lock.json").read_text())
    env["mlir_toolchain"] = lock["release_tag"]
    env[VISIBLE_CPUS] = visible_cpus()
    return env


def visible_cpus() -> int:
    """The CPUs this process may run on, as MLIR's thread pool counts them
    (its measured children inherit them): the affinity mask where the
    platform has one, which ``docker run --cpuset-cpus`` and ``taskset``
    set, else every CPU."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


# What a measured process gets as PATH: the same in every run, whatever the
# job's PATH is (it runs nothing it looks up; Valgrind is given by its path).
RUN_PATH = "/usr/bin:/bin"


def run_dir() -> Path:
    """The measured processes' own folder (their HOME, the marks library),
    at the same path in every run of a checkout: the path strings a process
    starts with are hashed and allocated before a case runs, and a folder
    named at random moved a case's count by up to 0.67% between runs."""
    return ROOT / "build" / "perf-gate"


def _run_env(pythonpath: str, home: str) -> dict[str, str]:
    """A fixed environment: the process sees the same variables, with the
    same values, and so the same stack and heap layout, in every run."""
    return {
        "PATH": RUN_PATH,
        "HOME": home,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONPATH": pythonpath,
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        # One MLIR context for the whole run, made by the first compile: a
        # new one is otherwise made every 256 modules, inside whichever
        # case reaches that number.
        "CUDAQ_PULSE_CONTEXT_MAX_MODULES": str(1 << 40),
        "CUDAQ_PULSE_CONTEXT_MAX_WORDS": str(1 << 40),
        # NumPy's OpenBLAS otherwise starts a worker per CPU, whose waiting
        # for work Callgrind counts with the case that runs meanwhile.
        "OPENBLAS_NUM_THREADS": "1",
    }


def _structural(
    python: str, env: dict[str, str]
) -> tuple[dict[str, dict[str, int]], dict[str, float]]:
    """Each case's program sizes, and the tolerances the cases declare."""
    out = subprocess.run(
        [python, str(CASES), "--structural"], env=env, capture_output=True, text=True, cwd=ROOT
    )
    if out.returncode:
        sys.exit(f"perf gate: {CASES.name} --structural failed:\n{out.stderr}")
    result = json.loads(out.stdout)
    return result["sizes"], result["tolerances"]


def _byte_compile(python: str, env: dict[str, str], pythonpath: str) -> None:
    """Byte-compiles the package, the benchmarks and the installed packages
    first, so no run compiles a module inside a case."""
    purelib = subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        text=True,
    ).strip()
    for directory in (pythonpath, str(ROOT / "benchmarks"), purelib):
        subprocess.run(
            [python, "-m", "compileall", "-q", directory],
            env={**env, "PYTHONDONTWRITEBYTECODE": ""},
            check=True,
            stdout=subprocess.DEVNULL,
        )


def _build_marks(directory: Path) -> Path:
    library = directory / "libperf_gate_marks.so"
    compiler = os.environ.get("CC") or shutil.which("cc") or "gcc"
    subprocess.run(
        [compiler, "-O2", "-shared", "-fPIC", "-o", str(library), str(MARKS)], check=True
    )
    return library


def _no_aslr() -> list[str]:
    """``setarch -R`` where the kernel lets this process turn off address
    randomization (a container's seccomp profile may not)."""
    setarch = shutil.which("setarch")
    if setarch is None:
        return []
    command = [setarch, platform.machine(), "-R"]
    probe = subprocess.run([*command, "true"], capture_output=True)
    return command if probe.returncode == 0 else []


class GateError(Exception):
    """Measurements that cannot be trusted: the gate fails in every mode."""


@dataclass
class Dump:
    name: str
    events: dict[str, int]
    summary: dict[str, int] | None


# A cost line starts with its positions (a number, "0x" address, or a
# "+n", "-n" or "*" relative to the last one) or, without positions, its
# first event.
_COST_LINE = re.compile(r"[0-9+*-]")


def parse_dump(text: str) -> Dump | None:
    """One Callgrind dump written by a ``perf_gate_stop`` client request, or
    None for any other dump.

    The events are the ``totals:`` line, which Callgrind writes as the sum
    of the dump's self-cost lines: the lines after ``calls=`` (a call's
    inclusive cost) and ``jump=``/``jcnd=`` are not self cost. The sum is
    checked against it. The header's ``summary:`` is kept for comparison."""
    trigger = re.search(r"^desc: Trigger: Client Request: (.+)$", text, re.MULTILINE)
    if trigger is None:
        return None
    name = trigger.group(1).strip()
    names: list[str] | None = None
    positions = 1  # "positions: line" when the header does not say
    summary = totals = None
    self_cost: list[int] = []
    not_self = False

    def costs(fields: list[str]) -> dict[str, int]:
        if names is None or len(fields) > len(names):
            raise GateError(f"dump for {name}: costs {fields} do not match its events: line")
        values = [int(v) for v in fields]
        return dict(zip(names, values + [0] * (len(names) - len(values)), strict=True))

    for line in text.splitlines():
        if line.startswith("positions:"):
            positions = len(line.partition(":")[2].split())
        elif line.startswith("events:"):
            names = line.partition(":")[2].split()
            self_cost = [0] * len(names)
        elif line.startswith("summary:"):
            summary = costs(line.partition(":")[2].split())
        elif line.startswith("totals:"):
            totals = costs(line.partition(":")[2].split())
        elif line.startswith(("calls=", "jump=", "jcnd=")):
            not_self = True
        elif _COST_LINE.match(line):
            if not_self:
                not_self = False
                continue
            for i, value in enumerate(costs(line.split()[positions:]).values()):
                self_cost[i] += value
    if names is None or totals is None:
        raise GateError(f"dump for {name} has no events: or totals: line (truncated?)")
    if list(totals.values()) != self_cost:
        raise GateError(
            f"dump for {name}: totals {list(totals.values())} differ from the sum of its "
            f"cost lines {self_cost}"
        )
    return Dump(name, totals, summary)


def estimated_cycles(events: dict[str, int]) -> float | None:
    """``L1 hits + 5 x LL hits + 35 x memory accesses``, from a dump with
    cache simulation."""
    if not all(name in events for name in CACHE_EVENTS):
        return None
    accesses = events["Ir"] + events["Dr"] + events["Dw"]
    l1_misses = events["I1mr"] + events["D1mr"] + events["D1mw"]
    ll_misses = events["ILmr"] + events["DLmr"] + events["DLmw"]
    return (accesses - l1_misses) + 5 * (l1_misses - ll_misses) + 35 * ll_misses


Difference = tuple[str, dict[str, int]]


def _callgrind(
    python: str,
    env: dict[str, str],
    marks: Path,
    directory: Path,
    prefix: list[str],
    state: int = 0,
    extra: tuple[str, ...] = (),
) -> tuple[dict[str, dict[str, float]], list[Difference]]:
    """One Callgrind run of every case from starting state *state* (cases.py,
    starting_state): its events per repetition, and how far each dump's
    summary is above its totals. The dumps and Valgrind's log stay in
    *directory*; *extra* goes to cases.py."""
    directory.mkdir(parents=True)
    command = [
        *prefix,
        shutil.which("valgrind") or "valgrind",
        "--tool=callgrind",
        "--instr-atstart=no",
        "--cache-sim=yes",
        *CACHES,
        f"--callgrind-out-file={directory}/callgrind.out",
        python,
        str(CASES),
        "--measure",
        str(marks),
        "--state",
        str(state),
        *extra,
    ]
    out = subprocess.run(command, env=env, capture_output=True, text=True, cwd=ROOT)
    (directory / "valgrind.log").write_text(out.stderr)
    if out.returncode:
        raise GateError(f"Callgrind run failed ({directory.name}):\n{out.stderr[-4000:]}")
    reps = json.loads(out.stdout.strip().splitlines()[-1])
    results: dict[str, dict[str, float]] = {}
    differences: list[Difference] = []
    for path in sorted(directory.glob("callgrind.out*")):
        dump = parse_dump(path.read_text(errors="replace"))
        if dump is None:
            continue
        if dump.name not in reps or dump.name in results:
            raise GateError(f"unexpected Callgrind dump {path.name} for {dump.name}")
        n = reps[dump.name]
        cycles = estimated_cycles(dump.events)
        results[dump.name] = {
            "instructions": dump.events.get("Ir", 0) / n,
            "estimated_cycles": float("nan") if cycles is None else cycles / n,
            "reps": n,
        }
        if dump.summary is not None:
            above = {k: dump.summary.get(k, 0) - v for k, v in dump.events.items()}
            differences.append((f"{dump.name} ({directory.name}/{path.name})", above))
    missing = set(reps) - set(results)
    if missing:
        raise GateError(f"no Callgrind dump for {', '.join(sorted(missing))} ({directory.name})")
    return results, differences


# The most instructions the marks' own blocks can put between a dump's
# summary and its totals.
MARKS_INSTRUCTIONS = 64


def dump_notes(differences: list[Difference]) -> tuple[list[str], str]:
    """Warnings for the dumps whose summary: differs from their totals: in
    a way the marks do not explain, and a note when the others differ by
    a few events, which the marks do.

    The summary is the running total since the zeroing request, counted
    instruction by instruction under --cache-sim=yes. The cost lines count
    a block's instructions when the next block starts: they leave out the
    marks' block that ends in the dump request, and take in the one that
    ends in the zeroing request, which the summary leaves out. So the two
    differ by at most MARKS_INSTRUCTIONS in each event, by how much
    depending on where the case's last blocks end and on which of the
    marks' accesses miss the simulated cache."""
    if not differences:
        return [], ""

    def moved(above: dict[str, int]) -> str:
        return ", ".join(f"{k} {v:+d}" for k, v in above.items() if v)

    def explained(above: dict[str, int]) -> bool:
        return all(abs(v) <= MARKS_INSTRUCTIONS for v in above.values())

    counted = collections.Counter(
        tuple(sorted(above.items())) for _, above in differences if explained(above)
    )
    shared = dict(counted.most_common(1)[0][0]) if counted else {}
    usual = moved(shared)
    if len(counted) > 1:
        usual = f"at most {MARKS_INSTRUCTIONS} in each event (most often {usual})"
    odd = [(where, above) for where, above in differences if not explained(above)]
    warnings = [
        f"{where}: the dump's summary: differs from its totals: by {moved(above)}"
        + (f", not {usual} like the other dumps" if any(shared.values()) else "")
        for where, above in odd
    ]
    note = ""
    if any(shared.values()):
        note = (
            f"{'every other' if odd else 'every'} dump's summary: is {usual} from its "
            "totals: (the marks' own blocks); the totals are used"
        )
    return warnings, note


def measure_instructions(
    python: str, env: dict[str, str], processes: int, workdir: Path, dumps: Path
) -> tuple[dict[str, Measured], list[Difference], bool]:
    """Each case's instructions per repetition in *processes* runs, made side
    by side, run k from starting state k (their dumps in *dumps*; the marks
    library in *workdir*, the run folder), how far each dump's summary is
    above its totals, and whether address randomization was off. A case's
    count is the median of its runs' (count)."""
    marks = _build_marks(workdir)
    prefix = _no_aslr()
    with concurrent.futures.ThreadPoolExecutor(processes) as pool:
        runs = list(
            pool.map(
                lambda k: _callgrind(python, env, marks, dumps / f"run{k}", prefix, state=k),
                range(processes),
            )
        )
    measured: dict[str, Measured] = {}
    differences: list[Difference] = []
    for run, run_differences in runs:
        differences += run_differences
        for name, values in run.items():
            m = measured.setdefault(name, Measured())
            m.instructions.append(values["instructions"])
            m.estimated_cycles.append(values["estimated_cycles"])
            m.reps = int(values["reps"])
    return measured, differences, bool(prefix)


def count(values: list[float]) -> float:
    """A case's count from its runs' counts, one per starting state: their
    median, which a run from an unlucky state does not move."""
    return statistics.median(values)


PythonWork = dict[str, dict[str, float]]
# Each case's count measured on the base, and its Python work there.
Base = dict[str, tuple[float, dict[str, float] | None]]


def measure_python_work(python: str, env: dict[str, str]) -> tuple[PythonWork | None, str]:
    """Each case's Python-level work per repetition (bytecodes, Python
    calls, C calls), from two native runs of ``cases.py --python-work``
    made side by side, or None and why it is not used: the counts take
    Python 3.12's sys.monitoring, and two runs must agree."""

    def run(_: int) -> PythonWork:
        out = subprocess.run(
            [python, str(CASES), "--python-work"],
            env=env,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        if out.returncode:
            raise GateError(f"{CASES.name} --python-work failed:\n{out.stderr[-4000:]}")
        return json.loads(out.stdout.strip().splitlines()[-1])

    try:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            first, second = pool.map(run, range(2))
    except GateError as e:
        return None, f"Python work not counted: {e}"
    if not first:
        return None, "Python work not counted: it takes sys.monitoring (Python 3.12+)"
    if first != second:
        differ = sorted(n for n in set(first) | set(second) if first.get(n) != second.get(n))
        return None, (
            f"Python work not used: two identical runs counted it differently ({', '.join(differ)})"
        )
    return first, ""


def _count(x: float) -> str:
    return f"{x:,.3f}".rstrip("0").rstrip(".")


def work_changes(expected: dict[str, float], measured: dict[str, float]) -> list[str]:
    """Each counter of Python work with its change per repetition, or an
    empty list if none changed."""
    keys = [*measured, *(k for k in expected if k not in measured)]
    if all(expected.get(k) == measured.get(k) for k in keys):
        return []
    changes = []
    for k in keys:
        old, new = expected.get(k), measured.get(k)
        if old == new:
            changes.append(f"{k} same")
        elif old is None or new is None:
            changes.append(
                f"{k} {'none' if old is None else _count(old)} -> "
                f"{'none' if new is None else _count(new)}"
            )
        else:
            delta = _count(new - old)
            changes.append(
                f"{k} {_count(old)} -> {_count(new)} ({'' if new < old else '+'}{delta})"
            )
    return changes


# Instructions per repetition below which a count is wrong, not fast (a
# compile or a load is well above a million), and pairs of cases whose first
# does several times the work of the second.
MINIMUM = 200
MINIMUM_COMPILE = 100_000
HEAVIER = (
    ("first_compile", "compile_bell"),
    ("compile_surface_d5", "compile_bell"),
    ("compile_calls_large", "compile_calls_small"),
)


def implausible(measured: dict[str, Measured], cases: set[str]) -> list[str]:
    """Why the instruction counts cannot be right: a case of *cases* without
    a count, a count of zero or one too small for its case, or a heavier
    case measuring less than twice a lighter one. Empty if plausible."""
    problems = [f"{name}: no instruction count measured" for name in sorted(cases - set(measured))]
    for name, m in sorted(measured.items()):
        heavy = name.startswith(("compile_", "first_", "load_"))
        least = MINIMUM_COMPILE if heavy else MINIMUM
        if not m.instructions or not all(x >= least for x in m.instructions):
            problems.append(
                f"{name}: {', '.join(_num(x) for x in m.instructions) or 'no'} instructions "
                f"per repetition measured; a count below {least:,} is not plausible"
            )
    for heavy, light in HEAVIER:
        if heavy in measured and light in measured:
            h, lo = count(measured[heavy].instructions), count(measured[light].instructions)
            if not h >= 2 * lo or lo <= 0:
                problems.append(
                    f"{heavy} measured {_num(h)} instructions per repetition, not more than "
                    f"twice {light}'s {_num(lo)}: the counts do not follow the work"
                )
    return problems


@dataclass
class Row:
    name: str
    baseline: float | None
    measured: float | None
    spread: float | None
    cycles: float | None
    sizes: str
    verdict: str
    tolerance: float = REGRESSION
    # The count of each run, run k from starting state k; *measured* is
    # their median.
    runs: list[float] = field(default_factory=list)
    # How the case's Python work compares with the baseline's: None where
    # either has none, else each counter's change (empty if the same).
    work_changes: list[str] | None = None
    # The change of the case's count from its base's, where the base ran
    # the same Python work, and why the row is not compared with its base
    # (None: no base was given; "": it is).
    own: float | None = None
    scope: str | None = None
    # Against a base this job built or measured: the named functions whose
    # calls differed, each with its layout class (None: outside them); None
    # where the calls were not compared.
    calls: list[tuple[str, str | None]] | None = None
    # Whether the row is layout only against its base (the base's Python
    # work, and no call outside the layout classes differs): None where no
    # base judged it. ``base_name`` is the base's short commit.
    on_base: bool | None = None
    base_name: str = ""
    # Where that base ran: built in this job (a change to native code), or
    # its Python sources measured on this build.
    base_where: str = "built in this job"
    # For a layout-only row that fails against its base: what to bring to
    # the owner (shift_detail), from the dumps of the tree and the base.
    shift: str = ""
    # For a row that failed as a regression, with an address-keyed function
    # that moved against the baseline's records or its base: its judgement on
    # the rest.
    keyed: Keyed | None = None

    @property
    def work(self) -> str:
        if self.work_changes is None:
            return ""
        return "changed" if self.work_changes else "same"

    @property
    def delta(self) -> float | None:
        if self.baseline is None or self.measured is None or not self.baseline:
            return None
        return self.measured / self.baseline - 1


def compare(
    baseline: dict[str, Any],
    sizes: dict[str, dict[str, int]],
    instructions: dict[str, Measured] | None,
    python_work: PythonWork | None = None,
    base: Base | None = None,
    scope: str | None = None,
    native: NativeBase | None = None,
    tree_calls: list[dict[str, Calls]] | None = None,
    base_calls: list[dict[str, Calls]] | None = None,
    base_name: str = "",
) -> list[Row]:
    """One row per case of the baseline or of this run, with its verdict:
    ``ok``, ``faster`` (within ``IMPROVEMENT``), ``new`` (a case the
    baseline does not have yet, with its sizes and counts, which passes) or
    a failure: ``slower``, ``improved`` (update the baseline), ``sizes``,
    ``removed``, ``no baseline``. In bootstrap mode a case without an
    instruction count is ``bootstrap``, which passes. Where this run and the baseline both
    have the case's Python work, the row has its changes. Against a base
    (*base*, the base's Python sources measured on this build, with its
    calls *base_calls*, one dict per run; or *native*, a base built in this
    job), a row is layout only when the base ran the same Python work and,
    in most runs, every function outside the layout classes was called as
    many times in this tree's run (*tree_calls*) as in the base's run from
    the same state (judge_calls); a failing layout-only row is ``layout``, which
    passes, when its count is at most its tolerance above the base's (any
    lower count passes). *base_name* names the base in the reasons."""
    cases = baseline.get("cases", {})
    bootstrap = baseline.get("bootstrap") is True
    rows = []
    for name in sorted(set(cases) | set(sizes)):
        expected = cases.get(name)
        if name not in sizes:
            rows.append(Row(name, None, None, None, None, "", "removed"))
            continue
        new = expected is None
        if expected is None:
            # Not in the baseline yet: its sizes and counts are measured and
            # reported, not gated, until a baseline taken from main's CI
            # includes it.
            expected = {}
            sized = ", ".join(f"{key} {value}" for key, value in sorted(sizes[name].items()))
        else:
            changed = [
                f"{key} {expected.get(key)} -> {value}"
                for key, value in sorted(sizes[name].items())
                if expected.get(key) != value
            ]
            changed += [
                f"{key} {expected[key]} -> none"
                for key in sorted(expected)
                if key not in NOT_SIZES and key not in sizes[name]
            ]
            sized = "; ".join(changed) or "same"
        tolerance = float(expected.get("tolerance", REGRESSION))
        row = Row(
            name,
            expected.get("instructions"),
            None,
            None,
            None,
            sized,
            "new" if new else "sizes" if sized != "same" else "ok",
            tolerance,
        )
        if instructions is not None:
            m = instructions.get(name)
            if m is not None:
                low, high, middle = min(m.instructions), max(m.instructions), count(m.instructions)
                row.measured = middle
                row.runs = list(m.instructions)
                row.spread = (high - low) / middle if middle else 0.0
                row.cycles = count(m.estimated_cycles)
            work = (python_work or {}).get(name)
            if work is not None and "python_work" in expected:
                row.work_changes = work_changes(expected["python_work"], work)
            if row.baseline is None:
                if row.verdict == "ok":
                    row.verdict = "bootstrap" if bootstrap else "no baseline"
            elif row.verdict == "ok" and row.delta is not None:
                if row.delta > tolerance:
                    row.verdict = "slower"
                elif row.delta < -IMPROVEMENT:
                    row.verdict = "improved"
                elif row.delta < -tolerance:
                    row.verdict = "faster"
            row.scope = scope
            row.base_name = base_name
            # Its base: built in this job (a change to native code), else
            # the base's Python sources on this build.
            judged: tuple[float, Any, list[Calls] | None] | None = None
            if native is not None and name in native and tree_calls is not None:
                judged = native[name]
            elif base is not None and name in base:
                row.base_where = "measured on this build"
                base_count, base_work = base[name]
                judged = (
                    base_count,
                    base_work,
                    None if base_calls is None else [run.get(name, {}) for run in base_calls],
                )
            # A baseline without Python work (format 1) is not compared with a
            # base, and a gain only with the baseline's work, so that a gain
            # from changed work is kept by a new baseline.
            if (
                judged is not None
                and row.measured
                and work is not None
                and row.work_changes is not None
                and (row.verdict != "improved" or row.work_changes == [])
            ):
                base_count, base_work, calls = judged
                if base_work != work:
                    row.on_base = False
                    if native is not None and name in native:
                        row.scope = "its base, built in this job, ran other Python work"
                elif base_count:
                    row.own = row.measured / base_count - 1
                    row.on_base = True
                    if calls is not None:
                        row.calls, row.on_base = judge_calls(
                            [run.get(name, {}) for run in tree_calls or []], calls
                        )
                    # Layout only: judged against its base, at the same limit
                    # above it; lower passes and is not a gain to keep.
                    if (
                        row.on_base
                        and row.verdict in ("slower", "improved")
                        and row.own <= row.tolerance
                    ):
                        row.verdict = "layout"
        rows.append(row)
    return rows


# A case not in the baseline yet ("new") is reported and passes: a baseline
# comes only from a CI run (--help, taking a baseline), and the first one
# taken from main's CI after the case is added gates it.
# A gain ("improved") is reported and passes (gain_notes): only a slowdown
# fails on instructions.
FAILING = {"slower", "sizes", "removed", "no baseline"}


def failure_kind(r: Row) -> str | None:
    """What a failure on instructions is: ``layout only`` (against its base,
    the base's Python work and no call outside the layout classes differs;
    without a base, the same Python work as the baseline's and a change
    within ``LAYOUT_SHIFT`` either way), else a ``regression`` or a
    ``gain``; None for other failures."""
    if r.verdict not in ("slower", "improved"):
        return None
    if r.on_base is True:
        return "layout only"
    # Calls of its own code differ on its base: not layout.
    if r.on_base is False and r.own is not None:
        return "regression" if r.verdict == "slower" else "gain"
    if may_be_layout(r) and r.work_changes == []:
        return "layout only"
    return "regression" if r.verdict == "slower" else "gain"


def may_be_layout(r: Row) -> bool:
    """Whether its base could judge a failure on instructions: within
    ``LAYOUT_SHIFT`` either way, with the Python work of both the baseline
    and this run. A slower row is judged on its base's work, not the
    baseline's (code merged after the baseline can change a case's work);
    a gain only with the baseline's work, so that a gain from changed work
    is kept by a new baseline."""
    return (
        r.verdict in ("slower", "improved")
        and r.delta is not None
        and abs(r.delta) <= LAYOUT_SHIFT
        and r.work_changes is not None
        and (r.work_changes == [] or r.verdict == "slower")
    )


def _by_class(calls: list[tuple[str, str | None]] | None) -> str:
    """The calls that differed from the base's, counted by layout class."""
    if calls is None:
        return "calls not compared"
    counted = collections.Counter(cls for _, cls in calls if cls is not None)
    # Outside the classes in fewer than half the runs (judge_calls).
    few = [what for what, cls in calls if cls is None]
    if not counted and not few:
        return "no call differs"
    text = (
        "calls differ only in layout classes ("
        + ", ".join(f"{cls} {n}" for cls, n in sorted(counted.items()))
        + ")"
        if counted
        else "no call in a layout class differs"
    )
    if few:
        text += f"; outside them, in fewer than half the runs: {', '.join(few)}"
    return text


def _base(r: Row) -> str:
    return f"its base {r.base_name}" if r.base_name else "its base"


def failure_reason(r: Row) -> str:
    """Why a failing row fails. A failure on instructions says its kind
    (``failure_kind``) and what judged it: its base built in this job (a
    layout-only row, by its change from the base), else the stored
    baseline, with why its base did not judge it. Every kind fails."""
    kind = failure_kind(r)
    reason = {
        "slower": f"{_pct(r.delta)} instructions (limit +{100 * r.tolerance:g}%)",
        "improved": f"{_pct(r.delta)} instructions (beyond -{100 * IMPROVEMENT:g}%)",
        "sizes": f"program sizes changed: {r.sizes}",
        "removed": "in the baseline but no longer a case",
        "no baseline": "no instruction count in the baseline",
    }[r.verdict]
    if kind is None:
        return f"{r.name}: {reason}"
    keyed = (
        f"; judged outside its address-keyed functions: {keyed_text(r.keyed, r.tolerance)}: fails"
        if r.keyed is not None
        else ""
    )
    if r.on_base is True:
        return (
            f"{r.name}: layout only, {_pct(r.own)} from {_base(r)} {r.base_where} "
            f"(limit +{100 * r.tolerance:g}%): fails, the owner's to accept or not; same Python "
            f"work; {_by_class(r.calls)}"
            + (f"; bring to the owner: {r.shift}" if r.shift else "")
            + keyed
        )
    if kind == "gain":
        reason += ": passes, kept by the next baseline from main's CI"
    if kind == "layout only":
        reason += f"; {LAYOUT_ONLY}"
    elif r.work_changes == []:
        reason += f"; {NATIVE_ONLY}"
    elif r.work_changes:
        reason += f"; Python work changed per repetition: {', '.join(r.work_changes)}"
    if r.on_base is False:
        outside = [what for what, cls in (r.calls or []) if cls is None]
        if r.own is None:
            why = f"{_base(r)} ran other Python work"
        else:
            # Every one, so that a reader can audit the row.
            why = f"calls differ outside the layout classes on {_base(r)}: {', '.join(outside)}"
        reason += f"; judged against the stored baseline: {why}"
    elif r.scope:
        reason += f"; judged against the stored baseline: no base built in this job ({r.scope})"
    return f"{r.name}: {kind}, {reason}{keyed}"


def gain_notes(rows: list[Row]) -> list[str]:
    """One line for each row more than ``IMPROVEMENT`` below the baseline
    (and not judged against its base): reported, and passing."""
    notes = []
    for r in rows:
        if r.verdict != "improved":
            continue
        line = f"{r.name}: gain, {_pct(r.delta)} instructions (beyond -{100 * IMPROVEMENT:g}%)"
        if r.work_changes:
            line += f"; Python work changed per repetition: {', '.join(r.work_changes)}"
        elif r.work_changes == []:
            line += "; same Python work" + (
                f" (within {100 * LAYOUT_SHIFT:g}%: may be layout only)"
                if abs(r.delta or 0) <= LAYOUT_SHIFT
                else ": the change is below Python, in native code"
            )
        notes.append(line + ": passes")
    return notes


def layout_notes(rows: list[Row]) -> list[str]:
    """One line for each row that passed as layout."""
    return [
        f"{r.name}: layout, {_pct(r.own)} from {_base(r)} {r.base_where} "
        f"(limit +{100 * r.tolerance:g}%): passes, not a gain to keep; {_by_class(r.calls)}"
        for r in rows
        if r.verdict == "layout" and r.own is not None
    ]


def keyed_notes(rows: list[Row]) -> list[str]:
    """One line for each row that passed as address-keyed."""
    return [
        f"{r.name}: address-keyed, {_pct(r.delta)} against the stored baseline"
        + ("" if r.keyed.records else f" and {_pct(r.keyed.whole)} from {_base(r)} {r.base_where}")
        + f"; {keyed_text(r.keyed, r.tolerance)}: passes, not a gain to keep"
        for r in rows
        if r.verdict == "address-keyed" and r.keyed is not None
    ]


def not_python_or_text(files: list[str]) -> list[str]:
    """The paths of *files* that are not Python sources or text (PYTHON_OR_TEXT;
    ci.yml holds the perf-gate job)."""
    return [
        f
        for f in files
        if f == ".github/workflows/ci.yml"
        or not any(fnmatch.fnmatchcase(f, p) for p in PYTHON_OR_TEXT)
    ]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=120
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return None if out.returncode else out.stdout


def build_inputs(rev: str) -> str | None:
    """What the perf-gate job reads of pyproject.toml and uv.lock at *rev*:
    the build tables, and the locked packages of the project's dependencies
    and its build group (uv sync --no-default-groups --group build): every
    entry of a package's name, since a lock split by Python version may
    lock a name more than once."""
    try:
        py = tomllib.loads(_git("show", f"{rev}:pyproject.toml") or "")
        lock = tomllib.loads(_git("show", f"{rev}:uv.lock") or "")
    except tomllib.TOMLDecodeError:
        return None
    tool = py.get("tool", {})
    keep: dict[str, Any] = {
        "build-system": py.get("build-system"),
        "build": py.get("dependency-groups", {}).get("build"),
        **{k: tool.get(k) for k in ("uv", "setuptools_scm")},
        # What goes into an sdist does not reach the build this job makes.
        "scikit-build": {k: v for k, v in (tool.get("scikit-build") or {}).items() if k != "sdist"},
    }
    packages: dict[str, list[dict[str, Any]]] = {}
    for p in lock.get("package", []):
        packages.setdefault(p["name"], []).append(p)
    root = [p for p in lock.get("package", []) if p.get("source", {}).get("virtual") == "."]
    todo = [
        d["name"]
        for p in root
        for d in p.get("dependencies", []) + p.get("dev-dependencies", {}).get("build", [])
    ]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name not in seen and name in packages:
            seen.add(name)
            todo += [d["name"] for p in packages[name] for d in p.get("dependencies", [])]
    keep["locked"] = [p for n in sorted(seen) for p in packages[n]]
    return json.dumps(keep, sort_keys=True, default=str)


def measured_paths(commit: str, head: str = "HEAD") -> list[str] | None:
    """The paths of measured code in which *head* differs from *commit* (a
    rename lists both), or None if git cannot compare them."""
    out = _git("diff", "--name-only", "--no-renames", commit, head, "--")
    if out is None:
        return None
    others = not_python_or_text([line for line in out.splitlines() if line])
    if set(others) & set(BUILD_FILES):
        before, after = build_inputs(commit), build_inputs(head)
        if before is not None and before == after:
            others = [f for f in others if f not in BUILD_FILES]
    return others


def base_scope(commit: str) -> str:
    """Why this tree's rows are not compared with its base *commit*: it is
    not an ancestor of this tree (the commit the change was applied to: a
    pull request's first parent, a branch's merge base with main), or the
    change touches measured code, or git cannot tell; "" when they are."""
    base = _git("rev-parse", "--verify", f"{commit}^{{commit}}")
    if base is None:
        return f"git cannot find the base {commit[:8]}"
    if _git("merge-base", "--is-ancestor", base.strip(), "HEAD") is None:
        return f"the base {commit[:8]} is not an ancestor of this tree"
    others = measured_paths(commit)
    if others is None:
        return f"git cannot compare this tree with its base {commit[:8]}"
    if not others:
        return ""
    more = f" and {len(others) - 3} more" if len(others) > 3 else ""
    return f"the change touches measured code: {', '.join(others[:3])}{more}"


def measure_base(
    commit: str,
    python: str,
    env: dict[str, str],
    pythonpath: str,
    processes: int,
    workdir: Path,
    dumps: Path,
) -> tuple[Base | None, str]:
    """Each case's count and Python work on the base's Python sources, which
    replace the tree's under FRONTEND for the measurement, so that the
    same build, paths and environment run them; or None and why not. The
    tree's sources are restored after it (FRONTEND must have no
    uncommitted change; a file only the base has stays, untracked, and
    the build has no link to it)."""
    if _git("status", "--porcelain", "--", FRONTEND) != "":
        return None, f"{FRONTEND} differs from HEAD's, or git cannot tell"
    if _git("restore", f"--source={commit}", "--worktree", "--", FRONTEND) is None:
        return None, f"git cannot check out the base's {FRONTEND}"
    try:
        _byte_compile(python, env, pythonpath)
        measured, _, _ = measure_instructions(python, env, processes, workdir, dumps)
        work, why = measure_python_work(python, env)
    except (GateError, subprocess.CalledProcessError) as e:
        return None, f"the base could not be measured: {str(e).splitlines()[0]}"
    finally:
        if _git("restore", "--source=HEAD", "--worktree", "--", FRONTEND) is None:
            raise GateError(f"git cannot restore {FRONTEND} after measuring the base")
    if work is None:
        return None, f"on the base, {why}"
    return {n: (count(m.instructions), work.get(n)) for n, m in measured.items()}, ""


# A native function, as (object file name, function name).
Function = tuple[str, str]
Calls = dict[Function, int]
# Each case's count, Python work and calls (one dict per run) on a base
# built in this job.
NativeBase = dict[str, tuple[float, dict[str, float] | None, list[Calls]]]


def dump_calls(text: str) -> Calls:
    """The calls made to each function in one Callgrind dump, from its
    ``calls=`` lines: the callee is the ``cfn=`` before it, in the object
    of the ``cob=`` before that or else of its caller (``ob=``). Names and
    objects are compressed to ``(id)`` after their first use; a recursion
    level's ``'n`` suffix counts with its function."""
    names: dict[str, str] = {}
    objects: dict[str, str] = {}

    def expand(table: dict[str, str], value: str) -> str:
        m = re.match(r"\((\d+)\)(?: (.*))?$", value)
        if m is None:
            return value
        if m.group(2) is not None:
            table[m.group(1)] = m.group(2)
        return table.get(m.group(1), value)

    calls: Calls = {}
    ob = cob = cfn = ""
    for line in text.splitlines():
        if line.startswith("ob="):
            ob = expand(objects, line[3:].strip())
        elif line.startswith("cob="):
            cob = expand(objects, line[4:].strip())
        elif line.startswith("fn="):
            expand(names, line[3:].strip())
            cob = ""
        elif line.startswith("cfn="):
            cfn = expand(names, line[4:].strip())
        elif line.startswith("calls="):
            key = (Path(cob or ob).name, re.sub(r"'\d+$", "", cfn))
            calls[key] = calls.get(key, 0) + int(line[6:].split()[0])
            cob = ""
    return calls


def layout_class(function: Function) -> str | None:
    """The layout class of *function* (LAYOUT_CLASSES), or None."""
    obj, name = function
    for label, obj_pattern, name_pattern in LAYOUT_CLASSES:
        if (obj_pattern is None or re.search(obj_pattern, obj)) and (
            name_pattern is None or re.search(name_pattern, name)
        ):
            return label
    return None


def call_differences(tree: Calls, base: Calls) -> list[tuple[str, str | None]]:
    """The functions called a different number of times in *tree* than in
    *base*, each as "object:name (base -> tree)" with its layout class."""
    differ = []
    for function in sorted(set(tree) | set(base)):
        before, after = base.get(function, 0), tree.get(function, 0)
        if before != after:
            obj, name = function
            differ.append((f"{obj}:{name} ({before} -> {after})", layout_class(function)))
    return differ


def judge_calls(tree: list[Calls], base: list[Calls]) -> tuple[list[tuple[str, str | None]], bool]:
    """Each run's calls in *tree* against the base's run from the same
    starting state in *base*: every function called a different number of
    times in any run, as call_differences names it (with "in n of K runs"
    where not in all), and whether most runs (more than half) differ only
    in layout classes. One run's layout can move a call that is outside
    the classes; a change of the code moves it in every run."""
    if not base or len(tree) != len(base):
        return [(f"the calls of {len(tree)} runs against {len(base)} on the base", None)], False
    # Each function that differs: as its first differing run names it, its
    # class, and in how many runs it differs.
    seen: dict[str, list[Any]] = {}
    outside = 0
    for tree_run, base_run in zip(tree, base, strict=True):
        differ = call_differences(tree_run, base_run)
        outside += any(cls is None for _, cls in differ)
        for what, cls in differ:
            seen.setdefault(what.rsplit(" (", 1)[0], [what, cls, 0])[2] += 1
    differences = [
        (what if n == len(tree) else f"{what} in {n} of {len(tree)} runs", cls)
        for what, cls, n in (seen[key] for key in sorted(seen))
    ]
    return differences, 2 * outside < len(tree)


def run_dirs(dumps: Path) -> list[Path]:
    """The folders of one measurement's runs, run k at index k."""
    runs: list[Path] = []
    while (dumps / f"run{len(runs)}").is_dir():
        runs.append(dumps / f"run{len(runs)}")
    return runs


def case_texts(dumps: Path) -> dict[str, str]:
    """Each case's dump, from the dumps of one Callgrind run."""
    out: dict[str, str] = {}
    for path in sorted(dumps.glob("callgrind.out*")):
        text = path.read_text(errors="replace")
        trigger = re.search(r"^desc: Trigger: Client Request: (.+)$", text, re.MULTILINE)
        if trigger is not None:
            out[trigger.group(1).strip()] = text
    return out


def case_calls(dumps: Path) -> dict[str, Calls]:
    """Each case's calls, from the dumps of one Callgrind run."""
    return {name: dump_calls(text) for name, text in case_texts(dumps).items()}


def calls_by_run(dumps: Path) -> list[dict[str, Calls]]:
    """Each case's calls in each run of one measurement, run k at index k."""
    return [case_calls(run) for run in run_dirs(dumps)]


def dump_costs(text: str) -> dict[Function, int]:
    """The instructions each function executed itself (exclusive ``Ir``) in
    one Callgrind dump: its cost lines, not those after a ``calls=`` line,
    which are what a call cost in all."""
    names: dict[str, str] = {}
    objects: dict[str, str] = {}

    def expand(table: dict[str, str], value: str) -> str:
        m = re.match(r"\((\d+)\)(?: (.*))?$", value)
        if m is None:
            return value
        if m.group(2) is not None:
            table[m.group(1)] = m.group(2)
        return table.get(m.group(1), value)

    costs: dict[Function, int] = {}
    ob = ""
    fn: Function | None = None
    after_call = False
    for line in text.splitlines():
        if line.startswith("ob="):
            ob = expand(objects, line[3:].strip())
        elif line.startswith("cob="):
            expand(objects, line[4:].strip())
        elif line.startswith("fn="):
            fn = (Path(ob).name, re.sub(r"'\d+$", "", expand(names, line[3:].strip())))
        elif line.startswith("cfn="):
            expand(names, line[4:].strip())
        elif line.startswith("calls="):
            after_call = True
        elif line[:1].isdigit() or line[:1] in "+-*":
            if after_call:
                after_call = False
                continue
            parts = line.split()
            if fn is not None and len(parts) > 1 and parts[1].isdigit():
                costs[fn] = costs.get(fn, 0) + int(parts[1])
    return costs


def _short(name: str, width: int = 90) -> str:
    """A function's name without its template and call arguments, cut to
    *width* characters: enough to find it in the dumps."""
    out, depth = [], 0
    for ch in name:
        if ch in "<(":
            if depth == 0:
                out.append("<...>" if ch == "<" else "(...)")
            depth += 1
        elif ch in ">)" and depth:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    short = "".join(out)
    return short if len(short) <= width else short[: width - 3] + "..."


def median_pair(pairs: list[tuple[str, str]]) -> tuple[str, str]:
    """Of each run's dumps of a case (this tree's, its base's from the same
    starting state), the pair whose change of instructions is the median
    (the lower of the two middle ones): the run that shows how the row's
    median moved."""

    def change(pair: tuple[str, str]) -> float:
        tree, base = (sum(dump_costs(text).values()) for text in pair)
        return tree / base if base else 0.0

    changes = [change(pair) for pair in pairs]
    return pairs[sorted(range(len(pairs)), key=lambda k: changes[k])[(len(pairs) - 1) // 2]]


def shift_detail(tree: str, base: str, top: int = 3) -> str:
    """What carried a layout-only row's shift from its base's dump *base*
    to this tree's *tree*: the change of instructions by layout class (and
    outside them), and the *top* functions whose cost moved most, each with
    its calls and its cost per call on both sides."""
    after, before = dump_costs(tree), dump_costs(base)
    tree_calls, base_calls = dump_calls(tree), dump_calls(base)
    moved = {f: after.get(f, 0) - before.get(f, 0) for f in set(after) | set(before)}
    by_class: collections.Counter[str] = collections.Counter()
    for function, d in moved.items():
        by_class[layout_class(function) or "outside the layout classes"] += d
    classes = ", ".join(
        f"{cls} {d:+,}" for cls, d in sorted(by_class.items(), key=lambda kv: -abs(kv[1])) if d
    )
    largest = []
    for function, d in sorted(moved.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top]:
        if not d:
            break
        n, m = base_calls.get(function, 0), tree_calls.get(function, 0)
        per = (
            f"{before.get(function, 0) / n:,.1f} -> {after.get(function, 0) / m:,.1f} "
            "instructions per call"
            if n and m
            else f"calls {n:,} -> {m:,}"
        )
        largest.append(f"{function[0]}:{_short(function[1])} ({m:,} calls, {per}, {d:+,})")
    return f"the shift by class: {classes or 'none'}; the largest changes: " + (
        "; ".join(largest) or "none"
    )


def address_keyed(function: Function) -> bool:
    """Whether *function* is one of ADDRESS_KEYED."""
    return any(re.search(pattern, function[1]) for pattern in ADDRESS_KEYED)


@dataclass(frozen=True)
class Keyed:
    """A row judged outside its address-keyed functions, against the
    baseline's records of them (*records*) or its base's dump. *whole* and
    *remainder* are its change from that reference, all of it and less the
    listed functions' change in cost per call, each a fraction of the
    reference's count; *excluded* is those functions' change as a
    fraction of the tree's count. *against_baseline* is the rest's change
    from the stored baseline, which judges it (*passes*: at most the row's
    tolerance). *taken_out* names each function taken out, with its calls
    and its cost per call on both sides; *left_in* each listed function
    entered a different number of times."""

    whole: float
    remainder: float
    excluded: float
    taken_out: tuple[str, ...]
    left_in: tuple[str, ...]
    against_baseline: float | None = None
    passes: bool = False
    # Whether its listed functions were judged against the baseline's records
    # of them (address_keyed_records), else against its base's dump.
    records: bool = False
    # Whether what was taken out exceeded LAYOUT_SHIFT of the baseline's count.
    too_much: bool = False
    # The runs judged, each against its own reference: *against_baseline*
    # and *too_much* are from their medians, the rest from the run with the
    # median rest.
    runs: int = 1


def address_keyed_judgement(tree: str, base: str) -> Keyed | None:
    """The address-keyed functions of a case's dump *tree* against its
    base's dump *base* (judge_address_keyed)."""
    return judge_address_keyed(
        dump_costs(tree), dump_costs(base), dump_calls(tree), dump_calls(base)
    )


# How many more or fewer times than its base a row may enter a listed
# function and still have its change in cost per call taken out: 1% of the
# base's entries, and at least one. With so few new entries the cost per
# call is measured almost wholly on the base's own keys.
ADDRESS_KEYED_ENTRIES = 0.01


def entry_cap(entries: int) -> int:
    """The most entries a listed function may gain or lose against
    *entries* on the base and still be judged by its cost per call."""
    return max(1, int(ADDRESS_KEYED_ENTRIES * entries))


def judge_address_keyed(
    after: dict[Function, int],
    before: dict[Function, int],
    tree_calls: Calls,
    base_calls: Calls,
) -> Keyed | None:
    """From each function's own instructions (*after* in the tree, *before*
    on the base) and its calls: for each ADDRESS_KEYED function entered at
    least once on both sides, and at most entry_cap more or fewer times in
    the tree, its change in cost per call over the tree's entries is taken
    out, and the entries it gained or lost stay in at the base's cost per
    call. None when nothing was taken out, where the rule has nothing to
    judge."""
    total, tree_total = sum(before.values()), sum(after.values())
    if not total or not tree_total:
        return None
    excluded = 0.0
    taken_out, left_in = [], []
    for function in sorted(set(after) | set(before)):
        if not address_keyed(function):
            continue
        n, m = base_calls.get(function, 0), tree_calls.get(function, 0)
        a, b = after.get(function, 0), before.get(function, 0)
        name = f"{function[0]}:{_short(function[1])}" if function[0] else _short(function[1])
        if n and m and abs(m - n) <= entry_cap(n):
            # Its change in cost per call over the tree's entries; the
            # entries it gained or lost stay in the rest at the base's
            # cost per call.
            took = m * (a / m - b / n)
            excluded += took
            if m == n and a != b:
                taken_out.append(
                    f"{name} ({n:,} calls, {b / n:,.1f} -> {a / n:,.1f} per call, {a - b:+,})"
                )
            elif m != n:
                taken_out.append(
                    f"{name} ({n:,} -> {m:,} calls, {b / n:,.1f} -> {a / m:,.1f} per call, "
                    f"taken out {took:+,.0f}, left in for {m - n:+,} calls "
                    f"{(m - n) * b / n:+,.0f})"
                )
        elif a != b or n != m:
            left_in.append(
                f"{name} (calls {n:,} -> {m:,}, more than {entry_cap(n) if n else 0} apart, "
                f"{a - b:+,})"
            )
    if not taken_out:
        return None
    whole = tree_total - total
    return Keyed(
        whole / total,
        (whole - excluded) / total,
        excluded / tree_total,
        tuple(taken_out),
        tuple(left_in),
    )


# A case's dump: its text, or the file that holds it.
DumpText = str | Path


def _text(dump: DumpText) -> str:
    return dump.read_text(errors="replace") if isinstance(dump, Path) else dump


def apply_address_keyed(
    rows: list[Row],
    trees: list[dict[str, DumpText]],
    bases: list[dict[str, DumpText]],
    records: dict[str, dict[str, list[float]]] | None = None,
    reps: dict[str, int] | None = None,
) -> None:
    """Judge each row that fails as a regression (``slower``) outside its
    address-keyed functions, run by run (*trees*, each case's dump in each
    run): against the baseline's *records* of them when it has some, for
    the case's *reps* repetitions, else against its base's dump from the
    same starting state in *bases*. The median of its runs' counts less
    their change, against the stored baseline, passes as ``address-keyed``
    when at most its tolerance above it (judge_row)."""
    for r in rows:
        if r.verdict != "slower" or not trees or any(r.name not in run for run in trees):
            continue
        recorded = (records or {}).get(r.name)
        if recorded and r.measured and r.baseline and r.name in (reps or {}):
            judge_row(
                r,
                [
                    judge_against_records(
                        _text(run[r.name]), recorded, r.baseline, (reps or {})[r.name]
                    )
                    for run in trees
                ],
            )
        elif len(bases) == len(trees) and all(r.name in run for run in bases):
            judge_row(
                r,
                [
                    address_keyed_judgement(_text(tree[r.name]), _text(base[r.name]))
                    for tree, base in zip(trees, bases, strict=True)
                ],
            )


def judge_row(r: Row, keyed: list[Keyed | None]) -> None:
    """Judge a ``slower`` row *r* on *keyed*, its address-keyed functions in
    each run against the baseline's records or its base's run from the same
    starting state: the median of its runs' counts less their change (none
    where nothing was taken out), against the stored baseline, passes as
    ``address-keyed`` when at most its tolerance above it and the median of
    what was taken out is at most LAYOUT_SHIFT of the baseline's count. The
    run with the median rest names what was taken out. One run's layout
    noise moves its listed functions; the median of the runs does not
    follow it."""
    if all(k is None for k in keyed) or not r.measured or not r.baseline:
        return
    runs = r.runs or [r.measured]
    if len(runs) != len(keyed):
        return
    taken = [0.0 if k is None else k.excluded * n for k, n in zip(keyed, runs, strict=True)]
    rests = [n - t for n, t in zip(runs, taken, strict=True)]
    # The run whose rest is the median (the lower of the two middle ones).
    middle = sorted(range(len(rests)), key=lambda k: rests[k])[(len(rests) - 1) // 2]
    against = statistics.median(rests) / r.baseline - 1
    too_much = abs(statistics.median(taken)) > LAYOUT_SHIFT * r.baseline
    named = keyed[middle] or next(k for k in keyed if k is not None)
    r.keyed = replace(
        named,
        against_baseline=against,
        passes=against <= r.tolerance and not too_much,
        too_much=too_much,
        runs=len(keyed),
    )
    if r.keyed.passes:
        r.verdict = "address-keyed"


def address_keyed_records_of_runs(texts: list[str], reps: int) -> dict[str, list[float]]:
    """address_keyed_records over a case's dump in each run (*texts*): for
    each function, the median of its entries and the median of its own
    instructions over the runs (a run that did not enter it counts as 0),
    for the functions entered in most of them."""
    each = [address_keyed_records(text, reps) for text in texts]
    names = sorted({name for run in each for name in run})
    medians = {
        name: [
            round(statistics.median(run.get(name, [0.0, 0.0])[i] for run in each), 3)
            for i in (0, 1)
        ]
        for name in names
    }
    return {name: m for name, m in medians.items() if m[0]}


def address_keyed_records(text: str, reps: int) -> dict[str, list[float]]:
    """Each ADDRESS_KEYED function a case's dump *text* entered: its entries
    and its own instructions per repetition, as a baseline records them."""
    costs, calls = dump_costs(text), dump_calls(text)
    # By name, summed over the objects that hold one.
    totals: dict[str, list[int]] = {}
    for function in set(costs) | set(calls):
        if address_keyed(function):
            total = totals.setdefault(function[1], [0, 0])
            total[0] += calls.get(function, 0)
            total[1] += costs.get(function, 0)
    return {
        name: [round(entries / reps, 3), round(cost / reps, 3)]
        for name, (entries, cost) in sorted(totals.items())
        if entries
    }


def judge_against_records(
    tree: str, records: dict[str, list[float]], baseline: float, reps: int
) -> Keyed | None:
    """judge_records on a case's dump *tree*."""
    return judge_records(dump_costs(tree), dump_calls(tree), records, baseline, reps)


def judge_records(
    after: dict[Function, int],
    tree_calls: Calls,
    records: dict[str, list[float]],
    baseline: float,
    reps: int,
) -> Keyed | None:
    """judge_address_keyed of a case's own instructions *after* and calls
    *tree_calls* against the baseline's *records* of its listed functions
    and its count *baseline*, each per repetition, for *reps* repetitions:
    like for like, without a base."""
    # The listed functions by name, summed over the objects that hold one,
    # as the records keep them.
    merged: dict[Function, int] = {}
    merged_calls: Calls = {}
    for function, cost in after.items():
        key = ("", function[1]) if address_keyed(function) else function
        merged[key] = merged.get(key, 0) + cost
    for function, n in tree_calls.items():
        key = ("", function[1]) if address_keyed(function) else function
        merged_calls[key] = merged_calls.get(key, 0) + n
    after, tree_calls = merged, merged_calls
    before: dict[Function, int] = {}
    base_calls: Calls = {}
    for name, (entries, cost) in records.items():
        before["", name] = round(cost * reps)
        base_calls["", name] = round(entries * reps)
    before["", "(the rest of the baseline)"] = round(baseline * reps) - sum(before.values())
    keyed = judge_address_keyed(after, before, tree_calls, base_calls)
    return None if keyed is None else replace(keyed, records=True)


def keyed_text(k: Keyed, tolerance: float) -> str:
    """What a row's address-keyed judgement says: the rest's change from the
    stored baseline and its limit, its change from the base, and every
    function taken out or left in."""
    where = "the baseline's records" if k.records else "the base"
    runs = f", the median of {k.runs} runs" if k.runs > 1 else ""
    median = " in the run with the median rest" if k.runs > 1 else ""
    text = (
        f"outside the address-keyed functions {_pct(k.against_baseline)} against the stored "
        f"baseline (limit +{100 * tolerance:g}%{runs})"
        + ("" if k.records else f", {_pct(k.remainder)} from the base{median}")
        + f"; taken out{median}, against {where}: "
        + "; ".join(k.taken_out)
    )
    if k.too_much:
        text += (
            f"; what was taken out is more than {100 * LAYOUT_SHIFT:g}% of the baseline's count, "
            "so the whole count is judged"
        )
    if k.left_in:
        text += "; left in, entered a different number of times: " + "; ".join(k.left_in)
    return text


def build_tree(source: Path, build: Path, python: str) -> None:
    """Configures and builds the package in *source* as the perf-gate job
    builds it (GATE_CMAKE_ARGS)."""
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            *GATE_CMAKE_ARGS,
            f"-DPython3_EXECUTABLE={python}",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "--target", "pulse"], check=True)


def has_symbols(pythonpath: Path) -> bool:
    """Whether the native extension under *pythonpath* keeps its symbols,
    which name its functions in the dumps."""
    native = sorted((pythonpath / "cudaq_pulse" / "_native").glob("_cudaq_pulse_native*"))
    nm = shutil.which("nm")
    if not native or nm is None:
        return False
    out = subprocess.run([nm, str(native[0])], capture_output=True, text=True)
    return bool(out.stdout.strip())


def native_base_scope(commit: str) -> str:
    """Why a change to native code cannot be judged against its base built
    in this job: it touches what would measure the base differently
    (NATIVE_BASE_REFUSED), or git cannot tell; "" when it can."""
    out = _git("diff", "--name-only", "--no-renames", commit, "HEAD", "--")
    if out is None:
        return f"git cannot compare this tree with its base {commit[:8]}"
    refused = [
        f for f in out.splitlines() if any(fnmatch.fnmatchcase(f, p) for p in NATIVE_BASE_REFUSED)
    ]
    if refused and set(refused) <= set(BUILD_FILES):
        before, after = build_inputs(commit), build_inputs("HEAD")
        if before is not None and before == after:
            refused = []
    return f"the change touches {', '.join(refused[:3])}" if refused else ""


# Beside the tree's built package, the name it waits under while the base's
# stands in its place.
ASIDE = ".perf-gate-tree"
# In the folder a base is checked out in, the file that says its build
# succeeded: CI saves the base's compiler cache only then.
BASE_BUILT = "base-built"


def stage_package(built: Path, checkout: Path, root: Path, staged: Path) -> None:
    """Lays out the new directory *staged* as the package built at *built* in
    the checkout *checkout*, to run from the tree *root*: a link into the
    checkout's FRONTEND points at the same file under *root*'s (other links
    are kept), every other file is copied, and nothing byte-compiled is
    taken (it names the path it was compiled from)."""
    frontends = {checkout / FRONTEND, checkout.resolve() / FRONTEND}
    staged.mkdir()
    for folder, dirs, files in os.walk(built):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        here = Path(folder)
        for name in [*dirs, *sorted(f for f in files if not f.endswith(".pyc"))]:
            path = here / name
            to = staged / path.relative_to(built)
            if path.is_symlink():
                target = Path(os.readlink(path))
                for frontend in frontends:
                    if target.is_absolute() and target.is_relative_to(frontend):
                        target = root / FRONTEND / target.relative_to(frontend)
                        break
                to.symlink_to(target)
            elif path.is_dir():
                to.mkdir()
            else:
                shutil.copy2(path, to)


def _build_base(source: Path, workdir: Path, python: str) -> str:
    """Builds the base checked out at *source* (*workdir*/base-tree) as the
    job builds the tree, then marks *workdir* (BASE_BUILT); or why not."""
    cache = ROOT / ".cache"
    if cache.exists():
        (source / ".cache").symlink_to(cache)
    try:
        build_tree(source, source / "build" / "dev", python)
    except (OSError, subprocess.CalledProcessError) as e:
        return f"the base could not be built: {e}"
    (workdir / BASE_BUILT).touch()
    return ""


def build_base(commit: str, python: str, workdir: Path) -> str:
    """Checks *commit* out in *workdir*/base-tree and builds it as a base
    is built beside the tree (measure_native_base), then removes the
    checkout; "" or why it was not built. On main, CI builds the commit
    pushed so, at the folder every run builds its base in, so that the
    base cache it saves holds what the next change's base compiles."""
    source = workdir / "base-tree"
    if _git("worktree", "add", "--detach", str(source), commit) is None:
        return f"git cannot check out {commit[:8]}"
    try:
        return _build_base(source, workdir, python)
    finally:
        _git("worktree", "remove", "--force", str(source))


def measure_native_base(
    commit: str, python: str, pythonpath: str, processes: int, workdir: Path, dumps: Path
) -> tuple[NativeBase | None, str]:
    """Each case's count, Python work and calls on the base, checked out
    beside the tree, built as the job builds it, and run from the tree's
    paths: its FRONTEND sources replace the tree's, and its built package
    the tree's at *pythonpath* (stage_package; the tree's waits beside it,
    ASIDE), so that the same path strings, environment and working
    directory run it. The tree is restored after it, a file only the base
    has removed (FRONTEND must have no uncommitted or untracked change, so
    that nothing of the tree's is). Or None and why not."""
    if "CUDAQ_PULSE_KEEP_SYMBOLS" not in (_git("show", f"{commit}:CMakeLists.txt") or ""):
        return None, "the base cannot keep its extension's symbols (it predates the option)"
    if _git("status", "--porcelain", "--", FRONTEND) != "":
        return None, f"{FRONTEND} differs from HEAD's, or git cannot tell"
    tree_python = Path(pythonpath)
    aside = tree_python.with_name(tree_python.name + ASIDE)
    if aside.exists() or aside.is_symlink():
        return None, f"{aside} is in the way"
    source = workdir / "base-tree"
    if _git("worktree", "add", "--detach", str(source), commit) is None:
        return None, f"git cannot check out the base {commit[:8]}"
    try:
        build = source / "build" / "dev"
        why = _build_base(source, workdir, python)
        if why:
            return None, why
        if not has_symbols(build / "python"):
            return None, "the base's extension has no symbols"
        try:
            if _git("restore", f"--source={commit}", "--worktree", "--", FRONTEND) is None:
                return None, f"git cannot check out the base's {FRONTEND}"
            try:
                tree_python.rename(aside)
            except OSError as e:
                return None, f"the tree's package cannot make way for the base's: {e}"
            try:
                stage_package(build / "python", source, ROOT, tree_python)
                # A link left into the base's folder would run it from there
                # again: a path that differs from the tree's.
                folders = (str(source), str(source.resolve()))
                stray = [
                    link
                    for link in tree_python.rglob("*")
                    if link.is_symlink() and os.readlink(link).startswith(folders)
                ]
                if stray:
                    raise GateError(f"the base's package links into its checkout: {stray[0]}")
                env = _run_env(pythonpath, str(run_dir() / "home"))
                _byte_compile(python, env, pythonpath)
                measured, _, _ = measure_instructions(python, env, processes, run_dir(), dumps)
                work, why = measure_python_work(python, env)
            except (GateError, OSError, subprocess.CalledProcessError) as e:
                return None, f"the base could not be measured: {str(e).splitlines()[0]}"
            finally:
                try:
                    if tree_python.exists():
                        shutil.rmtree(tree_python)
                finally:
                    aside.rename(tree_python)
        finally:
            if (
                _git("restore", "--source=HEAD", "--worktree", "--", FRONTEND) is None
                or _git("clean", "-fdq", "--", FRONTEND) is None
            ):
                raise GateError(f"git cannot restore {FRONTEND} after measuring the base")
        if work is None:
            return None, f"on the base, {why}"
        calls = calls_by_run(dumps)
        return {
            n: (count(m.instructions), work.get(n), [run.get(n, {}) for run in calls])
            for n, m in measured.items()
        }, ""
    finally:
        _git("worktree", "remove", "--force", str(source))


# The record of a base measured beside the gate (--base-only), or by the
# gate itself (--save-base), in its directory beside the dumps of its runs.
BASE_RECORD = "base.json"
# Beside it, the key CI caches it under (base_cache_key).
BASE_CACHE_KEY = "cache-key"
BASE_CACHE = "perf-gate-base-v1"
# The scope of a commit measured as the base of the changes after it
# (--next-base): CI, on main.
NEXT_BASE = "measured as the base of the changes after it"


def host_key(environment: dict[str, Any]) -> dict[str, Any]:
    """What a base measured on another runner must share with this one to
    stand for a base measured here: the environment the baseline pins
    (_environment), the kernel, and the CPU's vendor, model and flags (what
    Valgrind's emulated CPU, and so glibc's choice of its string functions,
    follows)."""
    cpu: dict[str, str] = {}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            key = key.strip()
            if key in ("vendor_id", "model name", "flags") and key not in cpu:
                cpu[key] = value.strip()
    except OSError:
        pass
    return {**environment, "kernel": platform.release(), "cpu": cpu}


def host_digest(environment: dict[str, Any]) -> str:
    """A short digest of host_key, for the base cache's key."""
    text = json.dumps(host_key(environment), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def base_kind(commit: str) -> str:
    """How a failing row of this tree would be judged against its base
    *commit*: "base" (the base's Python sources on this build), or
    "native-base" (the base built beside the tree), or "" when it would
    not be."""
    scope = base_scope(commit)
    if not scope:
        return "base"
    if scope.startswith("the change touches measured code") and not native_base_scope(commit):
        return "native-base"
    return ""


def base_cache_key(kind: str, commit: str, environment: dict[str, Any]) -> str:
    """The key CI caches a base under: its kind, its commit, for a base
    measured on this tree's build this tree's commit too (the build it ran
    on), and the host (host_digest); "" without a kind or a commit."""
    sha = (_git("rev-parse", "--verify", f"{commit}^{{commit}}") or "").strip()
    if not kind or not sha:
        return ""
    head = (_git("rev-parse", "--verify", "HEAD^{commit}") or "").strip()
    tree = [head] if kind == "base" else []
    return "-".join([BASE_CACHE, kind, sha, *tree, host_digest(environment)])


def base_record(
    commit: str, environment: dict[str, Any], processes: int, no_aslr: bool
) -> dict[str, Any]:
    """A base's record (BASE_RECORD) before it is measured."""
    return {
        "commit": (_git("rev-parse", "--verify", f"{commit}^{{commit}}") or "").strip(),
        # The tree whose build a base of kind "base" ran on.
        "head": (_git("rev-parse", "--verify", "HEAD^{commit}") or "").strip(),
        "host": host_key(environment),
        "processes": processes,
        # Whether its Callgrind runs had address randomization off, as the
        # gate's own must for a base to stand in for one measured there.
        "no_aslr": no_aslr,
        "kind": None,
        "scope": "",
        "why": "",
        "counts": {},
    }


def write_base_record(out: Path, record: dict[str, Any], environment: dict[str, Any]) -> None:
    """Writes *record* (BASE_RECORD) and its cache key (BASE_CACHE_KEY) into *out*."""
    (out / BASE_RECORD).write_text(json.dumps(record, indent=2) + "\n")
    key = base_cache_key(record["kind"] or "", record["commit"], environment)
    (out / BASE_CACHE_KEY).write_text(key + "\n")


def save_base(
    out: Path,
    kind: str,
    commit: str,
    scope: str,
    environment: dict[str, Any],
    processes: int,
    no_aslr: bool,
    counts: dict[str, list[Any]],
    dumps: Path,
) -> None:
    """Writes a base the gate measured itself into *out* as --base-only
    would (--save-base), for CI to cache; nothing if *out* already holds
    a record (the base it was given)."""
    if (out / BASE_RECORD).exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(dumps / kind, out / "dumps" / kind)
    record = base_record(commit, environment, processes, no_aslr)
    record.update(kind=kind, scope=scope, counts=counts)
    write_base_record(out, record, environment)


def measure_base_only(
    commit: str,
    python: str,
    pythonpath: str,
    processes: int,
    environment: dict[str, Any],
    out: Path,
    base_dir: Path | None = None,
    next_base: bool = False,
) -> str:
    """Measures the base *commit* as this tree's gate would if a row failed
    (base_scope: on the tree's build, or built beside it, in *base_dir*
    when given: --base-dir), on a runner of its own, and writes the record
    (BASE_RECORD), its cache key and the dumps (DIR/dumps/base or
    native-base) into *out*; or writes why it measured nothing. With
    *next_base*, measures *commit* built beside the tree, as the base of
    the changes after it (CI, on main). Returns that reason, "" when the
    base was measured."""
    record = base_record(commit, environment, processes, bool(_no_aslr()))
    out.mkdir(parents=True, exist_ok=True)
    dumps = out / "dumps"
    scope = NEXT_BASE if next_base else base_scope(commit)
    record["scope"] = scope
    why = ""
    tree = Path(pythonpath)
    if not scope:
        record["kind"] = "base"
        # The tree's build, which the base's Python sources run on.
        if not (tree / "cudaq_pulse").is_dir():
            build_tree(ROOT, tree.parent, python)
        env = _run_env(pythonpath, str(run_dir() / "home"))
        base, why = measure_base(
            commit, python, env, pythonpath, processes, run_dir(), dumps / "base"
        )
        if base is not None:
            record["counts"] = {n: [c, w] for n, (c, w) in base.items()}
    elif next_base or scope.startswith("the change touches measured code"):
        record["kind"] = "native-base"
        why = native_base_scope(commit)
        if not why:
            # The tree's package makes way for the base's (measure_native_base):
            # this job does not build the tree.
            tree.mkdir(parents=True, exist_ok=True)
            if base_dir is not None:
                base_dir.mkdir(parents=True, exist_ok=True)
                native, why = measure_native_base(
                    commit, python, pythonpath, processes, base_dir, dumps / "native-base"
                )
            else:
                with tempfile.TemporaryDirectory(prefix="perf-gate-") as tmp:
                    native, why = measure_native_base(
                        commit, python, pythonpath, processes, Path(tmp), dumps / "native-base"
                    )
            if native is not None:
                record["counts"] = {n: [c, w] for n, (c, w, _) in native.items()}
    else:
        why = scope
    record["why"] = why
    write_base_record(out, record, environment)
    return why


def measured_beside(
    directory: Path | None,
    fetch: str | None,
    kind: str,
    commit: str,
    scope: str,
    environment: dict[str, Any],
    processes: int,
    dumps: Path,
    *,
    no_aslr: bool,
) -> tuple[dict[str, tuple[float, dict[str, float] | None]] | None, str]:
    """A base measured before the gate needed it (--base-only, or an
    earlier gate's --save-base: in CI, from the cache), its runs' dumps
    copied to *dumps* / *kind*: each case's count and Python work; or None
    and why it does not stand for a base measured here, which is then
    measured here. It stands for one only when it is the same base commit,
    judged the same way (*kind*; a base of kind "base", which ran on the
    tree's build, for the same tree), from as many starting states, with
    address randomization off as in this job's runs (*no_aslr*) or on as
    in them, on a host with the same environment, kernel and CPU
    (host_key). A base built beside the tree (native-base) is measured the
    same whichever change it is the base of (*scope* names the change's
    files), so it stands in for any of them."""
    if directory is None:
        return None, "no base measured beside this job"
    if fetch:
        got = subprocess.run(fetch, shell=True, check=False)
        if got.returncode:
            return None, f"the base measured beside this job was not fetched ({got.returncode})"
    path = directory / BASE_RECORD
    if not path.is_file():
        return None, "no base was measured beside this job"
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return None, f"the base measured beside this job cannot be read: {e}"
    sha = (_git("rev-parse", "--verify", f"{commit}^{{commit}}") or "").strip()
    head = (_git("rev-parse", "--verify", "HEAD^{commit}") or "").strip()
    host = host_key(environment)
    theirs = record.get("host") or {}
    differ = sorted(k for k in set(host) | set(theirs) if host.get(k) != theirs.get(k))
    runs = directory / "dumps" / kind
    problem = (
        "it measured another commit"
        if not sha or record.get("commit") != sha
        else f"it measured nothing: {record.get('why')}"
        if record.get("why")
        else "it judged the change another way"
        if record.get("kind") != kind
        or (kind == "base" and (record.get("scope") != scope or record.get("head") != head))
        else f"its host differs ({', '.join(differ)})"
        if differ
        else "its address randomization differs from this job's"
        if record.get("no_aslr") is not no_aslr
        else "it ran from other starting states"
        if record.get("processes") != processes or len(run_dirs(runs)) != processes
        else ""
    )
    if problem:
        return None, f"the base measured beside this job is not used: {problem}"
    shutil.copytree(runs, dumps / kind)
    return {n: (float(c), w) for n, (c, w) in record["counts"].items()}, ""


def failure_counts(rows: list[Row]) -> str:
    """The failures on instructions by kind, as "1 regression, 2 gains"."""
    counted = collections.Counter(failure_kind(r) for r in rows if r.verdict in FAILING)
    plural = {"regression": "regressions", "gain": "gains", "layout only": "layout only"}
    return ", ".join(
        f"{counted[k]} {k if counted[k] == 1 else plural[k]}" for k in plural if counted[k]
    )


def anchor_errors(
    anchor: dict[str, Any],
    instructions: dict[str, Measured] | None,
    name: str,
    baseline: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Each case's change from its anchor (one line each, for the log): the
    lower of the *anchor*'s count and the *baseline*'s, and a failure for
    each more than ``ANCHOR_DRIFT`` above it. A case the anchor does not
    count is not compared."""
    drift: list[str] = []
    errors: list[str] = []
    for case, m in sorted((instructions or {}).items()):
        fixed = anchor.get("cases", {}).get(case, {}).get("instructions")
        if not fixed:
            continue
        lower = ((baseline or {}).get("cases", {}).get(case) or {}).get("instructions")
        if lower and lower < fixed:
            fixed, name_of = lower, "the baseline, below the anchor"
        else:
            name_of = f"the anchor {name}"
        measured = count(m.instructions)
        change = measured / fixed - 1
        drift.append(f"{case} {_pct(change)}")
        if measured - fixed > ANCHOR_DRIFT * fixed:
            errors.append(
                f"{case}: {_pct(change)} instructions above {name_of} "
                f"(limit +{100 * ANCHOR_DRIFT:g}%): main's runs have added up to more than "
                "the anchor allows; find the cause, or take a new anchor with a "
                "perf_baseline run (--help, the anchor)"
            )
    return drift, errors


def baseline_error(baseline: dict[str, Any], frozen: bool = False) -> str | None:
    """Why the baseline is not allowed, or None: an instruction count that
    is not a positive number, a ``bootstrap`` field next to counts, or any
    ``bootstrap`` field on a *frozen* branch (main, which releases are cut
    from; tools/release-meta.py refuses it for a release tag too).

    Bootstrap mode (instruction counts measured and reported, not gated)
    is allowed only while no case has a count: taking a CI run's
    measurements as the baseline drops the field, so the gate cannot stay
    in bootstrap mode once it has counts."""
    form = baseline.get("format", 1)
    if form not in READABLE_FORMATS:
        return (
            f"format {form!r} is not one this tool reads ({', '.join(map(str, READABLE_FORMATS))})"
        )
    cases = baseline.get("cases", {})
    bad = sorted(
        n
        for n, c in cases.items()
        if "instructions" in c
        and not (isinstance(c["instructions"], (int, float)) and c["instructions"] > 0)
    )
    if bad:
        return f"instruction counts must be positive numbers ({', '.join(bad)})"
    flag = baseline.get("bootstrap", False)
    if flag not in (True, False):
        return f"bootstrap must be true or false, not {flag!r}"
    if frozen and "bootstrap" in baseline:
        return (
            '"bootstrap" is not allowed on main: adopt a measured baseline before the '
            "freeze (CONTRIBUTING.md, The perf gate)"
        )
    counted = sorted(n for n, c in cases.items() if "instructions" in c)
    if flag and counted:
        return (
            "bootstrap is true but the baseline has instruction counts "
            f"({', '.join(counted[:3])}{', ...' if len(counted) > 3 else ''}); "
            'remove "bootstrap" so the counts are gated'
        )
    return None


def unmeasured_baseline(baseline: dict[str, Any]) -> str | None:
    """Why the baseline is not a measured one, or None: it is in bootstrap
    mode, a case has no instruction count, or it does not record the
    environment and the CI run its counts were measured in."""
    if "bootstrap" in baseline:
        return 'it has a "bootstrap" field, which a measured baseline does not'
    cases = baseline.get("cases", {})
    missing = sorted(n for n, c in cases.items() if "instructions" not in c)
    if not cases or missing:
        return "it has no instruction count" + (
            f" for {', '.join(missing[:3])}{', ...' if len(missing) > 3 else ''}"
            if missing
            else "s"
        )
    if not baseline.get("environment"):
        return "it does not record the environment its counts were measured in"
    source = baseline.get("source")
    if not (isinstance(source, dict) and source.get("run") and source.get("commit")):
        return "it does not name the CI run its counts were measured in"
    return None


def strict_errors(
    baseline: dict[str, Any],
    measured: bool,
    no_aslr: bool,
    why_not: str = "",
    name: str = BASELINE.name,
) -> list[str]:
    """Why a run is not one a merge may wait for (``--strict``), or []: no
    instruction counts were *measured* (*why_not* says why), they were
    measured with address randomization on (not *no_aslr*), or the baseline
    is not a measured one (*name* is its file's). A run that fails here
    gated no count, or gated counts that do not repeat."""
    errors = []
    why_not = why_not.removeprefix("instruction counts ").removeprefix("not measured")
    if not measured:
        errors.append(
            "--strict: no instruction counts were measured"
            + (f" ({why_not})" if why_not else "")
            + ", so only the program sizes were compared"
        )
    elif not no_aslr:
        errors.append(
            "--strict: the counts were measured with address randomization on "
            "(setarch -R is missing or not permitted here), so they do not repeat"
        )
    unmeasured = unmeasured_baseline(baseline)
    if unmeasured:
        errors.append(
            f"--strict: {name} is not a measured baseline: {unmeasured} (--help, taking a baseline)"
        )
    return errors


def _pct(x: float | None) -> str:
    return "" if x is None else f"{100 * x:+.2f}%"


def _spread(x: float) -> str:
    return "0" if x == 0 else f"{100 * x:.3g}%"


def _num(x: float | None) -> str:
    return "" if x is None or x != x else f"{x:,.0f}"


def render(rows: list[Row], markdown: bool) -> str:
    header = (
        "case",
        "baseline Ir",
        "measured Ir",
        "change",
        "spread",
        "est. cycles",
        "sizes",
        "Python work",
        "verdict",
    )
    table = [
        (
            r.name,
            _num(r.baseline),
            _num(r.measured),
            _pct(r.delta),
            "" if r.spread is None else _spread(r.spread),
            _num(r.cycles),
            r.sizes,
            r.work,
            r.verdict,
        )
        for r in rows
    ]
    if markdown:
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(cells) + " |" for cells in table]
        return "\n".join(lines)
    widths = [max(len(str(c)) for c in col) for col in zip(header, *table, strict=True)]
    return "\n".join(
        "  ".join(
            str(c).ljust(w) if i in (0, 6, 7) else str(c).rjust(w)
            for i, (c, w) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()
        for cells in (header, *table)
    )


def tolerance_error(baseline: dict[str, Any], tolerances: dict[str, float]) -> str | None:
    """Why the baseline's tolerances are not the ones the cases declare, or
    None. A case the baseline does not have yet is not compared: its
    tolerance comes with its first baseline."""
    cases = baseline.get("cases", {})
    recorded = {n: c["tolerance"] for n, c in cases.items() if "tolerance" in c}
    declared = {n: t for n, t in tolerances.items() if n in cases}
    if recorded == declared:
        return None
    return (
        f"its tolerances {recorded} are not those {CASES.name} declares {declared}: "
        "update the baseline (without Valgrind, --update keeps its counts)"
    )


def environment_error(baseline: dict[str, Any], environment: dict[str, Any]) -> str | None:
    """Why counts measured in *environment* cannot be compared with the
    baseline's, or None: they were measured in another one. A baseline
    taken before the gate recorded the visible CPU count is compared
    without it (``cpu_warning``)."""
    expected = baseline.get("environment", {})
    differ = [
        f"{key} {expected.get(key)!r} -> {value!r}"
        for key, value in environment.items()
        if expected.get(key) != value and (key != VISIBLE_CPUS or key in expected)
    ]
    if not differ:
        return None
    return (
        f"its counts were measured in another environment ({'; '.join(differ)}): "
        "take this run as the baseline (--help, taking a baseline)"
    )


def cpu_refusal(baseline: dict[str, Any], environment: dict[str, Any]) -> str | None:
    """Why a run that gates its counts against *baseline* is refused before
    it measures, or None: the baseline was taken with another number of
    visible CPUs, which moves the counts by itself (the module's
    docstring). A baseline without the count is not refused
    (``cpu_warning``)."""
    expected = baseline.get("environment", {}).get(VISIBLE_CPUS)
    seen = environment.get(VISIBLE_CPUS)
    if expected is None or seen is None or expected == seen:
        return None
    return (
        f"Perf gate refused: the baseline was measured with {expected} visible CPUs, this run "
        f"sees {seen}; pin the run to {expected} CPUs (docker run --cpuset-cpus=0-"
        f"{int(expected) - 1} or taskset -c 0-{int(expected) - 1}; docker run --cpus does "
        "not change the count)"
    )


def cpu_warning(baseline: dict[str, Any], environment: dict[str, Any]) -> str | None:
    """The warning for a baseline that has counts and an environment but
    no visible CPU count (taken before the gate recorded it), or None."""
    recorded = baseline.get("environment")
    if not recorded or VISIBLE_CPUS in recorded or VISIBLE_CPUS not in environment:
        return None
    return (
        "the baseline does not record how many CPUs its run saw (it was taken before the "
        f"gate recorded them), so this run, which sees {environment[VISIBLE_CPUS]}, is not "
        "checked against it; the next baseline taken in CI records the count"
    )


def _source(processes: int) -> dict[str, Any] | None:
    """The CI run a measurement is taken in, or None outside GitHub Actions."""
    run = os.environ.get("GITHUB_RUN_ID")
    if not run:
        return None
    return {
        "repository": os.environ.get("GITHUB_REPOSITORY", ""),
        "run": int(run),
        "attempt": int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
        "event": os.environ.get("GITHUB_EVENT_NAME", ""),
        "ref": os.environ.get("GITHUB_REF", ""),
        "commit": os.environ.get("GITHUB_SHA", ""),
        "processes": processes,
    }


def as_baseline(
    environment: dict[str, Any],
    sizes: dict[str, dict[str, int]],
    instructions: dict[str, Measured] | None,
    previous: dict[str, Any],
    tolerances: dict[str, float],
    source: dict[str, Any] | None = None,
    python_work: PythonWork | None = None,
    records: dict[str, dict[str, list[float]]] | None = None,
) -> dict[str, Any]:
    """This run in the baseline's format, with the tolerances the cases
    declare, the run it was measured in and the cases' Python work.
    Without instruction counts the previous baseline's are kept, with their
    Python work, environment and run, and a case the previous baseline does
    not have is left out: it stays ``new`` until a run with counts takes
    it, where its sizes alone would make it ``no baseline``, which fails.
    A previous baseline with no cases (a bootstrap taking its first sizes)
    takes every case."""
    old = previous.get("cases", {})
    cases = {}
    for name in sorted(sizes):
        if instructions is None and old and name not in old:
            continue
        entry: dict[str, Any] = dict(sorted(sizes[name].items()))
        if instructions is not None and name in instructions:
            m = instructions[name]
            entry["instructions"] = round(count(m.instructions))
            cycles = count(m.estimated_cycles)
            if cycles == cycles:
                entry["estimated_cycles"] = round(cycles)
            if python_work and name in python_work:
                entry["python_work"] = python_work[name]
            if records and records.get(name):
                entry["address_keyed"] = records[name]
        else:
            for key in ("instructions", "estimated_cycles", "python_work", "address_keyed"):
                if key in old.get(name, {}):
                    entry[key] = old[name][key]
        if name in tolerances:
            entry["tolerance"] = tolerances[name]
        cases[name] = entry
    out: dict[str, Any] = {"format": FORMAT}
    if instructions is not None:
        out["environment"] = environment
        if source is not None:
            out["source"] = source
    else:
        if previous.get("bootstrap") is True:
            out["bootstrap"] = True
        out["environment"] = previous.get("environment", {})
        if "source" in previous:
            out["source"] = previous["source"]
    out["cases"] = cases
    return out


def _update_command() -> str:
    run = os.environ.get("GITHUB_RUN_ID")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if run and repo:
        return f"gh run download {run} -R {repo} -n perf-gate-baseline -D benchmarks/baselines"
    return (
        "python tools/perf-gate.py --update   (the program sizes; the instruction counts "
        "come from a CI run: --help, taking a baseline)"
    )


_REGENERATE = """\
the baseline in CI:
  Every run but the one that takes a baseline compares with main's own
  measurement: the perf-gate-baseline artifact of the newest push to
  main whose perf gate passed, read through the API as data
  (tools/perf-gate-main-baseline.py, which says which run it took). The
  committed benchmarks/baselines/perf_gate.json is taken instead when
  there is none, when it is newer, when its environment differs (a new
  pin), or when the change changes it (a baseline taken on purpose,
  below). Nothing commits to main: the committed file is the fallback
  and changes only by a pull request.

the anchor:
  Every CI run but the one that takes a baseline also compares each case
  with its anchor (--anchor): the lower of the committed
  benchmarks/baselines/perf_gate.json and the baseline the run compares
  with, and fails a case more than 1% above it. Each of main's runs may
  be up to its tolerance above the last; the anchor bounds what they add
  up to, and as it follows a gain down, a gain is not room to creep back.
  A pull request is held to it too, so that its merge cannot turn main
  red. The log and the summary give every case's change from it. Only a
  new baseline taken as below (a perf_baseline run, its artifact
  committed in a pull request) moves the committed anchor up.

taking a baseline:
  The instruction counts are only taken in CI's environment (the perf-gate
  job of .github/workflows/ci.yml); every run of the job uploads its
  measurements, in the baseline's format, as the perf-gate-baseline
  artifact. To take a new baseline, for a change that moves the counts on
  purpose or for a new toolchain pin, whose counts fail the gate until
  then:

  1. Once the change is on its pull request's branch in this repository,
     run only the perf gate there, and find the run:
       gh workflow run ci.yml --ref BRANCH -f perf_baseline=true
       gh run list -w ci.yml -b BRANCH -e workflow_dispatch -L 1
  2. In the run's job summary, check that the counts are valid (no "not
     valid" banner) and that no case is reported for its spread between
     the starting states (the spread column).
  3. Take its measurements as the baseline and commit them, with no other
     change, on top of the branch, which must still be the commit the run
     measured (the file's source.commit; if the branch has moved, take the
     baseline again):
       gh run download RUN -R OWNER/REPO -n perf-gate-baseline \\
         -D benchmarks/baselines
     The file then records the run, its environment (with the MLIR
     toolchain and the visible CPU count), the cases' tolerances and
     their Python work (format 2), and has no "bootstrap" field.
  4. The pull request's run of that commit must pass the gate.

  A run is compared with that baseline only when it sees as many CPUs as
  the baseline's run did (environment.visible_cpus); otherwise it is
  refused before it measures, with exit status 1, except the CI run that
  takes a baseline (not --strict), which measures the new count. Pin
  them with docker run --cpuset-cpus=0-3 or taskset -c 0-3 (docker run
  --cpus does not change the count).

regressions, gains and "layout only":
  A row above its limit fails the gate, and says its kind; the log's
  "Perf gate failed" line and the summary count them by kind. A gain
  passes.
  - regression: above the limit. Find the cause, or, if it is intended,
    take a new baseline.
  - gain: more than 1% below. Reported (a notice, and the summary's
    "Gains"), and passes: in CI the baseline is the newest measurement of
    main's own CI (below), so the gain is kept once it is merged.
  - layout only: the same Python work as the baseline's (its "Python
    work" column says "same"), or as its base's where the row was
    compared with its base, and a change of at most 2% either way. The
    case ran the same bytecodes and calls, so its count moved below
    Python, most likely in the layout of the interpreter's caches and
    memory. The gate counts each case from several starting states and
    compares their median (--processes, below), so that a change elsewhere
    moves it little; judge it
    before taking a new baseline: compare its Callgrind dumps (the
    perf-gate-callgrind-dumps artifact, with callgrind_annotate) with
    those of the baseline's run, and look for the functions whose counts
    moved. If its own change moved it by layout, it passes (base
    comparison, below).
  A regression or gain lists each counter of Python work that changed;
  with the same work but more than 2%, it says the change is in native
  code.

  A case declares its own tolerance in benchmarks/perf_gate/cases.py,
  and the next baseline records it. To
  compare with an earlier baseline, such as the last one of the previous
  LLVM version:
       git show COMMIT:benchmarks/baselines/perf_gate.json > old.json
       python tools/perf-gate.py --baseline old.json

base comparison:
  A row's count also moves with the code merged before the change, so CI
  gives the gate the commit the change was applied to (--base-commit: the
  first parent of a pull request's merge commit, a branch's merge base
  with main for a dispatched run, or a push's previous tip; it must be an
  ancestor of the tree). A failure on instructions is then compared with
  its base, if the change keeps the base's measured code: it touches only
  the package's Python sources and files this job never reads
  (pyproject.toml and uv.lock only outside what the job builds), as git
  says. Native code,
  the build, ci.yml, the gate and its cases are measured code; if git
  cannot tell, the limits apply. The gate then checks out the base's
  core/frontend over the tree's, so that the same build, paths and
  environment run it, measures it as it measured the tree, and restores
  the tree's. A row whose case ran the same Python work on the base, and
  called every function outside the layout classes (below) as many times,
  is layout only: it passes as "layout", with a notice, when its count is
  at most 0.4% above the base's, and any lower count passes. The base's
  Python work is compared, not the baseline's: code merged after the
  baseline was taken can change a case's work, and a change on top of it
  ran the same. Hidden native work behind the same calls passes below
  0.4% above the base per change. A gain that passes this way is not
  kept: a later change can give it back. The base is measured only when
  a row fails on instructions, in about half a minute; its dumps are in
  the base directory of the dumps.

  In CI the gate measures the base in its own job, on its own runner,
  and keeps it in the repository's cache, keyed by the base commit, how
  it is judged and the host (--base-key: environment, kernel, CPU model
  and flags); a base measured here is written with --save-base DIR. On
  main, the perf-gate-base job measures each pushed commit as the base of
  the changes after it (--base-only DIR --next-base) and caches it the
  same way. The gate takes a cached base (--base-measured DIR) only when
  a row needs its base, and only when it is the same commit, judged the
  same way (for a Python-only change, on the same tree), from as many
  starting states, with address randomization as off (or on) as in its
  own runs, on a host with the same environment, kernel and CPU model and
  flags (measured_beside); otherwise it measures the base here. Either
  way the base's dumps are where they would be.

native base comparison:
  A change to native code moves the build's layout too, and its base's
  Python sources cannot run on its build. When such a change has a
  failure the base could judge, the gate checks the base out beside the
  tree (in a new temporary folder, or under --base-dir: CI's two jobs pass
  one path, so that both build the base with the same compiler commands
  and the perf-gate-base job's compiler cache hits from run to run; a
  base built so is measured the same whichever change it is the base of,
  so a cached one stands in for any of them),
  builds it as the job builds the tree (--build, with the extension's
  symbols kept: the same code, with names; then BASE_BUILT in the
  folder), and runs it once
  under Callgrind (2 to 3 minutes in all) from the tree's own paths: for
  that run the base's Python sources stand in the tree's, and its built
  package in the tree's build (stage_package), so the base and the tree
  run with the same path strings, environment and working directory (the
  path strings alone, hashed and allocated as the process starts, move a
  case's count by up to 0.5%). A row is layout only when the
  case ran the same Python work on the base and every named function
  outside the layout classes was called as many times in the tree as on
  the base; it passes as "layout" when its count is at most 0.4% above
  the base's (any lower count passes). The classes are kinds of
  functions whose number of calls follows addresses and not the program:
  the equality and comparison callbacks of hash and ordered containers
  (one per probe of a table of pointers, or per comparison in a tree
  ordered by them: MLIR's uniquer, a DenseMapInfo's isEqual, a
  std::map's comparisons), the interpreter's own functions (its dict
  probes, version tags and caches; what Python runs is compared on its
  own), allocation (libc's allocator, C++'s new and delete, LLVM's
  buffers: when a container grows follows its probes), memory copies
  (libc's memcpy, memmove, memset and memcmp: a growing container copies
  its blocks), and code without a name, in libc or in no mapped object.
  Every other named function, libc's others among them, is compared. The
  row's notice lists every function whose calls differed, with its
  class, to audit. What passes this way: native work that changes no
  named function's number of calls outside those kinds, such as a longer
  loop inside one function or a costlier inline computation, and more
  lookups in a hash or ordered container whose only named trace is its
  equality or comparison callback (the lookups themselves are inlined),
  or more allocations or memory copies (an extra copy of a vector,
  inlined), up to 0.4% above the base per change. A new type or
  attribute changes the calls of the uniquer itself, and new work calls
  the program's own functions: both fail. A change to the gate, its
  cases, the job or the pins is not compared this way, nor a base from
  before the extension's symbols were kept, nor a tree whose extension
  has none; its dumps are in the native-base directory of the dumps.

address-keyed functions:
  A few functions of the pinned MLIR toolchain look a key up in a hash
  table, and the instructions each call takes follow where the key lands
  (ADDRESS_KEYED: the uniquer's parametric storage lookup, an attribute
  storage's initialization, an operation's registration, each keyed on a
  TypeID). A change that moves the build's layout moves their cost per
  call while they do the same work. The baseline records, for each case,
  each listed function's entries and instructions per repetition
  (address_keyed, taken with its count from the same run). A row that
  fails as a regression is also judged against those records: for each
  listed function it entered as often as the baseline's run, or at most
  1% of those entries (and at least one) more or fewer times, its change
  in cost per call over its own entries is taken out; the entries it
  gained or lost stay in the rest at the baseline's cost per call, so
  more work is counted as work at that price, and a function entered
  more or fewer times than that keeps all its change in the rest. When
  that rest is at most its tolerance (0.4% unless the case declares its
  own) above the stored baseline, and what was taken out is at most 2%
  of the baseline's count, it passes as "address-keyed", with a notice
  that gives each listed function's entries and cost per call in the
  baseline and in the row, what was taken out and what was left in; it
  is not a gain to keep and the baseline is not changed. The rest is
  compared like for like with the baseline's, so an address-keyed change
  merged into main does not stay in later rows, and nothing outside the
  listed functions can add up across merges. The baseline's environment
  pins the MLIR toolchain, so the listed functions' code is the same as
  when the baseline was taken. A baseline without these records (taken
  before this rule) is judged the same way against the change's base,
  when this job built or measured one (either way above). A name is
  added to the list in a pull request of its own, with what it keys on
  and the CI runs that showed it entered as often on both sides with its
  cost per call moved, and the owner approves it; only MLIR or LLVM
  functions may be listed.
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=_REGENERATE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument(
        "--base-commit",
        metavar="SHA",
        help="the commit this tree's change was applied to: a failure it could judge is "
        "compared with it (--help, base comparison)",
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        help="also fail a case more than ANCHOR_DRIFT (1%%) above the lower of this "
        "baseline's count and --baseline's: CI, with the committed baseline (--help, the anchor)",
    )
    parser.add_argument("--update", action="store_true", help="rewrite the baseline")
    parser.add_argument("--out", type=Path, help="write this run in the baseline's format")
    parser.add_argument("--summary", type=Path, help="append a Markdown report to this file")
    parser.add_argument(
        "--processes",
        type=int,
        default=STATES,
        help="Callgrind runs, made side by side, run k from starting state k; a case's count "
        "is their median",
    )
    parser.add_argument("--pythonpath", default="build/dev/python")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--sizes-only", action="store_true", help="skip the instruction counts (no Valgrind)"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail unless instruction counts were measured, with address randomization off, "
        "against a measured baseline: for a run that a merge waits for",
    )
    parser.add_argument(
        "--dumps", type=Path, help="keep Callgrind's dumps and logs in this new directory"
    )
    parser.add_argument(
        "--build",
        type=Path,
        metavar="DIR",
        help="only build the package into DIR as the perf-gate job does (GATE_CMAKE_ARGS), "
        "as it builds a base it compares by calls",
    )
    parser.add_argument(
        "--base-only",
        type=Path,
        metavar="DIR",
        help="only measure the base (--base-commit) as a failing row would have it measured, "
        "into DIR, for the gate's --base-measured",
    )
    parser.add_argument(
        "--next-base",
        action="store_true",
        help="with --base-only: measure --base-commit built beside the tree, as the base of "
        "the changes after it (CI's perf-gate-base job, on main, for the base cache)",
    )
    parser.add_argument(
        "--base-key",
        action="store_true",
        help="only print the key CI caches this tree's base (--base-commit) under: how a "
        "failing row would be judged against it, its commit and the host; nothing if no "
        "row would be",
    )
    parser.add_argument(
        "--save-base",
        type=Path,
        metavar="DIR",
        help="when this run measures its base itself, write it into DIR as --base-only "
        "would (unless DIR holds a base already), for CI to cache",
    )
    parser.add_argument(
        "--base-measured",
        type=Path,
        metavar="DIR",
        help="a base measured by --base-only: used, when a row needs its base, in place of "
        "measuring it here if it stands for one measured here (measured_beside)",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        metavar="DIR",
        help="check the base out and build it in DIR/base-tree, not in a new temporary "
        "folder, when it is built beside the tree (DIR/base-built once the build "
        "succeeded): at the same path in every run, its compiler commands repeat and a "
        "compiler cache hands its objects back (CI's perf-gate-base job and the gate "
        "pass the same DIR; only the base job keeps that cache)",
    )
    parser.add_argument(
        "--base-build",
        metavar="SHA",
        help="only check SHA out and build it in --base-dir as a base is built, to fill a "
        "compiler cache for later bases (CI, on main); exit status 1 if it did not build",
    )
    parser.add_argument(
        "--fetch-base",
        metavar="COMMAND",
        help="a shell command that fills --base-measured's DIR, run only when a row needs its base",
    )
    args = parser.parse_args()
    if args.base_key:
        if args.base_commit:
            print(
                base_cache_key(
                    base_kind(args.base_commit), args.base_commit, _environment(args.python)
                )
            )
        return 0
    if args.next_base and not args.base_only:
        parser.error("--next-base measures with --base-only")
    if args.build:
        build_tree(ROOT, (ROOT / args.build).resolve(), args.python)
        return 0
    if args.base_build:
        if not args.base_dir:
            parser.error("--base-build builds in --base-dir")
        base_dir = args.base_dir.resolve()
        base_dir.mkdir(parents=True, exist_ok=True)
        why = build_base(args.base_build, args.python, base_dir)
        print(f"{args.base_build} not built as a base: {why}" if why else "built as a base")
        return 1 if why else 0
    if args.base_only:
        if not args.base_commit:
            parser.error("--base-only measures the --base-commit")
        if run_dir().exists():
            shutil.rmtree(run_dir())
        (run_dir() / "home").mkdir(parents=True)
        why = measure_base_only(
            args.base_commit,
            args.python,
            str((ROOT / args.pythonpath).resolve()),
            args.processes,
            _environment(args.python),
            args.base_only.resolve(),
            args.base_dir.resolve() if args.base_dir else None,
            next_base=args.next_base,
        )
        print(f"base not measured: {why}" if why else "base measured")
        return 0
    if args.dumps and args.dumps.exists() and any(args.dumps.iterdir()):
        parser.error(f"--dumps {args.dumps} is not empty")
    if args.strict and (args.sizes_only or args.update):
        parser.error("--strict gates a run on its counts: not with --sizes-only or --update")

    pythonpath = str((ROOT / args.pythonpath).resolve())
    aside = Path(pythonpath + ASIDE)
    if aside.exists() or aside.is_symlink():
        sys.exit(
            f"perf gate: {aside} is the tree's package, set aside by a run stopped while it "
            f"measured a base: move it back to {pythonpath} (the package there is the base's)"
        )
    # A run stopped while the base stands in the tree's place (a cancelled
    # job, timeout) puts the tree back as it leaves.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
    environment = _environment(args.python)
    gated = any("instructions" in c for c in baseline.get("cases", {}).values())
    # Whether this run measures instruction counts (the reasons it would not
    # are the notes below, where it measures).
    counted = (
        not args.sizes_only
        and shutil.which("valgrind") is not None
        and (platform.system(), platform.machine()) == ("Linux", "x86_64")
    )
    # A run that would gate its counts against a baseline taken with another
    # number of visible CPUs is refused before it measures. --update takes
    # this run's counts, with its count, and gates nothing; so does CI's run
    # that takes a baseline (the one run there without --strict), which must
    # measure and upload the new count, failing on the environment as any
    # change of pin does.
    taking = args.update or (bool(os.environ.get("GITHUB_ACTIONS")) and not args.strict)
    refused = cpu_refusal(baseline, environment) if gated and counted and not taking else None
    if refused:
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::error title=Perf gate::{refused}")
        print(refused)
        if args.summary:
            with args.summary.open("a") as f:
                f.write(f"## Perf gate: instructions and program sizes\n\n**{refused}.**\n")
        return 1
    cpu_note = cpu_warning(baseline, environment) if gated and counted and not args.update else None
    # Instruction counts that cannot be right fail the gate in every mode.
    problems: list[str] = []
    differences: list[Difference] = []

    with tempfile.TemporaryDirectory(prefix="perf-gate-") as tmp:
        workdir = Path(tmp)
        # The run folder starts empty: what an earlier run left in its HOME
        # is not this run's.
        if run_dir().exists():
            shutil.rmtree(run_dir())
        (run_dir() / "home").mkdir(parents=True)
        env = _run_env(pythonpath, str(run_dir() / "home"))
        _byte_compile(args.python, env, pythonpath)
        sizes, tolerances = _structural(args.python, env)
        instructions = None
        python_work: PythonWork | None = None
        base: Base | None = None
        native: NativeBase | None = None
        tree_calls: list[dict[str, Calls]] | None = None
        base_calls: list[dict[str, Calls]] | None = None
        scope = None
        no_aslr = False
        note = work_note = ""
        if args.sizes_only:
            note = "instruction counts skipped (--sizes-only)"
        elif shutil.which("valgrind") is None:
            note = "instruction counts skipped: valgrind is not installed"
        elif (platform.system(), platform.machine()) != ("Linux", "x86_64"):
            note = "instruction counts skipped: the baseline is for Linux x86-64"
        else:
            dumps = args.dumps.resolve() if args.dumps else workdir / "callgrind"
            try:
                instructions, differences, no_aslr = measure_instructions(
                    args.python, env, args.processes, run_dir(), dumps
                )
            except GateError as e:
                problems.append(f"Callgrind: {e}")
                note = "instruction counts not measured"
            else:
                problems += implausible(instructions, set(sizes))
                note = "address randomization " + (
                    "off (setarch -R)" if no_aslr else "on: setarch -R is not permitted here"
                )
                python_work, work_note = measure_python_work(args.python, env)
                # The base is measured only when a row is slower: a
                # layout-only row is judged against it. A gain passes.
                if (
                    args.base_commit
                    and not problems
                    and python_work is not None
                    and any(
                        r.verdict == "slower" and r.work_changes is not None
                        for r in compare(baseline, sizes, instructions, python_work)
                    )
                ):
                    scope = base_scope(args.base_commit)
                    if not scope:
                        base, beside = measured_beside(
                            args.base_measured,
                            args.fetch_base,
                            "base",
                            args.base_commit,
                            scope,
                            environment,
                            args.processes,
                            dumps,
                            no_aslr=no_aslr,
                        )
                        if beside:
                            print(beside)
                    if not scope and base is not None:
                        base_calls = calls_by_run(dumps / "base")
                        tree_calls = calls_by_run(dumps)
                    elif not scope:
                        base, scope = measure_base(
                            args.base_commit,
                            args.python,
                            env,
                            pythonpath,
                            args.processes,
                            run_dir(),
                            dumps / "base",
                        )
                        if base is not None:
                            base_calls = calls_by_run(dumps / "base")
                            tree_calls = calls_by_run(dumps)
                            if args.save_base:
                                save_base(
                                    args.save_base.resolve(),
                                    "base",
                                    args.base_commit,
                                    "",
                                    environment,
                                    args.processes,
                                    no_aslr,
                                    {n: [c, w] for n, (c, w) in base.items()},
                                    dumps,
                                )
                    elif scope.startswith("the change touches measured code"):
                        # A change to native code: judged on its base built
                        # here, by the calls its native functions made.
                        why = native_base_scope(args.base_commit)
                        if not why and not has_symbols(Path(pythonpath)):
                            why = "this tree's extension has no symbols (build it with --build)"
                        if not why:
                            counts, beside = measured_beside(
                                args.base_measured,
                                args.fetch_base,
                                "native-base",
                                args.base_commit,
                                scope,
                                environment,
                                args.processes,
                                dumps,
                                no_aslr=no_aslr,
                            )
                            if counts is not None:
                                calls = calls_by_run(dumps / "native-base")
                                native = {
                                    n: (c, w, [run.get(n, {}) for run in calls])
                                    for n, (c, w) in counts.items()
                                }
                            else:
                                print(beside)
                                base_dir = workdir
                                if args.base_dir:
                                    base_dir = args.base_dir.resolve()
                                    base_dir.mkdir(parents=True, exist_ok=True)
                                native, why = measure_native_base(
                                    args.base_commit,
                                    args.python,
                                    pythonpath,
                                    args.processes,
                                    base_dir,
                                    dumps / "native-base",
                                )
                                if native is not None and args.save_base:
                                    save_base(
                                        args.save_base.resolve(),
                                        "native-base",
                                        args.base_commit,
                                        scope,
                                        environment,
                                        args.processes,
                                        no_aslr,
                                        {n: [c, w] for n, (c, w, _) in native.items()},
                                        dumps,
                                    )
                            tree_calls = calls_by_run(dumps)
                        if why:
                            scope += f"; and not against its base built here: {why}"
        # The dumps the judgements below read, each case's in each run,
        # while they exist: without --dumps they go with the work directory.
        tree_texts: list[dict[str, str]] = []
        base_texts: list[dict[str, str]] = []
        if instructions is not None:
            tree_texts = [case_texts(run) for run in run_dirs(dumps)]
            if native is not None or base is not None:
                where = dumps / ("native-base" if native is not None else "base")
                base_texts = [case_texts(run) for run in run_dirs(where)]

    # Each case's repetitions, as cases.py ran them.
    reps = {name: m.reps for name, m in (instructions or {}).items() if m.reps}
    rows = compare(
        baseline,
        sizes,
        instructions,
        python_work,
        base,
        scope,
        native,
        tree_calls,
        base_calls,
        (args.base_commit or "")[:8],
    )
    # A regression: judged outside its address-keyed functions, against the
    # baseline's records of them, else against its base in this job.
    records = {
        name: case["address_keyed"]
        for name, case in baseline.get("cases", {}).items()
        if case.get("address_keyed")
    }
    if any(r.verdict == "slower" for r in rows):
        apply_address_keyed(rows, tree_texts, base_texts, records, reps)
    # A layout-only row that fails against its base: what carried its shift.
    failing = [r for r in rows if r.on_base is True and r.verdict in FAILING]
    for r in failing:
        pairs = [
            (tree[r.name], base[r.name])
            for tree, base in zip(tree_texts, base_texts, strict=False)
            if r.name in tree and r.name in base
        ]
        if pairs and len(pairs) == len(tree_texts):
            r.shift = shift_detail(*median_pair(pairs))
    notes = layout_notes(rows)
    keyed = keyed_notes(rows)
    gains = gain_notes(rows)
    # Counts that failed the checks are reported but never become a baseline.
    # The listed functions' entries and cost per repetition, from this run's
    # dumps, for the baseline that this run may become.
    recorded: dict[str, dict[str, list[float]]] = {}
    if not problems:
        recorded = {
            name: address_keyed_records_of_runs([run[name] for run in tree_texts], reps[name])
            for name in reps
            if tree_texts and all(name in run for run in tree_texts)
        }
    measured = as_baseline(
        environment,
        sizes,
        None if problems else instructions,
        baseline,
        tolerances,
        _source(args.processes),
        python_work,
        recorded,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(measured, indent=2) + "\n")

    print(render(rows, markdown=False))
    if note:
        print(f"\n{note}")
    env_diff = None
    if instructions is not None and (gated or baseline.get("environment")):
        env_diff = environment_error(baseline, environment)
    if env_diff and not gated:
        print(f"\nNot gated, but {env_diff.removeprefix('its ')}")
    bootstrapped = [r for r in rows if r.verdict == "bootstrap"]
    # The runs start from different states, so they differ; a case whose
    # count depends on the state by more than SPREAD_WARNING is reported.
    unstable = [r for r in rows if r.spread is not None and r.spread > SPREAD_WARNING]
    spread_lines = [
        f"{r.name} varied by {_spread(r.spread)} ({r.spread * (r.measured or 0):.3g} "
        f"instructions per repetition) between {args.processes} starting states"
        for r in unstable
    ]
    dump_warnings, dump_note = dump_notes(differences)
    if len(dump_warnings) > 3:
        dump_warnings = [*dump_warnings[:3], f"and {len(dump_warnings) - 3} more dumps"]
    if dump_note:
        print(f"\n{dump_note}")
    if python_work and not any("python_work" in c for c in baseline.get("cases", {}).values()):
        work_note = (
            "the baseline has no Python work, so a moved instruction count is not labelled "
            "with it until the next baseline"
        )
    if work_note:
        print(f"\n{work_note}")
    if cpu_note:
        print(f"\nWarning: {cpu_note}")
    for line in spread_lines + dump_warnings + ([cpu_note] if cpu_note else []):
        print(f"::warning title=Perf gate::{line}")
    if os.environ.get("GITHUB_ACTIONS"):
        for line in notes:
            why = AS_NATIVE_BASE if native is not None else AS_BASE
            print(f"::notice title=Perf gate::{line}: {why}")
        for line in keyed:
            print(f"::notice title=Perf gate::{line}: {AS_KEYED}")
        for line in gains:
            print(f"::notice title=Perf gate::{line}")
    if gains:
        print("\nGains (pass):\n" + "".join(f"  {line}\n" for line in gains))
    if notes:
        why = AS_NATIVE_BASE if native is not None else AS_BASE
        print("\nLayout:\n" + "".join(f"  {line}\n" for line in notes) + f"  ({why})")
    if keyed:
        print("\nAddress-keyed:\n" + "".join(f"  {line}\n" for line in keyed) + f"  ({AS_KEYED})")
    if bootstrapped and not problems and not args.strict:
        print(
            "\nBOOTSTRAP MODE: the baseline has no instruction counts for "
            f"{len(bootstrapped)} case(s); they are measured and reported, not gated."
            f"\nTo gate them, take this run as the baseline and commit it:\n  {_update_command()}"
        )
        if os.environ.get("GITHUB_ACTIONS"):
            print(
                "::warning title=Perf gate::bootstrap mode: instruction counts are not gated "
                "until this run's perf-gate-baseline artifact is committed"
            )

    # Cases the baseline does not have yet: reported, not gated.
    added = [r.name for r in rows if r.verdict == "new"]
    new_note = (
        f"{len(added)} case(s) not in the baseline yet ({', '.join(added)}): measured and "
        "reported, not gated, until a baseline taken from main's CI includes them"
        if added
        else ""
    )
    if new_note:
        print(f"\n{new_note[0].upper()}{new_note[1:]}.")
        if os.environ.get("GITHUB_ACTIONS"):
            # On main each is a warning with its count, on the run's page,
            # until the baseline taken from this run's artifact is committed.
            on_main = os.environ.get("GITHUB_REF") == "refs/heads/main"
            for r in rows:
                if r.verdict == "new":
                    counted = (
                        f"{_num(r.measured)} instructions per repetition"
                        if r.measured
                        else "no instruction count"
                    )
                    line = (
                        f"{r.name} is not in the baseline: {counted}, not gated; take the "
                        f"baseline from this run's perf-gate-baseline artifact: {_update_command()}"
                    )
                    print(f"::{'warning' if on_main else 'notice'} title=Perf gate::{line}")

    failures = [r for r in rows if r.verdict in FAILING]
    if args.update:
        if problems:
            print("\nThe instruction counts are not valid; the baseline was not written:")
            for line in problems:
                print(f"  {line}")
            return 1
        args.baseline.write_text(json.dumps(measured, indent=2) + "\n")
        print(f"\nWrote {args.baseline}")
        if instructions is None:
            print("Only the program sizes were updated: " + note)
        return 0

    lines = list(problems)
    lines += [failure_reason(r) for r in failures]
    kinds = failure_counts(rows)
    invalid = baseline_error(baseline, frozen=os.environ.get("GITHUB_REF") == "refs/heads/main")
    if invalid:
        lines.append(f"{args.baseline.name}: {invalid}")
    stale = tolerance_error(baseline, tolerances)
    if stale:
        lines.append(f"{args.baseline.name}: {stale}")
    if env_diff and gated:
        lines.append(f"{args.baseline.name}: {env_diff}")
    # A run a merge waits for must have gated its counts.
    strict: list[str] = []
    if args.strict:
        strict = strict_errors(
            baseline, instructions is not None, no_aslr, note, args.baseline.name
        )
    lines += strict
    anchor_drift: list[str] = []
    if args.anchor and not problems:
        anchor_drift, drifted = anchor_errors(
            json.loads(args.anchor.read_text()), instructions, args.anchor.name, baseline
        )
        lines += drifted
        if anchor_drift:
            print(
                f"\nAgainst the anchor (the lower of {args.anchor} and the baseline): "
                + ", ".join(anchor_drift)
            )
    if os.environ.get("GITHUB_ACTIONS"):
        dumps_hint = "the perf-gate-callgrind-dumps artifact has each run's dumps and Valgrind log"
    elif args.dumps:
        dumps_hint = f"each run's dumps and Valgrind log are in {args.dumps}"
    else:
        dumps_hint = "keep the dumps with --dumps DIR"
    if os.environ.get("GITHUB_ACTIONS"):
        for line in lines:
            print(f"::error title=Perf gate::{line}")
    if args.summary:
        with args.summary.open("a") as f:
            f.write("## Perf gate: instructions and program sizes\n\n")
            if problems:
                f.write(
                    "> [!CAUTION]\n"
                    "> **The instruction counts are not valid**, so this run fails in every "
                    "mode and its counts are not in its perf-gate-baseline artifact: "
                    + " ".join(f"{line}." for line in problems)
                    + f" To inspect: {dumps_hint}.\n\n"
                )
            elif bootstrapped and not args.strict:
                f.write(
                    "> [!WARNING]\n"
                    f"> **Bootstrap mode.** {len(bootstrapped)} case(s) have no instruction "
                    "count in the baseline: they are measured and reported below but not "
                    "gated. Program sizes are gated as always. To make the gate blocking, "
                    "take this run's measurements as the baseline and commit "
                    "`benchmarks/baselines/perf_gate.json` (this drops `bootstrap`):\n"
                    ">\n"
                    f"> ```\n> {_update_command()}\n> ```\n\n"
                )
            if spread_lines:
                f.write(
                    "> [!CAUTION]\n"
                    "> **A case's runs from the starting states differed widely.** "
                    + " ".join(f"{line}." for line in spread_lines)
                    + "\n\n"
                )
            if dump_warnings:
                f.write(
                    "> [!WARNING]\n"
                    "> **Callgrind's dump summaries differ from their totals** more than "
                    "the marks explain (the totals, the sum of the cost lines, are used): "
                    + " ".join(f"{line}." for line in dump_warnings)
                    + f" To inspect: {dumps_hint}.\n\n"
                )
            f.write(render(rows, markdown=True) + "\n\n")
            if gains:
                f.write(
                    "> [!TIP]\n"
                    f"> **Gains ({len(gains)}), which pass.** "
                    + " ".join(f"{line}." for line in gains)
                    + " The baseline taken from main's CI after the merge keeps them.\n\n"
                )
            if notes:
                f.write(
                    "> [!NOTE]\n"
                    f"> **Layout ({len(notes)}).** "
                    + " ".join(f"{line}." for line in notes)
                    + f" In each, {AS_NATIVE_BASE if native is not None else AS_BASE} "
                    + (
                        "(`python tools/perf-gate.py --help`, native base comparison).\n\n"
                        if native is not None
                        else "(`python tools/perf-gate.py --help`, base comparison).\n\n"
                    )
                )
            if keyed:
                f.write(
                    "> [!NOTE]\n"
                    f"> **Address-keyed ({len(keyed)}).** "
                    + " ".join(f"{line}." for line in keyed)
                    + f" In each, {AS_KEYED} "
                    "(`python tools/perf-gate.py --help`, address-keyed functions).\n\n"
                )
            own = ", ".join(f"{n} +{100 * t:g}%" for n, t in sorted(tolerances.items()))
            f.write(
                f"Fails above +{100 * REGRESSION:.1f}% "
                + (f"(own tolerances: {own}) " if own else "")
                + "instructions per repetition, or on any change in program size; more than "
                f"{100 * IMPROVEMENT:.1f}% below is a gain, which passes; a row with "
                "its base's Python work, and no call outside the layout classes that differs "
                "from its base's, is judged against its base built in this job: it passes as "
                f"layout up to +{100 * REGRESSION:.1f}% above it, and any lower count passes "
                "(verdict layout). A regression with a base in this job is also judged on its "
                "count less the change of the address-keyed functions it entered as often as "
                "the base: it "
                "passes as address-keyed when that rest is within its tolerance above the "
                "stored baseline. "
                f"Spread: largest difference between the runs from {args.processes} starting "
                "states, of their median. "
                "Python work: the bytecodes, Python calls and C calls of a repetition, "
                "counted natively, against the baseline's; it labels a failure, and "
                "does not gate.\n\n"
            )
            if note:
                f.write(f"{note}\n\n")
            if anchor_drift:
                f.write(
                    f"Against the anchor, the lower of `{args.anchor}` and the baseline "
                    f"(limit +{100 * ANCHOR_DRIFT:g}%): " + ", ".join(anchor_drift) + ".\n\n"
                )
            if new_note:
                f.write(f"{new_note[0].upper()}{new_note[1:]}.\n\n")
            if work_note:
                f.write(f"{work_note[0].upper()}{work_note[1:]}.\n\n")
            if dump_note:
                f.write(f"{dump_note[0].upper()}{dump_note[1:]}.\n\n")
            if env_diff and not gated:
                f.write(f"Not gated, but {env_diff.removeprefix('its ')}.\n\n")
            if cpu_note:
                f.write(f"> [!WARNING]\n> {cpu_note[0].upper()}{cpu_note[1:]}.\n\n")
            if lines:
                f.write(
                    f"**Failed{f' ({kinds})' if kinds else ''}:**\n\n"
                    + "".join(f"- {line}\n" for line in lines)
                    + "\n"
                )
                if strict:
                    f.write(
                        "A run that a merge waits for passes `--strict`: it must measure "
                        "its instruction counts, with address randomization off, against a "
                        "measured baseline.\n"
                    )
                elif not problems:
                    f.write(
                        "If the change is intended, take this run as the baseline and "
                        f"commit it:\n\n```\n{_update_command()}\n```\n"
                    )
    if lines:
        print(f"\nPerf gate failed{f' ({kinds})' if kinds else ''}:")
        for line in lines:
            print(f"  {line}")
        if problems:
            print(f"\nThe instruction counts are not valid; {dumps_hint}.")
        elif strict:
            print(
                "\n--strict: a run that a merge waits for must measure its instruction "
                "counts, with address randomization off, against a measured baseline."
            )
        else:
            print(f"\nIf the change is intended, update the baseline:\n  {_update_command()}")
        return 1
    if bootstrapped:
        print("\nPerf gate passed in bootstrap mode: instruction counts were not gated.")
    else:
        passed = (
            [f"{len(gains)} gain{'s' * (len(gains) > 1)}"] * bool(gains)
            + [f"{len(notes)} layout"] * bool(notes)
            + [f"{len(keyed)} address-keyed"] * bool(keyed)
        )
        print("\nPerf gate passed" + (f" ({', '.join(passed)})." if passed else "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
