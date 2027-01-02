# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which CI jobs a change runs: the classifier of tools/ci-changes.py, the
conditions the workflows put on their jobs, and the summary that holds a run
to them, tools/ci-ok.py (source tree only)."""

import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TOOL = _ROOT / "tools" / "ci-changes.py"
_OK = _ROOT / "tools" / "ci-ok.py"
_WORKFLOWS = _ROOT / ".github" / "workflows"
pytestmark = pytest.mark.skipif(not _TOOL.exists(), reason="needs the source tree's tools/")


def _classify(paths):
    spec = importlib.util.spec_from_file_location("ci_changes", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.classify(paths)


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_classifier_prints_help_without_reading_stdin(flag, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("ci_changes", _TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    paths = io.StringIO("README.md\n")
    monkeypatch.setattr(sys, "stdin", paths)
    assert tool.main([flag]) == 0
    output = capsys.readouterr()
    assert "Usage:" in output.out and "--all" in output.out
    assert output.err == "" and paths.tell() == 0


@pytest.mark.parametrize("args", [["-x"], ["--all", "-x"]])
def test_classifier_rejects_unknown_options_without_reading_stdin(args, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("ci_changes", _TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    paths = io.StringIO("README.md\n")
    monkeypatch.setattr(sys, "stdin", paths)
    assert tool.main(args) == 2
    output = capsys.readouterr()
    assert output.out == "" and paths.tell() == 0
    assert len(output.err.splitlines()) == 1 and "-x" in output.err


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], "native=false\npython=false\ndocs=true\nrust=false\nconsole=false\n"),
        (["--all"], "native=true\npython=true\ndocs=true\nrust=true\nconsole=true\n"),
        # A push runs every job but the console's, which follows its paths.
        (["--push"], "native=true\npython=true\ndocs=true\nrust=true\nconsole=false\n"),
    ],
)
def test_classifier_keeps_its_workflow_arguments(args, expected, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("ci_changes", _TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    paths = io.StringIO("README.md\n")
    monkeypatch.setattr(sys, "stdin", paths)
    assert tool.main(args) == 0
    assert capsys.readouterr() == (expected, "")
    assert (paths.tell() == 0) == ("--all" in args)


def test_a_push_of_the_console_runs_the_console_job(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("ci_changes", _TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(sys, "stdin", io.StringIO("pulse-lab/console/src/App.tsx\n"))
    assert tool.main(["--push"]) == 0
    assert capsys.readouterr().out == (
        "native=true\npython=true\ndocs=true\nrust=true\nconsole=true\n"
    )


META, DOCS, PYTHON, RUST, NATIVE = (
    {"native": False, "python": False, "docs": False, "rust": False, "console": False},
    {"native": False, "python": False, "docs": True, "rust": False, "console": False},
    {"native": False, "python": True, "docs": True, "rust": False, "console": False},
    {"native": False, "python": False, "docs": False, "rust": True, "console": False},
    {"native": True, "python": True, "docs": True, "rust": False, "console": False},
)
# Rust and the console stand apart from the three nested classes: a native
# change runs neither unless it is in their paths.
CONSOLE = {**META, "console": True}
NATIVE_CONSOLE = {**NATIVE, "console": True}
NATIVE_RUST = {**NATIVE, "rust": True}
EVERY = {**NATIVE, "rust": True, "console": True}


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        # The repository's own files: lint alone.
        (["CITATION.cff"], META),
        (["CODE_OF_CONDUCT.md", "SUPPORT.md", ".github/ISSUE_TEMPLATE/bug.yml"], META),
        # The pages, and the two files the pages or their tests read.
        (["docs/tutorials/coherence.rst"], DOCS),
        (["README.md"], DOCS),
        (["CHANGELOG.md", "CITATION.cff"], DOCS),
        # Files that tests read: the contributing guide, the license files.
        (["CONTRIBUTING.md"], DOCS),
        (["LICENSE", "LICENSES/Apache-2.0.txt", "NOTICE", "THIRD_PARTY_NOTICES"], DOCS),
        (["SECURITY.md"], DOCS),
        (["docs/_ext/a11y.py", "docs/_static/a11y.css"], DOCS),
        # The Python package, its tests and what runs them: a docstring too.
        (["core/frontend/cudaq_pulse/ops/__init__.py"], PYTHON),
        (["tests/test_units.py"], PYTHON),
        (["docs/index.rst", "tests/test_docs_a11y.py"], PYTHON),
        (["pyrightconfig.json", ".pre-commit-config.yaml"], PYTHON),
        (["tools/perf-gate.py", "benchmarks/perf_gate/cases.py"], PYTHON),
        (["tools/build-mlir-toolchain.sh", "tests/runtime/test_simulate.py"], PYTHON),
        (["rust/cudaq-pulse/src/lib.rs"], RUST),
        (["docs/rust/getting_started.rs"], DOCS | {"rust": True}),
        (["examples/rust/02_two_qubit_cross_resonance.rs"], PYTHON | {"rust": True}),
        (["core/capi/abi/cqp-0.symbols", "core/schema/packed.toml"], RUST),
        (["tests/parity/cases.toml"], PYTHON | {"rust": True}),
        (["tools/check-full-parity.py"], PYTHON | {"rust": True}),
        (["tools/check-kernel-language.py"], PYTHON | {"rust": True}),
        (["tools/check-rust-parity.py"], PYTHON | {"rust": True}),
        (["tools/gen-rust-builder-oracle.py"], PYTHON | {"rust": True}),
        (["core/capi/lib/Version.cpp"], NATIVE_RUST),
        (["core/capi/include/cudaq-pulse-c/module.h"], NATIVE_RUST),
        # The Rust jobs' own workflows run them, and stay native.
        ([".github/workflows/rust.yml"], NATIVE_RUST),
        ([".github/workflows/rust-callgrind.yml"], NATIVE_RUST),
        # A native change elsewhere does not run the Rust jobs on a pull
        # request; a push to main runs them.
        (["core/mlir/core/Module.cpp"], NATIVE),
        # What the native build reads from those directories is native: the
        # pinned toolchain and its fetcher, the compiled fake of the GPU
        # runtime, compiled sources and CMake files, the build's
        # configuration and the pinned versions of its tools.
        (["tools/mlir-toolchain.lock.json"], NATIVE),
        (["tools/fetch-mlir-toolchain.py"], NATIVE),
        (["tests/runtime/fake_cudensitymat/fake_cudensitymat.cpp"], NATIVE),
        (["tests/runtime/fake_cudensitymat/include/cudensitymat.h"], NATIVE),
        (["tests/runtime/fake_cudensitymat/README"], NATIVE),
        (["tests/runtime/cudm_callback_table_test.cpp"], NATIVE),
        (["examples/custom_passes/cpp/CMakeLists.txt"], NATIVE),
        (["examples/custom_passes/cpp/DriveCount.cpp"], NATIVE),
        (["examples/custom_passes/cpp/FindPulse.cmake"], NATIVE),
        (["benchmarks/perf_gate/marks.c"], NATIVE),
        (["pyproject.toml"], NATIVE),
        (["uv.lock"], NATIVE),
        (["docs/index.rst", "uv.lock"], NATIVE),
        # The compiler, the runtime, the build and the workflows: everything.
        (["core/mlir/transforms/ScheduleAlap.cpp"], NATIVE),
        (["CMakeLists.txt"], NATIVE),
        (["test/Dialect/Pulse/ops.mlir"], NATIVE),
        ([".github/workflows/ci.yml"], NATIVE),
        ([".github/actions/changes/action.yml"], NATIVE),
        (["README.md", "core/mlir/bindings/bindings.cpp"], NATIVE),
        # Pulse Lab's browser console, its lockfile and its configuration:
        # the console job alone, beside lint.
        (["pulse-lab/console/src/App.tsx"], CONSOLE),
        (["pulse-lab/console/package-lock.json", "pulse-lab/console/package.json"], CONSOLE),
        (["pulse-lab/console/vite.config.ts", "pulse-lab/console/tsconfig.json"], CONSOLE),
        (["pulse-lab/console/src/App.tsx", "README.md"], {**DOCS, "console": True}),
        (["pulse-lab/console/src/App.tsx", "tests/test_units.py"], {**PYTHON, "console": True}),
        (["pulse-lab/console/src/App.tsx", "core/mlir/Pass.cpp"], NATIVE_CONSOLE),
        # The console job's own workflow runs it, and stays native.
        ([".github/workflows/pulse-lab-console.yml"], NATIVE_CONSOLE),
        # The rest of Pulse Lab is native and does not run the console job,
        # even the files the console imports.
        (["pulse-lab/web/visual.js"], NATIVE),
        (["pulse-lab/browser-starter/devices/transmons.json"], NATIVE),
        (["pulse-lab/examples/starters/transmons/lab.json"], NATIVE),
        (["pulse-lab/pulselab/electronics.py"], NATIVE),
        (["pulse-lab/pulselab/python_provenance.py"], NATIVE),
        (["pulse-lab/pulselab/server.py"], NATIVE),
        (["pulse-lab/native/src/engine.cpp"], NATIVE),
        (["pulse-lab/console-notes.txt"], NATIVE),
        # What the tool cannot place runs everything; so does no list at all.
        (["a_new_directory/file.txt"], NATIVE),
        (["docs.txt"], NATIVE),
        (["README.md.orig"], NATIVE),
        ([], EVERY),
        (["", "  "], EVERY),
    ],
)
def test_a_change_is_classed_by_the_widest_thing_it_touches(paths, expected):
    assert _classify(paths) == expected


def test_every_top_level_entry_of_the_repository_is_placed_on_purpose():
    """A new top-level file or directory is native until someone places it;
    this test names the ones that are, so that a move is a decision."""
    classes = {
        name: _classify([name + "/x" if (_ROOT / name).is_dir() else name]) for name in _tracked()
    }
    assert {name for name, c in classes.items() if c == NATIVE} == {
        *(".clang-format", ".github", "CMakeLists.txt", "CMakePresets.json", "cmake", "core"),
        *("packaging", "pulse-lab", "pyproject.toml", "test", "uv.lock"),
    }
    assert _classify(["core/frontend/cudaq_pulse/compiler.py"]) == PYTHON
    assert _classify([".github/ISSUE_TEMPLATE/bug.yml"]) == META
    assert _classify(["rust/Cargo.toml"]) == RUST
    assert _classify(["pulse-lab/console/src/main.tsx"]) == CONSOLE


def test_the_console_job_runs_for_the_console_and_its_own_workflow_alone():
    """Beside the console, only the job's workflow runs the console job, and
    it stays native."""
    module = _module()
    assert module.CONSOLE == ("pulse-lab/console/",)
    assert module.CONSOLE_INPUTS == (".github/workflows/pulse-lab-console.yml",)
    assert (_ROOT / module.CONSOLE_INPUTS[0]).exists()
    assert _classify(list(module.CONSOLE_INPUTS)) == NATIVE_CONSOLE


def test_every_compiled_source_and_cmake_file_is_native():
    """Whatever directory holds it: the build of every compiler reads it."""
    if not shutil.which("git"):
        pytest.skip("needs git")
    out = subprocess.run(["git", "ls-files"], cwd=_ROOT, capture_output=True, text=True)
    if out.returncode:
        pytest.skip("not a git checkout")
    suffixes = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".td", ".cmake")
    sources = [
        path
        for path in out.stdout.splitlines()
        if path.endswith(suffixes) or path.rsplit("/", 1)[-1] == "CMakeLists.txt"
    ]
    assert len(sources) > 50
    # A source in a Rust path (the C API, a Rust test fixture) is native and
    # Rust both.
    rust = tuple(name for name in _module().RUST if name.endswith("/"))
    assert [
        path
        for path in sources
        if _classify([path]) != (NATIVE_RUST if path.startswith(rust) else NATIVE)
    ] == []


def _tracked():
    out = subprocess.run(
        ["git", "ls-tree", "--name-only", "HEAD"], cwd=_ROOT, capture_output=True, text=True
    )
    if out.returncode:
        pytest.skip("not a git checkout")
    return out.stdout.split()


def _jobs(workflow):
    """Each job's ``needs`` and ``if`` as text, read without a YAML parser:
    a job starts at a two-space key and holds its lines up to the next."""
    text = (_WORKFLOWS / workflow).read_text(encoding="utf-8")
    body = text[text.index("\njobs:\n") + len("\njobs:\n") :]
    jobs = {}
    starts = [m.start() for m in re.finditer(r"(?m)^  [A-Za-z][\w-]*:\n", body)]
    for start, end in zip(starts, [*starts[1:], len(body)], strict=True):
        part = body[start:end]
        name = part.split(":", 1)[0].strip()
        needs = re.search(r"(?m)^    needs: (.*)$", part)
        condition = re.search(r"(?ms)^    if: (.*?)\n    (?=[a-z-]+:)", part)
        jobs[name] = (
            needs.group(1) if needs else "",
            " ".join(condition.group(1).split()) if condition else "",
        )
    return jobs


# The class a job waits for; lint and the summary wait for none.
_CI = {
    "build": "python == 'true'",
    "build-macos": "python == 'true'",
    "test": "python == 'true'",
    "test-macos": "python == 'true'",
    "build-free-threaded": "python == 'true'",
    "perf-gate": "python == 'true'",
    "perf-gate-base": "python == 'true'",
    "perf-gate-rust": "rust == 'true'",
    "full-parity": "rust == 'true'",
    "test-free-threaded": "python == 'true'",
    "old-compilers": "native == 'true'",
    "test-docs": "docs == 'true'",
    "rust": "rust == 'true'",
    "native-equivalence-build": "docs == 'true'",
    "native-equivalence": "docs == 'true'",
    "console": "console == 'true'",
}


def test_each_ci_job_runs_for_the_class_that_can_break_it():
    jobs = _jobs("ci.yml")
    # perf-gate-base-cache runs after perf-gate-base, when it built a base.
    others = {"changes", "lint", "ci-ok", "gpu", "perf-gate-base-cache"}
    assert set(_CI) | others == set(jobs), "a new job needs a class here"
    for job, wanted in _CI.items():
        needs, condition = jobs[job]
        assert "changes" in needs, job
        assert f"needs.changes.outputs.{wanted}" in condition, (job, condition)
    # The pages' tests run alone only when no test job runs them anyway.
    assert "needs.changes.outputs.python != 'true'" in jobs["test-docs"][1]
    # Lint runs for every change.
    assert "needs.changes" not in jobs["lint"][1] and "changes" not in jobs["lint"][0]


def test_a_failed_build_leg_leaves_the_other_legs_tests_running():
    # The test job waits for every leg of the build job; a failed leg would
    # skip all of them unless the condition holds without success().
    condition = _jobs("ci.yml")["test"][1]
    assert condition.startswith("${{ !cancelled() && "), condition


def _job_text(workflow, job):
    text = (_WORKFLOWS / workflow).read_text(encoding="utf-8")
    start = text.index(f"\n  {job}:\n") + 1
    end = re.search(r"(?m)^  [A-Za-z][\w-]*:\n", text[start + 1 :])
    return text[start : start + 1 + end.start()] if end else text[start:]


# Each test job's matrix of parts, (first, SHARDS): 0 is the leg's checks,
# 1 to SHARDS its pytest suite (tests/_shard.py). macOS runners are few and
# queue, so its leg has fewer parts.
_SHARDED = {"test": (0, 16), "test-macos": (0, 8), "test-free-threaded": (1, 16)}


@pytest.mark.parametrize("job", sorted(_SHARDED))
def test_each_test_job_runs_every_part_of_its_leg_once(job):
    text = _job_text("ci.yml", job)
    first, count = _SHARDED[job]
    assert re.search(r"(?m)^      SHARDS: (\d+)$", text).group(1) == str(count)
    shards = re.search(r"(?m)^        shard: \[([\d, ]+)\]$", text).group(1)
    assert [int(part) for part in shards.split(",")] == list(range(first, count + 1))
    if first == 0:
        assert (
            "PART: ${{ matrix.shard == 0 && 'checks' || matrix.shard == 'guard' && 'guard'"
            " || 'tests' }}"
        ) in text
    # The parts' pytest runs take --shard I/SHARDS, and each part's times
    # go to an artifact of its own.
    ci = _job_text("ci.yml", "build") + _job_text("ci.yml", "build-free-threaded")
    assert ci.count("format('{0}/{1}', matrix.shard, env.SHARDS)") == 2
    assert ci.count('--shard="$SHARD"') == 2
    assert ci.count("-${{ matrix.shard || 1 }}\n") == 2


def test_export_equivalence_runs_every_cpu_shard():
    text = _job_text("ci.yml", "native-equivalence")
    shards = re.search(r"(?m)^        shard: (\[.*\])$", text).group(1)
    assert json.loads(shards) == [f"{index}/8" for index in range(1, 9)]
    assert "needs: [changes, native-equivalence-build]" in text
    assert "--export-v2-mode=compare" in text
    assert "-m 'not gpu' --level 3" in text
    assert '--shard="$SHARD" --durations-log=' in text
    assert "matrix.shard == '1/8' && steps.unpack.outcome == 'success'" in text
    assert "failure() && steps.compare-tests.outcome == 'failure'" in text
    assert "--last-failed --last-failed-no-failures=none" in text


def test_the_perf_guard_is_a_part_of_its_own_on_every_leg_that_runs_it():
    """On a push and a manual run each leg's perf guard (scaling and memory)
    runs beside its checks, not after them, which made the checks the
    longest job of the run; a pull request's build job still runs it with
    everything else (PART all). Every leg that ran it with its checks has a
    guard part: the Linux x86-64 legs and macOS, never linux-aarch64."""
    ci = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    legs = ci[ci.index("    steps: &leg-steps\n") : ci.index("\n  build-macos:\n")]
    steps = legs.split("\n      - ")
    guard = next(
        step for step in steps if step.startswith("name: Perf guard (scaling and memory)\n")
    )
    assert (
        "if: (env.PART == 'guard' || env.PART == 'all') && matrix.platform != 'linux-aarch64'\n"
    ) in guard
    assert "tests/test_perf_guard.py --run-benchmarks -m scaling" in guard
    # The part takes its leg's build as the others do.
    fetch = [step for step in steps if "download-artifact@" in step or "Unpack the build" in step]
    assert len(fetch) == 2
    assert all(
        "env.PART == 'checks' || env.PART == 'tests' || env.PART == 'guard'" in s for s in fetch
    )
    parts = (
        "PART: ${{ matrix.shard == 0 && 'checks' || matrix.shard == 'guard' && 'guard'"
        " || 'tests' }}"
    )
    for job, legs in (
        ("test", [("linux-x86_64", "ubuntu-24.04", py) for py in ("3.12", "3.13", "3.14", "3.15")]),
        ("test-macos", [("macos-aarch64", None, "3.12")]),
    ):
        text = _job_text("ci.yml", job)
        assert parts in text, job
        assert "matrix.shard == 'guard' && 'perf guard'" in text.splitlines()[1], job
        found = re.findall(r"(?m)^          - \{ (.*shard: guard) \}$", text)
        wanted = [
            f"platform: {platform}, "
            + (f"runner: {runner}, " if runner else "")
            + f'python: "{python}", shard: guard'
            for platform, runner, python in legs
        ]
        assert found == wanted, job
        # Each guard leg is a leg of the job's matrix.
        for platform, _, python in legs:
            assert (
                f"platform: [{platform}" in text or f"platform: [linux-x86_64, {platform}" in text
            )
            assert f'"{python}"' in re.search(r"(?m)^        python: \[(.*)\]$", text).group(1)


def test_the_base_is_built_at_one_path_with_a_compiler_cache_of_its_own():
    """The gate and the perf-gate-base job build a base beside the tree in
    the same folder (perf-gate.py --base-dir), so its compiler commands
    repeat from run to run. The base job keeps a cache of its own
    (base-perf-gate, over the perf-gate job's, which it only reads); on
    main it also builds the pushed commit as a base, the base of the
    changes after it, and saves the cache when a base built. The gate reads
    the base cache for a base it builds itself. Each drops what it did not
    use before a save; main keeps only the newest base cache."""
    gate = _job_text("ci.yml", "perf-gate")
    base = _job_text("ci.yml", "perf-gate-base")
    folder = "--base-dir /tmp/perf-gate-base"
    assert gate.count(folder) == 1 and base.count(folder) == 2
    caches = {
        "perf-gate": ("perf-gate", "base-perf-gate", None),
        "perf-gate-base": (
            "base-perf-gate",
            "perf-gate",
            "save: ${{ steps.built.outputs.built == 'true' }}",
        ),
    }
    for job, (key, also, save) in caches.items():
        steps = _job_text("ci.yml", job).split("uses: ./.github/actions/ccache\n")[1:]
        assert [step.split("\n")[:4] for step in steps] == [
            [
                "        with:",
                f"          step: {step}",
                f"          key: {key}",
                f"          also: {also}",
            ]
            for step in ("setup", "save")
        ], job
        if save:
            assert steps[1].split("\n")[4] == f"          {save}", job
    # Main builds the pushed commit as a base, without failing the job.
    tip = base[base.index("- name: Build this commit as the next changes' base (main)\n") :]
    tip = tip.split("\n      - ")[0]
    assert "if: github.event_name == 'push' && github.ref == 'refs/heads/main'\n" in tip
    assert "continue-on-error: true\n" in tip
    assert "perf-gate.py --base-build HEAD --base-dir /tmp/perf-gate-base" in tip
    # perf-gate.py writes base-built (BASE_BUILT) once a base built.
    assert (
        "- id: built\n"
        "        if: ${{ !cancelled() }}\n"
        '        run: echo "built=$([ -f /tmp/perf-gate-base/base-built ]'
        ' && echo true || echo false)"'
    ) in base
    assert "built: ${{ steps.built.outputs.built }}" in base
    assert "base-built" in (_ROOT / "tools" / "perf-gate.py").read_text(encoding="utf-8")
    # Neither job may write to the repository's caches; one small job on
    # main deletes the older base caches, only those saved before this
    # push's, and only when this push's is listed.
    assert "actions: write" not in gate + base
    clean = _job_text("ci.yml", "perf-gate-base-cache")
    assert "needs: perf-gate-base\n" in clean
    assert "github.event_name == 'push' && github.ref == 'refs/heads/main'" in clean
    assert "needs.perf-gate-base.outputs.built == 'true'" in clean
    assert "    permissions:\n      actions: write\n    steps:" in clean
    assert "checkout" not in clean and "container" not in clean
    assert "KEEP: ccache-v1-base-perf-gate-${{ github.sha }}" in clean
    assert 'if [ -z "$kept" ]; then' in clean
    assert "select(.created_at < $t)" in clean
    assert 'gh api -X DELETE "$caches/$id" || true' in clean
    # The other leg's cache is restored beneath this leg's, counted again,
    # and what the job did not use of it is dropped before a save.
    action = (_ROOT / ".github" / "actions" / "ccache" / "action.yml").read_text(encoding="utf-8")
    also = action.index("- name: Restore another leg's compiler cache\n")
    own = action.index("- name: Restore the compiler cache\n")
    assert also < own
    assert "if: inputs.step == 'setup' && inputs.also != ''" in action[also:own]
    assert "key: ccache-v1-${{ inputs.also }}-${{ github.sha }}" in action[also:own]
    count = action[own:].index("- name: Count the restored caches\n")
    assert "ccache --cleanup" in action[own + count : own + count + 200]
    assert 'echo "CCACHE_JOB_START=$(date +%s)"' in action
    drop = action[action.index("- name: Drop what this job did not use\n") :]
    assert "if: inputs.step == 'save' && inputs.also != ''" in drop
    assert 'ccache --evict-older-than "$(( $(date +%s) - CCACHE_JOB_START + 60 ))s"' in drop
    assert drop.index("ccache --evict") < drop.index("- name: Save the compiler cache")
    assert action.count("actions/cache/restore@") == 2 and action.count("actions/cache/save@") == 1


def test_no_compiler_cache_key_is_another_s_prefix():
    """A leg restores the newest cache whose key starts with its own
    (restore-keys: ccache-v1-KEY-): were one leg's key and a dash the start
    of another's, it would restore that leg's objects and build nearly cold,
    with no error."""
    ci = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    rust = (_WORKFLOWS / "rust.yml").read_text(encoding="utf-8")
    named = re.findall(r"(?m)^          (?:key|also): (.+)$", ci + rust)
    platforms = ("linux-x86_64", "linux-aarch64", "macos-aarch64")
    pythons = ("3.12", "3.13", "3.14", "3.15")
    compilers = re.findall(r"\{ compiler: ([\w.-]+),", ci)
    assert compilers
    keys = set()
    for key in named:
        if key == "${{ matrix.platform }}-py${{ matrix.python }}":
            keys |= {f"{p}-py{v}" for p in platforms for v in pythons}
        elif key == "linux-x86_64-${{ matrix.compiler }}":
            keys |= {f"linux-x86_64-{c}" for c in compilers}
        elif key == "${{ matrix.platform }}-rust":
            keys |= {f"{p}-rust" for p in platforms}
        else:
            assert "${{" not in key, key
            keys.add(key)
    assert {"perf-gate", "base-perf-gate", "linux-x86_64-py3.14t"} <= keys
    clashes = [(a, b) for a in keys for b in keys if a != b and b.startswith(a + "-")]
    assert clashes == []


def test_a_pull_request_runs_no_macos_job():
    """macOS runners are few and queue: a pull request runs the Linux legs
    alone; a push to main, a manual run and the nightly run test macOS."""
    jobs = _jobs("ci.yml")
    macos = [job for job in jobs if "macos" in job]
    assert macos == ["build-macos", "test-macos"]
    plan = _ok().plan
    for job in macos:
        assert "github.event_name != 'pull_request'" in jobs[job][1], job
        every = {"native": True, "python": True, "docs": True, "rust": True, "console": True}
        assert not plan(**every, pull_request=True)[job]
        assert plan(**every, pull_request=False)[job]
    nightly = (_WORKFLOWS / "property-nightly.yml").read_text(encoding="utf-8")
    assert "  schedule:\n" in nightly
    assert '{ platform: macos-aarch64, runner: macos-15, python: "3.12" }' in nightly


def test_only_a_push_to_main_saves_the_compiler_cache():
    """Every build restores main's last compiler cache; a pull request or a
    manual run on a branch writes none (.github/actions/ccache)."""
    action = (_ROOT / ".github" / "actions" / "ccache" / "action.yml").read_text(encoding="utf-8")
    saves = action.split("- name: Save the compiler cache\n", 1)[1]
    condition = " ".join(saves.split("uses:", 1)[0].split())
    assert "github.event_name == 'push' && github.ref == 'refs/heads/main'" in condition
    assert action.count("actions/cache/save@") == 1
    assert "actions/cache@" not in action
    # Each build that compiles the package sets the cache up before it
    # configures.
    ci = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    for job in ("build", "build-free-threaded", "old-compilers", "perf-gate", "test-docs"):
        text = _job_text("ci.yml", job) if job != "build" else ci[ci.index("\n  build:\n") :]
        setup = text.index("uses: ./.github/actions/ccache\n")
        assert "step: setup" in text[setup : setup + 120], job
        build = min(text.index(word) for word in ("cmake", "perf-gate.py --build") if word in text)
        assert setup < build, job
    # The jobs that read another job's cache only print its hit rate.
    for job in ("perf-gate-base", "test-docs"):
        steps = _job_text("ci.yml", job).split("uses: ./.github/actions/ccache\n")[1:]
        assert [step.split("\n")[1].strip() for step in steps] == ["step: setup", "step: save"], job
    steps = _job_text("ci.yml", "test-docs").split("uses: ./.github/actions/ccache\n")[1:]
    assert 'save: "false"' not in steps[0] and 'save: "false"\n' in steps[1]
    for job in ("build", "build-free-threaded", "old-compilers", "perf-gate"):
        text = _job_text("ci.yml", job)
        assert "step: save\n" in text and 'save: "false"' not in text, job


def test_the_editor_types_check_runs_in_one_test_leg_from_a_fresh_environment():
    """It is steps of the legs' jobs (the build job's, which the test job
    runs too), so the summary waits for it with them: on the Linux x86-64,
    Python 3.12 leg, with the checks, last, with the installed component in
    an environment outside the checkout."""
    ci = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "editor-types" not in _jobs("ci.yml")
    test = re.split(r"\n\n  (?=[#A-Za-z])", ci[ci.index("\n  build:\n") + 1 :])[0]
    assert "    steps: &leg-steps\n" in test
    steps = test.split("\n      - ")[1:]
    editor = [step for step in steps if step.startswith("name: Editor types, ")]
    assert len(editor) == 3 and editor == steps[-3:]
    leg = (
        "if: matrix.platform == 'linux-x86_64' && matrix.python == '3.12'"
        " && (env.PART == 'checks' || env.PART == 'all')\n"
    )
    assert all(leg in step and "continue-on-error" not in step for step in editor)
    install, environment, check = editor
    assert "cmake --install build/dev --component CudaqPulse --prefix installed" in install
    assert 'uv venv "$RUNNER_TEMP/user"' in environment
    assert 'cp -R installed/. "$site/"' in environment
    assert "PYTHONPATH" not in environment + check and "uv run" not in environment + check
    assert "python3 tools/check-editor-types.py" in check
    assert '--python "$RUNNER_TEMP/user/bin/python"' in check
    assert '--pyright "$RUNNER_TEMP/user/bin/pyright"' in check
    # The leg is in the matrix, and pyright is the version the tests use.
    assert "platform: [linux-x86_64, linux-aarch64]\n" in test
    assert 'python: ["3.12", ' in test
    assert "- { platform: linux-x86_64, runner: ubuntu-24.04 }" in test
    version = re.search(r'"pyright==([\d.]+)"', (_ROOT / "pyproject.toml").read_text()).group(1)
    assert f"pyright=={version} " in environment


def test_the_perf_gate_runs_for_every_change_that_can_move_it():
    """The gate measures the compiler and the Python frontend: a change of
    either class runs it, and python is true for both."""
    assert _classify(["core/mlir/bindings/bindings.cpp"])["python"]
    assert _classify(["core/frontend/cudaq_pulse/kernel/_kernel.py"])["python"]
    assert _classify(["benchmarks/baselines/perf_gate.json"])["python"]
    assert _classify(["tools/perf-gate.py"])["python"]
    assert "needs.changes.outputs.python == 'true'" in _jobs("ci.yml")["perf-gate"][1]


def test_the_summary_waits_for_every_job_and_always_runs():
    jobs = _jobs("ci.yml")
    needs, condition = jobs["ci-ok"]
    waited = set(re.findall(r"[\w-]+", needs))
    # gpu runs elsewhere; perf-gate-base-cache deletes main's older base
    # caches and gates nothing.
    assert waited == set(jobs) - {"ci-ok", "gpu", "perf-gate-base-cache"}
    assert condition.startswith("${{ always()")


def _ok():
    spec = importlib.util.spec_from_file_location("ci_ok", _OK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _needs(results, answers=None):
    """The ``needs`` context of a job that waits for *results*, with the
    classifier's *answers* as the outputs of ``changes``."""
    needs = {job: {"result": result, "outputs": {}} for job, result in results.items()}
    if answers is not None and "changes" in needs:
        needs["changes"]["outputs"] = answers
    return needs


def _run_ok(*args, needs, **env):
    """tools/ci-ok.py as the workflows run it."""
    needs = needs if isinstance(needs, str) else json.dumps(needs)
    return subprocess.run(
        [sys.executable, str(_OK), *args],
        env={"NEEDS": needs, **env},
        capture_output=True,
        text=True,
    )


def _summary(results, answers=None, **env):
    return _run_ok("summary", needs=_needs(results, answers), **env)


def _answers(widest, console=False):
    """The classifier's outputs for a change of the class *widest*, and of
    the console or not."""
    order = ("none", "docs", "python", "native")
    answers = {
        name: "true" if widest in order[order.index(name) :] else "false"
        for name in ("native", "python", "docs")
    }
    answers["rust"] = "true" if widest in ("native", "rust") else "false"
    answers["console"] = "true" if console else "false"
    return answers


_ALL = (
    "changes",
    "lint",
    "console",
    "build",
    "build-macos",
    "test",
    "test-macos",
    "test-docs",
    "perf-gate",
    "perf-gate-base",
    "perf-gate-rust",
    "full-parity",
    "build-free-threaded",
    "test-free-threaded",
    "old-compilers",
    "rust",
    "native-equivalence-build",
    "native-equivalence",
)


def _results(ran, **other):
    """Every job of the summary: *ran* succeeded, the others were skipped."""
    return {**{job: "success" if job in ran else "skipped" for job in _ALL}, **other}


_PYTHON_JOBS = (
    "changes",
    "lint",
    "build",
    "build-macos",
    "test",
    "test-macos",
    "perf-gate",
    "perf-gate-base",
    "build-free-threaded",
    "test-free-threaded",
    "native-equivalence-build",
    "native-equivalence",
)
_RUST_JOBS = ("rust", "perf-gate-rust", "full-parity")
_NATIVE_JOBS = (*_PYTHON_JOBS, "old-compilers", *_RUST_JOBS)
_DOCS_JOBS = ("changes", "lint", "test-docs", "native-equivalence-build", "native-equivalence")


@pytest.mark.parametrize(
    ("widest", "results", "passes"),
    [
        # Each class of change, with the jobs it needs and no other.
        ("native", _results(_NATIVE_JOBS), True),
        ("python", _results(_PYTHON_JOBS), True),
        ("docs", _results(_DOCS_JOBS), True),
        ("rust", _results(("changes", "lint", *_RUST_JOBS)), True),
        ("rust", _results(("changes", "lint", "rust", "perf-gate-rust")), False),
        ("rust", _results(("changes", "lint", "rust")), False),
        ("rust", _results(("changes", "lint")), False),
        ("none", _results(("changes", "lint")), True),
        # A job the change needs failed or was cancelled.
        ("python", _results(_PYTHON_JOBS, test="failure"), False),
        ("python", _results(_PYTHON_JOBS, **{"perf-gate": "cancelled"}), False),
        ("docs", _results(_DOCS_JOBS, lint="failure"), False),
        # A job the change needs was skipped: every native job, one of them,
        # the pages' tests, lint.
        ("native", _results(("changes", "lint")), False),
        ("native", _results(_PYTHON_JOBS), False),
        ("python", _results(("changes", "lint")), False),
        ("python", _results(_PYTHON_JOBS, **{"test-free-threaded": "skipped"}), False),
        ("docs", _results(("changes", "lint")), False),
        ("native", _results(_NATIVE_JOBS, lint="skipped"), False),
        # A job the change does not need was skipped, which is the plan; one
        # that ran although the plan leaves it out is a plan that is wrong.
        ("python", _results(_PYTHON_JOBS, **{"old-compilers": "skipped"}), True),
        ("python", _results(_NATIVE_JOBS), False),
        ("python", _results(_PYTHON_JOBS, **{"test-docs": "success"}), False),
        ("docs", _results(_DOCS_JOBS, **{"old-compilers": "failure"}), False),
    ],
)
def test_the_summary_passes_when_every_job_the_change_needs_succeeded(widest, results, passes):
    done = _summary(results, _answers(widest))
    assert (done.returncode == 0) == passes, done.stdout + done.stderr
    assert done.returncode in (0, 1)


@pytest.mark.parametrize(
    ("widest", "results", "passes"),
    [
        # The console alone: lint and the console job, and none of the
        # native jobs.
        ("none", _results(("changes", "lint", "console")), True),
        ("none", _results(("changes", "lint")), False),
        ("none", _results(("changes", "lint"), console="failure"), False),
        ("none", _results(("changes", "lint"), console="cancelled"), False),
        ("none", _results((*_NATIVE_JOBS, "console")), False),
        # Beside a wider class, the console job joins that class's jobs.
        ("native", _results((*_NATIVE_JOBS, "console")), True),
        ("native", _results(_NATIVE_JOBS), False),
        ("docs", _results((*_DOCS_JOBS, "console")), True),
    ],
)
def test_the_summary_holds_a_console_change_to_the_console_job(widest, results, passes):
    done = _summary(results, _answers(widest, console=True))
    assert (done.returncode == 0) == passes, done.stdout + done.stderr


def test_the_console_job_runs_for_no_other_change():
    for widest in ("none", "docs", "python", "native"):
        ran = {"none": ("changes", "lint"), "docs": _DOCS_JOBS}.get(widest)
        ran = ran or (_NATIVE_JOBS if widest == "native" else _PYTHON_JOBS)
        assert _summary(_results(ran), _answers(widest)).returncode == 0, widest
        done = _summary(_results((*ran, "console")), _answers(widest))
        assert done.returncode == 1 and "console" in done.stderr, widest


@pytest.mark.parametrize(
    ("result", "answers"),
    [
        # The classifier did not succeed, whatever it answered.
        ("failure", _answers("native")),
        ("cancelled", _answers("docs")),
        ("skipped", _answers("none")),
        ("failure", {}),
        # It succeeded without an answer, or with one that is no answer.
        ("success", {}),
        ("success", {"native": "", "python": "", "docs": "", "console": ""}),
        ("success", {"native": "true", "python": "true", "console": "false"}),
        ("success", {"native": "false", "python": "false", "docs": "True", "console": "false"}),
        ("success", {"native": "false", "python": "yes", "docs": "true", "console": "false"}),
        ("success", {"native": "false", "python": True, "docs": "true", "console": "false"}),
        ("success", {"native": "false", "python": "false", "docs": "false"}),
        ("success", {"native": "false", "python": "false", "docs": "false", "console": "1"}),
        # Each nested class includes the ones after it.
        ("success", {"native": "true", "python": "false", "docs": "true", "console": "false"}),
        ("success", {"native": "false", "python": "true", "docs": "false", "console": "true"}),
    ],
)
def test_the_summary_fails_without_a_classifier_that_succeeded_and_answered(result, answers):
    # Whatever the other jobs did: all skipped, or all passed.
    for ran in (("lint",), _ALL):
        done = _summary(_results(ran, changes=result), answers)
        assert done.returncode == 1, done.stdout + done.stderr
        assert "changes" in done.stderr


def test_the_summary_fails_on_a_needs_context_it_cannot_hold_to_the_plan():
    native = _answers("native")
    # A job of the plan that the summary does not wait for, and one it waits
    # for that the plan does not know.
    missing = _results(_NATIVE_JOBS)
    del missing["old-compilers"]
    assert _summary(missing, native).returncode == 1
    assert _summary(_results(_NATIVE_JOBS, deploy="success"), native).returncode == 1
    assert _summary(_results(_NATIVE_JOBS, deploy="skipped"), native).returncode == 1
    # No context at all.
    for needs in ("", "null", "[]", "{", '"success"'):
        assert _run_ok("summary", needs=needs).returncode == 2
    assert _run_ok("summary", needs={}).returncode == 1
    assert _run_ok("summary", needs={"changes": "success"}).returncode == 1
    assert _run_ok(needs={}).returncode == 2
    assert _run_ok("summary", "docs", needs={}).returncode == 2


def test_a_gpu_only_run_and_a_baseline_run_are_held_to_their_own_plans():
    # A pull-request/<N> branch runs the gpu job alone: nothing here ran.
    nothing = _results(())
    assert _summary(nothing, GPU_ONLY="true").returncode == 0
    assert _summary(nothing, GPU_ONLY="false").returncode == 1
    assert _summary(nothing).returncode == 1
    assert _summary(_results(("lint",)), GPU_ONLY="true").returncode == 1
    assert _summary(_results((), test="failure"), GPU_ONLY="true").returncode == 1
    # A manual run that takes the perf gate's baseline runs the gate alone.
    native = _answers("native")
    gate = _results(("changes", "perf-gate"))
    assert _summary(gate, native, PERF_BASELINE="true").returncode == 0
    assert _summary(gate, native, PERF_BASELINE="false").returncode == 1
    assert _summary(gate, native, PERF_BASELINE="").returncode == 1
    assert _summary(_results(("changes",)), native, PERF_BASELINE="true").returncode == 1
    assert _summary(_results(_NATIVE_JOBS), native, PERF_BASELINE="true").returncode == 1


def test_a_pull_request_is_held_to_one_job_per_leg():
    # Its build jobs test the Linux legs; the test jobs and macOS are skipped.
    python = _answers("python")
    tests = ("test", "test-macos", "test-free-threaded", "build-macos")
    legs = _results(tuple(job for job in _PYTHON_JOBS if job not in tests))
    assert _summary(legs, python, PULL_REQUEST="true").returncode == 0
    assert _summary(legs, python, PULL_REQUEST="false").returncode == 1
    assert _summary(_results(_PYTHON_JOBS), python, PULL_REQUEST="true").returncode == 1
    assert _summary(_results(_PYTHON_JOBS), python, PULL_REQUEST="false").returncode == 0


def _condition(text):
    """A job's ``if:`` as a Python expression of the run's context and the
    classifier's answers; only the forms the workflow uses are read."""
    text = text.removeprefix(">- ")
    assert text.startswith("${{ ") and text.endswith(" }}"), text
    text = text[4:-3]
    # Run though a job it needs failed: the plan is the same.
    text = text.removeprefix("!cancelled() && ")
    for old, new in (
        ("!startsWith(github.ref, 'refs/heads/pull-request/')", "(not gpu_only)"),
        ("!inputs.perf_baseline", "(not perf_baseline)"),
        # A merge queue's group is tested as a pull request is.
        (
            "github.event_name != 'pull_request' && github.event_name != 'merge_group'",
            "(not pull_request)",
        ),
        ("&&", "and"),
    ):
        text = text.replace(old, new)
    text = re.sub(r"needs\.changes\.outputs\.(\w+) == 'true'", r"\1", text)
    text = re.sub(r"needs\.changes\.outputs\.(\w+) != 'true'", r"(not \1)", text)
    assert re.fullmatch(r"[a-z_() ]+", text), f"a condition this test cannot read: {text}"
    return text


def test_the_plan_is_the_condition_of_each_job():
    """tools/ci-ok.py's plan and the jobs' ``if:`` lines say the same, for
    every kind of run and every class of change."""
    jobs = _jobs("ci.yml")
    conditions = {job: _condition(condition) for job, (_, condition) in jobs.items() if job in _ALL}
    assert set(conditions) == set(_ALL)
    plan = _ok().plan
    for gpu_only, perf_baseline, pull_request, widest, console in itertools.product(
        (False, True),
        (False, True),
        (False, True),
        ("none", "docs", "python", "rust", "native"),
        (False, True),
    ):
        answers = {name: value == "true" for name, value in _answers(widest, console).items()}
        context = {
            "gpu_only": gpu_only,
            "perf_baseline": perf_baseline,
            "pull_request": pull_request,
        }
        planned = plan(**answers, **context)
        assert set(planned) == set(_ALL)
        for job, condition in conditions.items():
            runs = eval(condition, {"__builtins__": {}}, {**answers, **context})
            assert planned[job] == runs, (job, condition, answers, context)


def test_the_summary_runs_the_tool_with_the_whole_context():
    ci = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    job = ci[ci.index("  ci-ok:\n") : ci.index("\n  gpu:\n")]
    assert "NEEDS: ${{ toJSON(needs) }}" in job
    assert "GPU_ONLY: ${{ startsWith(github.ref, 'refs/heads/pull-request/') }}" in job
    assert "PERF_BASELINE: ${{ inputs.perf_baseline }}" in job
    assert "run: python3 tools/ci-ok.py summary\n" in job
    assert "actions/checkout@" in job and "persist-credentials: false" in job


def test_the_console_job_is_one_small_job_on_node_24():
    """ci.yml's console job calls pulse-lab-console.yml, which runs within
    ci.yml's run (its concurrency, its token): one Linux job on Node 24
    with a tight limit, the lockfile's install, the type check, the Vitest
    suite and the build, and nothing else: no lint, no matrix, no artifact,
    no secret."""
    job = _job_text("ci.yml", "console")
    assert "    uses: ./.github/workflows/pulse-lab-console.yml\n" in job
    assert "secrets" not in job
    text = (_WORKFLOWS / "pulse-lab-console.yml").read_text(encoding="utf-8")
    triggers = text.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
    assert re.findall(r"(?m)^  (\w+):$", triggers) == ["workflow_call"]
    assert "\npermissions:\n  contents: read\n\njobs:\n" in text
    assert list(_jobs("pulse-lab-console.yml")) == ["check"]
    assert "    runs-on: ubuntu-24.04\n    timeout-minutes: 10\n" in text
    for word in ("strategy:", "matrix", "concurrency:", "upload-artifact", "secrets."):
        assert word not in text, word
    assert text.count("persist-credentials: false\n") == text.count("actions/checkout@") == 2
    assert 'node-version: "24.24.0"\n' in text
    assert (
        "cache: npm\n          cache-dependency-path: pulse-lab/console/package-lock.json\n" in text
    )
    assert "working-directory: pulse-lab/console\n" in text
    runs = re.findall(r"(?m)^ +(?:- )?run: (.*)$", text)
    assert runs == [
        "npm ci --no-audit --no-fund",
        "npx tsc --noEmit",
        "npm run test:run",
        "npm run build",
    ]


def test_sanitizers_skip_only_on_the_classifiers_word():
    """The job is a required check whose skipped run counts as passed: it is
    skipped when the classifier succeeded and said ``false``, and otherwise
    runs, its first step after the checkout (and the checkout again, when
    the first stopped) failing unless the classifier succeeded and answered."""
    needs, condition = _jobs("sanitizers.yml")["sanitizers"]
    assert "changes" in needs
    assert condition == (
        "${{ !cancelled() && (needs.changes.result != 'success' || "
        "needs.changes.outputs.python != 'false' || needs.changes.outputs.native != 'false' || "
        "needs.changes.outputs.rust != 'false') }}"
    )
    text = (_WORKFLOWS / "sanitizers.yml").read_text(encoding="utf-8")
    steps = text[text.index("\n  sanitizers:\n") :]
    steps = re.findall(
        r"(?m)^      - (?:name|uses|run|id|if): (.*)$", steps[steps.index("    steps:") :]
    )
    assert steps[:2] == ["checkout", "steps.checkout.outcome != 'success'"]
    assert steps[2] == "The classifier succeeded and answered"
    assert "run: python3 tools/ci-ok.py classifier python native rust\n" in text


def test_pages_builds_follow_the_publication_plan_and_deploy_only_from_main():
    workflow = (_WORKFLOWS / "docs.yml").read_text(encoding="utf-8")
    triggers = workflow.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
    assert re.findall(r"(?m)^  (\w+):$", triggers) == [
        "push",
        "pull_request",
        "schedule",
        "workflow_dispatch",
    ]
    assert "    branches: [main]\n" in triggers
    # Every pull request, to main or to staging, builds the pages.
    assert "  pull_request:\n  schedule:\n" in triggers
    preview = (_WORKFLOWS / "pulse-lab-preview.yml").read_text(encoding="utf-8")
    preview_triggers = preview.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
    assert re.findall(r"(?m)^  (\w+):$", preview_triggers) == ["workflow_dispatch", "workflow_call"]
    jobs = _jobs("docs.yml")
    assert jobs["changes"] == ("", "github.event_name == 'pull_request'")
    assert jobs["publish-plan"] == ("", "github.event_name != 'pull_request'")
    assert jobs["lab"] == ("publish-plan", "needs.publish-plan.outputs.publish == 'true'")
    # A push to main builds the pages whether or not it publishes them.
    assert jobs["build"] == (
        "[changes, publish-plan, lab]",
        ">- ${{ !cancelled() && ((github.event_name == 'pull_request' && "
        "(needs.changes.result != 'success' || needs.changes.outputs.docs != 'false')) || "
        "(github.event_name != 'pull_request' && needs.publish-plan.result == 'success' && "
        "(needs.lab.result == 'success' || needs.lab.result == 'skipped'))) }}",
    )
    build = _job_text("docs.yml", "build")
    assert "name: docs (build)" in build
    assert "run: python3 tools/ci-ok.py classifier docs\n" in build
    for step in ("Download the tested browser Lab", "Include Pulse Lab in the docs site"):
        assert f"- name: {step}\n        if: needs.lab.result == 'success'" in build
    assert (
        "- if: needs.lab.result == 'success'\n        uses: actions/upload-pages-artifact" in build
    )
    assert jobs["deploy"][0] == "[lab, build]"
    assert "github.ref == 'refs/heads/main'" in jobs["deploy"][1]
    assert "needs.lab.result == 'success'" in jobs["deploy"][1]


@pytest.mark.parametrize(
    ("event", "response", "expected"),
    [
        ("push", "true", "publish=true\n"),
        ("push", "false", "publish=false\n"),
        ("push", "error", None),
        ("schedule", "error", "publish=true\n"),
        ("workflow_dispatch", "error", "publish=true\n"),
    ],
)
def test_pages_plan_builds_on_first_merge_nightly_or_manual_dispatch(
    tmp_path, event, response, expected
):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("needs bash to run the workflow step")
    plan = textwrap.dedent(_job_text("docs.yml", "publish-plan").split("        run: |\n", 1)[1])
    output = tmp_path / "output"
    completed = subprocess.run(
        [
            bash,
            "-ec",
            'gh() { [[ "$RESPONSE" != error ]] || return 1; printf \'%s\\n\' "$RESPONSE"; }\n'
            + plan,
        ],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "BEFORE": "a" * 40,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "example/pulse",
            "RESPONSE": response,
        },
    )
    if expected is None:
        assert completed.returncode != 0 and not output.exists()
    else:
        assert completed.returncode == 0, completed.stderr
        assert output.read_text() == expected


@pytest.mark.parametrize(
    ("result", "outputs", "passes"),
    [
        ("success", {"docs": "true"}, True),
        # The job's condition skips it for this answer; the step agrees.
        ("success", {"docs": "false"}, True),
        ("success", {"docs": "true", "python": ""}, True),
        ("failure", {"docs": "true"}, False),
        ("failure", {}, False),
        ("cancelled", {}, False),
        ("skipped", {}, False),
        ("success", {}, False),
        ("success", {"docs": ""}, False),
        ("success", {"docs": "1"}, False),
        ("success", {"python": "true"}, False),
    ],
)
def test_the_classifier_step_fails_unless_it_succeeded_and_answered(result, outputs, passes):
    done = _run_ok("classifier", "docs", needs={"changes": {"result": result, "outputs": outputs}})
    assert done.returncode == (0 if passes else 1), done.stdout + done.stderr
    assert _run_ok("classifier", "docs", needs={}).returncode == 1
    assert _run_ok("classifier", "pages", needs={}).returncode == 2


def _changes_action(tmp_path, before, after, *, event="pull_request", base=None, pushed_over=""):
    """The ``changes`` action's own script, run in a repository whose base
    commit holds the files *before* and whose head holds *after*; what it
    printed and what it wrote to the step's outputs. *pushed_over* is the
    push event's ``before``; ``"base"`` names the base commit."""
    if not all(shutil.which(tool) for tool in ("git", "bash", "python3")):
        pytest.skip("needs git, bash and python3")
    action = (_ROOT / ".github/actions/changes/action.yml").read_text(encoding="utf-8")
    script = action[action.index("      run: |\n") + len("      run: |\n") :]
    script = "\n".join(line[8:] for line in script.splitlines())
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    shutil.copy(_TOOL, repo / "tools" / "ci-changes.py")

    def git(*args):
        identity = ("-c", "user.name=test", "-c", "user.email=test@example.com")
        done = subprocess.run(
            ["git", *identity, "-c", "commit.gpgsign=false", *args],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def commit(files):
        for path in set(before) | set(after):
            (repo / path).unlink(missing_ok=True)
        for path, text in files.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text)
        git("add", "-A")
        git("commit", "-q", "--allow-empty", "-m", "a commit")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    first, head = commit(before), commit(after)
    outputs = tmp_path / "outputs"
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script],
        cwd=repo,
        env={
            "PATH": os.environ["PATH"],
            "EVENT": event,
            "BASE": first if base is None else base,
            "BEFORE": first if pushed_over == "base" else pushed_over,
            "GITHUB_SHA": head,
            "GITHUB_OUTPUT": str(outputs),
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    answers = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    return {name: value == "true" for name, value in answers.items()}, done.stdout


_LONG = "".join(
    f"line {n} of a file long enough to be followed through a rename\n" for n in range(40)
)


@pytest.mark.parametrize(
    ("before", "after", "expected", "listed"),
    [
        # A file that the change adds.
        ({"README.md": "a"}, {"README.md": "a", "docs/new.rst": "b"}, DOCS, ["docs/new.rst"]),
        ({"README.md": "a"}, {"README.md": "a", "tests/test_new.py": "b"}, PYTHON, None),
        ({"README.md": "a"}, {"README.md": "a", "core/mlir/New.cpp": "b"}, NATIVE, None),
        ({"README.md": "a"}, {"README.md": "a", "a_new_directory/x": "b"}, NATIVE, None),
        # A file that it removes counts as the file did.
        ({"README.md": "a", "CITATION.cff": "b"}, {"README.md": "a"}, META, ["CITATION.cff"]),
        ({"README.md": "a", "docs/old.rst": "b"}, {"README.md": "a"}, DOCS, ["docs/old.rst"]),
        ({"README.md": "a", "tests/test_old.py": "b"}, {"README.md": "a"}, PYTHON, None),
        ({"README.md": "a", "test/old.mlir": "b"}, {"README.md": "a"}, NATIVE, None),
        # A file that it moves counts under both names: the tree it left lost one.
        (
            {"test/moved.mlir": _LONG},
            {"docs/moved.mlir": _LONG},
            NATIVE,
            ["docs/moved.mlir", "test/moved.mlir"],
        ),
        (
            {"tests/test_moved.py": _LONG},
            {"docs/test_moved.py": _LONG},
            PYTHON,
            ["docs/test_moved.py", "tests/test_moved.py"],
        ),
        ({"docs/a.rst": _LONG}, {"docs/b.rst": _LONG}, DOCS, ["docs/a.rst", "docs/b.rst"]),
        # A file that it edits; the widest class of several.
        ({"SUPPORT.md": "a"}, {"SUPPORT.md": "b"}, META, ["SUPPORT.md"]),
        ({"uv.lock": "a", "docs/a.rst": "a"}, {"uv.lock": "b", "docs/a.rst": "b"}, NATIVE, None),
        # The console alone.
        (
            {"README.md": "a", "pulse-lab/console/src/App.tsx": "a"},
            {"README.md": "a", "pulse-lab/console/src/App.tsx": "b"},
            CONSOLE,
            ["pulse-lab/console/src/App.tsx"],
        ),
        # A change of nothing has no path, and runs every job.
        ({"README.md": "a"}, {"README.md": "a"}, EVERY, None),
    ],
)
def test_the_action_classes_what_a_pull_request_adds_removes_and_moves(
    tmp_path, before, after, expected, listed
):
    answers, printed = _changes_action(tmp_path, before, after)
    assert answers == expected
    if listed is not None:
        assert sorted(printed.split()[: len(listed)]) == listed


@pytest.mark.parametrize(
    ("event", "base"),
    [
        # A base that is not in the checkout, or that the event does not name.
        ("pull_request", "0" * 40),
        ("pull_request", "not-a-commit"),
        ("pull_request", ""),
        # Only a pull request is classed.
        ("push", None),
        ("workflow_dispatch", None),
    ],
)
def test_the_action_asks_for_every_job_when_it_cannot_compare(tmp_path, event, base):
    before, after = {"SUPPORT.md": "a"}, {"SUPPORT.md": "b"}
    answers, _ = _changes_action(tmp_path, before, after, event=event, base=base)
    assert answers == EVERY


@pytest.mark.parametrize(
    ("after", "pushed_over", "expected"),
    [
        # A push runs every job, the Rust jobs included; the console's only
        # when it changes the console or that job's workflow.
        ({"SUPPORT.md": "b"}, "base", NATIVE_RUST),
        ({"SUPPORT.md": "a", "core/mlir/New.cpp": "b"}, "base", NATIVE_RUST),
        ({"SUPPORT.md": "a", "pulse-lab/console/src/App.tsx": "b"}, "base", EVERY),
        ({"SUPPORT.md": "a", ".github/workflows/pulse-lab-console.yml": "b"}, "base", EVERY),
        ({"SUPPORT.md": "a", "pulse-lab/web/visual.js": "b"}, "base", NATIVE_RUST),
        # A tip it cannot compare with (a new branch, a force push): every job.
        ({"SUPPORT.md": "b"}, "0" * 40, EVERY),
        ({"SUPPORT.md": "b"}, "", EVERY),
    ],
)
def test_a_push_runs_the_console_job_only_for_a_change_it_checks(
    tmp_path, after, pushed_over, expected
):
    before = {"SUPPORT.md": "a"}
    answers, _ = _changes_action(tmp_path, before, after, event="push", pushed_over=pushed_over)
    assert answers == expected


def test_the_sanitizer_job_to_require_fails_on_each_of_its_steps():
    """Nothing in the address+undefined row is allowed to fail: only the
    thread row may, and the job keeps the name that is required."""
    job = _job_text("sanitizers.yml", "sanitizers")
    assert "    name: sanitizers (${{ matrix.name }})\n" in job
    assert "- { name: address+undefined," in job
    assert re.findall(r"continue-on-error: (.*)", job) == [
        "${{ matrix.sanitizers == 'thread' }}",
        "true",
    ]
    # The step that may fail is the first checkout, stopped after 3 minutes;
    # the checkout again after it may not.
    assert "      - id: checkout\n" in job
    assert "        timeout-minutes: 3\n        continue-on-error: true\n" in job
    assert "timeout " not in job
    for step in ("check-pulse-runtime", "check-pulse-mlir", "Python binding smoke check"):
        assert step in job


def test_the_sanitizer_smoke_check_names_tests_that_exist():
    job = _job_text("sanitizers.yml", "sanitizers")
    named = re.findall(r"(tests/[\w/]+\.py)::(\w+)", job)
    assert {path for path, _ in named} == {
        "tests/test_native_bindings.py",
        "tests/test_load.py",
        "tests/test_import.py",
    }
    assert 3 <= len(named) <= 8, "a smoke check, not the suite"
    for path, test in named:
        assert f"\ndef {test}(" in (_ROOT / path).read_text(encoding="utf-8"), (path, test)
    # A whole file or directory would not be a smoke check.
    code = "\n".join(line for line in job.splitlines() if not line.lstrip().startswith("#"))
    assert len(re.findall(r"(?<![\w/])tests\b", code)) == len(named)


def test_the_python_sweep_under_the_sanitizers_is_advisory():
    """It cannot fail the run or the required job, says so in its name, and
    leaves pull requests alone."""
    jobs = _jobs("sanitizers.yml")
    assert set(jobs) == {"changes", "sanitizers", "python-sweep-build", "python-sweep"}
    assert jobs["sanitizers"][0] == "changes"
    needs, condition = jobs["python-sweep-build"]
    assert needs == "changes"
    assert "github.event_name != 'pull_request'" in condition
    build = _job_text("sanitizers.yml", "python-sweep-build")
    assert "    name: sanitizers (python sweep build, advisory)\n" in build
    assert "\n    continue-on-error: true\n" in build
    assert "steps.upload.outputs.artifact-id" in build

    needs, condition = jobs["python-sweep"]
    assert needs == "python-sweep-build"
    assert "needs.python-sweep-build.outputs.artifact != ''" in condition
    sweep = _job_text("sanitizers.yml", "python-sweep")
    assert "    name: sanitizers (python sweep ${{ matrix.shard }}, advisory)\n" in sweep
    assert "\n    continue-on-error: true\n" in sweep
    assert "shard: [1/8, 2/8, 3/8, 4/8, 5/8, 6/8, 7/8, 8/8]" in sweep
    assert '--shard="$SHARD"' in sweep
    assert '-m "not gpu and not slow"' in sweep
    assert 'PATH="$PWD/.venv/bin:$PWD/build/san/bin:$PATH"' in sweep


def test_the_nightly_hash_seeds_are_drawn_each_run_logged_and_counted():
    """Two seeds are drawn in the run, not written in the workflow; each has
    a job of its own that runs the suite under it and names it; and the
    nightly issue waits for both and gives the seeds."""
    text = (_WORKFLOWS / "property-nightly.yml").read_text(encoding="utf-8")
    jobs = _jobs("property-nightly.yml")
    # Every job but the report-only coverage counts toward the issue.
    waited = set(re.findall(r"[\w-]+", jobs["nightly-issue"][0]))
    assert waited == set(jobs) - {"nightly-issue", "coverage", "coverage-report"}
    assert {"seeds", "hash-seeds"} <= waited
    assert jobs["hash-seeds"][0] == "seeds" and jobs["seeds"][0] == ""

    def job(name):
        return re.split(r"\n\n  (?=[#A-Za-z])", text[text.index(f"\n  {name}:\n") + 1 :])[0]

    draw = job("seeds")
    assert "shuf -i 1-4294967295 -n 2" in draw
    assert 'echo "first=${seeds[0]}"' in draw and 'echo "second=${seeds[1]}"' in draw
    assert "::notice title=PYTHONHASHSEED::" in draw and "$GITHUB_STEP_SUMMARY" in draw
    assert not re.search(r"PYTHONHASHSEED[=:] *\d", text), "a seed written in the workflow"
    suite = job("hash-seeds")
    for output in ("first", "second"):
        assert f"          - ${{{{ needs.seeds.outputs.{output} }}}}\n" in suite
    assert suite.split("\n    needs:")[0].endswith("PYTHONHASHSEED=${{ matrix.seed }})")
    assert "          PYTHONHASHSEED: ${{ matrix.seed }}\n" in suite
    assert 'if [ -z "$PYTHONHASHSEED" ]; then' in suite
    assert 'pytest tests -q -m "not gpu" -p no:cacheprovider' in suite
    assert "continue-on-error" not in draw + suite
    assert "fail-fast: false" in suite and re.search(r"(?m)^    timeout-minutes: \d+$", suite)
    # The test legs no longer run the suite a second and third time.
    assert "hash-seeds: true" not in text and "for seed in" not in text
    issue = job("nightly-issue")
    for name in ("first", "second"):
        assert f"{name.upper()}_SEED: ${{{{ needs.seeds.outputs.{name} }}}}\n" in issue
    assert "were given the hash seeds $FIRST_SEED and $SECOND_SEED" in issue
    assert issue.count('"$seeds" \\\n') == 1


def _module():
    spec = importlib.util.spec_from_file_location("ci_changes", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_test_reads_a_file_that_runs_lint_alone():
    """A file of META runs no test, so no test may read one."""
    names = [name.rstrip("/") for name in _module().META if not name.startswith(".github/")]
    names.remove(".gitignore")
    patterns = {name: re.compile(rf"[\"'/]{re.escape(name)}[\"']") for name in names}
    readers = set()
    for path in (_ROOT / "tests").rglob("*.py"):
        if path.name == "test_ci_changes.py":
            continue
        source = path.read_text(encoding="utf-8")
        readers.update(
            (path.name, name) for name, pattern in patterns.items() if pattern.search(source)
        )
    assert not readers


def test_the_pages_job_runs_every_test_that_reads_a_file_of_the_docs_class():
    """test-docs runs alone for a change of the docs class: each test file
    that names one of those files is in its list, or docs.yml runs it."""
    ci = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    listed = set(
        re.findall(r"tests/[\w/]+\.py", ci[ci.index("  test-docs:") : ci.index("  ci-ok:")])
    )
    listed |= set(
        re.findall(r"tests/[\w/]+\.py", (_WORKFLOWS / "docs.yml").read_text(encoding="utf-8"))
    )
    names = [name for name in _module().DOCS if name != "docs/"]
    pattern = "|".join(re.escape(name.rstrip("/")) for name in names)
    reads = re.compile(rf"[\"'/]({pattern})[\"'/]|\"docs\"|'docs'|/ \"docs\"|docs/[\w/]+\.rst")
    missing = {
        path.relative_to(_ROOT).as_posix()
        for path in (_ROOT / "tests").glob("*.py")
        if reads.search(path.read_text(encoding="utf-8"))
    } - listed
    assert not missing


def test_the_action_compares_a_pull_request_with_its_base_without_following_renames():
    action = (_ROOT / ".github/actions/changes/action.yml").read_text(encoding="utf-8")
    assert '"$EVENT" != pull_request && "$EVENT" != merge_group ]] ||' in action
    assert "git diff --name-only --no-renames" in action
    assert action.count("ci-changes.py --all") == 1


def test_the_summary_has_the_required_name_only_where_it_is_the_whole_run():
    ci = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    job = ci[ci.index("  ci-ok:\n") :]
    review = "(github.event_name == 'pull_request' || github.event_name == 'merge_group')"
    assert f"{review} || github.ref == 'refs/heads/main'" in job
    assert "!inputs.perf_baseline && 'ci-ok' ||" in job
    assert _summary(_results(())).returncode != 0


# The perf gate's baseline from main's CI (tools/perf-gate-main-baseline.py):
# only a push to main of this repository whose perf gate passed, read as
# data; the committed baseline otherwise.
_MAIN_BASELINE = _ROOT / "tools" / "perf-gate-main-baseline.py"
_REPO = "NVIDIA/cudaq-pulse"


def _main_baseline():
    spec = importlib.util.spec_from_file_location("perf_gate_main_baseline", _MAIN_BASELINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(run_id, **overrides):
    run = {
        "id": run_id,
        "event": "push",
        "head_branch": "main",
        "status": "completed",
        "conclusion": "cancelled",
        "path": ".github/workflows/ci.yml",
        "head_sha": f"{run_id:040d}",
        "repository": {"full_name": _REPO},
        "head_repository": {"full_name": _REPO},
    }
    run.update(overrides)
    return run


# Every run that is not a completed push to main of this repository, newest
# first, ahead of the one run that is.
_NOT_MAIN = [
    _run(9, event="pull_request"),
    _run(8, event="pull_request", head_repository={"full_name": "someone/cudaq-pulse"}),
    _run(7, head_repository={"full_name": "someone/cudaq-pulse"}),
    _run(6, head_branch="pull-request/12"),
    _run(5, event="workflow_dispatch"),
    _run(4, status="in_progress"),
    _run(3, path=".github/workflows/wheels.yml"),
    _run(2, repository={"full_name": "someone/cudaq-pulse"}),
    _run(11, head_repository=None),
]


def test_the_main_baseline_reads_only_completed_pushes_to_main_of_this_repository():
    tool = _main_baseline()
    runs = [*_NOT_MAIN, _run(1), _run(42)]
    assert tool.main_push_runs(runs, _REPO, current=42) == [1]
    assert tool.main_push_runs(runs, "someone/cudaq-pulse", current=0) == []
    # The perf gate job of the run's latest attempt, not the run, passed.
    assert tool.gate_passed([{"name": "lint", "conclusion": "failure"},
                             {"name": "perf gate (instructions and sizes)",
                              "conclusion": "success"}])  # fmt: skip
    assert not tool.gate_passed([{"name": "perf gate (x)", "conclusion": "failure"}])
    assert not tool.gate_passed([{"name": "perf gate base (x)", "conclusion": "success"}])
    assert not tool.gate_passed([])
    good = {"id": 5, "name": "perf-gate-baseline", "expired": False, "workflow_run": {"id": 1}}
    assert tool.artifact_id([good], 1) == 5
    assert tool.artifact_id([{**good, "expired": True}], 1) is None
    assert tool.artifact_id([{**good, "workflow_run": {"id": 2}}], 1) is None
    assert tool.artifact_id([{**good, "name": "perf-gate-base-1"}], 1) is None
    # Two in one run (a re-run's): the newer.
    assert tool.artifact_id([good, {**good, "id": 6}], 1) == 6


def _zip(files):
    import zipfile

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return out.getvalue()


def _measured_on(of, committed, **source):
    return {
        **committed,
        "source": {
            "repository": _REPO,
            "run": of["id"],
            "attempt": 1,
            "event": "push",
            "ref": "refs/heads/main",
            "commit": of["head_sha"],
            "processes": 11,
            **source,
        },
    }


def test_the_artifact_is_data_checked_against_the_run_it_came_from():
    tool = _main_baseline()
    committed = json.loads((_ROOT / tool.COMMITTED).read_text())
    run = _run(1)
    baseline = _measured_on(run, committed)
    assert tool.read_baseline(_zip({"perf_gate.json": json.dumps(baseline)})) == baseline
    # Anything but one perf_gate.json of a JSON object is not read.
    for files in (
        {"perf_gate.json": "{}", "run.sh": "echo"},
        {"../perf_gate.json": "{}"},
        {"perf_gate.json": "[1]"},
        {"perf_gate.json": "not json"},
    ):
        assert tool.read_baseline(_zip(files)) is None, files
    assert tool.read_baseline(b"not a zip") is None
    assert tool.why_not(baseline, run, _REPO, committed) is None
    for key, value in (
        ("event", "pull_request"),
        ("ref", "refs/heads/pull-request/12"),
        ("repository", "someone/cudaq-pulse"),
        ("run", 2),
        ("commit", "f" * 40),
    ):
        why = tool.why_not(_measured_on(run, committed, **{key: value}), run, _REPO, committed)
        assert why and why.startswith(f"its source.{key} is "), (key, why)
    other = {**baseline, "environment": {**committed["environment"], "valgrind": "x"}}
    assert "environment differs" in tool.why_not(other, run, _REPO, committed)
    assert "bootstrap" in tool.why_not({**baseline, "bootstrap": True}, run, _REPO, committed)


def _api(runs, committed, gates=None, artifacts=None, fail=False):
    """A stand-in for the REST API over *runs*; every path asked is logged."""
    asked = []

    def api(path):
        asked.append(path)
        if fail:
            raise subprocess.CalledProcessError(1, ["gh", "api", path])
        assert path.startswith(f"repos/{_REPO}/actions/")
        if path.startswith(f"repos/{_REPO}/actions/workflows/ci.yml/runs?"):
            assert "branch=main" in path and "event=push" in path
            return json.dumps({"workflow_runs": runs}).encode()
        run_id = int(re.search(r"/(?:runs|artifacts)/(\d+)", path).group(1))
        if path.endswith("/jobs?per_page=100"):
            passed = (gates or {}).get(run_id, "success")
            return json.dumps({"jobs": [{"name": "perf gate (i)", "conclusion": passed}]}).encode()
        if "/artifacts?name=perf-gate-baseline" in path:
            listed = [] if run_id in (artifacts or ()) else [
                {"id": 1000 + run_id, "name": "perf-gate-baseline", "expired": False,
                 "workflow_run": {"id": run_id}}
            ]  # fmt: skip
            return json.dumps({"artifacts": listed}).encode()
        if path.endswith("/zip"):
            run = next(r for r in runs if r["id"] == run_id - 1000)
            return _zip({"perf_gate.json": json.dumps(_measured_on(run, committed))})
        raise AssertionError(path)

    api.asked = asked
    return api


def test_the_gate_takes_main_s_newest_passing_measurement(tmp_path, monkeypatch, capsys):
    tool = _main_baseline()
    committed = json.loads((_ROOT / tool.COMMITTED).read_text())
    monkeypatch.setenv("GITHUB_REPOSITORY", _REPO)
    monkeypatch.setenv("GITHUB_RUN_ID", "99")
    # Newest first: runs that are not main's pushes, main's push 30 whose
    # gate failed, 21 without its artifact, then 20, which is taken.
    newer = committed["source"]["run"] + 1
    runs = [*_NOT_MAIN, _run(newer + 30), _run(newer + 21), _run(newer + 20), _run(newer + 10)]
    api = _api(runs, committed, gates={newer + 30: "failure"}, artifacts={newer + 21})
    out = tmp_path / "main" / "perf_gate.json"
    assert tool.main([str(out)], api, after=lambda commit: True) == 0
    taken = json.loads(out.read_text())
    assert taken["source"]["run"] == newer + 20 and taken["cases"] == committed["cases"]
    assert f"main's CI measurement of run {newer + 20}" in capsys.readouterr().out
    # Not one request concerned a run that is not a push to main here, and
    # only the taken run's artifact was downloaded.
    for run in _NOT_MAIN:
        assert not any(f"/runs/{run['id']}/" in path for path in api.asked)
    assert [path for path in api.asked if path.endswith("/zip")] == [
        f"repos/{_REPO}/actions/artifacts/{1000 + newer + 20}/zip"
    ]


@pytest.mark.parametrize("case", ["api fails", "none passed", "committed is newer"])
def test_the_gate_falls_back_to_the_committed_baseline(tmp_path, monkeypatch, capsys, case):
    tool = _main_baseline()
    committed = json.loads((_ROOT / tool.COMMITTED).read_text())
    monkeypatch.setenv("GITHUB_REPOSITORY", _REPO)
    # Whatever its run id: the run's commit predates the committed baseline.
    run = _run(committed["source"]["run"] + 1)
    api = _api(
        [*_NOT_MAIN, run],
        committed,
        gates={run["id"]: "failure" if case == "none passed" else "success"},
        fail=case == "api fails",
    )
    out = tmp_path / "perf_gate.json"
    after = lambda commit: case != "committed is newer"  # noqa: E731
    assert tool.main([str(out)], api, after=after) == 0
    assert not out.exists()
    log = capsys.readouterr().out
    assert "benchmarks/baselines/perf_gate.json" in log
    # A failure to read the API is a warning on the run's page.
    assert ("::warning title=Perf gate::main's runs could not be read" in log) == (
        case == "api fails"
    )
    if case == "committed is newer":
        assert "predates the last change of benchmarks/baselines/perf_gate.json" in log
        # Its artifact was never downloaded.
        assert not any(path.endswith("/zip") for path in api.asked)


def _git(root, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_stale_main_measurement_never_beats_a_newly_committed_baseline(tmp_path):
    """R1 takes a baseline on a pull request's branch; R2 measures main
    before it merges; the merge's own run R3 is cancelled; R4, the next
    run, must not take R2's measurement over the committed baseline, though
    R2's run id is higher than R1's."""
    tool = _main_baseline()
    root = tmp_path / "repo"
    (root / "benchmarks" / "baselines").mkdir(parents=True)
    baseline = root / tool.COMMITTED
    _git(root, "init", "-q", "-b", "main")
    baseline.write_text('{"run": 0}\n')
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "an old baseline")
    _git(root, "checkout", "-qb", "change")
    (root / "code.py").write_text("x = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "a change that moves a count")
    baseline.write_text('{"run": 1}\n')  # R1, the branch's perf_baseline run
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "its baseline")
    _git(root, "checkout", "-q", "main")
    (root / "other.py").write_text("y = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "another merge")
    r2 = _git(root, "rev-parse", "HEAD")  # R2 measured this
    _git(root, "merge", "-q", "--no-ff", "-m", "merge the change", "change")
    merged = _git(root, "rev-parse", "HEAD")  # R3, cancelled
    (root / "later.py").write_text("z = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "a later merge")
    # R4 runs here: R2 predates the committed baseline; the merge and
    # later commits do not.
    assert not tool.measured_after(r2, root)
    assert tool.measured_after(merged, root)
    assert tool.measured_after(_git(root, "rev-parse", "HEAD"), root)
    # A commit git does not have is not taken.
    assert not tool.measured_after("f" * 40, root)
    # The change itself changes the committed baseline: its own is taken.
    assert tool.changes_committed(r2, root)
    assert not tool.changes_committed(merged, root)
    assert not tool.changes_committed(None, root) and not tool.changes_committed("", root)
    # A base git cannot compare with: the committed baseline, to be safe.
    assert tool.changes_committed("f" * 40, root)


def test_a_run_s_newest_artifact_is_taken_and_an_oversized_one_never_read():
    tool = _main_baseline()
    art = {"name": "perf-gate-baseline", "expired": False, "workflow_run": {"id": 1}}
    older = {**art, "id": 5, "created_at": "2026-12-17T01:00:00Z"}
    newer = {**art, "id": 6, "created_at": "2026-12-17T02:00:00Z"}
    assert tool.artifact_id([newer, older], 1) == 6
    assert tool.artifact_id([older, newer], 1) == 6
    big = {**newer, "size_in_bytes": tool.MAX_BYTES + 1}
    assert tool.artifact_id([big], 1) is None
    assert tool.artifact_id([big, older], 1) == 5
    # A zip whose file says it is larger than the limit is not read.
    import zipfile

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("perf_gate.json", " " * (tool.MAX_BYTES + 1))
    assert tool.read_baseline(out.getvalue()) is None
    # A corrupt deflate stream is not read, and raises nothing.
    good = io.BytesIO()
    with zipfile.ZipFile(good, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("perf_gate.json", json.dumps({"cases": {}}) * 50)
    data = bytearray(good.getvalue())
    start = data.index(b"perf_gate.json") + len(b"perf_gate.json")
    for i in range(start, start + 40):
        data[i] ^= 0xFF
    assert tool.read_baseline(bytes(data)) is None


def test_the_perf_gate_step_reads_main_s_baseline_only_as_data():
    text = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    job = text[text.index("\n  perf-gate:\n") : text.index("\n  perf-gate-base:\n")]
    # Read-only: the token reads the repository and its runs, nothing else.
    assert "    permissions:\n      contents: read\n      actions: read\n" in job
    step = job[job.index("- name: Perf gate\n") :]
    script = step[step.index("run: |") : step.index("\n\n")]
    # No expression is expanded into the script; inputs come as variables.
    assert "${{" not in script
    calls = [line.strip() for line in script.splitlines() if "perf-gate-main-baseline" in line]
    assert calls == [
        'python3 tools/perf-gate-main-baseline.py perf-gate/main/perf_gate.json "$base"'
    ]
    # Taken only where the run does not take a baseline.
    lines = [line.strip() for line in script.splitlines()]
    assert lines[lines.index(calls[0]) - 2 : lines.index(calls[0])] == ["strict=", "else"]
    source = _MAIN_BASELINE.read_text()
    # gh with fixed arguments, never a shell; the zip is read in memory.
    assert "shell=True" not in source and ".extract" not in source and "exec(" not in source
    assert 'subprocess.run(["gh", "api", path]' in source


def test_every_gated_run_holds_the_cases_to_the_committed_anchor():
    text = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    job = text[text.index("\n  perf-gate:\n") : text.index("\n  perf-gate-base:\n")]
    step = job[job.index("- name: Perf gate\n") :]
    script = step[step.index("run: |") : step.index("\n\n")]
    lines = [line.strip() for line in script.splitlines()]
    at = lines.index('if [ "$PERF_BASELINE" = true ]; then')
    # Pull requests and pushes alike: only a perf_baseline run, which
    # writes the baseline, goes without it.
    assert lines[at - 1 : at + 3] == ["anchor=", lines[at], "strict=", "else"]
    assert lines[at + 5 : at + 7] == ["anchor=benchmarks/baselines/perf_gate.json", "fi"]
    # Set nowhere else, and passed to the gate only when set.
    assert [line for line in lines if line.startswith("anchor=")] == [
        "anchor=",
        "anchor=benchmarks/baselines/perf_gate.json",
    ]
    assert script.count("--anchor") == 1 and '${anchor:+--anchor "$anchor"}' in script


def _provenance_script():
    """The run block of ci.yml's staging provenance step, unindented."""
    text = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    step = text[text.index("- name: Verify Rust staging commit provenance") :]
    body = step[step.index("run: |\n") + len("run: |\n") : step.index("\n      - id: kind")]
    return textwrap.dedent(body)


@pytest.mark.parametrize("second_parent, passes", [("main", True), ("other", False)])
def test_staging_provenance_takes_a_merge_of_main_alone(tmp_path, second_parent, passes):
    """A pull request into staging may merge main (a second parent on
    origin/main) and nothing else; the author check still holds for the
    branch's own commits."""
    if not shutil.which("git") or not shutil.which("bash"):
        pytest.skip("needs git and bash")
    staging = ("Staging Author", "staging@example.com")
    other = ("Someone Else", "someone@example.com")

    def git(*args, who=staging):
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": who[0],
            "GIT_AUTHOR_EMAIL": who[1],
            "GIT_COMMITTER_NAME": who[0],
            "GIT_COMMITTER_EMAIL": who[1],
        }
        return subprocess.run(
            ["git", "-c", "init.defaultBranch=main", *args],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(name, who=staging):
        (tmp_path / name).write_text(name, encoding="utf-8")
        git("add", name)
        git("commit", "-q", "-m", f"{name}\n\nSigned-off-by: {who[0]} <{who[1]}>", who=who)

    git("init", "-q")
    commit("base")
    base = git("rev-parse", "HEAD")
    git("checkout", "-q", "-b", "side")
    commit("side", who=other)
    git("checkout", "-q", "main")
    commit("on-main", who=other)
    git("update-ref", "refs/remotes/origin/main", "main")
    git("checkout", "-q", "-b", "branch", base)
    commit("own")
    identity = f"{staging[0]} <{staging[1]}>"
    merged = "origin/main" if second_parent == "main" else "side"
    git("merge", "-q", "--no-ff", "-m", f"Merge\n\nSigned-off-by: {identity}", merged)
    commit("after")
    run = subprocess.run(
        ["bash", "-c", _provenance_script()],
        cwd=tmp_path,
        env={
            **os.environ,
            "BASE_SHA": base,
            "HEAD_SHA": git("rev-parse", "HEAD"),
            "STAGING_IDENTITY": identity,
        },
        capture_output=True,
        text=True,
    )
    assert (run.returncode == 0) == passes, run.stderr
    if not passes:
        assert "must have one parent" in run.stderr


def _rust_workflow():
    return (_WORKFLOWS / "rust.yml").read_text(encoding="utf-8")


def test_a_pull_request_runs_the_linux_rust_legs_in_parts():
    """A pull request and a merge queue's group run the Rust jobs on Linux
    alone, each platform in four parts side by side, each part held to 20
    minutes; a push to main, a manual run and the nightly run add macOS and
    the compile-scaling measurement."""
    rust = _job_text("ci.yml", "rust")
    review = "github.event_name != 'pull_request' && github.event_name != 'merge_group'"
    assert "    uses: ./.github/workflows/rust.yml\n" in rust
    assert f"      macos: ${{{{ {review} }}}}\n" in rust
    assert f"      scaling: ${{{{ {review} }}}}\n" in rust
    workflow = _rust_workflow()
    assert "  workflow_call:\n" in workflow
    assert (
        "${{ fromJSON(inputs.macos\n"
        '          && \'["linux-x86_64", "linux-aarch64", "macos-aarch64"]\'\n'
        '          || \'["linux-x86_64", "linux-aarch64"]\') }}'
    ) in workflow
    assert "        part: [checks, tests, snippets, doctests]\n" in workflow
    assert re.findall(r"(?m)^    timeout-minutes: (\d+)$", workflow) == ["20"]
    # macOS runs only where inputs.macos asks for it.
    assert workflow.count("macos-15") == 1
    assert "if: inputs.scaling && matrix.part == 'tests'" in workflow
    nightly = _job_text("property-nightly.yml", "rust")
    assert "uses: ./.github/workflows/rust.yml" in nightly and "macos: true" in nightly


def test_the_rust_instruction_counts_and_parity_report_skip_pull_requests():
    """Callgrind and the full parity report, which waits for it, run on a
    push to main, a manual run and the nightly run."""
    jobs = _jobs("ci.yml")
    review = "github.event_name != 'pull_request' && github.event_name != 'merge_group'"
    for job in ("perf-gate-rust", "full-parity"):
        assert review in jobs[job][1], job
        every = {"native": True, "python": True, "docs": True, "rust": True, "console": True}
        assert not _ok().plan(**every, pull_request=True)[job]
        assert _ok().plan(**every, pull_request=False)[job]
    assert "concurrency" not in _job_text("ci.yml", "perf-gate-rust")
    nightly = _job_text("property-nightly.yml", "perf-gate-rust")
    assert "uses: ./.github/workflows/rust-callgrind.yml" in nightly


def test_a_rust_part_links_the_c_api_only_when_it_needs_it():
    """The checks part builds no native code; the others build the C API,
    and only the tests part runs its tests and saves the compiler cache."""
    workflow = _rust_workflow()
    assert (
        "      - if: matrix.part != 'checks'\n        uses: ./.github/actions/mlir-toolchain\n"
        in workflow
    )
    build = workflow[workflow.index("- name: Build the C API\n") :]
    assert build.startswith("- name: Build the C API\n        if: matrix.part != 'checks'\n")
    assert (
        "      - if: matrix.part == 'tests'\n        uses: ./.github/actions/ccache\n"
        "        with:\n          step: save\n"
    ) in workflow
    assert "--base origin/main" in workflow
    assert "--check-layouts --baseline origin/main" in workflow
