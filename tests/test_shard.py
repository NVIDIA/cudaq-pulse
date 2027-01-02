# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--shard I/N`` and ``--durations-log`` (tests/_shard.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
import zlib
from collections import Counter
from pathlib import Path

import pytest

from tests import _shard

_ROOT = Path(__file__).resolve().parents[1]


def _ids():
    """A suite's node ids: files of one test, sweeps, classes, odd params."""
    ids = [f"tests/test_one_{n}.py::test_it" for n in range(7)]
    ids += [f"tests/test_sweep.py::test_swept[{n}]" for n in range(500)]
    ids += [f"tests/kernel/test_k.py::TestK::test_case[a-{n}]" for n in range(37)]
    ids += ["tests/test_odd.py::test_x[a::b]", "tests/test_odd.py::test_x[]"]
    return ids


@pytest.mark.parametrize("count", [1, 2, 3, 8, 13, 600])
@pytest.mark.parametrize("recorded", ["none", "some", "all"])
def test_the_parts_are_disjoint_and_hold_every_test_once(count, recorded):
    ids = _ids()
    times = {
        "none": {},
        "some": {"tests/test_sweep.py::test_swept[3]": 40.0, "tests/test_one_2.py::test_it": 9.5},
        "all": {test: (zlib.crc32(test.encode()) % 97) / 10 for test in ids},
    }[recorded]
    parts = _shard.split(ids, count, times)
    assert len(parts) == len(ids)
    assert set(parts) <= set(range(count))
    chosen = [[t for t, p in zip(ids, parts, strict=True) if p == part] for part in range(count)]
    # Each test in exactly one part, and the parts together are the suite.
    assert sorted(t for part in chosen for t in part) == sorted(ids)
    assert sum(len(part) for part in chosen) == len(ids)
    # The same tests in another order give the same parts.
    again = _shard.split(ids[::-1], count, times)
    assert dict(zip(ids[::-1], again, strict=True)) == dict(zip(ids, parts, strict=True))


def test_nothing_recorded_gives_equal_counts_and_spreads_each_file():
    ids = _ids()
    parts = _shard.split(ids, 4, {})
    counts = Counter(parts)
    assert max(counts.values()) - min(counts.values()) <= 1
    sweep = Counter(p for t, p in zip(ids, parts, strict=True) if "test_sweep" in t)
    assert set(sweep) == {0, 1, 2, 3} and max(sweep.values()) - min(sweep.values()) <= 1


def test_the_parts_balance_the_recorded_time():
    ids = [f"tests/t.py::test[{n}]" for n in range(40)]
    times = {test: 1.0 for test in ids}
    times[ids[0]] = 30.0
    parts = _shard.split(ids, 2, times)
    load = Counter()
    for test, part in zip(ids, parts, strict=True):
        load[part] += times[test]
    # The long test's part takes the fewest others: 30 + 5 against 34.
    assert sorted(load.values()) == [34.0, 35.0]


def test_an_unrecorded_test_weighs_its_files_time_else_the_median_of_the_files():
    times = {"tests/a.py::slow": 40.0, "tests/a.py": 0.5, "tests/b.py": 0.25, "tests/c.py": 2}
    ids = ["tests/a.py::slow", "tests/a.py::new", "tests/b.py::x", "tests/d.py::new"]
    assert _shard.weights(ids, times) == [40.0, 0.5, 0.25, 0.5]
    assert _shard.weights(["tests/a.py::new"], {"tests/a.py::x": 3.0}) == [3.0]
    assert _shard.weights(["tests/a.py::new"], {}) == [1.0]


@pytest.mark.parametrize("count", [0, 1, 3, 4, 9, 50])
@pytest.mark.parametrize("workers", [1, 2, 4])
def test_the_runs_are_the_shares_the_scheduler_sends(count, workers):
    # pytest-xdist's work stealing: each idle worker in turn takes
    # len(pending) // (idle workers left).
    sizes, pending = [], count
    for left in range(workers, 0, -1):
        sizes.append(pending // left)
        pending -= sizes[-1]
    assert _shard.runs(count, workers) == sizes
    assert sum(sizes) == count


def test_the_slow_tests_head_the_runs_and_the_rest_keep_their_order():
    ids = [f"tests/t.py::test[{n}]" for n in range(20)]
    times = {test: 0.5 for test in ids}
    times |= {ids[7]: 300.0, ids[8]: 200.0, ids[9]: 150.0, ids[15]: 60.0, ids[16]: 12.0}
    order = _shard.order(ids, 3, times)
    assert sorted(order) == list(range(20))
    runs = [order[0:6], order[6:13], order[13:20]]
    assert [len(run) for run in runs] == _shard.runs(20, 3)
    # Longest first, each to the run with the least time so far.
    assert runs[0][:2] == [7, 0] and runs[1][:2] == [8, 16] and runs[2][:2] == [9, 15]
    rest = [i for run in runs for i in run if times[ids[i]] < _shard.SLOW]
    assert rest == sorted(rest)


@pytest.mark.parametrize("text", ["0/2", "3/2", "1", "a/b", "1/0", ""])
def test_a_shard_outside_one_to_n_is_a_usage_error(text):
    with pytest.raises(pytest.UsageError, match="--shard takes I/N"):
        _shard.parse(text)


def test_the_durations_file_maps_node_ids_to_seconds():
    recorded = _shard.load()
    assert all(key.startswith("tests/") and seconds >= 0 for key, seconds in recorded.items())


# In a small project of its own, through pytest and pytest-xdist.

_CONFTEST = """
from tests import _shard

def pytest_addoption(parser):
    _shard.add_options(parser)

def pytest_configure(config):
    _shard.register(config)
"""
_TESTS = """
import pytest

@pytest.mark.parametrize("case", range(23))
def test_swept(case):
    assert case != 17

def test_alone():
    pass
"""


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    for name in ("PYTEST_ADDOPTS", "FORCE_COLOR", "PY_COLORS"):
        env.pop(name, None)
    env["NO_COLOR"] = "1"
    return env


def _pytest(project, *args):
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *args],
        cwd=project,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["one process", "xdist"])
def test_the_shards_of_a_run_hold_its_tests_once_and_log_each(tmp_path, workers):
    (tmp_path / "conftest.py").write_text(textwrap.dedent(_CONFTEST).lstrip())
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_some.py").write_text(textwrap.dedent(_TESTS).lstrip())
    ran = []
    for index in (1, 2, 3):
        log = tmp_path / f"durations-{index}.tsv"
        run = _pytest(tmp_path, f"--shard={index}/3", f"--durations-log={log}", *workers)
        assert run.returncode in (0, 1), run.stdout + run.stderr
        rows = [line.split("\t") for line in log.read_text().splitlines()]
        assert all(len(row) == 4 and float(row[2]) >= 0 for row in rows)
        ran += [row[0] for row in rows]
        failed = [row[0] for row in rows if row[1] == "failed"]
        # A failure is named as it happens and in the log.
        for test in failed:
            assert f"FAILED {test} (call: E       assert 17 != 17)" in run.stdout
        assert [row[3] for row in rows if row[1] == "failed"] == [
            "call: E       assert 17 != 17"
        ] * len(failed)
        if "test_some.py::test_swept[17]" in [row[0] for row in rows]:
            assert failed == ["test_some.py::test_swept[17]"] and run.returncode == 1
        else:
            assert failed == [] and run.returncode == 0
    expected = [f"test_some.py::test_swept[{n}]" for n in range(23)] + ["test_some.py::test_alone"]
    assert sorted(ran) == sorted(expected)


def test_the_second_run_of_a_shard_runs_all_its_failed_tests(tmp_path):
    """tests/_run.py runs a shard's failed tests again with --last-failed and
    the same --shard: each must run again, none moved to another part."""
    (tmp_path / "conftest.py").write_text(textwrap.dedent(_CONFTEST).lstrip())
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_some.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.parametrize('case', range(24))\n"
        "def test_swept(case):\n"
        "    assert case % 4 == 0\n"
    )
    failed_anywhere = []
    for index in (1, 2, 3):
        # Each CI job has a cache of its own.
        cache = tmp_path / f".cache-{index}"
        log = tmp_path / f"durations-{index}.tsv"
        run = subprocess.run(
            [
                sys.executable,
                str(_ROOT / "tests" / "_run.py"),
                "-q",
                "-o",
                f"cache_dir={cache}",
                f"--shard={index}/3",
                f"--durations-log={log}",
            ],
            cwd=tmp_path,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert run.returncode == 1, run.stdout + run.stderr
        rows = [line.split("\t") for line in log.read_text().splitlines()]
        # The first run logs its 8 tests (equal weights, 24 tests, 3 parts),
        # 2 or more of them failing: split again, they would not all stay.
        first, second = rows[:8], rows[8:]
        failed = sorted(row[0] for row in first if row[1] == "failed")
        again = sorted(row[0] for row in second)
        assert len(failed) >= 2 and again == failed, run.stdout
        failed_anywhere += failed
    assert sorted(failed_anywhere) == sorted(
        f"test_some.py::test_swept[{n}]" for n in range(24) if n % 4
    )


@pytest.mark.parametrize("above", [0, 1e9])
def test_a_selection_that_weighs_too_much_runs_none_and_says_so(tmp_path, above):
    """--split-above: a selection that weighs SECONDS or more runs nothing,
    exits with status 0 and appends split=true to --split-output; a lighter
    one runs whole, as without the option, and writes nothing."""
    (tmp_path / "conftest.py").write_text(textwrap.dedent(_CONFTEST).lstrip())
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_some.py").write_text(textwrap.dedent(_TESTS).lstrip())
    out = tmp_path / "output"
    out.write_text("before=1\n")
    log = tmp_path / "durations.tsv"
    run = _pytest(
        tmp_path,
        "--shard=1/1",
        f"--durations-log={log}",
        f"--split-above={above}",
        f"--split-output={out}",
        "-k",
        "not 17",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    if above == 0:
        assert out.read_text() == "before=1\nsplit=true\n"
        assert "the 23 selected tests weigh" in run.stdout
        assert "they run in parts, in the test job" in run.stdout
        assert log.read_text() == ""
    else:
        assert out.read_text() == "before=1\n"
        assert len(log.read_text().splitlines()) == 23


def test_split_above_needs_an_output_and_seconds(tmp_path):
    (tmp_path / "conftest.py").write_text(textwrap.dedent(_CONFTEST).lstrip())
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_some.py").write_text(textwrap.dedent(_TESTS).lstrip())
    for args in (["--split-above=10"], ["--split-above=-1", f"--split-output={tmp_path / 'o'}"]):
        run = _pytest(tmp_path, *args)
        assert run.returncode == 4, run.stdout + run.stderr
        assert "--split-above takes seconds >= 0 and needs --split-output" in run.stderr


_CI = _ROOT / ".github" / "workflows" / "ci.yml"
_TOOL = _ROOT / "tools" / "ci" / "test-durations.py"
# A wheel's copy of the tests (tests/_sources.py) has neither.
_SOURCE_TREE = pytest.mark.skipif(
    not (_CI.exists() and _TOOL.exists()), reason="needs the source tree's .github/ and tools/"
)


def _ci_job(name):
    text = _CI.read_text(encoding="utf-8")
    start = text.index(f"\n  {name}:\n") + 1
    end = re.search(r"(?m)^  [A-Za-z][\w-]*:\n", text[start + 1 :])
    return text[start : start + 1 + end.start()]


@_SOURCE_TREE
@pytest.mark.parametrize(
    ("job", "build", "first"),
    [
        ("test", "build", 0),
        ("test-macos", "build-macos", 0),
        ("test-free-threaded", "build-free-threaded", 1),
    ],
)
def test_ci_gives_each_shard_its_part_of_one_shard_count(job, build, first):
    """The parts of a run are 1 to SHARDS, and pytest gets SHARDS; part 0 of
    the test job is the leg's checks. A pull request runs a test job only
    when its build job left the tests to it (--split-above), in fewer parts,
    and never on macOS."""
    text = _ci_job(job)
    shards = re.search(r"\n        shard: (.*)\n", text).group(1)
    count = re.search(r"\n      SHARDS: (.*)\n", text).group(1)
    review = "(github.event_name == 'pull_request' || github.event_name == 'merge_group')"
    if count.isdigit():
        pairs = [(int(count), json.loads(shards))]
    else:
        lists = re.fullmatch(r"\$\{\{ fromJSON\((.*) && '(.*)' \|\| '(.*)'\) \}\}", shards)
        counts = re.fullmatch(r"\$\{\{ (.*) && (\d+) \|\| (\d+) \}\}", count)
        assert lists.group(1) == counts.group(1) == review
        pairs = [(int(counts.group(n)), json.loads(lists.group(n))) for n in (2, 3)]
    for parts, listed in pairs:
        assert listed == list(range(first, parts + 1))
    head = text.split("\n    needs:")[0]
    assert "github.event_name != 'pull_request' && github.event_name != 'merge_group'" in head
    if job == "test-macos":
        assert "outputs.split" not in head
    else:
        assert f"|| needs.{build}.outputs.split == 'true')" in head
    assert re.search(r"\n      PART: .*\btests\b", text)
    # The test job runs its build job's steps.
    built = _ci_job(build)
    anchor = re.search(r"\n    steps: &([\w-]+)\n", built)
    steps = built if anchor else _ci_job("build")
    name = anchor.group(1) if anchor else "leg-steps"
    assert f"\n    steps: *{name}\n" in text
    # macOS has no pull request part: a pull request runs no macOS job.
    part = (
        "${{ (github.event_name == 'pull_request' || "
        "github.event_name == 'merge_group') && 'all' || 'build' }}"
    )
    if job == "test-macos":
        part = "build"
    assert f"\n      PART: {part}\n" in built
    assert "env.PART == 'tests' && format('{0}/{1}', matrix.shard, env.SHARDS) || '1/1'" in steps
    assert '--shard="$SHARD" --durations-log="$RUNNER_TEMP/durations.tsv"' in steps


def _durations_tool():
    spec = importlib.util.spec_from_file_location("test_durations", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@_SOURCE_TREE
def test_the_tool_keeps_slow_tests_by_id_and_the_rest_by_file(tmp_path):
    tool = _durations_tool()
    first, second = tmp_path / "a" / "durations.tsv", tmp_path / "b" / "durations.tsv"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text("tests/a.py::slow\tpassed\t4.0\t\ntests/a.py::x\tpassed\t0.1\t\n")
    second.write_text(
        "tests/a.py::slow\tpassed\t6.0\t\n"
        "tests/a.py::y\tfailed\t0.3\tcall: E boom\n"
        "tests/a.py::slow\tfailed\t1.0\tcall: E late\n"
        "tests/a.py::slow\tpassed\t1.0\t\n"
    )
    times, failed = tool.read([first, second])
    assert times == {"tests/a.py::slow": 6.0, "tests/a.py::x": 0.1, "tests/a.py::y": 0.3}
    assert failed == [
        "tests/a.py::y  (b, failed) call: E boom",
        "tests/a.py::slow  (b, passed when run again) call: E late",
    ]
    assert tool.compact(times, 1.0) == {"tests/a.py": 0.2, "tests/a.py::slow": 6.0}
    out = tmp_path / "durations.json"
    assert tool.main([str(first), str(second), "--output", str(out)]) == 0
    recorded = json.loads(out.read_text())
    assert _shard.weights(["tests/a.py::slow", "tests/a.py::new"], recorded) == [6.0, 0.2]
