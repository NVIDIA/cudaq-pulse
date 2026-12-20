# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The all-pairs and each-value selections that cut the tests marked
``pairwise`` and ``each_value`` (tests/_pairwise.py)."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests import _pairwise
from tests._pairwise import cover_pairs, cover_values, each_value, select

_ROOT = Path(__file__).resolve().parents[1]


def _pairs(rows):
    width = len(rows[0])
    return {
        (i, row[i], j, row[j]) for row in rows for i, j in itertools.combinations(range(width), 2)
    }


@pytest.mark.parametrize("sizes", [(2, 2, 2), (3, 3, 3), (2, 6, 3, 8), (5, 3, 25, 2, 3, 2)])
def test_the_picked_rows_hold_every_pair_and_every_value(sizes):
    rows = list(itertools.product(*(range(n) for n in sizes)))
    picked = [rows[index] for index in cover_pairs(rows)]
    assert _pairs(picked) == _pairs(rows)
    for factor, size in enumerate(sizes):
        assert {row[factor] for row in picked} == set(range(size))
    assert len(picked) < len(rows)


def test_the_same_rows_give_the_same_picks_in_order():
    rows = list(itertools.product("abc", "xyz", (1, 2, 3)))
    assert cover_pairs(rows) == cover_pairs(list(rows))
    assert cover_pairs(rows) == sorted(cover_pairs(rows))
    assert len(cover_pairs(rows)) == 10


def test_a_pair_no_row_makes_is_not_asked_for():
    rows = [row for row in itertools.product((0, 1), (0, 1), (0, 1, 2)) if not (row[0] and row[2])]
    picked = [rows[index] for index in cover_pairs(rows)]
    assert _pairs(picked) == _pairs(rows)


def test_seeds_are_kept():
    rows = list(itertools.product((0, 1), (0, 1), (0, 1)))
    assert {5, 6} <= set(cover_pairs(rows, seeds=[6, 5]))


def test_one_factor_keeps_every_value():
    assert cover_pairs([(0,), (1,), (2,)]) == [0, 1, 2]


def test_select_refuses_a_kept_case_that_is_not_a_case():
    with pytest.raises(ValueError, match="not among the cases"):
        select(["a", "b"], tuple, keep=["c"])


def test_select_keeps_the_cases_and_their_order():
    cases = [f"{a}{b}{c}" for a, b, c in itertools.product("ab", "xyz", "01")]
    kept = select(cases, tuple)
    assert kept == [case for case in cases if case in kept]
    assert _pairs([tuple(case) for case in kept]) == _pairs([tuple(case) for case in cases])


@pytest.mark.parametrize("sizes", [(1, 4), (3, 3), (2, 7), (14, 273), (3, 2, 5)])
def test_each_value_takes_as_many_rows_as_the_largest_factor_has_values(sizes):
    rows = list(itertools.product(*(range(n) for n in sizes)))
    picked = [rows[index] for index in cover_values(rows)]
    for factor, size in enumerate(sizes):
        assert {row[factor] for row in picked} == set(range(size))
    assert len(picked) == max(sizes)


def test_each_value_starts_from_its_seeds():
    rows = list(itertools.product("abc", "xy"))
    assert cover_values(rows, seeds=[5]) == [0, 2, 5]
    assert cover_values(rows, seeds=[1, 3]) == [1, 3, 4]


def test_each_value_keeps_its_kept_cases_beside_the_cover_in_order(monkeypatch):
    # The cut itself, whether or not this run gives --full-products.
    monkeypatch.setattr(_pairwise, "FULL", False)
    cases = [f"{a}{b}" for a, b in itertools.product("abcd", "xyz")]
    assert each_value(cases, tuple) == ["ax", "by", "cz", "dx"]
    assert each_value(cases, tuple, keep=["dz", "ay"]) == ["ax", "ay", "by", "cz", "dx", "dz"]
    with pytest.raises(ValueError, match="not among the cases"):
        each_value(cases, tuple, keep=["ew"])
    monkeypatch.setattr(_pairwise, "FULL", True)
    assert each_value(cases, tuple) == cases


# A project of its own, which marks its tests as this suite does.
_CONFTEST = """
from tests import _pairwise


def pytest_addoption(parser):
    _pairwise.add_options(parser)


def pytest_configure(config):
    config.addinivalue_line("markers", "pairwise: cut to all pairs")
    config.addinivalue_line("markers", "each_value: cut to each value")
    _pairwise.register(config)
"""
_TESTS = """
import pytest


@pytest.mark.pairwise(keep=["3-3-3"])
@pytest.mark.parametrize("a", [1, 2, 3])
@pytest.mark.parametrize("b", [1, 2, 3])
@pytest.mark.parametrize("c", [1, 2, 3])
def test_x(a, b, c):
    pass


@pytest.mark.each_value(keep=["y-3"])
@pytest.mark.parametrize("a", [1, 2, 3])
@pytest.mark.parametrize("b", ["x", "y"])
def test_two(a, b):
    pass


@pytest.mark.pairwise
@pytest.mark.parametrize("a", [None, None, 3])
@pytest.mark.parametrize("b", ["x", "y"])
@pytest.mark.parametrize("c", [0, 1])
def test_repeated(a, b, c):
    pass
"""


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("pairwise")
    (root / "conftest.py").write_text(_CONFTEST)
    (root / "test_cut.py").write_text(_TESTS)
    return root


def _collect(cwd, *args):
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")])
    )
    env.pop("PYTEST_ADDOPTS", None)
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "-q", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return run, [line for line in run.stdout.splitlines() if "::" in line]


def test_a_whole_product_is_cut_and_keeps_its_named_cases(project):
    run, ids = _collect(project, "test_cut.py::test_x")
    assert run.returncode == 0, run.stdout + run.stderr
    assert 9 <= len(ids) < 27
    assert "test_cut.py::test_x[3-3-3]" in ids
    run, ids = _collect(project, "--full-products", "test_cut.py::test_x")
    assert len(ids) == 27


def test_two_factors_are_cut_to_each_value_and_keep_their_kept_case(project):
    run, ids = _collect(project, "test_cut.py::test_two")
    assert run.returncode == 0, run.stdout + run.stderr
    assert ids == [
        "test_cut.py::test_two[x-1]",
        "test_cut.py::test_two[x-3]",
        "test_cut.py::test_two[y-2]",
        "test_cut.py::test_two[y-3]",
    ]
    _, ids = _collect(project, "--full-products", "test_cut.py::test_two")
    assert len(ids) == 6


def test_values_that_are_equal_are_still_values_of_their_own(project):
    _, ids = _collect(project, "test_cut.py::test_repeated")
    assert {i.rsplit("-", 1)[1] for i in ids} == {"None0]", "None1]", "3]"}


def test_cases_named_on_the_command_line_all_run(project):
    named = [f"test_cut.py::test_x[1-1-{c}]" for c in (1, 2, 3)] + ["test_cut.py::test_x[1-2-1]"]
    run, ids = _collect(project, *named)
    assert run.returncode == 0, run.stdout + run.stderr
    assert ids == named
    _, cut = _collect(project, "test_cut.py::test_x")
    dropped = next(i for i in named if i not in cut)
    _, ids = _collect(project, "test_cut.py::test_x", dropped)
    assert dropped in ids


def test_a_kept_id_that_names_no_case_is_refused(project, tmp_path):
    (tmp_path / "conftest.py").write_text(_CONFTEST)
    (tmp_path / "test_bad.py").write_text(_TESTS.replace('keep=["3-3-3"]', 'keep=["9-9-9"]'))
    for args in ((), ("--full-products",)):
        run, _ = _collect(tmp_path, *args, "test_bad.py")
        assert run.returncode != 0 and "names no case ['9-9-9']" in run.stdout + run.stderr


def test_a_cut_of_too_few_factors_is_refused(tmp_path):
    (tmp_path / "conftest.py").write_text(_CONFTEST)
    (tmp_path / "test_few.py").write_text(
        textwrap.dedent(
            """
            import pytest


            @pytest.mark.each_value
            @pytest.mark.parametrize("a", [1, 2])
            def test_x(a):
                pass
            """
        )
    )
    run, _ = _collect(tmp_path, "test_few.py")
    assert run.returncode != 0 and "each_value needs 2 factors" in run.stdout + run.stderr


def test_parameters_from_elsewhere_are_refused(tmp_path):
    (tmp_path / "conftest.py").write_text(_CONFTEST)
    (tmp_path / "test_fixture.py").write_text(
        textwrap.dedent(
            """
            import pytest


            @pytest.fixture(params=[1, 2])
            def extra(request):
                return request.param


            @pytest.mark.pairwise
            @pytest.mark.parametrize("a", [1, 2])
            @pytest.mark.parametrize("b", [1, 2])
            @pytest.mark.parametrize("c", [1, 2])
            def test_x(a, b, c, extra):
                pass
            """
        )
    )
    run, _ = _collect(tmp_path, "test_fixture.py")
    assert run.returncode != 0 and "['extra'] come from elsewhere" in run.stdout + run.stderr
