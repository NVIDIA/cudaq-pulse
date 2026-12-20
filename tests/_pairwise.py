# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""All-pairs selection of a test's parameter combinations.

A test whose parameters form a full product of three or more factors runs
only the combinations that ``cover_pairs`` picks: every pair of values that
two factors take together somewhere in the product is in at least one
picked combination. Every value of every factor is therefore kept, the
first and the last of an ordered factor included, and a combination keeps
the id pytest gives it in the full product.

Two ways to ask for it:

* ``@pytest.mark.pairwise`` above stacked ``@pytest.mark.parametrize``
  decorators. Each decorator is one factor. ``keep=["id", ...]`` runs the
  combinations of those ids beside the all-pairs ones: a case the level
  table names, or one that alone catches a fault the pairs miss.
* ``select(cases, key, keep)`` for a list of cases built as a product:
  *key* gives the factors of a case.

A product of two factors gains nothing from all pairs: each of its
combinations is a pair. ``@pytest.mark.each_value`` (two factors or more)
and ``each_value(cases, key, keep)`` run only the combinations that
``cover_values`` picks: every value of every factor in at least one of
them, and the cases in *keep* beside them. A pair of factors whose
combinations the code reads together keeps its full product.

``pytest --full-products`` runs every combination, as before the cut.

Only the standard library is imported here and nothing of the package: the
selection is deterministic and the same on every Python version.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Hashable, Iterable, Sequence, Sized
from typing import Any

import pytest

#: Set by ``--full-products``: every combination runs.
FULL = False

OPTION = "--full-products"


def cover_pairs(rows: Sequence[Sequence[Hashable]], seeds: Iterable[int] = ()) -> list[int]:
    """The indices, in order, of rows that hold every pair of values found
    together in *rows*.

    Each row gives one value for each factor; the rows are the combinations
    that exist (a constrained product leaves some out, and a pair it never
    makes is not asked for). *seeds* are taken first. Greedy: the next row
    is the one that adds the most pairs not yet held, the earliest on a
    tie, so the same rows give the same answer everywhere.
    """
    width = _width(rows)
    if width < 2:
        # One factor has no pairs: each of its values is a case of its own.
        return list(range(len(rows)))
    return _cover(
        [
            [(i, row[i], j, row[j]) for i in range(width) for j in range(i + 1, width)]
            for row in rows
        ],
        seeds,
    )


def cover_values(rows: Sequence[Sequence[Hashable]], seeds: Iterable[int] = ()) -> list[int]:
    """The indices, in order, of rows that hold every value each factor
    takes in *rows*: *seeds* first, then greedily as ``cover_pairs``. Of a
    full product, as many rows as its largest factor has values."""
    width = _width(rows)
    return _cover([[(i, row[i]) for i in range(width)] for row in rows], seeds)


def _width(rows: Sequence[Sequence[Hashable]]) -> int:
    width = len(rows[0]) if rows else 0
    if any(len(row) != width for row in rows):
        raise ValueError("every row needs a value for each factor")
    return width


def _cover(held: Sequence[Sequence[Hashable]], seeds: Iterable[int]) -> list[int]:
    """The indices, in order, of rows that together hold everything some
    row holds (*held*, per row): *seeds* first, then the row that adds the
    most not yet held, the earliest on a tie."""
    ids: dict[Hashable, int] = {}
    things_of = [[ids.setdefault(thing, len(ids)) for thing in things] for things in held]
    open_things = [True] * len(ids)
    gain = [len(set(things)) for things in things_of]
    rows_of: list[list[int]] = [[] for _ in ids]
    for index, things in enumerate(things_of):
        for thing in set(things):
            rows_of[thing].append(index)
    chosen: set[int] = set()

    def take(index: int) -> None:
        chosen.add(index)
        for thing in set(things_of[index]):
            if open_things[thing]:
                open_things[thing] = False
                for other in rows_of[thing]:
                    gain[other] -= 1

    for index in seeds:
        if index not in chosen:
            take(index)
    left = sum(open_things)
    while left:
        best = max(range(len(held)), key=lambda index: (gain[index], -index))
        left -= gain[best]
        take(best)
    return sorted(chosen)


def select[T](
    cases: Sequence[T], key: Callable[[T], Sequence[Hashable]], keep: Iterable[T] = ()
) -> list[T]:
    """The cases, in order, whose factors (``key(case)``) hold every pair
    of values found together among *cases*, and the cases in *keep*; all
    of them under ``--full-products``."""
    kept = list(keep)
    if any(case not in cases for case in kept):
        raise ValueError("select(keep=...) names a case that is not among the cases")
    if FULL:
        return list(cases)
    picked = set(cover_pairs([tuple(key(case)) for case in cases]))
    return [case for index, case in enumerate(cases) if index in picked or case in kept]


def each_value[T](
    cases: Sequence[T], key: Callable[[T], Sequence[Hashable]], keep: Iterable[T] = ()
) -> list[T]:
    """The cases, in order, whose factors (``key(case)``) hold every value
    each factor takes among *cases*, and the cases in *keep*; all of them
    under ``--full-products``."""
    kept = list(keep)
    if any(case not in cases for case in kept):
        raise ValueError("each_value(keep=...) names a case that is not among the cases")
    if FULL:
        return list(cases)
    picked = set(cover_values([tuple(key(case)) for case in cases]))
    return [case for index, case in enumerate(cases) if index in picked or case in kept]


def _factors(item: pytest.Item) -> list[tuple[tuple[str, ...], int | None]]:
    """The factors of *item*: the argnames of each of its parametrize
    decorators, with how many values the decorator gives (None when it
    cannot be told), in the order pytest joins their ids."""
    factors = []
    for mark in item.iter_markers("parametrize"):
        names = mark.args[0] if mark.args else mark.kwargs["argnames"]
        if isinstance(names, str):
            names = [name.strip() for name in names.split(",") if name.strip()]
        values = mark.args[1] if len(mark.args) > 1 else mark.kwargs.get("argvalues")
        factors.append((tuple(names), len(values) if isinstance(values, Sized) else None))
    return factors


def _named(config: pytest.Config) -> set[str]:
    """The cases named on the command line by their parameters, as the
    tail of their node ids."""
    return {arg.replace("\\", "/") for arg in config.args if "::" in arg and "[" in arg}


#: The markers of a cut, the fewest factors each needs and its cover.
_CUTS = {"pairwise": (3, cover_pairs), "each_value": (2, cover_values)}


def _pairwise(config: pytest.Config, items: list[pytest.Item]) -> list[pytest.Item]:
    """*items* without the combinations of marked tests that their cover
    (all pairs, or each value) leaves out.

    A test is cut only when every combination of its product was
    collected, so a run of some of its cases (by node id, or with
    ``--lf``) runs every one it collected. A case named on the command line
    always runs.
    """
    tests: dict[tuple[str, str], list[int]] = {}
    for index, item in enumerate(items):
        if hasattr(item, "callspec") and any(map(item.get_closest_marker, _CUTS)):
            key = (item.parent.nodeid if item.parent else "", item.originalname)
            tests.setdefault(key, []).append(index)
    named = _named(config)
    dropped: set[int] = set()
    for indices in tests.values():
        first = items[indices[0]]
        marks = {name: first.get_closest_marker(name) for name in _CUTS}
        marks = {name: mark for name, mark in marks.items() if mark is not None}
        if len(marks) > 1:
            raise pytest.UsageError(f"{first.nodeid}: pairwise or each_value, not both")
        [(cut, mark)] = marks.items()
        fewest, cover = _CUTS[cut]
        keep = set(mark.kwargs.get("keep", ()))
        factors = _factors(first)
        if len(factors) < fewest:
            raise pytest.UsageError(
                f"{first.nodeid}: {cut} needs {fewest} factors or more; "
                f"with {len(factors)} it would run every combination anyway"
            )
        covered = {name for names, _ in factors for name in names}
        for index in indices:
            callspec = items[index].callspec
            if set(callspec.params) - covered or len(callspec._idlist) != len(factors):
                raise pytest.UsageError(
                    f"{items[index].nodeid}: {cut} cuts only parametrize decorators; "
                    f"{sorted(set(callspec.params) - covered)} come from elsewhere"
                )
        sizes = [size for _, size in factors]
        whole = None not in sizes and len(indices) == math.prod(sizes)
        if not whole:
            continue
        ids = [items[index].callspec.id for index in indices]
        if keep - set(ids):
            raise pytest.UsageError(
                f"{first.nodeid}: {cut}(keep=...) names no case {sorted(keep - set(ids))}"
            )
        if FULL:
            continue
        # A value is told by its place among the decorator's values: its id
        # there, which pytest makes unique within the decorator.
        rows = [tuple(items[index].callspec._idlist) for index in indices]
        picked = set(cover(rows))
        for n, index in enumerate(indices):
            nodeid = items[index].nodeid
            if (
                n not in picked
                and ids[n] not in keep
                and not any(arg.endswith(nodeid) for arg in named)
            ):
                dropped.add(index)
    return [item for index, item in enumerate(items) if index not in dropped]


def add_options(parser: pytest.Parser) -> None:
    parser.addoption(
        OPTION,
        action="store_true",
        help="run every combination of the tests whose parameters are cut to all pairs "
        "or to each value (tests/_pairwise.py)",
    )


def register(config: pytest.Config) -> None:
    """Read ``--full-products`` and register the hook below."""
    global FULL
    FULL = bool(config.getoption(OPTION))
    config.pluginmanager.register(sys.modules[__name__], "tests-pairwise")


# Before every other hook of the collection (the test levels, -m, -k), so
# what they see and count is the cut.
@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[Any]) -> Any:
    kept = _pairwise(config, items)
    if len(kept) < len(items):
        left = set(map(id, kept))
        config.hook.pytest_deselected(items=[item for item in items if id(item) not in left])
        items[:] = kept
    return (yield)
