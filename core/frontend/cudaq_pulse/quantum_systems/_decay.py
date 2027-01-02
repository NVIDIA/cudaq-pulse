# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decay and dephasing that a qudit states per transition: ``t1_us``,
``t2_star_us`` and ``t2_echo_us`` given as mappings. Loaded where such a
qudit is first met, so that no other system loads it.

``t1_us={(1, 0): 50.0, (2, 1): 100.0}`` gives each directed transition
``(from, to)`` its time in microseconds: population moves from ``from`` to
``to`` at 1 / T, the collapse operator ``sqrt(1 / T) |to><from|``; an
upward rate is an entry like any other. ``t2_star_us={(0, 1): 30.0}``
gives each level pair ``(lower, upper)`` the T2* of its coherence, as a
Ramsey measures it: its pure part is 1 / T2* less half the decay rates out
of its two levels. Each stated pair is noise in that pair's splitting,
independent of the others: its collapse operator is
``sqrt(2 g) (sum of the projectors on the levels on the upper level's side
of the pair)``, the sides joined through the other stated pairs, so a pair
that is not stated dephases at the sum of the pure rates of the stated
pairs that set its two levels apart. A group of levels that states every
pair among them is noise they share: each pair dephases at its own rate,
by diagonal operators whose entries are points with
``|x_j - x_k|^2 = 2 g_jk``, refused when no such points exist. A level
joined to a group through other pairs moves with the group level it is
joined to; a level joined to none keeps its phase with the lowest level
of the pair or group: with ``(0, 1)`` alone, ``(1, 2)`` dephases as
``(0, 1)`` does and ``(0, 2)`` not at all.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

from .._errors import InvalidValueError, Problem, UnsupportedError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# The fields that may state per transition.
FIELDS = ("t1_us", "t2_star_us", "t2_echo_us")
# A key as a system file holds it: str((1, 0)).
_KEY = re.compile(r"\((\d+), (\d+)\)")
# The level counts _level_attributes writes, by quantum system qudit.
_LEVEL_COUNTS = re.compile(r"level_counts = \[([0-9, ]*)\]")
_FIX_FORMS = (
    "give t1_us and t2_star_us both per transition, as {(1, 0): 50.0} and {(0, 1): 30.0} "
    "(an empty mapping states none), or both as numbers"
)


def stated(qudit: Any) -> bool:
    """Whether *qudit* states its decay or dephasing per transition."""
    return any(isinstance(getattr(qudit, field), Mapping) for field in FIELDS)


def _entries(
    value: Mapping[Any, Any], path: str, directed: bool, problems: list[Problem]
) -> Mapping[tuple[int, int], float]:
    """The entries of *value*, keyed by ``(int, int)`` in order, with
    float times, read-only (a system's qudits do not change once it is
    built); what is wrong is added to *problems*."""
    found: dict[tuple[int, int], float] = {}
    for key, time in value.items():
        at = f"{path}[{key!r}]"
        if key.__class__ is str and _KEY.fullmatch(key):
            key = tuple(map(int, _KEY.fullmatch(key).groups()))  # type: ignore[union-attr]
        if not (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(k, int) and k.__class__ is not bool and k >= 0 for k in key)
        ):
            problems.append(
                Problem(
                    f"{key!r} is not a pair of levels",
                    path=at,
                    value=key,
                    fix="key each entry by two level indices, ints 0 or more, as (1, 0)",
                )
            )
            continue
        first, second = key
        if first == second or (not directed and first > second):
            what = (
                "a transition from a level to another"
                if directed
                else "a level pair, lower level first"
            )
            problems.append(
                Problem(
                    f"{key!r} is not {what}",
                    path=at,
                    value=key,
                    fix="give (from, to), two different levels"
                    if directed
                    else "give (lower, upper), as (0, 1)",
                )
            )
            continue
        if key in found:
            problems.append(Problem(f"states {key!r} twice", path=at, value=time))
            continue
        if (
            isinstance(time, bool)
            or not isinstance(time, (int, float))
            or not (math.isfinite(time) and time > 0)
        ):
            problems.append(
                Problem(
                    f"{time!r} is not a positive, finite number of microseconds",
                    path=at,
                    value=time,
                    fix="give the time in microseconds, more than 0; leave out a "
                    "transition that does not decay",
                )
            )
            continue
        found[key] = float(time)
    return MappingProxyType(dict(sorted(found.items())))


def _out_rates(decay: Mapping[tuple[int, int], float]) -> dict[int, float]:
    """The decay rate out of each level, in 1/us."""
    out: dict[int, float] = {}
    for (start, _), time in decay.items():
        out[start] = out.get(start, 0.0) + 1.0 / time
    return out


def _pure_rates(
    pairs: Mapping[tuple[int, int], float], decay: Mapping[tuple[int, int], float]
) -> dict[tuple[int, int], float]:
    """The pure dephasing rate of each stated pair, in 1/us: 1 / T2* less
    half the decay rates out of its two levels, 0 at least. A stated T2*
    longer than its decays allow is refused (``_pair_problems``), so the
    floor here only takes rounding. A T2* given as a number does not come
    here: the lowering floors its rate at 0 the same way (PulseToQOp), but
    accepts it, so one longer than 2 T1 is simulated as 2 T1."""
    out = _out_rates(decay)
    return {
        (lower, upper): max(0.0, 1.0 / time - (out.get(lower, 0.0) + out.get(upper, 0.0)) / 2.0)
        for (lower, upper), time in pairs.items()
    }


def _blocks(pairs: Iterable[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """The stated *pairs* in blocks: pairs that lie on one cycle are in one
    block, a pair on none is a block alone (Tarjan's biconnected
    components)."""
    near: dict[int, list[int]] = {}
    for a, b in pairs:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    found: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[tuple[int, int]] = []
    blocks: list[list[tuple[int, int]]] = []

    def visit(level: int, parent: int) -> None:
        found[level] = low[level] = len(found)
        for other in near[level]:
            if other not in found:
                stack.append((level, other))
                visit(other, level)
                low[level] = min(low[level], low[other])
                if low[other] >= found[level]:
                    block: list[tuple[int, int]] = []
                    while True:
                        edge = stack.pop()
                        block.append((min(edge), max(edge)))
                        if edge == (level, other):
                            break
                    blocks.append(sorted(block))
            elif other != parent and found[other] < found[level]:
                stack.append((level, other))
                low[level] = min(low[level], found[other])

    for level in sorted(near):
        if level not in found:
            visit(level, -1)
    return sorted(blocks)


def _group_points(levels: list[int], pure: Mapping[tuple[int, int], float]) -> Any:
    """Points x, one row per level of a group that states every pair among
    its *levels*, with |x_j - x_k|^2 = 2 g_jk (g the pure rate of the pair,
    1/us): the diagonal collapse operators, one per column, that dephase
    each pair at its stated rate. None if no such points exist."""
    import numpy as np

    n = len(levels)
    squared = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            squared[i, j] = squared[j, i] = 2.0 * pure[(levels[i], levels[j])]
    centre = np.eye(n) - 1.0 / n
    gram = -0.5 * centre @ squared @ centre
    values, vectors = np.linalg.eigh((gram + gram.T) / 2.0)
    scale = max(float(squared.max()), 1e-300)
    if values.min() < -1e-9 * scale:
        return None
    kept = values > 1e-12 * scale
    points = vectors[:, kept] * np.sqrt(values[kept])
    return points - points[0]


def _triangle(levels: list[int], pure: Mapping[tuple[int, int], float]) -> tuple[int, int] | None:
    """A pair of the group *levels* whose pure rate's square root is more
    than the sum of those of two pairs through a third level, or None."""
    for i, a in enumerate(levels):
        for j, b in enumerate(levels[i + 1 :], i + 1):
            for c in levels[j + 1 :]:
                roots = sorted((math.sqrt(pure[p]), p) for p in ((a, b), (a, c), (b, c)))
                if roots[2][0] > (roots[0][0] + roots[1][0]) * (1.0 + 1e-9) + 1e-12:
                    return roots[2][1]
    return None


def _pair_problems(
    pairs: Mapping[tuple[int, int], float],
    decay: Mapping[tuple[int, int], float],
    path: str,
    problems: list[Problem],
) -> None:
    """What the stated level pairs *pairs* cannot be: a T2* longer than
    the decays out of its levels allow; pairs that join two levels twice
    without stating every pair of a group of levels; a group whose rates
    no noise gives."""
    out = _out_rates(decay)
    too_long = False
    for (lower, upper), time in pairs.items():
        limit = out.get(lower, 0.0) + out.get(upper, 0.0)
        if limit > 0 and 1.0 / time < limit / 2.0 * (1.0 - 1e-12):
            too_long = True
            problems.append(
                Problem(
                    f"{time!r} is longer than the decays out of levels {lower} and {upper} "
                    f"allow, {2.0 / limit!r} us",
                    path=f"{path}[{(lower, upper)!r}]",
                    value=time,
                    fix="a T2* is at most 2 / (the decay rates out of its two levels): "
                    "give the measured T2*, or the decays that go with it",
                )
            )
    pure = _pure_rates(pairs, decay)
    for block in _blocks(pairs):
        levels = sorted({k for pair in block for k in pair})
        n = len(levels)
        if n == 2:
            continue
        if len(block) != n * (n - 1) // 2:
            missing = [
                (a, b) for i, a in enumerate(levels) for b in levels[i + 1 :] if (a, b) not in pairs
            ]
            problems.append(
                Problem(
                    f"pairs {', '.join(map(repr, block))} join levels {levels} more than once, "
                    f"and do not state every pair among them ({', '.join(map(repr, missing))} "
                    "not stated)",
                    path=path,
                    fix="state each pair whose noise is its own, at most one chain of pairs "
                    "between two levels (a pair joined through others dephases at the sum of "
                    "their pure rates), or every pair of a group of levels whose noise is "
                    "shared",
                )
            )
            continue
        if too_long:
            continue
        far = _triangle(levels, pure)
        if far is not None:
            problems.append(
                Problem(
                    f"pair {far!r} dephases at {pure[far]!r} / us, faster than two other pairs "
                    "of its group allow through a third level: the square root of its pure "
                    "rate is at most the sum of theirs",
                    path=f"{path}[{far!r}]",
                    value=pairs[far],
                    fix="give T2* times whose pure rates g meet sqrt(g_ac) <= sqrt(g_ab) + "
                    "sqrt(g_bc) for every three levels a, b, c of the group",
                )
            )
            continue
        if _group_points(levels, pure) is None:
            problems.append(
                Problem(
                    f"the pure rates of the pairs among levels {levels} are not those of any "
                    "noise in their energies: no points x_k have |x_j - x_k|^2 = 2 g_jk",
                    path=path,
                    fix="give T2* times whose pure rates are those of noise in the levels' "
                    "energies, as 2 g_jk = (e_j - e_k)^2 summed over independent sources e",
                )
            )


def qudit_problems(qudit: Any, where: str) -> tuple[list[Problem], dict[str, Any]]:
    """The problems of *qudit*, at *where*, which states its decay or
    dephasing per transition; without any, its fields as a system holds
    them (each mapping in order, its times floats)."""
    problems: list[Problem] = []
    t1, t2, echo = qudit.t1_us, qudit.t2_star_us, qudit.t2_echo_us
    if isinstance(t1, Mapping) != isinstance(t2, Mapping):
        field, other = "t1_us", "t2_star_us"
        if not isinstance(t1, Mapping):
            field, other = other, field
        problems.append(
            Problem(
                f"is given per transition, and {other} as a number: a qudit states its "
                "decay one way",
                path=f"{where}.{field}",
                fix=_FIX_FORMS,
            )
        )
        return problems, {}
    if not isinstance(t1, Mapping):
        # Only t2_echo_us is a mapping.
        problems.append(
            Problem(
                "is given per level pair, and t1_us and t2_star_us as numbers: a qudit "
                "states its decay one way",
                path=f"{where}.t2_echo_us",
                fix=_FIX_FORMS,
            )
        )
        return problems, {}
    if echo is not None and not isinstance(echo, Mapping):
        problems.append(
            Problem(
                f"{echo!r} is a number, and the qudit states T1 and T2* per transition",
                path=f"{where}.t2_echo_us",
                value=echo,
                fix="give the Hahn-echo T2 per level pair too, as {(0, 1): 40.0}, or None",
            )
        )
    thermal = qudit.thermal_population
    if thermal != 0:
        problems.append(
            Problem(
                f"{thermal!r} is a thermal population, and the qudit states its decay per "
                "transition, where an upward rate is an entry of t1_us",
                path=f"{where}.thermal_population",
                value=thermal,
                fix="leave thermal_population 0 and state the upward rate, as "
                "t1_us={..., (0, 1): 2000.0}",
            )
        )
    decay = _entries(t1, f"{where}.t1_us", True, problems)
    pairs = _entries(t2, f"{where}.t2_star_us", False, problems)
    _pair_problems(pairs, decay, f"{where}.t2_star_us", problems)
    held: dict[str, Any] = {"t1_us": decay, "t2_star_us": pairs}
    if isinstance(echo, Mapping):
        echoes = _entries(echo, f"{where}.t2_echo_us", False, problems)
        _pair_problems(echoes, decay, f"{where}.t2_echo_us", problems)
        held["t2_echo_us"] = echoes
    return problems, held


def held(description: Any, problems: list[Problem], stated_at: list[int]) -> list[Problem]:
    """*problems* of *description*, whose qudits at *stated_at* state their
    decay per transition: without main's numeric problems of the mappings,
    and with the problems of the mappings. Without a problem of theirs,
    the description holds those qudits with their mappings in order."""

    paths: set[str] = set()
    found: list[Problem] = []
    changes: dict[int, dict[str, Any]] = {}
    for index in stated_at:
        qudit = description.qudits[index]
        where = f"qudits[{index}]"
        paths.update(
            f"{where}.{field}" for field in FIELDS if isinstance(getattr(qudit, field), Mapping)
        )
        more, fields = qudit_problems(qudit, where)
        found += more
        changes[index] = fields
    problems = [p for p in problems if p.path not in paths] + found
    if not found:
        qudits = dict(description.qudits)
        for index, fields in changes.items():
            qudits[index] = qudits[index]._copy(fields)
        object.__setattr__(description, "qudits", MappingProxyType(qudits))
    return problems


class StatedDecay:
    """What a quantum system's description adds when one of its qudits
    states its decay per transition: its simulation attributes."""

    __slots__ = ()
    # The class it is made from, which a pickle rebuilds.
    _plain: type

    def _simulation_attributes(
        self,
        qudits: tuple[int, ...],
        *,
        integrator: str,
        dephasing: str = "t2_star",
        levels: str = "",
        module: Any = None,
    ) -> str:
        from ..runtime._attributes import _target_attributes

        target: Any = self
        plain = target.replace(
            qudits={
                index: _without_decay(q) if stated(q) else q for index, q in target.qudits.items()
            }
        )
        base = _target_attributes(
            plain, qudits, integrator=integrator, dephasing=dephasing, levels=levels, module=module
        )
        counts = _LEVEL_COUNTS.search(levels)
        by_index = [int(n) for n in counts.group(1).split(", ")] if counts else []
        operators = collapse_operators(target, qudits, by_index, dephasing)
        if not operators:
            return base
        from ..runtime._attributes import _NO_COLLAPSE, _f64_literal

        values = ", ".join(map(_f64_literal, operators))
        # In place of the empty list every simulation writes.
        return base.replace(_NO_COLLAPSE, f"pulse.collapse_operators = array<f64: {values}>", 1)

    def __reduce__(self) -> tuple[Any, ...]:
        made: Any = super().__reduce__()
        function, arguments, *rest = made
        if arguments and arguments[0] is type(self):
            arguments = (type(self)._plain, *arguments[1:])
        return (function, arguments, *rest)


def _without_decay(qudit: Any) -> Any:
    echo = None if qudit.t2_echo_us is None else 0.0
    return qudit._copy({"t1_us": 0.0, "t2_star_us": 0.0, "t2_echo_us": echo})


_CLASSES: dict[type, type] = {}


def stated_class(base: type) -> type:
    """The class of a description of *base*'s kind whose qudits state
    decay per transition, made when first needed."""
    if issubclass(base, StatedDecay):
        return base
    found = _CLASSES.get(base)
    if found is None:
        made = type(
            f"_StatedDecay{base.__name__.lstrip('_')}",
            (StatedDecay, base),
            {"__slots__": (), "__module__": base.__module__, "_plain": base},
        )
        # One class per base whichever thread makes it first.
        found = _CLASSES.setdefault(base, made)
    return found


def collapse_operators(
    target: Any, qudits: tuple[int, ...], levels: list[int], dephasing: str
) -> list[float]:
    """The collapse operators of the simulated *qudits* that state their
    decay per transition, *levels* simulated levels by quantum system
    qudit: for each, the qudit, its number of entries, then each entry's
    row, column and amplitude (sqrt of a rate in 1/ns)."""
    operators: list[float] = []
    for q in qudits:
        qudit = target.qudits[q]
        if not stated(qudit):
            continue
        d = levels[q] if q < len(levels) else 2
        decay = qudit.t1_us
        pairs = qudit.t2_star_us if dephasing == "t2_star" else qudit.t2_echo_us
        if pairs is None:
            raise InvalidValueError(f"qudit {q} has no Hahn-echo T2 to dephase at")
        for (start, end), time in decay.items():
            if start >= d:
                # Nothing is ever on a level that is not simulated.
                continue
            if end >= d:
                raise UnsupportedError(
                    f"qudit {q} states a decay from level {start} to level {end} "
                    f"(t1_us[{(start, end)!r}]), and is simulated with {d} levels, so the "
                    "population that leaves would have nowhere to go: simulate it with "
                    f"levels={{{q}: {end + 1}}} (or TransmonModel(levels={{{q}: {end + 1}}})), "
                    "where that level holds it"
                )
            operators += [q, 1, end, start, math.sqrt(1.0 / (time * 1e3))]
        for vector in dephasing_vectors(pairs, decay, d, 1e-3):
            moving = [(k, c) for k, c in enumerate(vector) if c != 0.0]
            operators += [q, len(moving)]
            for k, c in moving:
                operators += [k, k, c]
    return operators


def dephasing_vectors(
    pairs: Mapping[tuple[int, int], float],
    decay: Mapping[tuple[int, int], float],
    d: int,
    per_us: float = 1.0,
) -> list[list[float]]:
    """The diagonals, over levels 0 to d - 1, of the collapse operators
    that dephase as the stated *pairs* say (sqrt of a rate in units of
    *per_us* / us: 1e-3 for 1/ns), those that act
    on the d levels only. A pair alone in its block moves the levels on
    its upper level's side; a group that states every pair among its
    levels moves the levels joined to each of its levels by the points of
    ``_group_points``; a level joined to neither moves with the lowest
    level of the pair or group."""
    pure = _pure_rates(pairs, decay)
    vectors: list[list[float]] = []
    for block in _blocks(pairs):
        levels = sorted({k for pair in block for k in pair})
        if len(levels) == 2:
            rate = pure[block[0]]
            if rate <= 0.0:
                continue
            points = [[0.0], [math.sqrt(2.0 * rate * per_us)]]
        else:
            found = _group_points(levels, pure)
            if found is None:
                raise InvalidValueError(f"pairs {block} are not those of noise in the energies")
            points = (found * math.sqrt(per_us)).tolist()
        # Each level takes the value of the group level it is joined to
        # through the pairs outside this block.
        inside = set(block)
        others = [p for p in pairs if p not in inside]
        attach: dict[int, int] = {}
        for position, level in enumerate(levels):
            for k in _joined(others, level):
                attach[k] = position
        for column in range(len(points[0])):
            vector = [points[attach[k]][column] if k in attach else 0.0 for k in range(d)]
            if max(vector) - min(vector) > 0.0:
                vectors.append(vector)
    return vectors


def _joined(pairs: list[tuple[int, int]], level: int) -> list[int]:
    """*level* and the levels joined to it through *pairs*."""
    seen = {level}
    todo = [level]
    while todo:
        here = todo.pop()
        for a, b in pairs:
            other = b if a == here else a if b == here else None
            if other is not None and other not in seen:
                seen.add(other)
                todo.append(other)
    return sorted(seen)


# Readers of a qubit's T1 and T2* as numbers, for a qudit that states them
# per transition.


def qubit_rates(qudit: Any) -> tuple[float, float]:
    """The rates of *qudit*'s levels 0 and 1, in 1/us, as a qubit's T1 and
    T2* give them: what leaves level 1 (to any level), and the pure
    dephasing of the 0-1 coherence, stated or through other pairs."""
    decay = qudit.t1_us
    relax = _out_rates(decay).get(1, 0.0)
    pure = 0.5 * sum((v[1] - v[0]) ** 2 for v in dephasing_vectors(qudit.t2_star_us, decay, 2))
    return relax, pure


def relaxation_us(decay: Mapping[tuple[int, int], float], levels: int) -> float:
    """The slowest time in which the populations of a qudit that decays as
    *decay* says and is simulated with *levels* levels settle, in us: 1 /
    the smallest rate of the rate equations' modes that decay (T1 for a
    ladder of any length). Transitions out of levels not simulated are not
    simulated either, and do not count."""
    import numpy as np

    kept = {pair: time for pair, time in decay.items() if max(pair) < levels}
    if not kept:
        return 0.0
    n = 1 + max(max(pair) for pair in kept)
    rates = np.zeros((n, n))
    for (start, end), time in kept.items():
        rates[end, start] += 1.0 / time
        rates[start, start] -= 1.0 / time
    modes = -np.linalg.eigvals(rates).real
    scale = float(np.abs(rates).max())
    moving = modes[modes > 1e-12 * scale]
    return float(1.0 / moving.min()) if moving.size else 0.0
