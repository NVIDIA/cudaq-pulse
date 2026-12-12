# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement by several rules, ``compiled.replace_idle(rule_a,
rule_b, ...)``: the rules as one compilation reads them. A plain
``replace_idle(rule)`` does not load this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._errors import InvalidTypeError, InvalidValueError, UnsupportedError
from ._idle import IdleReplacement, _cycles

if TYPE_CHECKING:
    from ._device import Qudit


class _FillNames:
    """What messages name as the fill of several rules: ``__name__`` is
    their fills' names, so that ``f"{fill.__name__}()"`` reads
    ``dd() and cpmg4()``."""

    __slots__ = ("__name__",)

    def __init__(self, rules: tuple[IdleReplacement, ...]) -> None:
        names = [rule.fill.__name__ for rule in rules if rule.fill is not None]
        self.__name__ = "() and ".join(names)


class _Rules:
    """The rules of one ``replace_idle(rule_a, rule_b, ...)`` call: each
    names its qudits, and no qudit is named twice. The windows are found
    once, on the program without fills; each qudit's windows are filled as
    its own rule says (threshold, fill, alignment, leading and trailing),
    and the filled program is proved once, as for one rule.

    ``at(clock_ghz)`` gives, by qudit index, its rule and threshold
    in cycles; the planner and the tracer ask it. The other attributes are
    those the compilation reads of a rule as a whole."""

    __slots__ = ("rules", "fill", "qudits", "_cycles")
    if TYPE_CHECKING:
        rules: tuple[IdleReplacement, ...]
        fill: _FillNames
        qudits: tuple[Qudit, ...]
        _cycles: dict[float, _RulesAt]

    stagger = False
    threshold = 0

    def __init__(self, rules: tuple[IdleReplacement, ...]) -> None:
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "fill", _FillNames(rules))
        qudits = tuple(q for rule in rules for q in rule.qudits or ())
        object.__setattr__(self, "qudits", qudits)
        object.__setattr__(self, "_cycles", {})

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("the rules of replace_idle() are immutable")

    def at(self, clock_ghz: float) -> _RulesAt:
        """These rules on a quantum system of clock *clock_ghz*: each
        qudit's rule and threshold in cycles (``_RulesAt.per``)."""
        found = self._cycles.get(clock_ghz)
        if found is None:
            found = self._cycles[clock_ghz] = _RulesAt(self, clock_ghz)
        return found

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Rules) and other.rules == self.rules

    def __hash__(self) -> int:
        return hash(self.rules)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_Rules, (self.rules,))

    def __repr__(self) -> str:
        return ", ".join(repr(rule) for rule in self.rules)


class _RulesAt:
    """``_Rules`` on one clock, as one compilation reads it: ``per``, by
    qudit index, the qudit's rule and its threshold in cycles, which the
    planner (``_idle_windows.plan``) and the tracer (``_fill``) ask; and
    what is read of the rules as a whole."""

    __slots__ = ("rules", "fill", "qudits", "per")
    if TYPE_CHECKING:
        rules: tuple[IdleReplacement, ...]
        fill: _FillNames
        qudits: tuple[Qudit, ...]
        per: dict[int, tuple[IdleReplacement, int]]

    stagger = False
    threshold = 0

    def __init__(self, rules: _Rules, clock_ghz: float) -> None:
        self.rules = rules.rules
        self.fill = rules.fill
        self.qudits = rules.qudits
        self.per = {
            q.index: (rule, _cycles(rule.threshold, clock_ghz))
            for rule in rules.rules
            for q in rule.qudits or ()
        }


def several(rules: tuple[IdleReplacement, ...]) -> IdleReplacement | _Rules:
    """The rule of ``replace_idle(*rules)``: the one rule, or ``_Rules``
    once each is checked to name its own qudits."""
    for given in rules:
        if not isinstance(given, IdleReplacement):
            raise InvalidTypeError(f"replace_idle() takes a pulse.IdleReplacement, got {given!r}")
    if len(rules) == 1:
        return rules[0]
    if not rules:
        raise InvalidTypeError("replace_idle() takes a pulse.IdleReplacement, and was given none")
    seen: dict[Any, int] = {}
    for number, rule in enumerate(rules):
        if rule.fill is None:
            raise InvalidValueError(
                f"replace_idle(): rule {number + 1} has no fill; a rule with fill None lists the "
                "idle windows, and is given alone"
            )
        if rule.qudits is None:
            raise InvalidValueError(
                f"replace_idle(): rule {number + 1} ({rule.fill.__name__}) names no qudits; with "
                "several rules each names its own qudits (qudits=[...]), and no qudit is in two"
            )
        if rule.stagger:
            raise UnsupportedError(
                f"replace_idle(): rule {number + 1} ({rule.fill.__name__}) has stagger=; a "
                "staggered rule is given alone in this version"
            )
        for qudit in rule.qudits:
            if qudit in seen:
                raise InvalidValueError(
                    f"replace_idle(): {qudit!r} is named by rule {seen[qudit] + 1} and rule "
                    f"{number + 1}; each qudit's windows are filled by one rule"
                )
            seen[qudit] = number
    systems = {q.quantum_system.fingerprint for q in seen}
    if len(systems) > 1:
        raise InvalidValueError(
            "replace_idle(): the rules name qudits of different quantum systems"
        )
    return _Rules(tuple(rules))
