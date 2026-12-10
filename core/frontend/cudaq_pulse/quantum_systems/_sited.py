# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sites of a quantum system, the places its qudits can be
(``pulse.quantum_system(..., sites=[(x, y), ...])``), the site each qudit
starts at (``PhysicalQudit(..., site=i)``), and its zones, named sets of
sites (``zones={"entangling": range(16, 32)}``).

Imported at the first system that gives sites, zones or a qudit's site: a
system without them is built, compared, printed, pickled, written and
fingerprinted by ``base.py`` as before.
"""

from __future__ import annotations

import math
import numbers
import threading
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from .._errors import Problem, QuantumSystemDefinitionError, _count
from .._pickling import rebuilt
from .base import _Description

_LOCK = threading.Lock()


class SitedDescription:
    """What a description adds when its system has sites: their positions
    (``sites``), its zones (``zones``), both, and each qudit's site, in the
    fingerprint, equality, printing, pickling and ``replace``. Mixed in
    before the description's own class, with the storage of the slot
    ``_Description._sited``, so a description changes to it in place."""

    __slots__ = ()
    # The description class it extends; set on each class made from it.
    _without_sites: type[_Description]
    _sited: tuple[tuple[tuple[float, ...], ...], Mapping[str, frozenset[int]]]

    @property
    def sites(self) -> tuple[tuple[float, ...], ...]:
        return self._sited[0]

    @property
    def zones(self) -> Mapping[str, frozenset[int]]:
        return self._sited[1]

    @property
    def _fingerprint_extra(self) -> tuple[Any, ...]:
        extra: tuple[Any, ...] = super()._fingerprint_extra  # type: ignore[misc]
        qudits: Mapping[int, Any] = self.qudits  # type: ignore[attr-defined]
        started = tuple((i, q.site) for i, q in sorted(qudits.items()) if q.site is not None)
        zones = tuple((name, tuple(sorted(z))) for name, z in sorted(self.zones.items()))
        return (*extra, ("sites", self.sites, zones, started))

    @_fingerprint_extra.setter
    def _fingerprint_extra(self, value: tuple[Any, ...]) -> None:
        # A description with readout crosstalk writes its own extra into its
        # slot: the sites are added when it is read.
        mro = type(self).__mro__
        for klass in mro[mro.index(SitedDescription) + 1 :]:
            found = klass.__dict__.get("_fingerprint_extra")
            if found is not None:
                found.__set__(self, value)
                return

    def __eq__(self, other: object) -> bool:
        same: Any = super().__eq__(other)
        if same is not True:
            return bool(same) if same is not NotImplemented else same
        return bool(self._sited == other._sited)  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return super().__hash__()

    def __repr__(self) -> str:
        zones = {name: sorted(z) for name, z in self.zones.items()}
        return f"{super().__repr__()[:-1]}, sites={self.sites!r}, zones={zones!r})"

    def replace(self, **changes: Any) -> _Description:
        """A copy with *changes*, which may give ``sites`` and ``zones`` too;
        the rest are kept."""
        sites = changes.pop("sites", self.sites)
        zones = changes.pop("zones", self.zones)
        made: _Description = super().replace(**changes)  # type: ignore[misc]
        return sited(made, sites or None, zones or None)

    def __reduce__(self) -> tuple[Any, ...]:
        # As the description it extends, with the sites and zones given to it
        # again: building it checks them, which makes it this class again.
        reduced: Any = super().__reduce__()
        function: Any = reduced[0]
        arguments: tuple[Any, ...] = reduced[1]
        if function is rebuilt and arguments[0] is type(self):
            arguments = (self._without_sites, *arguments[1:])
        zones = {name: sorted(z) for name, z in self.zones.items()}
        return (_rebuilt_sited, (function, arguments, self.sites, zones))


def _rebuilt_sited(function: Any, arguments: tuple[Any, ...], sites: Any, zones: Any) -> Any:
    return sited(function(*arguments), sites or None, zones or None)


_CLASSES: dict[type, type] = {}


def sited_class(cls: type) -> type:
    """The class of a description of *cls* whose system has sites; *cls*
    itself if it is one."""
    if issubclass(cls, SitedDescription):
        return cls
    found = _CLASSES.get(cls)
    if found is None:
        with _LOCK:
            found = _CLASSES.get(cls)
            if found is None:
                found = type(
                    f"_Sited{cls.__name__.lstrip('_')}",
                    (SitedDescription, cls),
                    {"__slots__": (), "__module__": cls.__module__, "_without_sites": cls},
                )
                _CLASSES[cls] = found
    return found


def _real(value: Any) -> bool:
    return (
        value.__class__ is not bool
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def _index(value: Any) -> int | None:
    """*value* as a site index, or None if it is not a whole number."""
    if value.__class__ is bool or isinstance(value, (str, bytes)):
        return None
    try:
        return int(value.__index__())
    except (AttributeError, TypeError):
        return None


def _positions(sites: Any, problems: list[Problem]) -> tuple[tuple[tuple[float, ...], ...], int]:
    """The positions of *sites*, and how many sites it gives."""
    if isinstance(sites, (str, bytes, Mapping)) or not isinstance(sites, Iterable):
        problems.append(
            Problem(
                f"must be a list of positions, got {type(sites).__name__}",
                path="sites",
                fix="give each site's position in um, as [(0.0, 0.0), (4.0, 0.0)]",
            )
        )
        return (), 0
    positions: list[tuple[float, ...]] = []
    seen: dict[tuple[float, ...], int] = {}
    dimensions: int | None = None
    count = 0
    for i, position in enumerate(sites):
        count = i + 1
        where = f"sites[{i}]"
        if getattr(position, "ndim", None) == 1:
            # A row of a NumPy array of positions.
            position = tuple(position)
        if (
            isinstance(position, (str, bytes))
            or not isinstance(position, Sequence)
            or len(position) not in (2, 3)
            or not all(map(_real, position))
        ):
            problems.append(
                Problem(
                    f"{position!r} is not a position: 2 or 3 finite numbers, in um",
                    path=where,
                    fix="give (x, y) or (x, y, z) in um",
                )
            )
            continue
        point = tuple(float(x) for x in position)
        if dimensions is None:
            dimensions = len(point)
        elif len(point) != dimensions:
            problems.append(
                Problem(
                    f"has {len(point)} coordinates and the first site has {dimensions}",
                    path=where,
                    fix="give every site in the same number of coordinates",
                )
            )
            continue
        other = seen.get(point)
        if other is not None:
            problems.append(
                Problem(
                    f"is at {point}, where site {other} is",
                    path=where,
                    fix="give each site its own position",
                )
            )
            continue
        seen[point] = i
        positions.append(point)
    if not count:
        problems.append(
            Problem(
                "is empty",
                path="sites",
                fix="give each site's position, or leave sites out",
            )
        )
    return tuple(positions), count


def _zones(zones: Any, count: int, problems: list[Problem]) -> Mapping[str, frozenset[int]]:
    if not isinstance(zones, Mapping):
        problems.append(
            Problem(
                f"must map each zone's name to its sites, got {type(zones).__name__}",
                path="zones",
                fix='give them as {"entangling": range(16, 32)}',
            )
        )
        return MappingProxyType({})
    made: dict[str, frozenset[int]] = {}
    for name, members in zones.items():
        where = f"zones.{name}"
        if name.__class__ is not str or not name:
            problems.append(
                Problem(
                    f"{name!r} is not a zone name, a string that is not empty",
                    path="zones",
                    fix="name each zone with a string",
                )
            )
            continue
        if isinstance(members, (str, bytes, Mapping)) or not isinstance(members, Iterable):
            problems.append(
                Problem(
                    f"must be the zone's sites, got {type(members).__name__}",
                    path=where,
                    fix="give the indices of its sites, as range(16, 32) or [0, 1]",
                )
            )
            continue
        found: set[int] = set()
        for member in members:
            site = _index(member)
            if site is None:
                problems.append(
                    Problem(
                        f"{member!r} is not a site index, a whole number",
                        path=where,
                        fix="give the indices of its sites",
                    )
                )
            elif not 0 <= site < count:
                problems.append(
                    Problem(
                        f"site {site} is not a site of the system (it has "
                        f"{_count(count, 'site')}, 0 to {count - 1})",
                        path=where,
                        value=site,
                    )
                )
            else:
                found.add(site)
        made[name] = frozenset(found)
    return MappingProxyType(made)


def _start_problems(qudits: Mapping[int, Any], count: int) -> list[Problem]:
    problems: list[Problem] = []
    taken: dict[int, int] = {}
    for index, qudit in qudits.items():
        given = qudit.site
        if given is None:
            continue
        where = f"qudits[{index}].site"
        site = given
        if given.__class__ is bool or not isinstance(given, int):
            fix = "give the index of the site the qudit starts at, an int"
            if _index(given) is not None:
                fix += f", as site=int({given!r})"
            problems.append(Problem(f"{given!r} is not a site index, an int", path=where, fix=fix))
        elif not 0 <= site < count:
            problems.append(
                Problem(
                    f"site {site} is not a site of the system (it has "
                    f"{_count(count, 'site')}, 0 to {count - 1})",
                    path=where,
                    value=site,
                )
            )
        elif site in taken:
            problems.append(
                Problem(
                    f"site {site} is where qudit {taken[site]} starts; a site holds one qudit",
                    path=where,
                    value=site,
                    fix="start each qudit at a site of its own",
                )
            )
        else:
            taken[site] = index
    return problems


def sited(description: _Description, sites: Any, zones: Any) -> _Description:
    """*description* with the positions of its *sites* and its *zones*
    (each ``None`` when not given), checked: changed in place to the class
    that has them. A ``QuantumSystemDefinitionError`` lists every problem,
    each at its path (``sites[3]``, ``zones.entangling``,
    ``qudits[0].site``)."""
    problems: list[Problem] = []
    if sites is None:
        if zones is not None:
            problems.append(
                Problem(
                    "are sets of sites, and the system has none",
                    path="zones",
                    fix="give the system its sites=[...] too",
                )
            )
        problems += [
            Problem(
                f"is {q.site!r}, and the system has no sites",
                path=f"qudits[{i}].site",
                fix="give the system its sites=[...], or leave the qudit's site out",
            )
            for i, q in description.qudits.items()
            if q.site is not None
        ]
        raise QuantumSystemDefinitionError(
            f"{_count(len(problems), 'problem')} in the quantum system {description.name!r}",
            problems=problems,
        )
    # Sites are numbered as given, a refused one too: what names them is
    # checked against how many were given.
    positions, count = _positions(sites, problems)
    # Without a site, the zones name none: "sites is empty" says it once.
    made = _zones(zones, count, problems) if zones is not None and count else MappingProxyType({})
    if count:
        problems += _start_problems(description.qudits, count)
    if problems:
        raise QuantumSystemDefinitionError(
            f"{_count(len(problems), 'problem')} in the quantum system {description.name!r}",
            problems=problems,
        )
    set_ = object.__setattr__
    set_(description, "_sited", (positions, made))
    set_(description, "__class__", sited_class(type(description)))
    return description
