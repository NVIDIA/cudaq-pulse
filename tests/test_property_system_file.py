# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property-based tests of the system file reader (``QuantumSystem.from_dict``).

The reader promises to report every problem of a system file at once, each at
its path. Three properties hold it to that on small built systems:

1. Valid data, as ``as_dict`` writes it, reads back equal, and ``as_dict`` of
   what is read is the data given.
2. Each mistake in valid data, every one tried on each system drawn, raises
   ``QuantumSystemDefinitionError`` and nothing else, with exactly one problem,
   at the path of the mistake (or its entry's, for a required key deleted).
3. Two mistakes in different entries are two problems, one at each path: for
   each two entries, one mistake drawn in each.

A mistake is a required key deleted, a key misspelled or added, a value of
another JSON type, a number out of its range, or an index that names nothing.
A misspelled key may be reported at the misspelling or at the key it misspells.

The reader breaks the promise for a few families of mistakes, alone or in
twos, today. Each is in
``_KNOWN`` with its issue: the properties leave its mistakes out,
``test_each_known_failure_still_fails`` checks that they still fail (a fix must
remove its entry), and ``test_a_known_failure`` keeps one small file of each as
a strict xfail example.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import QuantumSystemDefinitionError
from cudaq_pulse._system import _Reader
from cudaq_pulse.quantum_systems import (
    Coupling,
    DispersiveReadout,
    MicrowaveDrive,
    PhysicalQudit,
    ResidualZZ,
)
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.property_settings import examples

pytestmark = pytest.mark.level2

# ── Valid system data ────────────────────────────────────────────────────────


def _maybe(values: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    return st.none() | values


def _between(low: float, high: float) -> st.SearchStrategy[float]:
    return st.floats(min_value=low, max_value=high, allow_nan=False, allow_infinity=False)


_confusions = st.tuples(_between(0.0, 0.2), _between(0.0, 0.2)).map(
    lambda error: [[1.0 - error[0], error[0]], [error[1], 1.0 - error[1]]]
)
_readouts = st.builds(
    DispersiveReadout,
    frequency_hz=_maybe(_between(6.5e9, 7.5e9)),
    dispersive_shift_hz=_maybe(_between(-2e6, -1e5)),
    linewidth_hz=_maybe(_between(1e5, 5e6)),
    efficiency=_between(0.1, 1.0),
    confusion=_maybe(_confusions),
    depletion_ns=_maybe(_between(50.0, 2000.0)),
)
_drives = st.builds(MicrowaveDrive, amplitude_scale_rad_per_ns=_between(0.01, 1.0))


@st.composite
def _qudits(draw: st.DrawFn, index: int) -> PhysicalQudit:
    """A qudit with each optional field given or left at its default."""
    optional = {}
    for name, values in (
        ("anharmonicity_hz", _between(-4e8, -1e8)),
        ("label", st.sampled_from(["q", "data ", "aux "]).map(lambda prefix: f"{prefix}{index}")),
        ("drive", _drives),
        ("readout", _readouts),
        ("t2_echo_us", _between(1.0, 400.0)),
        ("thermal_population", _between(0.0, 0.2)),
    ):
        if draw(st.booleans()):
            optional[name] = draw(values)
    frequency, t1, t2_star = (draw(_between(*r)) for r in ((4e9, 6e9), (1.0, 400.0), (1.0, 400.0)))
    return PhysicalQudit(index, frequency, t1, t2_star, **optional)


@st.composite
def systems(draw: st.DrawFn) -> pulse.QuantumSystem:
    """A built quantum system of two or three qudits, listed in any order with
    any indices, with or without couplings, residual ZZ entries, a layout and
    a control system of one or two controllers."""
    indices = draw(st.lists(st.integers(0, 5), min_size=2, max_size=3, unique=True))
    pairs = [(a, b) for n, a in enumerate(indices) for b in indices[n + 1 :]]
    couplings = draw(st.lists(st.sampled_from(pairs), unique=True))
    residual_zz = draw(st.lists(st.sampled_from(pairs), unique=True, max_size=2))
    control = None
    if draw(st.booleans()):
        split = draw(st.integers(1, len(indices)))
        control = pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    drive_lines=lines,
                    readout_lines=draw(st.lists(st.sampled_from(lines), unique=True)),
                    instruction_cycles=draw(st.integers(1, 4)),
                    min_idle_cycles=draw(st.integers(0, 8)),
                    max_pulses=draw(_maybe(st.integers(1, 1000))),
                )
                for lines in (indices[:split], indices[split:])
                if lines
            ]
        )
    return pulse.quantum_system(
        name=draw(st.text("abcxyz", min_size=1, max_size=6)),
        qudits={i: draw(_qudits(i)) for i in indices},
        couplings=[Coupling(pair, draw(_maybe(_between(1e5, 1e7)))) for pair in couplings],
        residual_zz=[ResidualZZ(pair, draw(_between(-1e5, 1e5))) for pair in residual_zz],
        layout=draw(_maybe(st.permutations(indices))),
        control_system=control,
    )


def _file(qs: pulse.QuantumSystem) -> dict[str, Any]:
    """The data of *qs*'s system file, as ``json.load`` reads it."""
    return json.loads(json.dumps(qs.as_dict()))


# ── Mistakes ─────────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class _Key:
    """What a key of a system file holds: the JSON kinds it takes, whether its
    entry must give it, and a number out of its range."""

    kinds: frozenset[str]
    required: bool = False
    out_of_range: float | None = None


def _key(*kinds: str, required: bool = False, out_of_range: float | None = None) -> _Key:
    return _Key(frozenset(kinds), required, out_of_range)


# A value of each JSON kind, given to a key that does not take that kind. A key
# of whole numbers is also given 1.5, and a key that takes no null is given null.
_NUMBER, _INT, _TEXT, _BOOL = "number", "int", "text", "bool"
_LIST, _MAPPING, _NULL = "list", "mapping", "null"
_OF_KIND: Mapping[str, Any] = {
    _NUMBER: 2.5,
    _TEXT: "x",
    _LIST: [1],
    _MAPPING: {"a": 1},
    _BOOL: True,
}

# The keys of each kind of entry. A qudit's frequency may be null: whether a
# null is a mistake depends on the other qudits, which give theirs one way.
_QUDIT = {
    "index": _key(_INT, required=True, out_of_range=-1),
    "frequency_hz": _key(_NUMBER, _NULL, required=True, out_of_range=-1.0),
    "anharmonicity_hz": _key(_NUMBER, _NULL),
    "t1_us": _key(_NUMBER, _MAPPING, required=True, out_of_range=-1.0),
    "t2_star_us": _key(_NUMBER, _MAPPING, required=True, out_of_range=-1.0),
    "label": _key(_TEXT),
    "drive": _key(_MAPPING, _NULL),
    "readout": _key(_MAPPING, _NULL),
    "t2_echo_us": _key(_NUMBER, _MAPPING, _NULL, out_of_range=-1.0),
    "thermal_population": _key(_NUMBER, out_of_range=1.5),
}
_DRIVE = {
    "kind": _key(_TEXT, required=True),
    "amplitude_scale_rad_per_ns": _key(_NUMBER, _NULL, out_of_range=-1.0),
}
_READOUT = {
    "kind": _key(_TEXT, required=True),
    "frequency_hz": _key(_NUMBER, _NULL, out_of_range=-1.0),
    "dispersive_shift_hz": _key(_NUMBER, _NULL),
    "linewidth_hz": _key(_NUMBER, _NULL, out_of_range=-1.0),
    # efficiency may be null: left out, it is 0.5, or the amplifier chain's.
    "efficiency": _key(_NUMBER, _NULL, out_of_range=1.5),
    "confusion": _key(_LIST, _NULL),
    "depletion_ns": _key(_NUMBER, _NULL, out_of_range=-1.0),
}
_COUPLING = {
    "qudits": _key(_LIST, required=True),
    "strength_hz": _key(_NUMBER, _NULL, required=True),
}
_RESIDUAL_ZZ = {"qudits": _key(_LIST, required=True), "rate_hz": _key(_NUMBER, required=True)}
_COUNT = _key(_INT, out_of_range=-1)
_CONTROLLER = {
    "clock_ghz": _key(_NUMBER, _NULL, out_of_range=-1.0),
    "cycles_per_timestep": _key(_INT, out_of_range=0),
    "instruction_cycles": _key(_INT, out_of_range=0),
    "min_idle_cycles": _COUNT,
    "sample_rate_ghz": _key(_NUMBER, _NULL, out_of_range=-1.0),
    "waveform_memory_samples": _key(_INT, _NULL, out_of_range=-1),
    "max_frequencies_per_line": _key(_INT, _NULL, out_of_range=0),
    "detectors": _key(_MAPPING),
    "detector_recovery_cycles": _COUNT,
    "feedback_latency_cycles": _COUNT,
    "max_pulses": _key(_INT, _NULL, out_of_range=-1),
    "max_fine_delay_ns": _key(_NUMBER, out_of_range=-1.0),
    "alignment_tolerance_cycles": _key(_NUMBER, out_of_range=-1.0),
    "supports_timeouts": _key(_BOOL),
    "drive_lines": _key(_LIST),
    "readout_lines": _key(_LIST),
    "clock_skew_cycles": _COUNT,
    "supports": _key(_LIST, _NULL),
    "backend": _key(_TEXT, _MAPPING, _NULL),
    "model": _key(_TEXT, _NULL),
    "version": _key(_TEXT, _NULL),
}
# The sections of the file that hold entries, by the key that holds them.
_SECTIONS = {
    "couplings": _key(_LIST),
    "residual_zz": _key(_LIST),
    "layout": _key(_LIST, _NULL),
    "control_system": _key(_MAPPING, _NULL),
}
# The first index that names no qudit of a small system.
_NOTHING = 90


@dataclasses.dataclass(frozen=True)
class Mistake:
    """One mistake in a system file's data, made at *key* of what is at the
    path *at*: the key deleted, misspelled as *value*, or given *value*
    (an added key is a key given a value). *paths* are the paths its one
    problem may be at."""

    what: str
    at: str
    key: str | int
    value: Any
    paths: tuple[str, ...]

    @property
    def entry(self) -> str:
        """The entry the mistake is in: ``qudits[1]`` for a mistake in that
        qudit or its readout, ``layout``, ``control_system.controllers[0]``."""
        path = self.at or str(self.key)
        found = re.match(r"control_system\.controllers\[\d+\]|[a-z_]+(\[\d+\])?", path)
        assert found is not None, path
        return found.group(0)

    def apply(self, data: Mapping[str, Any]) -> dict[str, Any]:
        """A copy of *data* with the mistake made."""
        broken = copy.deepcopy(dict(data))
        held = _at(broken, self.at)
        if self.what == "deleted":
            del held[self.key]
        elif self.what == "misspelled":
            held[self.value] = held.pop(self.key)
        else:
            held[self.key] = self.value
        return broken

    def __str__(self) -> str:
        where = f"{self.at}: " if self.at else ""
        return (
            f"{where}{self.key!r} {self.what} {self.value!r}, expected at {' or '.join(self.paths)}"
        )


def _at(data: Any, path: str) -> Any:
    for key, index in re.findall(r"([A-Za-z_]+)|\[(\d+)\]", path):
        data = data[key] if key else data[int(index)]
    return data


def _entries(data: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, _Key]]]:
    """The path of each entry of *data* and the keys of its kind."""
    yield "", {key: spec for key, spec in _SECTIONS.items() if key in data}
    for i, qudit in enumerate(data["qudits"]):
        yield f"qudits[{i}]", _QUDIT
        for member, keys in (("drive", _DRIVE), ("readout", _READOUT)):
            if qudit.get(member) is not None:
                yield f"qudits[{i}].{member}", keys
    for section, keys in (("couplings", _COUPLING), ("residual_zz", _RESIDUAL_ZZ)):
        for i in range(len(data.get(section, ()))):
            yield f"{section}[{i}]", keys
    if data.get("control_system") is not None:
        yield "control_system", {"controllers": _key(_LIST)}
        for i in range(len(data["control_system"]["controllers"])):
            yield f"control_system.controllers[{i}]", _CONTROLLER


def _path(at: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{at}[{key}]"
    return f"{at}.{key}" if at else key


def _misspelt(key: str) -> str:
    return key + key[-1]


def mistakes(data: Mapping[str, Any]) -> list[Mistake]:
    """Every mistake tried on *data*, the data of a valid system file."""
    found = []
    for at, keys in _entries(data):
        held = _at(data, at)
        for key, spec in keys.items():
            path = _path(at, key)
            if key in held:
                if spec.required:
                    found.append(Mistake("deleted", at, key, None, (path, at)))
                misspelt = _misspelt(key)
                found.append(Mistake("misspelled", at, key, misspelt, (_path(at, misspelt), path)))
            wrong = [v for kind, v in _OF_KIND.items() if kind not in spec.kinds]
            if _INT in spec.kinds:
                wrong = [v for v in wrong if v != _OF_KIND[_NUMBER]] + [1.5]
            if _NULL not in spec.kinds:
                wrong.append(None)
            if spec.out_of_range is not None:
                wrong.append(spec.out_of_range)
            found.extend(Mistake("given", at, key, value, (path,)) for value in wrong)
        found.append(Mistake("given", at, "unknown_key", 1, (_path(at, "unknown_key"),)))
    lists = [
        f"{s}[{i}].qudits"
        for s in ("couplings", "residual_zz")
        for i in range(len(data.get(s, ())))
    ]
    if data.get("layout") is not None:
        lists.append("layout")
    if data.get("control_system") is not None:
        for c in range(len(data["control_system"]["controllers"])):
            lists += [
                f"control_system.controllers[{c}].{n}" for n in ("drive_lines", "readout_lines")
            ]
    # Each list names its own missing index, so that two mistakes never name one.
    for nothing, at in enumerate(lists, start=_NOTHING):
        for i in range(len(_at(data, at))):
            found.append(Mistake("given", at, i, nothing, (_path(at, i),)))
    return found


def _problems(data: Mapping[str, Any]) -> list[str] | None:
    """The paths of the problems of *data*, or ``None`` when it reads."""
    try:
        pulse.QuantumSystem.from_dict(data)
    except QuantumSystemDefinitionError as error:
        return [problem.path for problem in error.problems]
    return None


# ── Known failures ───────────────────────────────────────────────────────────


def _qudit_index(mistake: Mistake) -> bool:
    return re.fullmatch(r"qudits\[\d+\]", mistake.at) is not None and mistake.key == "index"


def _named(data: Mapping[str, Any], index: Any, *, wiring: bool) -> bool:
    """Whether a coupling or residual ZZ entry of *data* names qudit *index*,
    or with *wiring*, the layout or a controller's line."""
    named = [i for s in ("couplings", "residual_zz") for e in data.get(s, ()) for i in e["qudits"]]
    if wiring:
        named += data.get("layout") or ()
        for controller in (data.get("control_system") or {}).get("controllers", ()):
            named += controller["drive_lines"] + controller["readout_lines"]
    return index in named


def _index_not_whole(mistake: Mistake, data: Mapping[str, Any]) -> bool:
    """A qudit given an index that is no whole number. A true is 1 and a false
    0: where a qudit listed before it has that index and no coupling or
    residual ZZ entry names it, the reader refuses it as a duplicate, at its
    path."""
    if not _qudit_index(mistake) or mistake.what != "given" or type(mistake.value) is int:
        return False
    if type(mistake.value) is bool:
        position = int(re.findall(r"\d+", mistake.at)[0])
        earlier = [qudit["index"] for qudit in data["qudits"][:position]]
        index = _at(data, mistake.at)["index"]
        return mistake.value not in earlier or _named(data, index, wiring=False)
    return True


def _index_left_out(mistake: Mistake, data: Mapping[str, Any]) -> bool:
    """A qudit whose index is deleted, misspelled or negative, while another
    entry names it: a coupling or residual ZZ entry, or for an index that is
    gone, also the layout or a controller's line."""
    if not _qudit_index(mistake) or (mistake.what == "given" and type(mistake.value) is not int):
        return False
    return _named(data, _at(data, mistake.at)["index"], wiring=mistake.what != "given")


def _pair_key_misspelled(mistake: Mistake, data: Mapping[str, Any]) -> bool:
    return (
        re.fullmatch(r"(couplings|residual_zz)\[\d+\]", mistake.at) is not None
        and mistake.what == "misspelled"
    )


def _component_unchecked(mistake: Mistake, data: Mapping[str, Any]) -> bool:
    if mistake.what != "given":
        return False
    if mistake.at.endswith(".drive"):
        return mistake.key == "amplitude_scale_rad_per_ns"
    return mistake.at.endswith(".readout") and (
        mistake.key in ("depletion_ns", "confusion")
        or (mistake.key == "frequency_hz" and isinstance(mistake.value, dict))
    )


def _section_not_list(mistake: Mistake, data: Mapping[str, Any]) -> bool:
    lists = (("", "couplings"), ("", "residual_zz"), ("control_system", "controllers"))
    return mistake.what == "given" and (mistake.at, mistake.key) in lists


def _controller_field(mistake: Mistake, data: Mapping[str, Any]) -> bool:
    return (
        re.fullmatch(r"control_system\.controllers\[\d+\]", mistake.at) is not None
        and mistake.what == "given"
        and mistake.key in _CONTROLLER
    )


def _controller_unchecked(mistake: Mistake, data: Mapping[str, Any]) -> bool:
    return _controller_field(mistake, data) and mistake.key == "supports_timeouts"


def _wiring_unchecked(mistakes: tuple[Mistake, ...], data: Mapping[str, Any]) -> bool:
    """An index in the layout or a controller's lines that names nothing,
    beside a mistake that leaves the reader with no quantum system to check
    them against: a qudit's value, or an entry naming a qudit that is not there."""
    wiring = [m for m in mistakes if _wiring(m)]
    others = [m for m in mistakes if m not in wiring]
    return (
        len(wiring) == 1
        and len(others) == 1
        and _Reader(None).quantum_system(others[0].apply(data)) is None
    )


def _index_shared(mistakes: tuple[Mistake, ...], data: Mapping[str, Any]) -> bool:
    """Two qudits given one index, which the reader keys them by: of two
    qudits whose index is -1, it reads, and reports, only the later."""
    return (
        len(mistakes) == 2
        and all(_qudit_index(m) and m.what == "given" for m in mistakes)
        and mistakes[0].value == mistakes[1].value
    )


@dataclasses.dataclass(frozen=True)
class _Known:
    """A family of mistakes that the reader does not report as one problem
    each, at its path, today, and the issue that tracks it. *matches* takes
    the mistakes, one or two, and the data they are made in."""

    issue: str
    title: str
    matches: Callable[[tuple[Mistake, ...], Mapping[str, Any]], bool]


def _alone(matches: Callable[[Mistake, Mapping[str, Any]], bool]) -> Any:
    return lambda mistakes, data: len(mistakes) == 1 and matches(mistakes[0], data)


# In order: mistakes are in the first family that matches them.
_KNOWN = (
    _Known(
        "#955",
        "a qudit index that is not an int crashes the reader or is reported at name",
        _alone(_index_not_whole),
    ),
    _Known(
        "#990",
        "a qudit read without its index is reported again at each entry that names it",
        _alone(_index_left_out),
    ),
    _Known(
        "#992",
        "a misspelled key of a coupling or residual ZZ entry is reported twice",
        _alone(_pair_key_misspelled),
    ),
    _Known(
        "#993",
        "three drive and readout values go unchecked; confusion is located at the readout",
        _alone(_component_unchecked),
    ),
    _Known(
        "#991",
        "couplings, residual_zz or controllers that is not a list crashes the reader",
        _alone(_section_not_list),
    ),
    _Known(
        "#993",
        "a controller's supports_timeouts is not checked: any value reads",
        _alone(_controller_unchecked),
    ),
    _Known(
        "#988",
        "qudits given one index are read as one: only the later is read and reported",
        _index_shared,
    ),
    _Known(
        "#989",
        "the layout and the controllers' lines are not checked when a qudit or entry has a problem",
        _wiring_unchecked,
    ),
)


def _known(mistakes: tuple[Mistake, ...], data: Mapping[str, Any]) -> _Known | None:
    """The known failure that *mistakes*, made together in *data*, are, or ``None``."""
    return next((known for known in _KNOWN if known.matches(mistakes, data)), None)


def _tried(data: Mapping[str, Any]) -> list[Mistake]:
    """The mistakes the properties try alone on *data*: all but the known failures."""
    return [mistake for mistake in mistakes(data) if _known((mistake,), data) is None]


def _independent(mistake: Mistake) -> bool:
    """Whether the properties try *mistake* beside another. A qudit index of
    true or false is tried only alone: it is 1 or 0, and so a duplicate of
    another qudit's index or not, depending on the other mistake."""
    return not (_qudit_index(mistake) and type(mistake.value) is bool)


def _wiring(mistake: Mistake) -> bool:
    return re.fullmatch(r"layout|.*_lines", mistake.at) is not None


def _overlap(a: Mistake, b: Mistake) -> bool:
    """Whether *a* and *b* are in one entry, or in an entry and a part of it."""
    outer, inner = sorted((a.entry, b.entry), key=len)
    return inner == outer or inner.startswith((f"{outer}[", f"{outer}."))


def _made(mistakes: tuple[Mistake, ...], data: Mapping[str, Any]) -> dict[str, Any]:
    for mistake in mistakes:
        data = mistake.apply(data)
    return dict(data)


def _each_once(paths: list[str], mistakes: tuple[Mistake, ...]) -> bool:
    """Whether *paths* are one problem for each of *mistakes*, at its path."""
    return len(paths) == len(mistakes) and all(
        sum(path in mistake.paths for path in paths) == 1 for mistake in mistakes
    )


def _paths(data: Mapping[str, Any]) -> list[str]:
    """The paths of the problems of *data*, which must raise
    ``QuantumSystemDefinitionError`` and nothing else."""
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    return [problem.path for problem in raised.value.problems]


def _still_fails(mistakes: tuple[Mistake, ...], data: Mapping[str, Any]) -> None:
    try:
        paths = _problems(_made(mistakes, data))
    except (TypeError, ValueError):
        return
    known = _known(mistakes, data)
    assert known is not None
    assert paths is None or not _each_once(paths, mistakes), (
        f"{'; '.join(map(str, mistakes))}: one problem each, at its path, now. Remove "
        f"{known.issue} from _KNOWN and its examples from _EXAMPLES."
    )


def _by_entry(mistakes: list[Mistake]) -> dict[str, list[Mistake]]:
    entries: dict[str, list[Mistake]] = {}
    for mistake in mistakes:
        entries.setdefault(mistake.entry, []).append(mistake)
    return entries


def _pairs(data: Mapping[str, Any], rng: Any) -> Iterator[tuple[Mistake, Mistake]]:
    """For each two entries of *data*, neither in the other, one mistake in
    each that the properties try together."""
    entries = list(_by_entry([m for m in _tried(data) if _independent(m)]).values())
    for i, first in enumerate(entries):
        for second in entries[i + 1 :]:
            if not _overlap(first[0], second[0]):
                yield rng.choice(first), rng.choice(second)


# ── Properties ───────────────────────────────────────────────────────────────


@given(qs=systems())
@settings(max_examples=examples(100))
def test_a_valid_file_reads_back_equal(qs):
    data = _file(qs)
    read = pulse.QuantumSystem.from_dict(data)
    assert read == qs
    assert read.fingerprint == qs.fingerprint
    assert read.as_dict() == data


@given(qs=systems())
@settings(max_examples=examples(25))
def test_one_mistake_is_one_problem_at_its_path(qs):
    data = _file(qs)
    for mistake in _tried(data):
        paths = _paths(mistake.apply(data))
        assert _each_once(paths, (mistake,)), f"{mistake}; problems at {paths}"


@given(qs=systems(), rng=st.randoms(use_true_random=False))
@settings(max_examples=examples(25))
def test_two_mistakes_in_different_entries_are_two_problems(qs, rng):
    data = _file(qs)
    for pair in _pairs(data, rng):
        if _known(pair, data) is None:
            paths = _paths(_made(pair, data))
            assert _each_once(paths, pair), f"{pair[0]}; {pair[1]}; problems at {paths}"


@given(qs=systems(), rng=st.randoms(use_true_random=False))
@settings(max_examples=examples(25))
def test_each_known_failure_still_fails(qs, rng):
    data = _file(qs)
    for mistake in mistakes(data):
        if _known((mistake,), data) is not None:
            _still_fails((mistake,), data)
    for pair in _pairs(data, rng):
        if _known(pair, data) is not None:
            _still_fails(pair, data)


# ── Known failures, each as one small file ──────────────────────────────────

_SMALL = pulse.quantum_system(
    name="small",
    qudits={
        0: PhysicalQudit(
            0,
            5.0e9,
            50.0,
            30.0,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=0.3),
            readout=DispersiveReadout(frequency_hz=7.0e9),
        ),
        1: PhysicalQudit(1, 5.1e9, 50.0, 30.0),
    },
    couplings=[Coupling((0, 1), 3.0e6)],
    layout=[0, 1],
    control_system=pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[0, 1])]),
)
_FIRST = "control_system.controllers[0]"
# One case of each known failure in _SMALL, by a name for its test.
_EXAMPLES = {
    "index-a-list": (Mistake("given", "qudits[0]", "index", [1], ("qudits[0].index",)),),
    "index-a-string": (Mistake("given", "qudits[0]", "index", "x", ("qudits[0].index",)),),
    "index-deleted": (
        Mistake("deleted", "qudits[0]", "index", None, ("qudits[0].index", "qudits[0]")),
    ),
    "coupling-key-misspelled": (
        Mistake(
            "misspelled",
            "couplings[0]",
            "strength_hz",
            "strength_hzz",
            ("couplings[0].strength_hzz", "couplings[0].strength_hz"),
        ),
    ),
    "drive-scale-a-string": (
        Mistake(
            "given",
            "qudits[0].drive",
            "amplitude_scale_rad_per_ns",
            "x",
            ("qudits[0].drive.amplitude_scale_rad_per_ns",),
        ),
    ),
    "readout-confusion-a-string": (
        Mistake("given", "qudits[0].readout", "confusion", "x", ("qudits[0].readout.confusion",)),
    ),
    "couplings-null": (Mistake("given", "", "couplings", None, ("couplings",)),),
    "supports-timeouts-a-string": (
        Mistake("given", _FIRST, "supports_timeouts", "x", (f"{_FIRST}.supports_timeouts",)),
    ),
    "index-negative-twice": (
        Mistake("given", "qudits[0]", "index", -1, ("qudits[0].index",)),
        Mistake("given", "qudits[1]", "index", -1, ("qudits[1].index",)),
    ),
    "layout-beside-a-qudit": (
        Mistake("given", "qudits[1]", "t1_us", -1.0, ("qudits[1].t1_us",)),
        Mistake("given", "layout", 0, 91, ("layout[0]",)),
    ),
}


def _strict_xfail(name: str, mistakes: tuple[Mistake, ...]) -> Any:
    known = _known(mistakes, _file(_SMALL))
    reason = f"{known.issue}: {known.title}" if known else "not a known failure"
    return pytest.param(mistakes, id=name, marks=pytest.mark.xfail(strict=True, reason=reason))


@pytest.mark.parametrize("mistakes", [_strict_xfail(*example) for example in _EXAMPLES.items()])
def test_a_known_failure(mistakes):
    assert _each_once(_paths(_made(mistakes, _file(_SMALL))), mistakes)


def test_each_known_failure_has_an_example():
    data = _file(_SMALL)
    tried = mistakes(data)
    assert all(mistake in tried for example in _EXAMPLES.values() for mistake in example)
    families = [_known(example, data) for example in _EXAMPLES.values()]
    assert None not in families
    assert {known.issue for known in families} == {known.issue for known in _KNOWN}
