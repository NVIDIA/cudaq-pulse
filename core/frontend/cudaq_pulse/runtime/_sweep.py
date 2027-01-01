# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweeps: ``simulate`` given arrays for float parameters.

``simulate(kernel, qudit, np.linspace(0, 0.4, 41))`` simulates the kernel
once per value, as a NumPy ufunc maps over its arguments: the arrays given
for float parameters broadcast together under NumPy's rules, and every
other argument (qudits, ints, scalars) is the same for every member. A
``list[float]`` parameter takes a list as one value; an array of two or
more dimensions given for it sweeps its leading axes, its last axis the
list of each member.

Loaded only for a call that may sweep: ``simulate`` looks at the class of
each argument and comes here for a list, a tuple or an array, unless each
goes to a ``list[float]`` parameter as its one list
(``simulate._may_sweep``); a call without one runs as it did.

The members share one compilation: each is the kernel's call with its own
values, which binds them to the module the first compiled
(``ScheduledKernel.bind`` does the same). They are simulated together
where ``simulate`` can (``simulate._simulate_members``): their states
stacked, one RK4 step for all of them. ``SweepResult`` holds each member's
``SimulationResult``, and its readers return arrays over the sweep's shape.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from types import EllipsisType
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._errors import (
    IndexOutOfRangeError,
    InvalidTypeError,
    InvalidValueError,
    PulseError,
    _count,
    _hide,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    import numpy.typing as npt

    from .._device import Qudit
    from .simulate import Branch, Measurement, SimulationResult

__all__ = ["SweepResult"]

# What a swept argument is: one value per member (float), one list per
# member (list[float]), or an int parameter (which a sweep does not sweep).
_FLOAT, _LIST, _INT = "float", "list[float]", "int"


def _is_int_annotation(annotation: Any, scope: dict[str, Any]) -> bool:
    if annotation is int:
        return True
    if isinstance(annotation, str):
        if annotation == "int":
            return True
        try:
            return eval(annotation, scope) is int
        except Exception:
            return False
    return False


def _kinds(program: Any, count: int) -> tuple[list[str | None], list[str]]:
    """The kind of the parameter each of *count* positional arguments of
    *program* goes to (``_FLOAT``, ``_LIST`` or None), and its name."""
    from ..compiler import ScheduledKernel
    from ..kernel import _kernel

    if isinstance(program, ScheduledKernel):
        if not program.parameters:
            # The module of one call takes no arguments: simulate refuses them.
            return [None] * count, [""] * count
        # A module's arguments are the values of its float parameters.
        given = list(program.parameters)
        given += [f"argument {i}" for i in range(len(given), count)]
        return [_FLOAT] * count, given[:count]
    kernel = getattr(program, "kernel", program)
    fn = getattr(kernel, "__pulse_kernel_fn__", None)
    if fn is None:
        # Not a kernel: simulate refuses it.
        return [None] * count, [""] * count
    kinds_by_index = getattr(kernel, "_kinds", {})
    names_all = getattr(kernel, "_names", ())
    annotations = getattr(fn, "__annotations__", {})
    scope = getattr(fn, "__globals__", {})
    code = fn.__code__
    positional = code.co_argcount
    kinds: list[str | None] = []
    names: list[str] = []
    for i in range(count):
        kind = kinds_by_index.get(i) if i < positional else None
        name = names_all[i] if i < len(names_all) else f"argument {i}"
        if kind == _kernel._FLOAT:
            kinds.append(_FLOAT)
        elif kind == _kernel._VECTOR:
            kinds.append(_LIST)
        elif i < positional and _is_int_annotation(annotations.get(name), scope):
            kinds.append(_INT)
        else:
            kinds.append(None)
        names.append(name)
    return kinds, names


def _swept_array(value: Any, kind: str | None, name: str) -> npt.NDArray[np.float64] | None:
    """*value* as the array a sweep takes for a parameter of *kind*, or None
    where it is one value."""
    if kind is None:
        return None
    if kind == _INT:
        if isinstance(value, np.ndarray) and value.ndim == 0:
            # An array of no dimensions is one value, left to the kernel.
            return None
        raise InvalidTypeError(
            f"{name!r} is an int parameter, which a sweep does not sweep; got {_shown(value)}. "
            "Sweep a float parameter instead (e.g. duration_ns: float, then "
            "wait(line, duration_ns * pulse.ns)), or call simulate once per value"
        )
    if kind == _FLOAT and isinstance(value, np.ndarray) and value.ndim == 0:
        # An array of no dimensions is one value, whatever its class.
        return None
    if kind == _LIST and (
        not isinstance(value, np.ndarray) or isinstance(value, np.matrix) or value.ndim < 2
    ):
        # A list, a tuple or an array of one dimension is one value of a
        # list[float] parameter (a matrix too: the kernel names what it
        # takes); an array of lists sweeps its leading axes.
        if not isinstance(value, np.ndarray) and any(
            isinstance(v, (list, tuple, np.ndarray)) for v in value
        ):
            raise InvalidTypeError(
                f"{name!r} is a list[float] parameter, which takes a list of numbers as "
                f"one value; got a list of lists, {_shown(value)}. To sweep it, give an "
                "array of two or more dimensions, np.array(...), whose last axis is each "
                "member's list"
            )
        return None
    if isinstance(value, np.ma.MaskedArray):
        raise InvalidTypeError(
            f"a sweep of {name!r} takes a plain array, not a masked one, whose masked "
            "values would be simulated too; give value.compressed() for the values not "
            "masked, or value.filled(x)"
        )
    # A bool is refused, as it is for a float argument, and None is no number.
    try:
        held = value if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    except ValueError:
        held = np.empty(0)
    if held.dtype.kind in "bO":
        for v in held.ravel():
            # Converting a NumPy complex scalar to float drops its imaginary part.
            if isinstance(v, (complex, np.complexfloating)):
                raise InvalidTypeError(
                    f"a sweep of {name!r} takes real numbers; got {_shown(value)}, which "
                    "holds a complex number"
                )
            if v is None or isinstance(v, (bool, np.bool_)):
                raise InvalidTypeError(
                    f"a sweep of {name!r} takes real numbers; got {_shown(value)}, which "
                    f"holds {'None' if v is None else 'a bool'}"
                )
    try:
        given = np.asarray(value)
        if given.dtype.kind == "c":
            raise TypeError
        array = np.asarray(given, dtype=float)
    except (TypeError, ValueError):
        raise InvalidTypeError(
            f"a sweep of {name!r} takes real numbers; got {_shown(value)}, which are not all "
            "real numbers (a list or array of lists of different lengths is not an array)"
        ) from None
    if kind == _FLOAT and array.ndim == 0:
        return None
    return array


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


class _Sweep:
    """The members of a sweep: each one's arguments, and the sweep's shape."""

    __slots__ = ("members", "shape")

    def __init__(self, members: list[tuple[Any, ...]], shape: tuple[int, ...]) -> None:
        self.members = members
        self.shape = shape


def swept(program: Any, args: tuple[Any, ...]) -> _Sweep | None:
    """The sweep of a call ``simulate(program, *args)``, or None where no
    float parameter is given an array: the call is simulated as one."""
    kinds, names = _kinds(program, len(args))
    arrays: dict[int, npt.NDArray[np.float64]] = {}
    for i, value in enumerate(args):
        if isinstance(value, (list, tuple, np.ndarray)):
            array = _swept_array(value, kinds[i], names[i])
            if array is not None:
                finite = np.isfinite(array)
                if not finite.all():
                    index = tuple(
                        int(axis) for axis in np.unravel_index(finite.argmin(), array.shape)
                    )
                    bad = float(array[index])
                    member = index if kinds[i] == _FLOAT else index[:-1]
                    kernel = getattr(program, "kernel", program)
                    name = getattr(kernel, "__name__", "simulate")
                    raise InvalidValueError(
                        f"{name}(): the sweep of {names[i]!r} holds {bad!r} at index {member}; "
                        "a float argument must be a finite number"
                    )
                arrays[i] = array
    if not arrays:
        return None
    shapes = {i: a.shape if kinds[i] == _FLOAT else a.shape[:-1] for i, a in arrays.items()}
    try:
        shape = np.broadcast_shapes(*shapes.values())
    except ValueError:
        given = ", ".join(f"{names[i]} {shapes[i]}" for i in shapes)
        raise InvalidValueError(
            f"the swept arguments do not broadcast together: {given}. Arrays broadcast as "
            "NumPy's do: give arrays of the same shape, or a grid from np.meshgrid (or "
            "a[:, None] against b) to sweep every pair"
        ) from None
    if 0 in shape:
        given = ", ".join(f"{names[i]} {shapes[i]}" for i in shapes)
        raise InvalidValueError(f"the sweep has no members: {given}")
    spread = {
        i: np.broadcast_to(a, shape if kinds[i] == _FLOAT else (*shape, a.shape[-1]))
        for i, a in arrays.items()
    }
    members = []
    for index in np.ndindex(shape):
        values = list(args)
        for i, a in spread.items():
            values[i] = float(a[index]) if kinds[i] == _FLOAT else a[index].tolist()
        members.append(tuple(values))
    return _Sweep(members, shape)


def _stacked(values: list[Any], shape: tuple[int, ...]) -> Any:
    """The members' *values* over the sweep's *shape*: a number array, or a
    number array with the values' own axes after the sweep's, where every
    value is a number or an array of one shape; otherwise an array of
    objects; a dict of them by key where every value is a dict of the same
    keys; a ``SweepResult`` where every value is a ``SimulationResult``."""
    from .simulate import SimulationResult

    first = values[0]
    if isinstance(first, SimulationResult) and all(isinstance(v, SimulationResult) for v in values):
        return SweepResult(values, shape)
    if isinstance(first, dict) and all(
        isinstance(v, dict) and v.keys() == first.keys() for v in values
    ):
        return {key: _stacked([v[key] for v in values], shape) for key in first}
    try:
        arrays = [np.asarray(v) for v in values]
    except Exception:
        arrays = []
    if arrays and all(
        a.dtype != object and a.shape == arrays[0].shape and a.dtype.kind in "biufc" for a in arrays
    ):
        return np.stack(arrays).reshape((*shape, *arrays[0].shape))
    out = np.empty(len(values), dtype=object)
    for k, v in enumerate(values):
        out[k] = v
    return out.reshape(shape)


def _emptied(one: Any, shape: tuple[int, ...]) -> Any:
    """What a reader gives a sweep of no members, of *shape*: *one*, what it
    gives a sweep of one member, without that member."""
    if isinstance(one, dict):
        return {key: _emptied(value, shape) for key, value in one.items()}
    if isinstance(one, SweepResult):
        return SweepResult([], shape, one._first)
    return one[:0].reshape((*shape, *one.shape[1:]))


# The error for *index*, which NumPy refused with *refused* for a sweep of
# *shape*.
def _bad_index(index: Any, shape: tuple[int, ...], refused: IndexError) -> PulseError:
    for part in index if isinstance(index, tuple) else (index,):
        if part is None or part is Ellipsis or isinstance(part, slice):
            continue
        if np.size(part) and np.asarray(part).dtype.kind not in "biu":
            wrong = part
            if isinstance(part, Sequence) and not isinstance(part, str):
                wrong = next((i for i in part if not hasattr(i, "__index__")), part)
            return InvalidTypeError(
                "a sweep is indexed by an int, a slice or a tuple of them, got "
                f"{type(wrong).__name__}: its members, of shape {shape}, are in the order of "
                "the swept values"
            )
    said = str(refused)
    if found := re.match(r"too many indices.* but (\d+) were indexed", said):
        takes = "1 index" if len(shape) == 1 else f"{len(shape)} indices"
        return IndexOutOfRangeError(
            f"the sweep has shape {shape}: it takes {takes}, got {found[1]}"
        )
    if found := re.match(r"index (-?\d+) is out of bounds for axis (\d+)", said):
        axis = int(found[2])
        n = shape[axis]
        indexed = f"indexed 0 to {n - 1} (or -{n} to -1)" if n else "with no members"
        if len(shape) > 1:
            return IndexOutOfRangeError(
                f"sweep index {found[1]} is out of range on axis {axis}: the sweep has shape "
                f"{shape}, that axis {indexed}"
            )
        has = f"{_count(n, 'member')}, {indexed}" if n else "no members"
        return IndexOutOfRangeError(f"sweep index {found[1]} is out of range: the sweep has {has}")
    return IndexOutOfRangeError(f"the sweep has shape {shape}: {said}")


class SweepResult:
    """The results of a sweep: ``simulate`` given an array for a float
    parameter simulates the program once per value, and returns one of
    these.

    ``shape`` is the sweep's shape, the shape the swept arrays broadcast to;
    ``result[i]`` (``result[i, j]`` for a grid) is that member's
    ``SimulationResult``, as ``simulate`` gives it for that member's values
    alone, and a slice is the sweep of the members it takes. Iterating
    gives the members along the first axis. Its readers read every member
    and return arrays over the sweep's shape:

    - ``level_populations(qudit)``: the sweep's shape, then one entry per
      level;
    - ``level_population(level, qudit)``: the sweep's shape;
    - ``density_matrix``: the sweep's shape, then the matrix's two axes;
    - ``gate_error(gate)`` and ``leakage()``: the sweep's shape;
      ``pauli_error(gate)``: a dict by Pauli label of arrays of the sweep's
      shape;
    - every other reader of ``SimulationResult`` (``records``,
      ``true_records``, ``returned``, ``errors``, ``counts``, ``times_ns``,
      ``acceptance``, ``measurements``, ``branches``, ``code_state(qudit)``,
      ``iq``, ``iq_trace(measurement)``) gives the members' values over the
      sweep's shape: a number array where they are numbers or arrays of
      one shape (``records`` with shots), an array of objects otherwise
      (``branches``, ``records`` without shots);
    - ``postselect(keep)``: the sweep of each member's post-selected
      result.

    ``qudits`` and ``dims`` are those of every member. A selection that
    takes no member, as a mask may, keeps both, and its readers return
    arrays of no entries.

    Example::

        @pulse.kernel
        def rabi(qudit, amplitude: float):
            drive_line = get_drive_line(qudit)
            drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))

        system = pulse.quantum_system("transmon_surface17")
        sweep = pulse.simulate(rabi, system.qudits[0], np.linspace(0, 0.4, 41))
        sweep.shape                  # (41,)
        sweep.level_population(1)    # an array of 41 populations
        sweep[16].level_population(1)  # member 16 alone: amplitude 0.16
    """

    __slots__ = ("_first", "_indices", "_members", "shape")

    shape: tuple[int, ...]

    def __init__(
        self,
        members: list[SimulationResult],
        shape: tuple[int, ...],
        first: SimulationResult | None = None,
    ) -> None:
        # A member's callback can refer back to the sweep through its globals.
        # An object array hides that cycle from Python's garbage collector.
        self._members = tuple(members)
        # What every member shares is read of the first: for a selection of no
        # members, *first*, the first of the sweep it was taken from.
        self._first: Any = members[0] if members else first
        self._indices = np.arange(len(members)).reshape(shape)
        self.shape = tuple(shape)

    @property
    def size(self) -> int:
        """The number of members."""
        return len(self._members)

    @property
    def ndim(self) -> int:
        """The number of the sweep's axes."""
        return len(self.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __iter__(self) -> Iterator[SimulationResult | SweepResult]:
        """The members along the first axis: each member's
        ``SimulationResult`` for a sweep of one dimension; for a grid, the
        ``SweepResult`` of each row, one dimension fewer. A type does not
        say how many dimensions a sweep has, so each is typed as either."""
        for k in range(self.shape[0]):
            yield self[k]

    # A type does not say how many dimensions a sweep has. An int is typed
    # as it reads a sweep of one dimension, a member (on a grid it takes a
    # row, a SweepResult); a tuple may take a member or a sweep of them.
    @overload
    def __getitem__(
        self, index: slice | EllipsisType | list[Any] | npt.NDArray[Any] | None
    ) -> SweepResult: ...
    @overload
    def __getitem__(self, index: int | np.integer[Any]) -> SimulationResult: ...
    @overload
    def __getitem__(self, index: tuple[Any, ...]) -> SimulationResult | SweepResult: ...
    def __getitem__(self, index: Any) -> SimulationResult | SweepResult:
        try:
            found = self._indices[index]
        except IndexError as refused:
            raise _bad_index(index, self.shape, refused) from None
        if isinstance(found, np.ndarray):
            return SweepResult([self._members[k] for k in found.flat], found.shape, self._first)
        member: SimulationResult = self._members[found]
        return member

    def _each(self, read: Callable[[SimulationResult], Any]) -> Any:
        if not self._members:
            return _emptied(_stacked([read(self._first)], (1,)), self.shape)
        return _stacked([read(m) for m in self._members], self.shape)

    @property
    def qudits(self) -> tuple[int, ...]:
        """The qudits every member models (``SimulationResult.qudits``)."""
        found: tuple[int, ...] = self._first.qudits
        return found

    @property
    def dims(self) -> tuple[int, ...]:
        """The levels of each qudit, in every member (``SimulationResult.dims``)."""
        found: tuple[int, ...] = self._first.dims
        return found

    @property
    def density_matrix(self) -> npt.NDArray[np.complex128]:
        """Each member's density matrix: the sweep's shape, then the
        matrix's two axes."""
        found: npt.NDArray[np.complex128] = self._each(lambda m: m.density_matrix)
        return found

    def level_populations(self, qudit: int | Qudit | None = None) -> npt.NDArray[np.float64]:
        """Each member's ``level_populations(qudit)``: the sweep's shape,
        then one entry per level of *qudit*."""
        found: npt.NDArray[np.float64] = self._each(lambda m: m.level_populations(qudit))
        return found

    def level_population(
        self, level: int, qudit: int | Qudit | None = None
    ) -> npt.NDArray[np.float64]:
        """Each member's ``level_population(level, qudit)``, over the
        sweep's shape."""
        found: npt.NDArray[np.float64] = self._each(lambda m: m.level_population(level, qudit))
        return found

    def gate_error(self, gate: Any) -> npt.NDArray[np.float64]:
        """Each member's ``gate_error(gate)``, over the sweep's shape."""
        found: npt.NDArray[np.float64] = self._each(lambda m: m.gate_error(gate))
        return found

    def leakage(self) -> npt.NDArray[np.float64]:
        """Each member's ``leakage()``, over the sweep's shape."""
        found: npt.NDArray[np.float64] = self._each(lambda m: m.leakage())
        return found

    def pauli_error(self, gate: Any) -> dict[str, npt.NDArray[np.float64]]:
        """Each member's ``pauli_error(gate)``: by Pauli label, an array
        over the sweep's shape."""
        found: dict[str, npt.NDArray[np.float64]] = self._each(lambda m: m.pauli_error(gate))
        return found

    @property
    def measurements(self) -> npt.NDArray[Any]:
        """Each member's ``measurements``, a list, over the sweep's shape:
        an array of objects (of numbers, with a last axis of no entries,
        where no member measures)."""
        found: npt.NDArray[Any] = self._each(lambda m: m.measurements)
        return found

    @property
    def branches(self) -> npt.NDArray[np.object_]:
        """Each member's ``branches``, a list, over the sweep's shape."""
        found: npt.NDArray[np.object_] = self._each(lambda m: m.branches)
        return found

    @property
    def records(self) -> npt.NDArray[Any]:
        """Each member's ``records``: with shots, the sweep's shape, then a
        row per shot and a column per measurement; an array of objects
        where the members hold no records (``None`` each) or records of
        different shapes."""
        found: npt.NDArray[Any] = self._each(lambda m: m.records)
        return found

    @property
    def true_records(self) -> npt.NDArray[Any]:
        """Each member's ``true_records``, shaped as ``records``."""
        found: npt.NDArray[Any] = self._each(lambda m: m.true_records)
        return found

    @property
    def times_ns(self) -> npt.NDArray[np.float64]:
        """Each member's ``times_ns``: the sweep's shape, then the start
        and the end."""
        found: npt.NDArray[np.float64] = self._each(lambda m: m.times_ns)
        return found

    @property
    def acceptance(self) -> npt.NDArray[np.float64]:
        """Each member's ``acceptance``, over the sweep's shape."""
        found: npt.NDArray[np.float64] = self._each(lambda m: m.acceptance)
        return found

    def postselect(self, keep: Callable[[Branch], bool], /) -> SweepResult:
        """The sweep of each member's ``postselect(keep)``, of the same
        shape."""
        found: SweepResult = self._each(lambda m: m.postselect(keep))
        return found

    @property
    def returned(self) -> npt.NDArray[Any] | dict[Any, Any]:
        """Each member's ``returned`` over the sweep's shape: an array of
        the sweep's shape, then each member's own axes (one entry per shot
        for a returned measurement); for a kernel that returns a dict, a
        dict of such arrays by its keys; an array of objects where the
        members return nothing (``None`` each) or values that do not
        stack."""
        found: npt.NDArray[Any] | dict[Any, Any] = self._each(lambda m: m.returned)
        return found

    @property
    def errors(self) -> npt.NDArray[Any] | dict[Any, Any]:
        """Each member's ``errors`` over the sweep's shape, an array or a
        dict of arrays as ``returned`` is; an array of objects (``None``
        each) for a kernel that returns no expectation."""
        found: npt.NDArray[Any] | dict[Any, Any] = self._each(lambda m: m.errors)
        return found

    @property
    def counts(self) -> npt.NDArray[Any] | dict[Any, Any]:
        """Each member's ``counts`` over the sweep's shape, an array or a
        dict of arrays as ``returned`` is; an array of objects (``None``
        each) for a kernel that returns no expectation."""
        found: npt.NDArray[Any] | dict[Any, Any] = self._each(lambda m: m.counts)
        return found

    def code_state(self, qudit: int | Qudit | None = None) -> npt.NDArray[np.object_]:
        """Each member's ``code_state(qudit)``, a ``CodeState``, over the
        sweep's shape."""
        found: npt.NDArray[np.object_] = self._each(lambda m: m.code_state(qudit))
        return found

    @property
    def iq(self) -> npt.NDArray[Any]:
        """Each member's ``iq``: the sweep's shape, then a row per shot and
        a column per measurement, complex; an array of objects where the
        members keep different numbers of shots, as after ``postselect``."""
        found: npt.NDArray[Any] = self._each(lambda m: m.iq)
        return found

    def iq_trace(self, measurement: int | Measurement) -> npt.NDArray[Any]:
        """Each member's ``iq_trace(measurement)``: the sweep's shape, then
        a row per shot and a column per sample, complex; an array of
        objects where the members keep different numbers of shots."""
        found: npt.NDArray[Any] = self._each(lambda m: m.iq_trace(measurement))
        return found

    def __reduce__(self) -> tuple[Any, ...]:
        return SweepResult, (list(self._members), self.shape, self._first)

    def __repr__(self) -> str:
        return (
            f"<SweepResult of {self.size} member{'s' if self.size != 1 else ''}, shape "
            f"{self.shape}, qudits {self.qudits}, dims {self.dims}>"
        )


def lowered_members(program: Any, sweep: _Sweep) -> list[Any]:
    """Each member's program: the kernel's call with its values (the
    compilation the first makes is the one every other binds its values
    to), or a module bound with them."""
    from ..compiler import ScheduledKernel

    if isinstance(program, ScheduledKernel):
        return [program.bind(values) for values in sweep.members]
    return [program.lower(*values) for values in sweep.members]


def simulated(program: Any, sweep: _Sweep, **options: Any) -> SweepResult:
    """``simulate(program, *args, **options)`` of a call whose arguments
    sweep: every member's result, simulated together where ``simulate``
    can (``simulate._simulate_members``), else one by one."""
    from ._state import _SharedStart
    from .simulate import _ORIGIN_OPTIONS, _Members, _Origin, _simulate_lowered, _UnbatchedError

    lowered = lowered_members(program, sweep)
    # The start every member takes, checked once for all of them.
    if options["initial_state"] is not None:
        options = {**options, "initial_state": _SharedStart(options["initial_state"])}
    members = _Members(options["initial_state"], lowered)
    together = {**options, "initial_state": members}
    try:
        first = _simulate_lowered(lowered[0], **together)
    except _UnbatchedError:
        first = None
    results = members.results
    if results is None:
        results = [_simulate_lowered(each, **options) for each in lowered]
    elif len(results) > 1:
        # What the model put on the result it returned (CatModel its own
        # model, for code_state) goes on every member's.
        assert first is results[0]
        added = vars(first).keys() - vars(results[1]).keys()
        for result in results[1:]:
            for key in added:
                vars(result)[key] = vars(first)[key]
    kept = tuple(options[name] for name in _ORIGIN_OPTIONS)
    for each, result in zip(lowered, results, strict=True):
        generic = each._generic
        result._origin = _Origin(
            (
                each if generic is None else generic,
                None if generic is None else each.arguments,
                options["t_end"],
                *kept,
            )
        )
    return SweepResult(results, sweep.shape)
