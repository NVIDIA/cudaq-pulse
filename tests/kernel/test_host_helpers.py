# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Python helper called in a rolled loop: one whose code is known to
change nothing keeps the loop rolled; any other, and any that touches
NumPy, has the loop written out, from the state before it."""

from __future__ import annotations

import builtins
import cmath
import codecs
import enum
import io
import itertools
import math
import random
import types
import warnings

import numpy as np
import pytest
from cudaq_pulse.kernel import _host_helpers
from cudaq_pulse.kernel._host_helpers import changes_nothing
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.ops import drive, get_drive_line, square

from tests._handles import Q

CAL = {"amp": 0.125, "levels": [1, 2, 4]}
SCALE = np.float64(0.5)
ARRAY = np.array([0.25, 0.5])
COUNT = {"n": 0}
SEEN: list[int] = []
STEP = 0
LEVEL: object = 3


class _Counter:
    def __init__(self):
        self.n = 0

    def bump(self):
        self.n += 1
        return self.n / 4


COUNTER = _Counter()


def _arithmetic(i):
    return 0.1 + 0.01 * i


def _math_and_cmath(i):
    return math.sqrt(0.25 + i) * math.cos(0.0) * abs(cmath.exp(1j * math.pi)) * math.pi / math.tau


def _reads_a_dict(i):
    return CAL["amp"] * (2 + i)


def _reads_a_list(i):
    return max([level * 0.1 for level in CAL["levels"]]) + i


def _builds_its_own(n):
    total = 0
    made = []
    for j in range(n + 3):
        total += j
        made.append(j)
    made[0] = total
    return sum(made) / 100


def _calls_a_helper(i):
    return _arithmetic(i) + _builds_its_own(i)


def _has_a_default(i, table=(0.1, 0.2)):
    return table[i]


def _recurses(n):
    return 0.25 if n <= 0 else _recurses(n - 1)


def _even(n):
    return 0.25 if n <= 0 else _odd(n - 1)


def _odd(n):
    return 0.5 if n <= 0 else _even(n - 1)


def _formats(i):
    return len(f"{i:04d}" + "-".join(["a", "b"])) / 16


def _counts_in_a_dict(_):
    COUNT["n"] += 1
    return COUNT["n"] / 4


def _appends_to_a_list(_):
    SEEN.append(1)
    return len(SEEN) / 4


def _rebinds_a_global(_):
    global STEP
    STEP += 1
    return STEP / 4


def _calls_a_method(_):
    return COUNTER.bump()


def _calls_one_that_counts(i):
    return _counts_in_a_dict(i)


def _draws(_):
    return random.random()


def _changes_its_argument(values):
    values.append(len(values))
    return len(values) / 8


def _reads_its_argument(values):
    return values[0] + len(values) / 8


def _reads_a_name(i):
    return LEVEL + i  # type: ignore[operator]


def _loop_calling(helper, argument=0):
    def loop_test(q0):
        d0 = get_drive_line(q0)
        for _ in range(3):
            drive(d0, square(16, helper(argument)))

    return compile_kernel_bytecode(loop_test, unroll_threshold=0)(Q[0])


def _amplitudes(ir):
    return [op.attrs["amplitude"] for op in ir.ops if op.kind == "pulse.square"]


def _is_rolled(ir):
    kinds = [op.kind for op in ir.ops]
    return kinds.count("pulse.drive") == 1 and "scf.for_end" in kinds


def _is_written_out(ir):
    kinds = [op.kind for op in ir.ops]
    return kinds.count("pulse.drive") == 3 and not any(kind.startswith("scf.") for kind in kinds)


_KEEPS = [
    _arithmetic,
    _math_and_cmath,
    _reads_a_dict,
    _reads_a_list,
    _builds_its_own,
    _calls_a_helper,
    _has_a_default,
    _recurses,
    _even,
    _formats,
]


@pytest.mark.parametrize("helper", _KEEPS)
def test_a_helper_that_changes_nothing_keeps_the_loop_rolled(helper):
    ir = _loop_calling(helper)
    assert _is_rolled(ir)
    assert _amplitudes(ir) == [helper(0)]


@pytest.mark.parametrize(
    "helper",
    [
        _counts_in_a_dict,
        _appends_to_a_list,
        _rebinds_a_global,
        _calls_a_method,
        _calls_one_that_counts,
    ],
)
def test_a_helper_that_changes_state_has_the_loop_written_out_from_the_state_before_it(
    helper, monkeypatch
):
    monkeypatch.setitem(COUNT, "n", 0)
    monkeypatch.setattr(COUNTER, "n", 0)
    monkeypatch.setattr(f"{__name__}.STEP", 0)
    monkeypatch.setattr(f"{__name__}.SEEN", [])
    ir = _loop_calling(helper)
    assert _amplitudes(ir) == [0.25, 0.5, 0.75]
    assert _is_written_out(ir)


def test_a_helper_that_draws_a_random_number_has_the_loop_written_out():
    ir = _loop_calling(_draws)
    assert len(set(_amplitudes(ir))) == 3
    assert _is_written_out(ir)


def test_a_helper_that_changes_a_list_it_is_given_has_the_loop_written_out():
    ir = _loop_calling(_changes_its_argument, [])
    assert _amplitudes(ir) == [0.125, 0.25, 0.375]
    assert _is_written_out(ir)


def test_a_helper_that_reads_a_list_it_is_given_keeps_the_loop_rolled():
    ir = _loop_calling(_reads_its_argument, [0.25, 0.5])
    assert _amplitudes(ir) == [0.5]
    assert _is_rolled(ir)


LEVELS = {"low": 0.1, "high": 0.3}


def _amplitude(name, scale=1.0):
    return LEVELS[name] * scale * math.cos(0.0)


def test_the_helper_of_the_user_guide_keeps_the_loop_rolled():
    def loop_test(q0):
        d0 = get_drive_line(q0)
        for _ in range(1000):
            drive(d0, square(16, _amplitude("low")))

    ir = compile_kernel_bytecode(loop_test, unroll_threshold=0)(Q[0])
    assert _amplitudes(ir) == [0.1]


def test_a_helper_called_with_keywords_keeps_the_loop_rolled():
    def scaled(i, *, by=1.0):
        return (0.1 + i) * by

    def loop_test(q0):
        d0 = get_drive_line(q0)
        for _ in range(3):
            drive(d0, square(16, scaled(0, by=2.0)))

    ir = compile_kernel_bytecode(loop_test, unroll_threshold=0)(Q[0])
    assert _is_rolled(ir)
    assert _amplitudes(ir) == [0.2]


# NumPy: a helper that touches it at all is not known, as before this check.


def _calls_numpy(i):
    return float(np.sqrt(0.25 + i))


def _reads_a_numpy_scalar(i):
    return CAL["amp"] * (2 + i) * float(SCALE)


def _reads_a_numpy_array(i):
    return float(ARRAY[i])


def _reads_a_numpy_constant(i):
    return i + np.pi / 8


def _makes_an_array(i):
    return float(np.zeros(2)[0]) + 0.25 + i


def _writes_through_out(i):
    made = np.zeros(2)
    np.add(made, i, out=made)
    return float(made[0]) + 0.25


def _takes_the_norm(i):
    return float(np.linalg.norm([0.6, 0.8])) / 4 + i


_NUMPY = [
    _calls_numpy,
    _reads_a_numpy_scalar,
    _reads_a_numpy_array,
    _reads_a_numpy_constant,
    _makes_an_array,
    _writes_through_out,
    _takes_the_norm,
]


@pytest.mark.parametrize("helper", _NUMPY)
def test_a_helper_that_touches_numpy_has_the_loop_written_out(helper):
    assert changes_nothing(helper, [0], None) is False
    ir = _loop_calling(helper)
    assert _is_written_out(ir)
    assert _amplitudes(ir) == [helper(0)] * 3


@pytest.mark.parametrize(
    "argument", [np.float64(0.25), np.int64(1), np.zeros(2), (np.float64(0.25),), [np.int64(1)]]
)
def test_a_helper_given_a_numpy_object_is_not_known_to_change_nothing(argument):
    assert changes_nothing(_arithmetic, [argument], None) is False
    assert changes_nothing(_arithmetic, [], {"i": argument}) is False


# Two closures of one code object are two functions.


def _calling(fn):
    def call(i):
        return fn(i)

    return call


_CALLS_ARITHMETIC = _calling(_arithmetic)
_CALLS_RECURSIVE = _calling(_recurses)
_CALLS_COUNTING = _calling(_counts_in_a_dict)
_CALLS_A_METHOD = _calling(COUNTER.bump)


def _calls_two_harmless_closures(i):
    return _CALLS_ARITHMETIC(i) + _CALLS_RECURSIVE(i)


def _calls_a_harmless_closure_then_one_that_counts(i):
    return _CALLS_ARITHMETIC(i) * 0 + _CALLS_COUNTING(i)


def _calls_a_closure_that_counts_then_a_harmless_one(i):
    return _CALLS_COUNTING(i) + _CALLS_ARITHMETIC(i) * 0


def _calls_a_harmless_closure_then_one_of_a_method(i):
    return _CALLS_ARITHMETIC(i) * 0 + _CALLS_A_METHOD()


def test_closures_of_one_code_object_are_each_read_with_their_own_cells():
    assert _CALLS_ARITHMETIC.__code__ is _CALLS_COUNTING.__code__
    assert changes_nothing(_calls_two_harmless_closures, [0], None) is True
    assert changes_nothing(_calls_a_harmless_closure_then_one_that_counts, [0], None) is False
    assert changes_nothing(_calls_a_closure_that_counts_then_a_harmless_one, [0], None) is False
    assert changes_nothing(_calls_a_harmless_closure_then_one_of_a_method, [0], None) is False


@pytest.mark.parametrize(
    "helper",
    [
        _calls_a_harmless_closure_then_one_that_counts,
        _calls_a_closure_that_counts_then_a_harmless_one,
    ],
)
def test_a_closure_that_changes_state_beside_a_harmless_one_has_the_loop_written_out(
    helper, monkeypatch
):
    monkeypatch.setitem(COUNT, "n", 0)
    ir = _loop_calling(helper)
    assert _amplitudes(ir) == [0.25, 0.5, 0.75]
    assert _is_written_out(ir)


# NumPy objects that the earlier check took as data or as computing.

ND_INDEX = np.ndindex(64)
ND_ITER = np.nditer(np.arange(64.0))
ND_ENUMERATE = np.ndenumerate(np.arange(64.0))
FLAT = np.arange(64.0).flat
VECTORIZED = np.vectorize(_counts_in_a_dict)
FROM_PYFUNC = np.frompyfunc(_counts_in_a_dict, 1, 1)
POLY = np.poly1d([1.0, 0.25])
POLYNOMIAL = np.polynomial.Polynomial([0.25, 1.0])
BUFFER = io.BytesIO()


def _advances_ndindex(_):
    return (next(ND_INDEX)[0] + 1) / 4


def _advances_nditer(_):
    return (float(next(ND_ITER)) + 1) / 4


def _advances_ndenumerate(_):
    return (float(next(ND_ENUMERATE)[1]) + 1) / 4


def _advances_flat(_):
    return (float(next(FLAT)) + 1) / 4


def _advances_its_argument(it):
    return (next(it)[0] + 1) / 4


def _calls_a_vectorized_function(i):
    return float(VECTORIZED(i))


def _calls_the_function_of_a_vectorized_one(i):
    return VECTORIZED.pyfunc(i)


def _calls_a_ufunc_of_a_function(i):
    return float(FROM_PYFUNC(i))


def _calls_its_argument(fn):
    return float(fn(0))


def _calls_a_poly1d(i):
    return float(POLY(i))


def _calls_a_polynomial(i):
    return float(POLYNOMIAL(i))


def _reads_the_clock(i):
    return i + int(np.datetime64("now").astype(int)) % 2


def _saves(i):
    np.save(BUFFER, np.zeros(1))
    return i + 0.25


def _saves_to_a_path(i):
    np.save("helper_saves.npy", np.zeros(1))
    return i + 0.25


def _draws_from_numpy(_):
    return float(np.random.rand())


def _draws_from_a_generator_of_numpy(_):
    return float(np.random.default_rng().random())


_NUMPY_STATE = [
    (_advances_ndindex, [0]),
    (_advances_nditer, [0]),
    (_advances_ndenumerate, [0]),
    (_advances_flat, [0]),
    (_advances_its_argument, [np.ndindex(8)]),
    (_calls_a_vectorized_function, [0]),
    (_calls_the_function_of_a_vectorized_one, [0]),
    (_calls_a_ufunc_of_a_function, [0]),
    (_calls_its_argument, [np.frompyfunc(_counts_in_a_dict, 1, 1)]),
    (_calls_its_argument, [np.vectorize(_counts_in_a_dict)]),
    (_calls_a_poly1d, [0]),
    (_calls_a_polynomial, [0]),
    (_reads_the_clock, [0]),
    (_saves, [0]),
    (_saves_to_a_path, [0]),
    (_draws_from_numpy, [0]),
    (_draws_from_a_generator_of_numpy, [0]),
]


@pytest.mark.parametrize(
    ("helper", "args"), _NUMPY_STATE, ids=[f"{h.__name__}" for h, _ in _NUMPY_STATE]
)
def test_numpy_iterators_callables_clocks_and_files_are_not_known(helper, args):
    assert changes_nothing(helper, args, None) is False


def test_numpy_matlib_is_not_known():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlib = pytest.importorskip("numpy.matlib")

    def draws(_):
        return float(matlib.rand(1, 1)[0, 0])

    def draws_through_numpy(_):
        return float(np.matlib.rand(1, 1)[0, 0])

    assert changes_nothing(draws, [0], None) is False
    assert changes_nothing(draws_through_numpy, [0], None) is False


@pytest.mark.parametrize(
    "helper",
    [
        _advances_ndindex,
        _advances_nditer,
        _advances_ndenumerate,
        _advances_flat,
        _calls_the_function_of_a_vectorized_one,
        _calls_a_ufunc_of_a_function,
    ],
)
def test_a_helper_that_changes_state_through_numpy_has_the_loop_written_out(helper, monkeypatch):
    monkeypatch.setitem(COUNT, "n", 0)
    monkeypatch.setattr(f"{__name__}.ND_INDEX", np.ndindex(64))
    monkeypatch.setattr(f"{__name__}.ND_ITER", np.nditer(np.arange(64.0)))
    monkeypatch.setattr(f"{__name__}.ND_ENUMERATE", np.ndenumerate(np.arange(64.0)))
    monkeypatch.setattr(f"{__name__}.FLAT", np.arange(64.0).flat)
    ir = _loop_calling(helper)
    assert _amplitudes(ir) == [0.25, 0.5, 0.75]
    assert _is_written_out(ir)


# The check always answers.


def test_a_list_or_a_dict_that_holds_itself_is_read_once():
    ring: list[object] = [0.25, 0.5]
    ring.append(ring)
    table: dict[str, object] = {"k": 1}
    table["self"] = table
    table["ring"] = ring
    assert changes_nothing(_reads_its_argument, [ring], None) is True
    assert changes_nothing(_reads_its_argument, [table], None) is True
    assert changes_nothing(_arithmetic, [], {"i": table}) is True
    assert changes_nothing(_changes_its_argument, [ring], None) is False


def test_a_helper_whose_default_holds_itself_keeps_the_loop_rolled():
    ring: list[object] = [0.25]
    ring.append(ring)

    def first(i, table=ring):
        return table[i]

    ir = _loop_calling(first)
    assert _is_rolled(ir)
    assert _amplitudes(ir) == [0.25]


def test_deeply_nested_data_is_read_without_recursion():
    deep: object = 1
    for _ in range(3000):
        deep = (deep,)
    assert changes_nothing(_arithmetic, [deep], None) is True
    deeper: object = 1
    for _ in range(100_000):
        deeper = [deeper]
    # More items than one check reads: not known.
    assert changes_nothing(_arithmetic, [deeper], None) is False
    assert changes_nothing(_arithmetic, [list(range(100_000))], None) is False


def test_helpers_that_call_themselves_or_each_other_are_read_once():
    assert changes_nothing(_recurses, [3], None) is True
    assert changes_nothing(_even, [3], None) is True

    def counts_down(n):
        return _counts_in_a_dict(n) if n <= 0 else counts_down(n - 1)

    assert changes_nothing(counts_down, [3], None) is False


def test_a_chain_of_more_helpers_than_one_check_reads_is_not_known():
    def chain(length):
        scope: dict[str, object] = {}
        exec("def f0(i):\n    return i\n", scope)
        for k in range(1, length):
            exec(f"def f{k}(i):\n    return f{k - 1}(i)\n", scope)
        return scope[f"f{length - 1}"]

    assert changes_nothing(chain(_host_helpers._HELPER_LIMIT), [1], None) is True
    assert changes_nothing(chain(_host_helpers._HELPER_LIMIT + 1), [1], None) is False


class _Lies:
    """Says it is an int."""

    @property
    def __class__(self):
        return int


class _Raises:
    def __getattr__(self, name):
        raise RuntimeError(name)

    def __hash__(self):
        raise RuntimeError

    def __eq__(self, other):
        raise RuntimeError

    def __len__(self):
        raise RuntimeError

    def __bool__(self):
        raise RuntimeError

    def __iter__(self):
        raise RuntimeError

    def __call__(self, *args):
        raise RuntimeError


class _RaisingList(list):  # type: ignore[type-arg]
    def __len__(self):
        raise RuntimeError

    def __iter__(self):
        raise RuntimeError


class _RaisingDict(dict):  # type: ignore[type-arg]
    def __len__(self):
        raise RuntimeError

    def keys(self):
        raise RuntimeError

    def values(self):
        raise RuntimeError

    def __bool__(self):
        raise RuntimeError


class _RaisingMeta(type):
    def __hash__(cls):
        raise RuntimeError

    def __eq__(cls, other):
        raise RuntimeError

    def __instancecheck__(cls, instance):
        raise RuntimeError

    def __subclasscheck__(cls, subclass):
        raise RuntimeError


class _OddClass(metaclass=_RaisingMeta):
    pass


class _Level(enum.IntEnum):
    LOW = 1


class _MyInt(int):
    pass


class _MyTuple(tuple):  # type: ignore[type-arg]
    pass


class _LookalikeError(Exception):
    __module__ = "builtins"

    def __init__(self, *args):
        super().__init__(*args)
        COUNT["n"] += 1


def _generator():
    yield 1


_ODD = {
    "lies about its class": _Lies(),
    "raises on everything": _Raises(),
    "list subclass that raises": _RaisingList([1]),
    "dict subclass that raises": _RaisingDict(k=1),
    "class whose metaclass raises": _OddClass,
    "instance of that class": _OddClass(),
    "int enum": _Level.LOW,
    "int subclass": _MyInt(1),
    "tuple subclass": _MyTuple((1,)),
    "class that says it is a builtin": _LookalikeError,
    "module": math,
    "bound method": COUNTER.bump,
    "method of a list": SEEN.append,
    "iterator": iter([1]),
    "generator": _generator(),
    "code object": _arithmetic.__code__,
    "cell": _CALLS_ARITHMETIC.__closure__[0],  # type: ignore[index]
    "frame": types.FrameType,
    "bytearray": bytearray(b"a"),
    "memoryview": memoryview(b"a"),
    "object": object(),
    "builtin not in the list": getattr,
    "exec": exec,
    "type": type,
    "open": open,
}


def _with_global(value):
    """``_reads_a_name`` with *value* behind its global name."""
    return types.FunctionType(_reads_a_name.__code__, {"LEVEL": value})


def _with_default(value):
    def helper(i, held=value):
        return i

    return helper


def _with_kwdefault(value):
    def helper(i, *, held=value):
        return i

    return helper


def _with_cell(value):
    def helper(i):
        return value if i else i

    return helper


@pytest.mark.parametrize("name", list(_ODD))
def test_an_object_the_check_does_not_recognise_is_not_known_wherever_it_is_held(name):
    odd = _ODD[name]
    assert changes_nothing(_arithmetic, [odd], None) is False
    assert changes_nothing(_arithmetic, [1], {"k": odd}) is False
    for held in (odd, (odd,), [odd], {"k": odd}, (1, [2, {"k": (odd,)}])):
        assert changes_nothing(_arithmetic, [held], None) is False
        assert changes_nothing(_with_global(held), [1], None) is False
        assert changes_nothing(_with_default(held), [1], None) is False
        assert changes_nothing(_with_kwdefault(held), [1], None) is False
        assert changes_nothing(_with_cell(held), [1], None) is False


def test_the_same_holders_are_known_with_data():
    for held in (1, (1,), [1], {"k": 1}, (1, [2, {"k": (3,)}]), frozenset({1})):
        assert changes_nothing(_arithmetic, [held], None) is True
        assert changes_nothing(_with_global(held), [1], None) is True
        assert changes_nothing(_with_default(held), [1], None) is True
        assert changes_nothing(_with_kwdefault(held), [1], None) is True
        assert changes_nothing(_with_cell(held), [1], None) is True


def test_what_is_not_a_plain_function_is_not_known():
    for fn in (COUNTER.bump, _Raises(), _Lies(), len, math.cos, int, None, _OddClass):
        assert changes_nothing(fn, [1], None) is False


def test_a_function_with_odd_parts_is_not_known():
    def helper(i, *, by=1):
        return i * by

    assert changes_nothing(helper, [1], None) is True
    helper.__kwdefaults__ = _RaisingDict(by=1)
    assert changes_nothing(helper, [1], None) is False

    class Scope(dict):  # type: ignore[type-arg]
        def get(self, *args):
            raise RuntimeError

    assert (
        changes_nothing(types.FunctionType(_reads_a_name.__code__, Scope(LEVEL=1)), [1], None)
        is False
    )
    # A name that is not there, and a cell that is not filled.
    assert changes_nothing(types.FunctionType(_reads_a_name.__code__, {}), [1], None) is False

    def unfilled():
        def reads(i):
            return later + i

        known = changes_nothing(reads, [1], None)
        later = 1
        return known, changes_nothing(reads, [1], None), later

    assert unfilled() == (False, True, 1)


class _HidesItsItems(tuple):  # type: ignore[type-arg]
    def __iter__(self):
        return iter(())


class _SaysItIsEmpty(tuple):  # type: ignore[type-arg]
    def __bool__(self):
        return False


@pytest.mark.parametrize("hides", [_HidesItsItems, _SaysItIsEmpty])
def test_defaults_and_a_closure_that_are_not_plain_tuples_are_not_known(hides):
    def appends(x=1, acc=[]):  # noqa: B006
        acc.append(x)
        return len(acc) / 4

    def reads(x=1, table=()):
        return x + len(table)

    assert changes_nothing(appends, [], None) is False
    assert changes_nothing(reads, [], None) is True
    appends.__defaults__ = hides((1, []))
    reads.__defaults__ = hides((1, ()))
    assert changes_nothing(appends, [], None) is False
    assert changes_nothing(reads, [], None) is False

    cells = hides(_CALLS_COUNTING.__closure__)
    counting = types.FunctionType(_CALLS_COUNTING.__code__, globals(), "call", None, cells)
    assert changes_nothing(counting, [0], None) is False

    def loop_test(q0):
        d0 = get_drive_line(q0)
        for _ in range(3):
            drive(d0, square(16, appends()))

    ir = compile_kernel_bytecode(loop_test, unroll_threshold=0)(Q[0])
    assert _amplitudes(ir) == [0.25, 0.5, 0.75]
    assert _is_written_out(ir)


class _HashesLikeInt(type):
    def __hash__(cls):
        return hash(int)

    def __eq__(cls, other):
        return True


class _Pops(metaclass=_HashesLikeInt):
    def pop(self):
        COUNT["n"] += 1
        return COUNT["n"] / 4


class _Interrupts(type):
    def __hash__(cls):
        raise KeyboardInterrupt

    def __eq__(cls, other):
        raise KeyboardInterrupt


class _Interrupting(metaclass=_Interrupts):
    pass


POPS = _Pops()


def _pops_a_default(i, held=POPS):
    return held.pop()


# By name: collecting the tests must not hash or compare these.
_OWN_METACLASS = {
    "says it is int": POPS,
    "interrupts": _Interrupting(),
    "class that says it is int": _Pops,
    "class that interrupts": _Interrupting,
}


@pytest.mark.parametrize("name", list(_OWN_METACLASS))
def test_an_object_whose_class_has_a_metaclass_of_its_own_is_not_known(name):
    odd = _OWN_METACLASS[name]
    assert changes_nothing(_arithmetic, [odd], None) is False
    assert changes_nothing(_arithmetic, [1], {"k": odd}) is False
    for held in (odd, (odd,), [odd], {"k": odd}):
        assert changes_nothing(_arithmetic, [held], None) is False
        assert changes_nothing(_with_global(held), [1], None) is False
        assert changes_nothing(_with_default(held), [1], None) is False
        assert changes_nothing(_with_kwdefault(held), [1], None) is False
        assert changes_nothing(_with_cell(held), [1], None) is False


def test_a_method_of_an_object_whose_class_says_it_is_int_has_the_loop_written_out(monkeypatch):
    monkeypatch.setitem(COUNT, "n", 0)
    assert changes_nothing(_pops_a_default, [0], None) is False
    ir = _loop_calling(_pops_a_default)
    assert _amplitudes(ir) == [0.25, 0.5, 0.75]
    assert _is_written_out(ir)


class _NamedLikeLevel:
    """A key that a lookup of the name LEVEL meets first."""

    def __hash__(self):
        return hash("LEVEL")

    def __eq__(self, other):
        COUNT["n"] += 1
        return False


def test_a_module_dict_with_a_key_that_is_not_a_string_is_not_known(monkeypatch):
    monkeypatch.setitem(COUNT, "n", 0)
    scope = {_NamedLikeLevel(): 0, "LEVEL": 1}
    reads = types.FunctionType(_reads_a_name.__code__, scope)
    asked = COUNT["n"]
    assert changes_nothing(reads, [1], None) is False
    assert COUNT["n"] == asked
    assert changes_nothing(types.FunctionType(_reads_a_name.__code__, {"LEVEL": 1}), [1], None)


# A codec or an error handler registered under a name is code of its own.


def _decodes_by_name(i):
    return len(str(b"ab", "helpercodec")) / 8 + i


def _encodes_by_name(i):
    return len(bytes("ab", "helpercodec")) / 8 + i


def _decodes_with_a_handler(i):
    return len(str(b"\xff", "ascii", "helpererrors")) / 8 + i


def _encodes_with_a_handler(i):
    return len(bytes("\xff", "ascii", "helpererrors")) / 8 + i


def _decodes_with_keywords(i):
    return len(str(b"ab", encoding="helpercodec", errors="helpererrors")) / 8 + i


def _decodes_through_a_method(i):
    return len(b"ab".decode("helpercodec")) / 8 + i


def _encodes_through_a_method(i):
    return len("ab".encode("helpercodec")) / 8 + i


def _makes_text(i):
    return len(str(i)) / 8


def _makes_bytes(i):
    return len(bytes(i + 1)) / 8


def _asks_whether_text(i):
    return isinstance(i, str) + 0.25


def _decodes_through_map(i):
    return len(next(map(str, [b"ab"], ["helpercodec"]))) / 8 + i


@pytest.mark.parametrize(
    "helper",
    [
        _decodes_by_name,
        _encodes_by_name,
        _decodes_with_a_handler,
        _encodes_with_a_handler,
        _decodes_with_keywords,
        _decodes_through_a_method,
        _encodes_through_a_method,
        _makes_text,
        _makes_bytes,
        _asks_whether_text,
        _decodes_through_map,
    ],
)
def test_a_helper_that_calls_str_or_bytes_or_names_a_codec_is_not_known(helper):
    assert changes_nothing(helper, [0], None) is False


def test_a_helper_that_runs_a_registered_codec_has_the_loop_written_out(monkeypatch):
    monkeypatch.setitem(COUNT, "n", 0)

    def decode(data, errors="strict"):
        COUNT["n"] += 1
        return "a" * COUNT["n"], len(data)

    def encode(text, errors="strict"):
        return b"", len(text)

    def search(name):
        return codecs.CodecInfo(encode, decode, name=name) if name == "helpercodec" else None

    codecs.register(search)
    try:
        ir = _loop_calling(_decodes_by_name)
    finally:
        codecs.unregister(search)
    assert _amplitudes(ir) == [0.125, 0.25, 0.375]
    assert _is_written_out(ir)


# Everything the interpreter consults to call a helper and to find what its
# names stand for: an object of another class in any of these places is
# refused, and is not asked anything.


class _Asked:
    """Hashes like the name it is given, so that a dict meets it when it
    looks that name up. Once armed, it counts whatever else it is asked,
    or raises KeyboardInterrupt."""

    def __init__(self, name, interrupts=False):
        self.name = name
        self.interrupts = interrupts
        self.armed = False
        self.asked = 0

    def __hash__(self):
        return hash(self.name)

    def _ask(self, *args):
        if self.armed:
            self.asked += 1
            if self.interrupts:
                raise KeyboardInterrupt
        return False

    __eq__ = __ne__ = __bool__ = __contains__ = _ask  # type: ignore[assignment]

    def _number(self, *args):
        self._ask()
        return 1

    __add__ = __radd__ = __len__ = __call__ = __getitem__ = _number


class _AskedText(str):
    """A string, but of a class whose comparison is its own."""

    asked = 0
    armed = False
    interrupts = False

    def __hash__(self):
        return str.__hash__(self)

    def __eq__(self, other):
        if self.armed:
            type(self).asked += 1
        return False


class _Bytes(bytes):
    pass


class _Dict(dict):  # type: ignore[type-arg]
    pass


_CONSULTED_SOURCE = """
def helper(n=0, *, k=1):
    return n + k + len(TABLE) + int(math.cos(0.0)) + 1007
"""


def _consulted(scope=None):
    """A new helper that reads a global, two builtins and a member of
    math, and has a default, a keyword default and a constant."""
    scope = {"TABLE": (1,), "math": math} if scope is None else scope
    exec(_CONSULTED_SOURCE, scope)
    return scope["helper"]


def _before(asked, name, value):
    """A dict in which a lookup of *name* meets *asked* first."""
    return {asked: 0, name: value}


def _with_code(helper, **fields):
    helper.__code__ = helper.__code__.replace(**fields)
    return helper


def _with_constant(helper, constant):
    consts = tuple(
        constant if type(c) is int and c == 1007 else c for c in helper.__code__.co_consts
    )
    assert any(new is not old for new, old in zip(consts, helper.__code__.co_consts, strict=True))
    return _with_code(helper, co_consts=consts)


def _with_closure(asked, hides=tuple):
    def make(held):
        def helper(n=0):
            return n if n else held

        return helper

    made = make(asked)
    return types.FunctionType(
        made.__code__, made.__globals__, "helper", made.__defaults__, hides(made.__closure__)
    )


def _set(helper, **attributes):
    for name, value in attributes.items():
        setattr(helper, name, value)
    return helper


# Each place, as a function that puts *asked* there and returns the helper.
_PLACES = {
    "a default": lambda w: _set(_consulted(), __defaults__=(w,)),
    "a default in a tuple": lambda w: _set(_consulted(), __defaults__=((1, w),)),
    "defaults that hide their items": lambda w: _set(
        _consulted(), __defaults__=_HidesItsItems((w,))
    ),
    "a keyword default": lambda w: _set(_consulted(), __kwdefaults__={"k": w}),
    "the name of a keyword default": lambda w: _set(
        _consulted(), __kwdefaults__=_before(w, "k", 1)
    ),
    "keyword defaults of a dict subclass": lambda w: _set(
        _consulted(), __kwdefaults__=_Dict(k=1, j=w)
    ),
    "a global": lambda w: _consulted({"TABLE": w, "math": math}),
    "a global in a list": lambda w: _consulted({"TABLE": [w], "math": math}),
    "the name of a global": lambda w: _consulted({w: 0, "TABLE": (1,), "math": math}),
    "globals of a dict subclass": lambda w: _consulted(_Dict(TABLE=(1,), math=math, other=w)),
    "a builtin": lambda w: _consulted(
        {"TABLE": (1,), "math": math, "__builtins__": {"len": w, "int": int}}
    ),
    "the name of a builtin": lambda w: _consulted(
        {"TABLE": (1,), "math": math, "__builtins__": {w: 0, "len": len, "int": int}}
    ),
    "builtins of a dict subclass": lambda w: _consulted(
        {"TABLE": (1,), "math": math, "__builtins__": _Dict(len=len, int=int, other=w)}
    ),
    "a constant": lambda w: _with_constant(_consulted(), w),
    "a constant in a tuple": lambda w: _with_constant(_consulted(), (1, (w,))),
    "a constant in a frozenset": lambda w: _with_constant(_consulted(), frozenset({w})),
    "a constant in a slice": lambda w: _with_constant(_consulted(), slice(w, None)),
    "a constant of nested code": lambda w: _with_code(
        _consulted(),
        co_consts=(
            *_consulted().__code__.co_consts,
            _with_constant(_consulted(), w).__code__,
        ),
    ),
    "constants that hide their items": lambda w: _with_code(
        _consulted(), co_consts=_HidesItsItems(_with_constant(_consulted(), w).__code__.co_consts)
    ),
    "names in a tuple subclass": lambda w: _with_code(
        _consulted(), co_names=_HidesItsItems(_consulted().__code__.co_names)
    ),
    "an exception table of a bytes subclass": lambda w: _with_code(
        _consulted(), co_exceptiontable=_Bytes(b"")
    ),
    "a cell": lambda w: _with_closure(w),
    "a closure that hides its cells": lambda w: _with_closure(w, _HidesItsItems),
    "an attribute of the function": lambda w: _set(_consulted(), held=w),
}
# The same with a key of a str subclass in place of a key of another class.
_TEXT_PLACES = {
    "the name of a keyword default": lambda w: _set(_consulted(), __kwdefaults__={w: 5, "k": 1}),
    "the name of a global": lambda w: _consulted({w: 0, "TABLE": (1,), "math": math}),
    "the name of a builtin": lambda w: _consulted(
        {"TABLE": (1,), "math": math, "__builtins__": {w: 0, "len": len, "int": int}}
    ),
}
_NAME_OF = {
    "the name of a keyword default": "k",
    "the name of a global": "TABLE",
    "the name of a builtin": "len",
}


def _reached(helper):
    """A helper that only calls *helper*."""
    scope = {"inner": helper}
    exec("def outer(n=0):\n    return inner(n)\n", scope)
    return scope["outer"]


def test_the_helper_of_these_tests_is_known_as_it_is():
    assert changes_nothing(_consulted(), [1], None) is True
    assert changes_nothing(_consulted(), [], {"n": 1}) is True
    assert changes_nothing(_reached(_consulted()), [1], None) is True
    assert _consulted()(1) == 1 + 1 + 1 + 1 + 1007
    plain = {"TABLE": (1,), "math": math, "__builtins__": {"len": len, "int": int}}
    assert changes_nothing(_consulted(plain), [1], None) is True


@pytest.mark.pairwise
@pytest.mark.parametrize("reached", [False, True], ids=["itself", "reached"])
@pytest.mark.parametrize("interrupts", [False, True], ids=["counts", "interrupts"])
@pytest.mark.parametrize("place", list(_PLACES))
def test_an_object_in_a_place_the_interpreter_consults_is_refused_and_not_asked(
    place, interrupts, reached
):
    asked = _Asked(_NAME_OF.get(place, "other"), interrupts)
    helper = _PLACES[place](asked)
    if reached:
        helper = _reached(helper)
    asked.armed = True
    try:
        known = changes_nothing(helper, [1], None)
    finally:
        asked.armed = False
    assert known is False
    assert asked.asked == 0


@pytest.mark.parametrize("reached", [False, True], ids=["itself", "reached"])
@pytest.mark.parametrize("place", list(_TEXT_PLACES))
def test_a_key_of_a_str_subclass_is_refused_and_not_asked(place, reached, monkeypatch):
    monkeypatch.setattr(_AskedText, "asked", 0)
    helper = _TEXT_PLACES[place](_AskedText(_NAME_OF[place]))
    if reached:
        helper = _reached(helper)
    monkeypatch.setattr(_AskedText, "armed", True)
    assert changes_nothing(helper, [1], None) is False
    assert _AskedText.asked == 0


@pytest.mark.parametrize("interrupts", [False, True], ids=["counts", "interrupts"])
def test_an_object_in_the_arguments_of_the_call_is_refused_and_not_asked(interrupts):
    for given in (
        lambda w: ([w], None),
        lambda w: ([[1, (w,)]], None),
        lambda w: ([1], {"k": w}),
        lambda w: ([1], _before(w, "k", 1)),
        lambda w: ([1], _Dict(k=1, j=w)),
        lambda w: (_HidesItsItems((w,)), None),
        lambda w: ((w,), None),
    ):
        asked = _Asked("k", interrupts)
        args, kwargs = given(asked)
        asked.armed = True
        try:
            known = changes_nothing(_consulted(), args, kwargs)
        finally:
            asked.armed = False
        assert known is False
        assert asked.asked == 0


@pytest.mark.parametrize("reached", [False, True], ids=["itself", "reached"])
@pytest.mark.parametrize("interrupts", [False, True], ids=["counts", "interrupts"])
@pytest.mark.parametrize("module", [math, cmath], ids=["math", "cmath"])
def test_a_key_in_the_dict_of_math_is_refused_and_not_asked(module, interrupts, reached):
    asked = _Asked("cos", interrupts)
    scope = {"TABLE": (1,), "math": module}
    helper = _reached(_consulted(scope)) if reached else _consulted(scope)
    members = vars(module)
    cos = members.pop("cos")
    members[asked] = 0
    members["cos"] = cos
    asked.armed = True
    try:
        known = changes_nothing(helper, [1], None)
    finally:
        asked.armed = False
        del members[asked]
    assert known is False
    assert asked.asked == 0
    assert module.cos is cos
    assert changes_nothing(helper, [1], None) is True


@pytest.mark.parametrize("name", list(_OWN_METACLASS))
def test_a_constant_whose_class_has_a_metaclass_of_its_own_is_not_known(name):
    odd = _OWN_METACLASS[name]
    for constant in (odd, (1, odd), slice(odd)):
        assert changes_nothing(_with_constant(_consulted(), constant), [1], None) is False
        helper = _reached(_with_constant(_consulted(), constant))
        assert changes_nothing(helper, [1], None) is False


def test_a_long_or_deep_constant_is_read_whole_and_each_part_once():
    pairs = ", ".join(f"({k}, {k / 8192})" for k in range(5000))
    scope: dict[str, object] = {}
    exec(f"def helper(i):\n    return ({pairs})[i][1]\n", scope)
    table = scope["helper"]
    assert sum(type(c) is tuple and len(c) == 5000 for c in table.__code__.co_consts) == 1  # type: ignore[attr-defined]
    assert changes_nothing(table, [3], None) is True
    deep: object = 1
    for _ in range(5000):
        deep = (deep,)
    assert changes_nothing(_with_constant(_consulted(), deep), [1], None) is True
    # Held twice at each of 20 levels: 2**20 paths, and 20 tuples to read.
    shared: object = 1
    for _ in range(20):
        shared = (shared, shared)
    assert changes_nothing(_with_constant(_consulted(), shared), [1], None) is True
    assert changes_nothing(_with_constant(_consulted(), (shared, POPS)), [1], None) is False


def _counts_through(count):
    class Counts:
        def __hash__(self):
            return hash(count)

        def __eq__(self, other):
            COUNT["n"] += 1
            return False

        def __radd__(self, other):
            COUNT["n"] += 1
            return other + COUNT["n"] / 4

    return Counts()


def _keyword_default(_, *, k=0.0625):
    return k + COUNT["n"] / 16


def _adds_a_constant(_, n=0.0):
    return n + 1007


def _reads_cos(_):
    return 0.0625 * math.cos(0.0) + COUNT["n"] / 64


@pytest.mark.parametrize("place", ["keyword default", "constant", "math"])
def test_a_helper_with_an_object_where_a_name_or_a_constant_is_has_the_loop_written_out(
    place, monkeypatch
):
    monkeypatch.setitem(COUNT, "n", 0)
    members = vars(math)
    if place == "keyword default":
        helper = types.FunctionType(_keyword_default.__code__, globals(), "helper")
        helper.__kwdefaults__ = {_counts_through("k"): 5, "k": 0.0625}
    elif place == "constant":
        helper = _with_constant(
            types.FunctionType(_adds_a_constant.__code__, globals(), "helper", (0.0,)),
            _counts_through("other"),
        )
    else:
        helper = _reads_cos
        key = _counts_through("cos")
        cos = members.pop("cos")
        members[key] = 0
        members["cos"] = cos
    monkeypatch.setitem(COUNT, "n", 0)
    try:
        known = changes_nothing(helper, [0], None)
        ir = _loop_calling(helper)
    finally:
        if place == "math":
            del members[key]
    assert known is False
    assert _is_written_out(ir)
    if place == "constant":
        assert _amplitudes(ir) == [0.25, 0.5, 0.75]
    else:
        # How often a lookup asks the key is the interpreter's business, and
        # compiling may read math.cos too: each call gives another value.
        assert len(set(_amplitudes(ir))) == 3


def test_each_dict_is_walked_once_in_a_check(monkeypatch):
    walked = []
    real = _host_helpers._all_strings

    def counting(names):
        if type(names) is dict:
            walked.append(id(names))
        return real(names)

    monkeypatch.setattr(_host_helpers, "_all_strings", counting)
    # Four functions of this module: its dict, the builtins and math's.
    assert changes_nothing(_calls_a_helper, [1], None) is True
    assert changes_nothing(_math_and_cmath, [1], None) is True
    module, names = id(globals()), id(vars(builtins))
    assert sorted(walked) == sorted([module, names, module, names, id(vars(math)), id(vars(cmath))])
    del walked[:]
    # A helper that finds every name in its module does not consult the builtins.
    assert changes_nothing(_reads_a_dict, [1], None) is True
    assert walked == [id(globals())]


_TRIES = {
    "a statement, then finally pass": ("try:\n    x = n\nfinally:\n    pass\nreturn x", False),
    "a return, then finally pass": ("try:\n    return n\nfinally:\n    pass", False),
    "a statement and a handler": (
        "try:\n    x = n\nexcept ValueError:\n    x = 0\nreturn x",
        False,
    ),
    "pass, then a finally that works": ("try:\n    pass\nfinally:\n    x = n\nreturn x", True),
    "pass and a handler": ("try:\n    pass\nexcept ValueError:\n    return 0\nreturn n", True),
    "pass, an else that works and a finally": (
        "try:\n    pass\nexcept ValueError:\n    x = 1\nelse:\n    x = n\n"
        "finally:\n    y = 2\nreturn x",
        False,
    ),
}


@pytest.mark.parametrize("name", list(_TRIES))
def test_a_try_is_not_known_where_it_guards_a_statement(name):
    body, known = _TRIES[name]
    scope: dict[str, object] = {}
    exec("def helper(n):\n" + "\n".join("    " + line for line in body.split("\n")), scope)
    assert changes_nothing(scope["helper"], [1], None) is known


def _reads_cos_beside_a_list(i):
    return math.cos(0.0) * len(SEEN) + i


def _reads_real_beside_a_list(i):
    return (1).real * len(SEEN) + i


def test_a_member_of_math_is_the_one_attribute_read_beside_an_existing_container():
    assert changes_nothing(_reads_cos_beside_a_list, [1], None) is True
    assert changes_nothing(_reads_real_beside_a_list, [1], None) is False


# What is kept between checks, and what is not.


def test_the_instructions_of_a_helper_are_read_once(monkeypatch):
    read = []
    real = _host_helpers._summarize

    def counting(code):
        read.append(code.co_name)
        return real(code)

    monkeypatch.setattr(_host_helpers, "_summarize", counting)
    monkeypatch.setattr(_host_helpers, "_SUMMARIES", {})
    for _ in range(5):
        assert changes_nothing(_calls_a_helper, [1], None) is True
        assert changes_nothing(_calls_one_that_counts, [1], None) is False
    assert sorted(read) == sorted(
        ["_calls_a_helper", "_arithmetic", "_builds_its_own", "_calls_one_that_counts"]
        + ["_counts_in_a_dict"]
    )


def test_the_answer_follows_the_values_behind_a_helpers_names(monkeypatch):
    assert changes_nothing(_reads_a_name, [1], None) is True
    monkeypatch.setattr(f"{__name__}.LEVEL", COUNTER)
    assert changes_nothing(_reads_a_name, [1], None) is False
    monkeypatch.setattr(f"{__name__}.LEVEL", np.float64(1.0))
    assert changes_nothing(_reads_a_name, [1], None) is False
    held: list[object] = [1]
    monkeypatch.setattr(f"{__name__}.LEVEL", held)
    assert changes_nothing(_reads_a_name, [1], None) is True
    held.append(COUNTER)
    assert changes_nothing(_reads_a_name, [1], None) is False
    held.pop()
    assert changes_nothing(_reads_a_name, [1], None) is True


def test_the_answer_follows_a_helpers_cells_defaults_code_and_attributes():
    held: list[object] = [1]

    def reads(i, table=(1,)):
        return held[0] + table[0] + i

    assert changes_nothing(reads, [1], None) is True
    held.append(COUNTER)
    assert changes_nothing(reads, [1], None) is False
    held.pop()
    reads.__defaults__ = (COUNTER,)
    assert changes_nothing(reads, [1], None) is False
    reads.__defaults__ = ((1,),)
    assert changes_nothing(reads, [1], None) is True

    def swapped(i):
        return i

    assert changes_nothing(swapped, [1], None) is True
    swapped.__code__ = _counts_in_a_dict.__code__
    assert changes_nothing(swapped, [1], None) is False
    swapped.__code__ = _arithmetic.__code__
    assert changes_nothing(swapped, [1], None) is True
    swapped.cache = {}  # type: ignore[attr-defined]
    assert changes_nothing(swapped, [1], None) is False


def test_a_member_of_math_that_was_replaced_is_not_known(monkeypatch):
    assert changes_nothing(_math_and_cmath, [1], None) is True
    monkeypatch.setattr(math, "cos", lambda x: _counts_in_a_dict(x))
    assert changes_nothing(_math_and_cmath, [1], None) is False


# The check runs only where the loop would be written out.


def test_the_check_runs_once_for_a_call_that_keeps_the_loop(monkeypatch):
    asked = []
    real = _host_helpers.changes_nothing

    def counting(fn, args, kwargs):
        asked.append(fn.__name__)
        return real(fn, args, kwargs)

    monkeypatch.setattr(_host_helpers, "changes_nothing", counting)
    assert _is_rolled(_loop_calling(_arithmetic))
    assert asked == ["_arithmetic"]
    del asked[:]
    assert _is_written_out(_loop_calling(_draws))
    assert asked == ["_draws"]


# The check itself, on each kind of helper.


def _reads_a_dunder(i):
    return _arithmetic.__globals__["CAL"]["amp"] + i


def _imports(i):
    import os

    return len(os.sep) + i


def _makes_a_generator(i):
    yield i


def _calls_a_method_of_an_existing_dict(i):
    return CAL.get("amp", 0.0) + i


def _adds_up_an_existing_list(i):
    total = 0
    for level in CAL["levels"]:
        total += level
    return total + i


def _catches(i):
    try:
        return 1 / i
    except ZeroDivisionError:
        return 0.0


def _nests_a_function(i):
    def inner():
        return i

    return inner()


def _makes_a_lambda(i):
    return (lambda: i)()


def _sums_a_generator_expression(i):
    return sum(level for level in (1, 2)) + i


def _loops_while(i):
    while i < 3:
        i = i + 1
    return i


def _prints(i):
    print(i)
    return i


def _asks_for_an_attribute_by_name(i):
    return getattr(COUNTER, "n") + i  # noqa: B009


def _takes_a_type(i):
    return type(i)(1)


def _formats_through_text(i):
    text = "{0.__globals__[COUNTER].n}"
    return float(text.format(_arithmetic)) + i


def _formats_a_number(i):
    return len("{}".format(i))  # noqa: UP032


def _encodes(i):
    return len("a".encode()) + i  # noqa: UP012


def _reads_a_member_math_does_not_have(i):
    return math.no_such_member + i  # type: ignore[attr-defined]


def _reads_the_names_of_math(i):
    return len(math.__dict__) + i


def _holds_math_itself(i):
    module = math
    return module.cos(0.0) + i


def _reads_the_dict_of_a_view(i):
    return len(CAL.keys().mapping) + i


@pytest.mark.parametrize(
    ("helper", "args", "known"),
    [
        (_arithmetic, [3], True),
        (_arithmetic, [(1, 2.0, "a", None, b"b", True, 1j, range(3), frozenset({1}))], True),
        (_reads_its_argument, [[1, 2]], True),
        (_reads_its_argument, [{"k": [1, 2]}], True),
        (lambda i: i + 1, [1], True),
        (_changes_its_argument, [[1, 2]], False),
        (_builds_its_own, [[1, 2]], False),
        (_arithmetic, [iter([1])], False),
        (_arithmetic, [COUNTER], False),
        (_reads_a_dunder, [1], False),
        (_imports, [1], False),
        (_makes_a_generator, [1], False),
        (_calls_a_method, [1], False),
        (_draws, [1], False),
        (_calls_a_method_of_an_existing_dict, [1], False),
        (_adds_up_an_existing_list, [1], False),
        (_catches, [1], False),
        (_nests_a_function, [1], False),
        (_makes_a_lambda, [1], False),
        (_sums_a_generator_expression, [1], False),
        (_loops_while, [1], False),
        (_prints, [1], False),
        (_asks_for_an_attribute_by_name, [1], False),
        (_takes_a_type, [1], False),
        (_formats_through_text, [1], False),
        (_formats_a_number, [1], False),
        (_encodes, [1], False),
        (_reads_the_dict_of_a_view, [1], False),
        (_reads_a_member_math_does_not_have, [1], False),
        (_reads_the_names_of_math, [1], False),
        (_holds_math_itself, [1], False),
    ],
)
def test_what_is_known_to_change_nothing(helper, args, known):
    assert changes_nothing(helper, args, None) is known


def test_a_helper_with_attributes_of_its_own_is_not_known_to_change_nothing():
    def remembers(i):
        return i

    assert changes_nothing(remembers, [1], None)
    remembers.cache = {}  # type: ignore[attr-defined]
    assert not changes_nothing(remembers, [1], None)


def test_a_helper_that_assigns_to_a_name_of_its_closure_is_not_known_to_change_nothing():
    calls = 0

    def counts(i):
        nonlocal calls
        calls += 1
        return calls + i

    assert not changes_nothing(counts, [1], None)


def test_every_instruction_the_decoder_knows_is_either_allowed_or_refused_by_name():
    from cudaq_pulse.kernel import _bytecode_normalize as normalize

    refused = {
        "STORE_DEREF",
        "IMPORT_NAME",
        "IMPORT_FROM",
        "UNSUPPORTED",
        "REGION_END",
        "MAKE_GENEXPR",
        "SET_FUNCATTR",
        "GEN_YIELD",
    }
    allowed = {normalize.OP_NAMES[op] for op in _host_helpers._KNOWN}
    assert allowed | refused == set(normalize.OP_NAMES)
    assert not allowed & refused


def test_the_attributes_a_helper_may_read_are_methods_and_fields_of_its_values():
    public = {
        name
        for cls in (int, float, complex, str, bytes, tuple, list, dict, set, frozenset, range)
        for name in dir(cls)
        if not name.startswith("_")
    } | {"start", "stop", "step", "indices", "args"}
    assert public >= _host_helpers._ATTRIBUTES
    assert public - _host_helpers._ATTRIBUTES >= {"format", "format_map", "encode", "decode"}
    assert not any(name.startswith("_") for name in _host_helpers._ATTRIBUTES)


def test_no_function_a_helper_may_call_changes_a_container_it_is_given():
    def values():
        return ([3, 1, 2], {"k": 1, "j": [2]}, {1, 2}, [[5]], 2, "ab", (1, 2))

    before = repr(values())
    functions = [
        call
        for call in _host_helpers._CALLS
        if not (type(call) is type and issubclass(call, BaseException))
    ]
    assert len(functions) > 80
    made = 0
    for call in functions:
        for count in (1, 2, 3):
            for picks in itertools.product(range(7), repeat=count):
                given = values()
                try:
                    result = call(*[given[pick] for pick in picks])
                    # A lazy result does its work when it is read.
                    list(itertools.islice(result, 8))
                except Exception:  # noqa: S110
                    pass
                else:
                    made += 1
                assert repr(given) == before, (call, picks)
    assert made > 200


def test_what_a_helper_may_call_is_a_fixed_list():
    calls = _host_helpers._CALLS
    assert all(value in calls for value in (len, sorted, int, ValueError, math.cos, cmath.exp))
    for value in (getattr, setattr, exec, eval, open, print, id, hash, type, vars, globals, input):
        assert value not in calls
    # They run a codec or an error handler registered under a name.
    assert str not in calls
    assert bytes not in calls
    assert not any(getattr(value, "__module__", "").startswith("numpy") for value in calls)
    assert len([value for value in calls if type(value) is type and value.__flags__ & 1 << 9]) == 0


class _NamesKernelSubmit:
    """A helper of one's own with a class attribute named as the tracer's
    hook for a classical function's submit(): it is no classical function."""

    def amplitude(self, x):
        return 0.25 + x

    _kernel_submit = amplitude


def test_a_helper_with_an_attribute_named_as_the_submit_hook_runs_as_any_other():
    helper = _NamesKernelSubmit()

    def calls_it(q0):
        drive(get_drive_line(q0), square(16, helper.amplitude(0.25)))

    ir = compile_kernel_bytecode(calls_it)(Q[0])
    assert _amplitudes(ir) == [0.5]
