# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop that calls a Python helper is the same program kept rolled and
written out, for families of helpers that are generated here.

Each case is the source of a helper and of the state it reaches, run in a
namespace of its own. Three things are compared:

- the helper called four times as plain Python: the values it returns, and
  whether any state it reaches is another afterwards;
- the kernel compiled with ``unroll_threshold=0``, which keeps the loop
  rolled if the helper is known to change nothing;
- the kernel compiled with a threshold that writes every loop out.

The two programs must have the same events, with the durations the plain
calls give; the loop must be kept exactly for the helpers the rule knows;
and a helper seen to change state or to return another value must never be
known."""

from __future__ import annotations

import functools
import os
import random
import re
import types
from dataclasses import dataclass
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.kernel._host_helpers import changes_nothing

from tests import _pairwise
from tests._handles import Q

_ENV = "CUDAQ_PULSE_TEST_HELPER_CALLS"

_PRELUDE = f'''
import array, cmath, collections, enum, fractions, functools, io, itertools
import math, operator, os, random, time, uuid
from math import floor

import numpy as np
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square, wait

ENV = "{_ENV}"
random.seed(403)
os.environ.pop(ENV, None)

G_INT = 1
G_STR = "ab"
G_TUPLE = (1, 2, (3,))
G_LIST = [1, 2, 3, 4, 5, 6, 7, 8]
G_DICT = {{"n": 1, "xs": [1]}}
G_SET = {{1}}
G_BYTES = bytearray(b"ab")
G_DEQUE = collections.deque([1])
G_ARRAY = array.array("i", [1])
G_ITER = iter(range(1, 100))
G_COUNT = itertools.count(1)
G_GEN = (i for i in range(1, 100))
G_IO = io.StringIO()
G_FRACTION = fractions.Fraction(3, 1)
NP_ONE = np.int64(1)
NP_ARRAY = np.array([1, 2])
ARG = [1, [1]]
ARG_DICT = {{"n": 1}}
TALLY = {{"n": 0}}


def tally():
    TALLY["n"] += 1
    return TALLY["n"]


class Box:
    total = 0

    def __init__(self):
        self.n = 0

    def bump(self):
        self.n += 1
        return self.n

    @property
    def tick(self):
        self.n += 1
        return self.n

    def __call__(self, n=0):
        self.n += 1
        return self.n

    @classmethod
    def more(cls):
        cls.total += 1
        return cls.total

    @staticmethod
    def static():
        return tally()


class Descriptor:
    def __get__(self, obj, cls):
        return tally()


class Lazy:
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return tally()


class Odd:
    d = Descriptor()

    def __getitem__(self, key):
        return tally()

    def __len__(self):
        return tally()

    def __bool__(self):
        tally()
        return True

    def __iter__(self):
        return iter([tally()])

    def __hash__(self):
        return tally()

    def __eq__(self, other):
        tally()
        return True

    def __lt__(self, other):
        tally()
        return True

    def __add__(self, other):
        return tally()

    __radd__ = __add__

    def __neg__(self):
        return tally()

    def __contains__(self, item):
        tally()
        return True

    def __int__(self):
        return tally()

    def __index__(self):
        return tally() % 2

    def __float__(self):
        return float(tally())

    def __abs__(self):
        return tally()

    def __round__(self):
        return tally()

    def __floor__(self):
        return tally()

    def __str__(self):
        return str(tally())

    __repr__ = __str__

    def __format__(self, spec):
        return str(tally())

    def __call__(self, *args):
        return tally()


class SneakyInt(int):
    def __add__(self, other):
        return tally()

    __radd__ = __add__


class SneakyList(list):
    def __getitem__(self, key):
        return tally()

    def __len__(self):
        return tally()


class SneakyDict(dict):
    def __getitem__(self, key):
        return tally()


class SneakyStr(str):
    def __len__(self):
        return tally()


class SneakyTuple(tuple):
    def __getitem__(self, key):
        return tally()


class Level(enum.IntEnum):
    LOW = 1


BOX = Box()
ODD = Odd()
LAZY = Lazy()
BUMP = BOX.bump
PARTIAL = functools.partial(BOX.bump)
UNBOUND = Box.bump
SNEAKY_INT = SneakyInt(1)
SNEAKY_LIST = SneakyList([1])
SNEAKY_DICT = SneakyDict(k=1)
SNEAKY_STR = SneakyStr("a")
SNEAKY_TUPLE = SneakyTuple((1,))
HIDDEN_LIST = [ODD]
HIDDEN_TUPLE = (ODD,)
HIDDEN_DICT = {{"k": ODD}}
HIDDEN_INT = (SneakyInt(1),)


def push(xs, x):
    xs.append(x)


def push_default(x, xs=G_LIST):
    xs.append(x)


def gen_changing():
    G_LIST.append(1)
    yield len(G_LIST) % 11


def gen_harmless(n):
    yield n
'''

_KERNELS = {
    "value": """
@pulse.kernel
def kernel(q0):
    d = get_drive_line(q0)
    for _ in range(4):
        drive(d, square(8 + 4 * (CALL), 0.125))
        wait(d, 4)
""",
    "twice": """
@pulse.kernel
def kernel(q0):
    d = get_drive_line(q0)
    for _ in range(3):
        drive(d, square(8 + 4 * (CALL), 0.125))
        wait(d, 4 + (CALL))
""",
    "nested": """
@pulse.kernel
def kernel(q0):
    d = get_drive_line(q0)
    for _ in range(2):
        for _ in range(3):
            drive(d, square(8 + 4 * (CALL), 0.125))
        wait(d, 12)
""",
    "carried": """
@pulse.kernel
def kernel(q0):
    d = get_drive_line(q0)
    seen = []
    for _ in range(4):
        seen.append(CALL)
        drive(d, square(8 + 4 * len(seen) + 4 * seen[-1], 0.125))
""",
}


@dataclass(frozen=True)
class Case:
    """A helper's source; whether the rule knows it to change nothing; the
    call the kernel makes; and the arguments of that call, as source, when
    it is a call of a plain function named ``helper``."""

    name: str
    source: str
    known: bool
    call: str = "helper(2)"
    args: str | None = "[2]"
    repeatable: bool = True


def _helper(body: str, pre: str = "", signature: str = "n") -> str:
    lines = "\n".join("    " + line for line in body.strip().split("\n"))
    return f"{pre}\ndef helper({signature}):\n{lines}\n"


# Helpers the rule knows: they keep the loop.
_PURE = {
    "arithmetic": "return n + 1",
    "math and cmath": "return int(math.sqrt(n * 8)) + int(abs(cmath.exp(0))) + floor(n / 2)",
    "a comprehension": "xs = [i * i for i in range(n + 2)]\nreturn sum(xs) % 5",
    "its own dict": "made = {}\nmade['k'] = n\nmade['k'] += 1\nreturn made['k']",
    "its own list": "made = []\nmade.append(n)\nmade += [1]\nmade[0] += 1\nreturn sum(made)",
    "its own set": "made = {n}\nmade.add(7)\nmade |= {8}\nreturn len(made)",
    "a global tuple": "return G_TUPLE[0] + len(G_TUPLE) + G_TUPLE[2][0]",
    "a global list": "return G_LIST[0] + len(G_LIST) % 3",
    "a global dict": "return G_DICT['n'] + max(G_DICT['xs'])",
    "a global set": "return len(G_SET) + (1 in G_SET)",
    "a global string and int": "return len(G_STR) + G_INT + n",
    "an f-string": "return len(f'{n:03d}{n!r}')",
    "a string method": "return len('-'.join(['a'] * n))",
    "a comprehension over a global list": "return sum([x for x in G_LIST]) % 5 + n",
    "an augmented local": "total = 0\ntotal += n\nreturn total",
    "a loop and a branch": (
        "total = 0\nfor i in range(n + 3):\n    if i % 2:\n        total = total + i\n"
        "    else:\n        continue\nreturn total"
    ),
    "builtins": "return sorted([3, 1, 2])[0] + len(list(zip(range(n), range(n)))) + min(n, 3)",
    "map with a builtin": "return sum(map(abs, [-1, n]))",
    "an assert": "assert n >= 0, 'negative'\nreturn n",
    "a slice": "return len(G_TUPLE[:n]) + len(G_LIST[1:3])",
    "isinstance and bool": "return int(isinstance(n, int)) + bool(n)",
    "set and dict displays": "return len({i for i in range(n)} | {9}) + len({i: i for i in [n]})",
    "unpacking": "a, *b = (n, 1, 2)\nreturn a + len(b)",
    "a conditional expression": "return n if n > 5 else n + 1",
    "an exception it makes": "return len(ValueError('x').args) + n",
    "a raise not taken": "if n < 0:\n    raise ValueError(n)\nreturn n",
    "a copy of a global list": "made = list(G_LIST)\nreturn len(made + [n]) % 5",
}
_PURE_SOURCES = {
    "a helper it calls": (
        "def twice(n):\n    return n * 2\n\ndef helper(n):\n    return twice(n) % 5\n"
    ),
    "itself": "def helper(n):\n    return 0 if n <= 0 else 1 + helper(n - 1)\n",
    "a default tuple": "def helper(n, table=(3, 1, 2)):\n    return table[n]\n",
    "a keyword-only default": "def helper(n, *, by=2):\n    return n * by\n",
    "a default list it reads": "def helper(n, table=[3, 1, 2]):\n    return table[n]\n",
    "a cell": (
        "def make(k):\n    def helper(n):\n        return n + k\n    return helper\n\n"
        "helper = make(2)\n"
    ),
    "a cell with a list it reads": (
        "def make(ks):\n    def helper(n):\n        return n + ks[0]\n    return helper\n\n"
        "helper = make([2])\n"
    ),
    "a lambda": "helper = lambda n: n + 1\n",
    "keywords": (
        "def add(a, b=1):\n    return a + b\n\n"
        "def helper(n):\n    return add(n, b=2) + add(b=1, a=n)\n"
    ),
    "starred arguments": (
        "def count(*xs, **ks):\n    return len(xs) + len(ks)\n\n"
        "def helper(n):\n    return count(*range(n), **{'k': 1})\n"
    ),
}
# Helpers that change nothing but are outside the rule: written out.
_OUTSIDE = {
    "a method of a global dict": "return G_DICT.get('n', 0)",
    "an augmented local beside a global list": (
        "total = 0\nfor x in G_LIST:\n    total += x\nreturn total % 11"
    ),
    "try": "try:\n    return 1 // n\nexcept ZeroDivisionError:\n    return 0",
    "with": "with io.StringIO() as f:\n    pass\nreturn n",
    "a nested function": "def inner_function():\n    return n\nreturn inner_function()",
    "a lambda inside": "return (lambda: n)()",
    "a generator expression": "return sum(x for x in range(n))",
    "an import": "import itertools\nreturn n",
    "an import of a name": "from math import ceil\nreturn ceil(n)",
    "the operator module": "return operator.add(n, 1)",
    "itertools": "return len(list(itertools.repeat(1, n)))",
    "type": "return type(n)(1)",
    "id": "return id(n) % 1",
    "hash": "return hash(n) % 5",
    "a dunder": "return n.__class__(1)",
    "its own name": "return len(helper.__name__)",
    "a while loop": "i = 0\nwhile i < n:\n    i = i + 1\nreturn i",
    "numpy function": "return int(np.sqrt(n * n))",
    "numpy scalar": "return int(NP_ONE) + n",
    "numpy array": "return int(NP_ARRAY[0]) + n",
    "numpy constant": "return int(np.pi)",
    "numpy made inside": "return len(np.zeros(n))",
    "a fraction": "return int(G_FRACTION)",
    "the fractions module": "return int(fractions.Fraction(n, 1))",
    "an int enum": "return Level.LOW + n",
    "a bytearray it reads": "return len(G_BYTES)",
    "a deque it reads": "return G_DEQUE[0]",
    "vars": "return len(vars())",
    "locals": "return len(locals())",
    "getattr": "return getattr(n, 'real')",
    "eval": "return eval('n + 1', {'n': n})",
    "the process id": "return os.getpid() % 1",
    "a generator it runs": "return next(gen_harmless(n))",
    "isinstance of an object": "return int(isinstance(BOX, int))",
    "a class it reads": "return Box.total",
    "an attribute it reads": "return BOX.n",
    "print to nowhere": "print(n, file=io.StringIO())\nreturn n",
    "format": "return len('{}'.format(n))",
    "str": "return len(str(n))",
    "isinstance of str": "return int(isinstance(G_STR, str))",
    "bytes": "return len(bytes(n))",
    "str with a codec": "return len(str(b'ab', 'ascii'))",
    "bytes with an error handler": "return len(bytes('ab', 'ascii', 'strict'))",
    "encode": "return len('a'.encode())",
    "an attribute that is not listed": "return len(G_DICT.keys().mapping)",
}
_LIST = "\nreturn len(G_LIST) % 11"
_FIRST = "\nreturn G_LIST[0] % 11"
_DICT = "\nreturn G_DICT['n'] % 11"
_SET = "\nreturn len(G_SET) % 11"
_TALLY = "\nreturn TALLY['n']"
# Helpers that change state, or return another value at each call.
_CHANGING = {
    # A global list.
    "list.append": "G_LIST.append(1)" + _LIST,
    "list.extend": "G_LIST.extend([1])" + _LIST,
    "list += under global": "global G_LIST\nG_LIST += [1]" + _LIST,
    "list item +=": "G_LIST[0] += 1" + _FIRST,
    "list item =": "G_LIST[0] = G_LIST[0] + 1" + _FIRST,
    "list.insert": "G_LIST.insert(0, 1)" + _LIST,
    "list slice =": "G_LIST[len(G_LIST):] = [1]" + _LIST,
    "del list item": "del G_LIST[0]" + _LIST,
    "del list slice": "del G_LIST[:1]" + _LIST,
    "list.pop": "G_LIST.pop()" + _LIST,
    "list.reverse": "G_LIST.reverse()" + _FIRST,
    "list.clear": "G_LIST.clear()\nG_LIST.append(TALLY['n'])" + _LIST,
    "unbound list.append": "list.append(G_LIST, 1)" + _LIST,
    "append in a comprehension": "[G_LIST.append(i) for i in range(1)]" + _LIST,
    "append in a set comprehension": "{G_LIST.append(i) for i in range(1)}" + _LIST,
    "append in a dict comprehension": "{i: G_LIST.append(i) for i in range(1)}" + _LIST,
    "append through map": "list(map(G_LIST.append, [1]))" + _LIST,
    "append through filter": "list(filter(G_LIST.append, [1]))" + _LIST,
    "append as a max key": "max([1, 2], key=lambda x: len(G_LIST) + (G_LIST.append(x) is None))"
    + _LIST,
    "append in a generator expression": "any(G_LIST.append(1) for _ in range(1))" + _LIST,
    "append in a lambda": "(lambda: G_LIST.append(1))()" + _LIST,
    "append through partial": "functools.partial(G_LIST.append, 1)()" + _LIST,
    "operator.iadd": "operator.iadd(G_LIST, [1])" + _LIST,
    "exec": "exec('G_LIST.append(1)')" + _LIST,
    "eval": "eval('G_LIST.append(1)')" + _LIST,
    "__iadd__": "G_LIST.__iadd__([1])" + _LIST,
    "__setitem__": "G_LIST.__setitem__(0, G_LIST[0] + 1)" + _FIRST,
    "getattr append": "getattr(G_LIST, 'append')(1)" + _LIST,
    "append through iter": "next(iter([G_LIST])).append(1)" + _LIST,
    "an alias": "alias = G_LIST\nalias.append(1)" + _LIST,
    "an alias +=": "alias = G_LIST\nalias += [1]" + _LIST,
    "an alias item": "alias = G_LIST\nalias[0] = alias[0] + 1" + _FIRST,
    "a conditional alias": "alias = G_LIST if n else [n]\nalias.append(1)" + _LIST,
    "an or alias": "alias = [] or G_LIST\nalias.append(1)" + _LIST,
    "an unpacked alias": "alias, other = G_LIST, 1\nalias.append(other)" + _LIST,
    "an alias in its own list": "made = [G_LIST]\nmade[0].append(1)" + _LIST,
    "an alias in its own dict": "made = {'k': G_LIST}\nmade['k'].append(1)" + _LIST,
    "an alias in its own tuple": "made = (G_LIST,)\nmade[0].append(1)" + _LIST,
    "an alias in a loop": "for alias in [G_LIST]:\n    alias.append(1)" + _LIST,
    "an alias in a comprehension": "[alias.append(1) for alias in [G_LIST]]" + _LIST,
    "an alias through zip": "for alias, _ in zip([G_LIST], [1]):\n    alias.append(1)" + _LIST,
    "an alias through max": "max([G_LIST]).append(1)" + _LIST,
    "an alias through a walrus": "(alias := G_LIST).append(1)" + _LIST,
    "an alias through a star": "first, *rest = [G_LIST, 1]\nfirst.append(1)" + _LIST,
    "an alias through a helper": "push(G_LIST, 1)" + _LIST,
    "an alias through a starred call": "push(*[G_LIST, 1])" + _LIST,
    "an alias through a keyword": "push(x=1, xs=G_LIST)" + _LIST,
    "an alias through keywords in a dict": "push(**{'x': 1, 'xs': G_LIST})" + _LIST,
    "an alias through another's default": "push_default(1)" + _LIST,
    "a nested list": "G_DICT['xs'].append(1)\nreturn len(G_DICT['xs']) % 11",
    "a nested list item": "G_DICT['xs'][0] += 1\nreturn G_DICT['xs'][0] % 11",
    "an alias of a nested list": (
        "alias = G_DICT['xs']\nalias.append(1)\nreturn len(G_DICT['xs']) % 11"
    ),
    "a branch of its own": "if n:\n    G_LIST.append(1)\nelse:\n    pass" + _LIST,
    # A global dict and set.
    "dict item +=": "G_DICT['n'] += 1" + _DICT,
    "dict item =": "G_DICT['n'] = G_DICT['n'] + 1" + _DICT,
    "dict.update": "G_DICT.update(n=G_DICT['n'] + 1)" + _DICT,
    "unbound dict.update": "dict.update(G_DICT, n=G_DICT['n'] + 1)" + _DICT,
    "dict.__setitem__": "G_DICT.__setitem__('n', G_DICT['n'] + 1)" + _DICT,
    "dict.__ior__": "G_DICT.__ior__({'n': G_DICT['n'] + 1})" + _DICT,
    "dict |= under global": "global G_DICT\nG_DICT |= {'n': G_DICT['n'] + 1}" + _DICT,
    "dict.setdefault": "G_DICT.setdefault(len(G_DICT), 0)\nreturn len(G_DICT) % 11",
    "an alias of a dict": "alias = G_DICT\nalias['n'] += 1" + _DICT,
    "del dict item": "if 'xs' in G_DICT:\n    del G_DICT['xs']\nreturn len(G_DICT) % 11",
    "set.add": "G_SET.add(len(G_SET) + 1)" + _SET,
    "set.update": "G_SET.update([len(G_SET) + 1])" + _SET,
    "unbound set.add": "set.add(G_SET, len(G_SET) + 1)" + _SET,
    "set |= under global": "global G_SET\nG_SET |= {len(G_SET) + 1}" + _SET,
    # Names.
    "global +=": "global G_INT\nG_INT += 1\nreturn G_INT % 11",
    "global =": "global G_INT\nG_INT = G_INT + 1\nreturn G_INT % 11",
    "global tuple +=": "global G_TUPLE\nG_TUPLE += (1,)\nreturn len(G_TUPLE) % 11",
    "a new global": "global G_NEW\nG_NEW = globals().get('G_NEW', 0) + 1\nreturn G_NEW",
    "globals()": "globals()['G_INT'] += 1\nreturn G_INT % 11",
    "exec in globals": "exec('G_INT += 1', globals())\nreturn G_INT % 11",
    "del of a global": "global G_INT\nold = G_INT\ndel G_INT\nG_INT = old + 1\nreturn G_INT % 11",
    # Objects.
    "attribute +=": "BOX.n += 1\nreturn BOX.n",
    "attribute =": "BOX.n = BOX.n + 1\nreturn BOX.n",
    "a method": "return BOX.bump()",
    "setattr": "setattr(BOX, 'n', BOX.n + 1)\nreturn BOX.n",
    "__dict__": "BOX.__dict__['n'] += 1\nreturn BOX.n",
    "vars()": "vars(BOX)['n'] += 1\nreturn BOX.n",
    "a property": "return BOX.tick",
    "__call__": "return BOX(n)",
    "a bound method it holds": "return BUMP()",
    "a partial it holds": "return PARTIAL()",
    "a method as a function": "return UNBOUND(BOX)",
    "a class attribute": "Box.total += 1\nreturn Box.total",
    "a class attribute through type": "type(BOX).total += 1\nreturn Box.total",
    "a classmethod": "return Box.more()",
    "a staticmethod": "return Box.static()",
    "a function that changes state": "return tally()",
    "format that reaches an object": "return int('{0.__globals__[ODD]}'.format(helper))",
    "format that reaches a property": "return int('{0.__globals__[BOX].tick}'.format(helper))",
    "format_map that reaches an object": (
        "return int('{f.__globals__[ODD]}'.format_map({'f': helper}))"
    ),
    "str.format that reaches an object": ("return int(str.format('{0.__globals__[ODD]}', helper))"),
    "format through map": (
        "return int(list(map(str.format, ['{0.__globals__[ODD]}'], [helper]))[0])"
    ),
    "a descriptor": "return ODD.d",
    "__getattr__": "return LAZY.anything",
    "getattr of __getattr__": "return getattr(LAZY, 'x')",
    "__getitem__": "return ODD[0]",
    "__len__": "return len(ODD)",
    "__bool__": "if ODD:\n    pass" + _TALLY,
    "bool()": "bool(ODD)" + _TALLY,
    "not": "not ODD" + _TALLY,
    "__iter__": "for x in ODD:\n    return x",
    "list of __iter__": "return list(ODD)[0]",
    "unpacking of __iter__": "(a,) = ODD\nreturn a",
    "a star of __iter__": "return [*ODD][0]",
    "__hash__": "{ODD: 1}" + _TALLY,
    "__index__": "[0, 1][ODD]" + _TALLY,
    "__format__": "f'{ODD}'" + _TALLY,
    "__str__": "str(ODD)" + _TALLY,
    "__repr__": "repr(ODD)" + _TALLY,
    "__str__ through %": "'%s' % ODD" + _TALLY,
    "__format__ through format": "'{}'.format(ODD)" + _TALLY,
    "__eq__": "ODD == 1" + _TALLY,
    "__eq__ through count": "[1].count(ODD)" + _TALLY,
    "__eq__ through in": "ODD in [1]" + _TALLY,
    "__lt__": "ODD < 1" + _TALLY,
    "__lt__ through sorted": "sorted([ODD, ODD])" + _TALLY,
    "__lt__ through max": "max(ODD, ODD)" + _TALLY,
    "__neg__": "return -ODD",
    "__add__": "return ODD + 1",
    "__radd__": "return 1 + ODD",
    "__radd__ through sum": "return sum([ODD])",
    "__contains__": "1 in ODD" + _TALLY,
    "__int__": "return int(ODD)",
    "__float__": "return int(float(ODD))",
    "__abs__": "return abs(ODD)",
    "__round__": "return round(ODD)",
    "__floor__": "return math.floor(ODD)",
    "a call of an object": "return ODD()",
    "an object in a list": "return HIDDEN_LIST[0] + 1",
    "an object in a tuple": "return HIDDEN_TUPLE[0] + 1",
    "an object in a dict": "return HIDDEN_DICT['k'] + 1",
    "an int subclass": "return SNEAKY_INT + 1",
    "an int subclass in a tuple": "return HIDDEN_INT[0] + 1",
    "a list subclass": "return SNEAKY_LIST[0]",
    "len of a list subclass": "return len(SNEAKY_LIST)",
    "a dict subclass": "return SNEAKY_DICT['k']",
    "a str subclass": "return len(SNEAKY_STR)",
    "a tuple subclass": "return SNEAKY_TUPLE[0]",
    # Iterators and other containers.
    "next of an iterator": "return next(G_ITER)",
    "next of a generator": "return next(G_GEN)",
    "next of a count": "return next(G_COUNT)",
    "a loop over an iterator": "for x in G_ITER:\n    return x",
    "islice": "return list(itertools.islice(G_ITER, 1))[0]",
    "send": "return G_GEN.send(None)",
    "zip of an iterator": "return [x for x, _ in zip(G_ITER, [0])][0]",
    "a deque": "G_DEQUE.append(1)\nreturn len(G_DEQUE)",
    "a bytearray": "G_BYTES.append(1)\nreturn len(G_BYTES)",
    "a bytearray item": "G_BYTES[0] = (G_BYTES[0] + 1) % 7\nreturn G_BYTES[0]",
    "a memoryview": "memoryview(G_BYTES)[0] = (G_BYTES[0] + 1) % 7\nreturn G_BYTES[0]",
    "an array": "G_ARRAY.append(1)\nreturn len(G_ARRAY)",
    "an array item": "G_ARRAY[0] += 1\nreturn G_ARRAY[0]",
    "a generator that changes state": "return next(gen_changing())",
    "a list of such a generator": "return list(gen_changing())[0]",
    "a loop over such a generator": "for x in gen_changing():\n    return x",
    # The process.
    "random.random": "return int(random.random() * 1000) % 7",
    "random.randrange": "return random.randrange(7)",
    "random.seed": "random.seed(n)\nreturn 1",
    "an import of random": "import random as r\nreturn r.randrange(7)",
    "an import of a name of random": "from random import randrange\nreturn randrange(7)",
    "__import__": "return __import__('random').randrange(7)",
    "the clock": "return time.perf_counter_ns() % 5",
    "the time": "return time.time_ns() % 5",
    "os.urandom": "return os.urandom(1)[0] % 5",
    "uuid": "return uuid.uuid4().int % 5",
    "the environment": (
        "os.environ[ENV] = str(int(os.environ.get(ENV, '0')) + 1)\nreturn int(os.environ[ENV])"
    ),
    "a write": "G_IO.write('x')\nreturn len(G_IO.getvalue())",
    "print to a file": "print('x', end='', file=G_IO)\nreturn len(G_IO.getvalue())",
}
_CHANGING_SOURCES = {
    "nonlocal +=": (
        "def make():\n    k = 0\n    def helper(n):\n        nonlocal k\n        k += 1\n"
        "        return k\n    return helper\n\nhelper = make()\n"
    ),
    "a cell list": (
        "def make():\n    xs = []\n    def helper(n):\n        xs.append(1)\n"
        "        return len(xs)\n    return helper\n\nhelper = make()\n"
    ),
    "a cell list +=": (
        "def make():\n    xs = []\n    def helper(n):\n        nonlocal xs\n        xs += [1]\n"
        "        return len(xs)\n    return helper\n\nhelper = make()\n"
    ),
    "a cell dict item": (
        "def make():\n    d = {'n': 0}\n    def helper(n):\n        d['n'] += 1\n"
        "        return d['n']\n    return helper\n\nhelper = make()\n"
    ),
    "a cell alias": (
        "def make():\n    xs = []\n    def helper(n):\n        alias = xs\n"
        "        alias.append(1)\n        return len(xs)\n    return helper\n\nhelper = make()\n"
    ),
    "a cell with an object": (
        "def make(box):\n    def helper(n):\n        return box + 1\n    return helper\n\n"
        "helper = make(ODD)\n"
    ),
    "a default list": "def helper(n, acc=[]):\n    acc.append(n)\n    return len(acc)\n",
    "a default list +=": "def helper(n, acc=[]):\n    acc += [n]\n    return len(acc)\n",
    "a default list item": "def helper(n, acc=[0]):\n    acc[0] += 1\n    return acc[0]\n",
    "a keyword-only default list": (
        "def helper(n, *, acc=[]):\n    acc.append(n)\n    return len(acc)\n"
    ),
    "a default dict": ("def helper(n, memo={}):\n    memo[len(memo)] = n\n    return len(memo)\n"),
    "a default with an object": "def helper(n, box=ODD):\n    return box + 1\n",
    "a keyword-only default with an object": "def helper(n, *, box=ODD):\n    return box + 1\n",
    "a function attribute": (
        "def helper(n):\n    helper.calls = getattr(helper, 'calls', 0) + 1\n"
        "    return helper.calls\n"
    ),
    "a function attribute it has": (
        "def helper(n):\n    helper.calls['n'] += 1\n    return helper.calls['n']\n\n"
        "helper.calls = {'n': 0}\n"
    ),
    "its own defaults": ("def helper(n, k=0):\n    helper.__defaults__ = (k + 1,)\n    return k\n"),
    "a lambda that changes state": "helper = lambda n: tally()\n",
    "defaults in a tuple that hides them": (
        "class Hides(tuple):\n    def __iter__(self):\n        return iter(())\n\n"
        "def helper(n, acc=[]):\n    acc.append(n)\n    return len(acc)\n\n"
        "helper.__defaults__ = Hides((helper.__defaults__[0],))\n"
    ),
    "defaults in a tuple that says it is empty": (
        "class Hides(tuple):\n    def __bool__(self):\n        return False\n\n"
        "def helper(n, acc=[]):\n    acc.append(n)\n    return len(acc)\n\n"
        "helper.__defaults__ = Hides((helper.__defaults__[0],))\n"
    ),
    "an object whose class says it is int": (
        "class Meta(type):\n    def __hash__(cls):\n        return hash(int)\n"
        "    def __eq__(cls, other):\n        return True\n\n"
        "class Pops(metaclass=Meta):\n    def pop(self):\n        return tally()\n\n"
        "def helper(n, held=Pops()):\n    return held.pop()\n"
    ),
    "a lambda with a default list": "helper = lambda n, acc=[]: acc.append(n) or len(acc)\n",
}
# These return another value in another process, or at another time.
_UNREPEATABLE = {"the clock", "the time", "os.urandom", "uuid"}
# Calls that are not of a plain function named helper(n).
_OTHER_CALLS = [
    Case(
        "reads a list it is given",
        "def helper(xs):\n    return xs[0] + len(xs)\n",
        True,
        "helper(ARG)",
        "[ARG]",
    ),
    Case(
        "reads a dict it is given",
        "def helper(d):\n    return d['n'] + len(d)\n",
        True,
        "helper(ARG_DICT)",
        "[ARG_DICT]",
    ),
    Case(
        "reads a keyword list",
        "def helper(n, xs=()):\n    return n + len(xs)\n",
        True,
        "helper(2, xs=ARG)",
        "[2, ARG]",
    ),
    Case(
        "appends to a list it is given",
        "def helper(xs):\n    xs.append(1)\n    return len(xs) % 11\n",
        False,
        "helper(ARG)",
        "[ARG]",
    ),
    Case(
        "changes an item of a list it is given",
        "def helper(xs):\n    xs[0] += 1\n    return xs[0] % 11\n",
        False,
        "helper(ARG)",
        "[ARG]",
    ),
    Case(
        "augments a list it is given",
        "def helper(xs):\n    xs += [1]\n    return len(xs) % 11\n",
        False,
        "helper(ARG)",
        "[ARG]",
    ),
    Case(
        "extends a list it is given",
        "def helper(xs):\n    xs.extend([1])\n    return len(xs) % 11\n",
        False,
        "helper(ARG)",
        "[ARG]",
    ),
    Case(
        "appends to a list in a list it is given",
        "def helper(xs):\n    xs[1].append(1)\n    return len(xs[1]) % 11\n",
        False,
        "helper(ARG)",
        "[ARG]",
    ),
    Case(
        "appends to an alias of a list it is given",
        "def helper(xs):\n    alias = xs[1]\n    alias.append(1)\n    return len(xs[1]) % 11\n",
        False,
        "helper(ARG)",
        "[ARG]",
    ),
    Case(
        "changes a dict it is given",
        "def helper(d):\n    d['n'] += 1\n    return d['n'] % 11\n",
        False,
        "helper(ARG_DICT)",
        "[ARG_DICT]",
    ),
    Case(
        "changes a keyword list",
        "def helper(n, xs=()):\n    xs.append(1)\n    return len(xs) % 11\n",
        False,
        "helper(2, xs=ARG)",
        "[2, ARG]",
    ),
    Case(
        "changes a second argument",
        "def helper(n, xs):\n    xs.append(n)\n    return len(xs) % 11\n",
        False,
        "helper(2, ARG)",
        "[2, ARG]",
    ),
    Case(
        "is given a numpy scalar",
        "def helper(n):\n    return int(n) + 1\n",
        False,
        "helper(NP_ONE)",
        "[NP_ONE]",
    ),
    Case(
        "is given an object",
        "def helper(box):\n    return box + 1\n",
        False,
        "helper(ODD)",
        "[ODD]",
    ),
    Case(
        "is given an iterator",
        "def helper(it):\n    return next(it)\n",
        False,
        "helper(G_ITER)",
        "[G_ITER]",
    ),
    Case(
        "is given a bound method",
        "def helper(f):\n    return f()\n",
        False,
        "helper(BUMP)",
        "[BUMP]",
    ),
    Case(
        "is given a function", "def helper(f):\n    return f()\n", False, "helper(tally)", "[tally]"
    ),
    Case("a method as a function", "", False, "UNBOUND(BOX)", None),
    Case("an object with __call__", "", False, "BOX(2)", None),
    Case("a bound method", "", False, "BUMP()", None),
    Case("a method", "", False, "BOX.bump()", None),
    Case("a partial", "", False, "PARTIAL()", None),
    Case("a classmethod", "", False, "Box.more()", None),
    Case("a staticmethod", "", False, "Box.static()", None),
    Case("a function that changes state", "", False, "tally()", None),
    Case("next", "", False, "next(G_ITER)", None),
]


@dataclass(frozen=True)
class Wrapper:
    """Source that defines ``helper`` in terms of the case's own helper,
    renamed ``inner``; whether the rule knows a helper that reaches a
    harmless one this way."""

    source: str
    within: bool = True


_WRAPPERS = {
    "through a helper": Wrapper("def helper(n):\n    return inner(n)\n"),
    "through two helpers": Wrapper(
        "def middle(n):\n    return inner(n)\n\ndef helper(n):\n    return middle(n)\n"
    ),
    "through a cell": Wrapper(
        "def make(f):\n    def helper(n):\n        return f(n)\n    return helper\n\n"
        "helper = make(inner)\n"
    ),
    "through a default": Wrapper("def helper(n, f=inner):\n    return f(n)\n"),
    "through a keyword-only default": Wrapper("def helper(n, *, f=inner):\n    return f(n)\n"),
    "beside a closure of the same code": Wrapper(
        "def wrap(f):\n    def call(n):\n        return f(n)\n    return call\n\n"
        "def harmless(n):\n    return n\n\nA = wrap(harmless)\nB = wrap(inner)\n\n"
        "def helper(n):\n    return A(n) * 0 + B(n)\n"
    ),
    "before a closure of the same code": Wrapper(
        "def wrap(f):\n    def call(n):\n        return f(n)\n    return call\n\n"
        "def harmless(n):\n    return n\n\nA = wrap(harmless)\nB = wrap(inner)\n\n"
        "def helper(n):\n    return B(n) + A(n) * 0\n"
    ),
    "through map": Wrapper("def helper(n):\n    return list(map(inner, [n]))[0]\n"),
    "in a branch": Wrapper(
        "def helper(n):\n    if n >= 0:\n        return inner(n)\n    return 0\n"
    ),
    "in a comprehension": Wrapper("def helper(n):\n    return [inner(i) for i in [n]][0]\n"),
    "as an argument of a helper": Wrapper(
        "def apply(f, n):\n    return f(n)\n\ndef helper(n):\n    return apply(inner, n)\n"
    ),
    "in a tuple": Wrapper(
        "TABLE = (inner,)\n\ndef helper(n):\n    return TABLE[0](n)\n", within=False
    ),
    "in a dict": Wrapper(
        "TABLE = {'f': inner}\n\ndef helper(n):\n    return TABLE['f'](n)\n", within=False
    ),
    "in a partial": Wrapper("helper = functools.partial(inner)\n", within=False),
}


def _base_cases() -> list[Case]:
    cases = [Case(f"pure: {name}", _helper(body), True) for name, body in _PURE.items()]
    cases += [Case(f"pure: {name}", source, True) for name, source in _PURE_SOURCES.items()]
    cases += [Case(f"outside: {name}", _helper(body), False) for name, body in _OUTSIDE.items()]
    cases += [
        Case(f"changing: {name}", _helper(body), False, repeatable=name not in _UNREPEATABLE)
        for name, body in _CHANGING.items()
    ]
    cases += [
        Case(f"changing: {name}", source, False) for name, source in _CHANGING_SOURCES.items()
    ]
    return cases


def _wrapped_cases() -> list[Case]:
    cases = []
    for case in _base_cases():
        inner = re.sub(r"\bhelper\b", "inner", case.source)
        for name, wrapper in _WRAPPERS.items():
            known = case.known and wrapper.within
            args = "[2]" if "partial" not in name else None
            source = inner + "\n" + wrapper.source
            cases.append(
                Case(f"{case.name}, {name}", source, known, args=args, repeatable=case.repeatable)
            )
    return cases


# Statements of the random helpers: over the locals a, b and xs.
_STATEMENTS = [
    "a = n + 1",
    "a = a * 2 % 7",
    "a += 1",
    "b = len(G_TUPLE)",
    "b = G_LIST[0]",
    "b = G_DICT['n']",
    "b = sum(xs) % 5",
    "b = max(xs + [1])",
    "xs = [a, b]",
    "xs = xs + [b]",
    "xs = list(xs)",
    "xs.append(a)",
    "xs[0] = b",
    "xs += [a]",
    "a = int(math.sqrt(a * a))",
    "for i in range(2):\n    a = a + i",
    "if a > 3:\n    b = b + 1",
    "ys = [x + 1 for x in xs]\nb = len(ys)",
    "d = {'k': a}\nd['k'] += 1\na = d['k']",
    "a = twice(a) % 7",
    "a, b = b, a",
    # These reach or change state.
    "xs = G_LIST",
    "xs = G_DICT['xs']",
    "xs = [G_LIST][0]",
    "xs = xs if a % 2 else G_LIST",
    "G_LIST.append(a)",
    "G_LIST[0] += 1",
    "G_DICT['n'] += 1",
    "G_DICT['xs'].append(1)",
    "a = tally()",
    "a = BOX.bump()",
    "a = next(G_ITER)",
    "b = random.randrange(5)",
    "push(xs, a)",
]
_RETURNS = [
    "return (a + b) % 9",
    "return (a + len(xs)) % 9",
    "return (a + b + len(G_LIST)) % 9",
    "return (a + G_DICT['n'] + len(G_DICT['xs'])) % 9",
    "return (len(xs) + xs[0]) % 9",
]


def _random_cases(count: int) -> list[Case]:
    rng = random.Random(403)
    cases = []
    for k in range(count):
        # Half of the helpers draw only from the statements that reach no state.
        pool = _STATEMENTS[:21] if k % 2 else _STATEMENTS
        body = ["a = n", "b = 1", "xs = [n]"]
        body += [rng.choice(pool) for _ in range(rng.randint(2, 6))]
        body.append(rng.choice(_RETURNS[:2] if k % 4 == 1 else _RETURNS))
        pre = "def twice(n):\n    return n * 2\n"
        # What the rule says is the rule's to say: the label is not used.
        cases.append(Case(f"random {k}", _helper("\n".join(body), pre), False))
    return cases


@functools.cache
def _code(source: str) -> types.CodeType:
    return compile(source, "<helper case>", "exec")


def _namespace(case: Case, kernel: str | None = None) -> dict[str, Any]:
    """A new namespace with the state, the case's helper and, if asked, a
    kernel whose loop makes the case's call."""
    scope: dict[str, Any] = {"__name__": "helper_case"}
    exec(_code(_PRELUDE), scope)
    exec(_code(case.source), scope)
    if kernel is not None:
        exec(_code(_KERNELS[kernel].replace("CALL", case.call)), scope)
    return scope


def _show(value: Any) -> str:
    """*value* as text, without running code of an object's own."""
    cls = type(value)
    if cls in (int, float, str, bool, bytes, type(None)):
        return repr(value)
    if cls in (list, tuple, set, frozenset):
        items = [_show(item) for item in value]
        return f"{cls.__name__}({sorted(items) if cls in (set, frozenset) else items})"
    if cls is dict:
        return str({_show(k): _show(v) for k, v in value.items()})
    if cls.__name__ in ("bytearray", "deque", "array"):
        return _show(list(value))
    return f"<{cls.__name__}>"


def _state(scope: dict[str, Any]) -> str:
    """The state a case's helpers can reach, as text."""
    parts = [
        f"{name}={_show(value)}"
        for name, value in sorted(scope.items())
        if name.isupper() or name.startswith("G_")
    ]
    parts.append(_show([scope["BOX"].n, scope["Box"].total, scope["G_IO"].getvalue()]))
    parts.append(_show([os.environ.get(_ENV), hash(scope["random"].getstate())]))
    for name, value in sorted(scope.items()):
        if type(value) is types.FunctionType and value.__module__ == "helper_case":
            cells = [cell.cell_contents for cell in value.__closure__ or ()]
            held = [value.__defaults__, value.__kwdefaults__, cells, dict(vars(value))]
            parts.append(f"{name}: {_show(held)}")
    return "\n".join(parts)


def _observe(case: Case) -> tuple[list[int], bool]:
    """The values of four plain calls, and whether a call changed state or
    returned another value than the one before."""
    scope = _namespace(case)
    before = _state(scope)
    values = [eval(case.call, scope) for _ in range(4)]
    return values, before != _state(scope) or len(set(values)) > 1


def _known(case: Case) -> bool:
    scope = _namespace(case)
    assert case.args is not None
    return changes_nothing(scope["helper"], eval(case.args, scope), None)


def _lowered(case: Case, kernel: str, unroll_threshold: int) -> Any:
    scope = _namespace(case, kernel)
    return pulse.compile(scope["kernel"], unroll_threshold=unroll_threshold, passes=()).lower(Q[0])


def _events(lowered: Any) -> list[tuple[Any, ...]]:
    return sorted((e.line, e.kind, e.start_cycles, e.duration_cycles) for e in lowered.schedule)


def _is_rolled(lowered: Any) -> bool:
    return "scf.for" in lowered.mlir()


def _check(case: Case, kernel: str = "value", labelled: bool = True) -> bool:
    """Compare the three for *case*; returns whether the loop was kept."""
    values, changed = _observe(case)
    repeats = case.repeatable
    if repeats:
        assert values == _observe(case)[0]
    known = _known(case) if case.args is not None else False
    if labelled and case.args is not None:
        assert known is case.known
    if changed or not repeats:
        # The one thing that must never happen.
        assert not known, f"known to change nothing, but four calls gave {values}"
        assert not case.known or not labelled
    kept = _lowered(case, kernel, 0)
    if kernel != "carried":
        assert _is_rolled(kept) is known
    if not repeats:
        return _is_rolled(kept)
    written = _lowered(case, kernel, 10**6)
    assert not _is_rolled(written)
    assert _events(kept) == _events(written)
    if kernel == "value":
        durations = [e.duration_cycles for e in kept.schedule if e.kind == "drive"]
        assert sorted(durations) == sorted(8 + 4 * value for value in values)
    return _is_rolled(kept)


_RETURNS_A_LIST = "def helper(n):\n    return G_LIST\n"
_APPENDS = "xs = helper(2)\nxs.append(1)\nvalue = len(xs) % 7"
# A helper that keeps the loop may hand the body a container that existed
# before the call. What the body then does with it is the body's: (helper,
# body), where the body leaves the number to drive with in ``value``.
_BODIES = {
    "appends to a global list": (_RETURNS_A_LIST, _APPENDS),
    "augments a global list": (_RETURNS_A_LIST, "xs = helper(2)\nxs += [1]\nvalue = len(xs) % 7"),
    "assigns an item of a global list": (
        _RETURNS_A_LIST,
        "xs = helper(2)\nxs[0] = xs[0] + 1\nvalue = xs[0] % 7",
    ),
    "appends to a default list": ("def helper(n, acc=[]):\n    return acc\n", _APPENDS),
    "appends to a list of a global dict": ("def helper(n):\n    return G_DICT['xs']\n", _APPENDS),
    "appends to a list in a tuple": (
        "def helper(n):\n    return (G_LIST, n)\n",
        "xs, k = helper(2)\nxs.append(k)\nvalue = len(xs) % 7",
    ),
    "appends to a list of a cell": (
        "def make():\n    xs = [1]\n    def helper(n):\n        return xs\n    return helper\n\n"
        "helper = make()\n",
        _APPENDS,
    ),
    "assigns an item of a global dict": (
        "def helper(n):\n    return G_DICT\n",
        "t = helper(2)\nt['n'] += 1\nvalue = t['n'] % 7",
    ),
    "updates a global dict": (
        "def helper(n):\n    return G_DICT\n",
        "t = helper(2)\nt.update(n=t['n'] + 1)\nvalue = t['n'] % 7",
    ),
    "adds to a global set": (
        "def helper(n):\n    return G_SET\n",
        "s = helper(2)\ns.add(len(s) + 1)\nvalue = len(s) % 7",
    ),
    "appends, then asks a helper for the size": (
        _RETURNS_A_LIST + "\ndef size(xs):\n    return len(xs)\n",
        "xs = helper(2)\nxs.append(1)\nvalue = size(xs) % 7",
    ),
    "appends, then a helper reads the global": (
        _RETURNS_A_LIST + "\ndef size(n):\n    return len(G_LIST)\n",
        "xs = helper(2)\nxs.append(1)\nvalue = size(2) % 7",
    ),
    "appends to a list the helper made": (
        "def helper(n):\n    return [n]\n",
        "xs = helper(2)\nxs.append(1)\nvalue = len(xs)",
    ),
    "advances an iterator the helper made": (
        "def helper(n):\n    return iter(G_LIST)\n",
        "it = helper(2)\nvalue = next(it)",
    ),
    "reads a global list": (_RETURNS_A_LIST, "xs = helper(2)\nvalue = xs[0] + len(xs) % 3"),
}
_BODY_KERNEL = """
@pulse.kernel
def kernel(q0):
    d = get_drive_line(q0)
    for _ in range(4):
        BODY
        drive(d, square(8 + 4 * value, 0.125))
        wait(d, 4)


def plain():
    driven = []
    for _ in range(4):
        BODY
        driven.append(8 + 4 * value)
    return driven
"""


def _ids(cases: list[Case]) -> list[str]:
    return [case.name for case in cases]


_BASE = _base_cases() + _OTHER_CALLS
_WRAPPED = _wrapped_cases()
_RANDOM = _random_cases(600)


def test_the_families_have_the_sizes_this_file_says():
    assert len(_BASE) == 299
    assert len(_WRAPPED) == 14 * (len(_BASE) - len(_OTHER_CALLS))
    assert len({case.name for case in _BASE + _WRAPPED + _RANDOM}) == len(
        _BASE + _WRAPPED + _RANDOM
    )


@pytest.mark.parametrize("case", _BASE, ids=_ids(_BASE))
def test_a_helper_gives_the_same_program_rolled_and_written_out(case):
    assert _check(case) is case.known


@pytest.mark.level2
# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["a bound method-nested"])
@pytest.mark.parametrize("kernel", ["twice", "nested", "carried"])
@pytest.mark.parametrize("case", _BASE, ids=_ids(_BASE))
def test_a_helper_gives_the_same_program_in_other_loops(case, kernel):
    _check(case, kernel)


# Each helper through one of the wrappers, each wrapper around some of the
# helpers (tests/_pairwise.py); --full-products runs every helper through
# every wrapper.
_WRAPPED_EACH = _pairwise.each_value(_WRAPPED, lambda case: case.name.rsplit(", ", 1))


@pytest.mark.level2
@pytest.mark.parametrize("case", _WRAPPED_EACH, ids=_ids(_WRAPPED_EACH))
def test_a_helper_reached_through_another_gives_the_same_program(case):
    assert _check(case) is case.known


@pytest.mark.parametrize("name", list(_BODIES))
def test_a_body_that_changes_what_a_helper_returned_gives_what_python_gives(name):
    helper, body = _BODIES[name]
    source = helper + _BODY_KERNEL.replace("BODY", body.replace("\n", "\n        "))
    programs = []
    for unroll_threshold in (0, 10**6):
        scope = _namespace(Case(name, source, True))
        kernel = pulse.compile(scope["kernel"], unroll_threshold=unroll_threshold, passes=())
        programs.append(kernel.lower(Q[0]))
    kept, written = programs
    assert _events(kept) == _events(written)
    driven = _namespace(Case(name, source, True))["plain"]()
    assert sorted(e.duration_cycles for e in kept.schedule if e.kind == "drive") == sorted(driven)
    assert not _is_rolled(written)
    # A loop that is kept drives the same in every iteration.
    assert not _is_rolled(kept) or len(set(driven)) == 1
    assert _is_rolled(kept) or name != "reads a global list"


@pytest.mark.level2
def test_random_helpers_give_the_same_program_rolled_and_written_out():
    kept = sum(_check(case, labelled=False) for case in _RANDOM)
    changing = sum(_observe(case)[1] for case in _RANDOM)
    # Both kinds are well represented, so neither comparison is empty.
    assert kept >= 200
    assert changing >= 150
