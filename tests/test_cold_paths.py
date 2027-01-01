# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The first use of each step loads only what the step needs.

Each check runs a fresh interpreter and lists the heavy modules a path left
in ``sys.modules``. ``test_import.py`` checks the import and compile of a
program; these add quantum systems with their calibration, a program's queries and
exports, classical calls and the modules behind them.
"""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest

from tests.export_v2.plugin import child_hook

_ROOT = str(Path(pulse.__file__).parent.parent)

# Modules of half a millisecond or more that compiling and exporting do not use.
_HEAVY = (
    "numpy",
    "pathlib",
    "urllib.parse",
    "ipaddress",
    "ctypes",
    "socket",
    "importlib.metadata",
    "cudaq_pulse.runtime.gpu",
    "hashlib",
    "json",
    "difflib",
    "textwrap",
)

_PROGRAM = """
import sys
import cudaq_pulse as p
from cudaq_pulse.classical import Link

@p.classical(min_latency_ns=200, nominal_latency_ns=300, max_latency_ns=400, link="gpu")
def decode(s: p.Bits) -> p.Bits:
    return [s[0]]

@p.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, drag(40, 0.2, 10.0, 0.5))
    sync(d, r)
    m = readout(r, square(500, 0.05))
    ok, c = decode.submit([m]).result(timeout=350 * p.ns)
    if ok:
        if c[0]:
            drive(d, square(20, 0.1))

system = p.ControlSystem(links={"gpu": Link(fixed_ns=100, bytes_per_ns=10, feedback_ns=50)})
dev = p.quantum_system("transmon_surface17")
low = p.compile(k, control_system=system).lower(dev.qudits[0])
"""


def _loaded(
    code: str, tmp_path: Path, modules: tuple[str, ...] = _HEAVY, *, replay: str = ""
) -> list[str]:
    script = tmp_path / "probe.py"
    source = f"{code}\nprint(sorted(m for m in {modules!r} if m in sys.modules))\n"
    env = dict(os.environ, PYTHONPATH=_ROOT)
    # Let the probe report its imports before loading the equivalence hook.
    hook = child_hook() if replay else ""
    if hook:
        source += hook + replay + "\n"
        env["PYTHONPATH"] += os.pathsep + str(Path(__file__).resolve().parents[1])
    script.write_text(source)
    result = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return ast.literal_eval(result.stdout.strip().splitlines()[-1])


def test_only_a_function_declared_with_a_timeout_loads_its_class(tmp_path):
    # A plain classical function, compiled and run on the host, never loads
    # classical._timed; declaring one with a timeout does.
    timed = ("cudaq_pulse.classical._timed",)
    code = _PROGRAM + "assert decode.submit([1]).result() == [1]\n"
    assert _loaded(code, tmp_path, timed) == []
    code += (
        "@p.classical(max_latency_ns=400, latency_mode='timeout', timeout_ns=250)\n"
        "def late(x: float) -> float:\n"
        "    return x\n"
    )
    assert _loaded(code, tmp_path, timed) == list(timed)


def test_devices_and_a_classical_program_load_no_heavy_module(tmp_path):
    code = (
        _PROGRAM
        + "p.quantum_system('transmon_lattice:4')\n"
        + "p.quantum_system('transmon_surface17', clock_ghz=1.0)\n"
        + "low.mlir(); low.schedule; low.segments; low.classical_report; str(low)\n"
        + "low.generic.bind([])\n"
    )
    assert _loaded(code, tmp_path) == []


def test_exports_load_no_heavy_module(tmp_path):
    code = (
        _PROGRAM
        + "from cudaq_pulse.controller import evaluate_expression, unroll\n"
        + "low.export_to_controller(); low.export_to_emulator()\n"
        + "unroll(low.export_to_controller(version=2))\n"
        + "evaluate_expression({'op': 'ne', 'type': 'int', 'of': [{'readout': 0}, {'const': 0}]},"
        + " readouts={0: 1})\n"
    )
    assert _loaded(code, tmp_path, replay="low.export_to_controller(version=2)") == []


def test_sampled_exports_load_no_heavy_module(tmp_path):
    # The export samples envelopes natively; only sample_waveform, which
    # returns an array, loads numpy.
    code = (
        _PROGRAM
        + "rate = 2 * dev.clock_ghz\n"
        + "low.export_to_controller(sample_rate_ghz=rate)\n"
        + "low.export_to_controller(sample_rate_ghz=rate, version=2)\n"
    )
    replay = "low.export_to_controller(sample_rate_ghz=rate, version=2)"
    assert _loaded(code, tmp_path, replay=replay) == []
    sample = code + "from cudaq_pulse.controller import sample_waveform\n"
    sample += "sample_waveform({'shape': 'neg', 'of': [{'shape': 'custom_samples',"
    sample += " 'samples': [0.5]}]}, 4)\n"
    assert _loaded(sample, tmp_path, ("numpy",), replay=replay) == ["numpy"]


def test_a_device_with_a_control_system_loads_no_heavy_module(tmp_path):
    code = (
        "import sys\nimport cudaq_pulse as p\n"
        "c = p.controller('reference.controller', drive_lines=[0, 1], readout_lines=[0, 1])\n"
        "p.quantum_system('transmon_surface17', layout=[0, 1],\n"
        "         control_system=p.ControlSystem(controllers=[c]))\n"
    )
    assert _loaded(code, tmp_path) == []


def test_an_idle_replacement_with_no_control_system_loads_no_control_systems(tmp_path):
    # Only a control system makes a line with a name, which idle replacement
    # looks for; with none, the control systems' module is not imported.
    code = (
        "import sys\nimport cudaq_pulse as p\n"
        "@p.kernel\n"
        "def held(a, b, cycles: int):\n"
        "    da = get_drive_line(a)\n"
        "    db = get_drive_line(b)\n"
        "    sync(da, db)\n"
        "    wait(da, cycles)\n"
        "    sync(da, db)\n"
        "@p.kernel\n"
        "def fill(q, window: int):\n"
        "    d = get_drive_line(q)\n"
        "    drive(d, square(16, 0.1))\n"
        "    wait(d, window - 16)\n"
        "dev = p.quantum_system('transmon_surface17')\n"
        "rule = p.IdleReplacement(fill, threshold=64)\n"
        "low = p.compile(held).replace_idle(rule).lower(dev.qudits[0], dev.qudits[1], 400)\n"
        "low.export_to_controller()\n"
    )
    assert _loaded(code, tmp_path, ("cudaq_pulse._system", "cudaq_pulse.classical._link")) == []


def test_detail_and_shot_duration_of_a_plain_program_load_no_control_systems(tmp_path):
    # Return delays (_acquire_offsets) are looked for only where a control
    # system has been made: a plain program's detail() and shot_duration()
    # import neither.
    code = (
        "import sys\nimport cudaq_pulse as p\n"
        "@p.kernel\n"
        "def k(q):\n"
        "    r = get_readout_line(q)\n"
        "    held = probe(r, square(100, 0.05))\n"
        "    acquire(held, 10, (square(30, 1.0), square(30, 0.0)), "
        "((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))\n"
        "dev = p.quantum_system('transmon_surface17')\n"
        "low = p.compile(k).lower(dev.qudits[0])\n"
        "low.detail()\nlow.shot_duration()\n"
    )
    assert _loaded(code, tmp_path, ("cudaq_pulse._system", "cudaq_pulse._acquire_offsets")) == []


def test_the_classical_call_helpers_load_neither_numpy_nor_ctypes(tmp_path):
    code = "import sys\nimport cudaq_pulse.runtime._calls\nimport cudaq_pulse.classical.wire\n"
    assert _loaded(code, tmp_path, ("numpy", "ctypes")) == []


def test_simulating_a_classical_program_loads_numpy(tmp_path):
    # The positive control of the checks above: the same probe sees numpy.
    code = _PROGRAM + "p.simulate(low)\n"
    assert _loaded(code, tmp_path, ("numpy",)) == ["numpy"]


_PLAIN = """
import sys
import cudaq_pulse as p

@p.kernel
def k(q):
    d = get_drive_line(q)
    drive(d, drag(40, 0.2, 10.0, 0.5))

dev = p.quantum_system("transmon_surface17")
low = p.compile(k).lower(dev.qudits[0])
"""

# What exporting a program does not build: the reports and their analyzer,
# the emulator and the call records.
_REPORTS = (
    "cudaq_pulse._controller_cost",
    "cudaq_pulse._classical_report",
    "cudaq_pulse.classical.emulation",
    "cudaq_pulse.classical._link",
    "cudaq_pulse.runtime._calls",
)


def test_a_program_in_cycles_loads_no_fractions(tmp_path):
    # Importing fractions compiles two regular expressions; only a clock
    # ratio of a control system, or reading a time's exact_ns, needs it.
    code = _PLAIN + "low.schedule; low.export_to_controller(); low.export_to_emulator()\n"
    assert _loaded(code, tmp_path, ("fractions", "decimal")) == []


def test_times_load_no_fractions(tmp_path):
    # Times do their exact arithmetic on ints.
    code = (
        _PLAIN + "t = (0.1 * p.us + 3 * p.ns) / 7 - p.ns\n"
        "assert repr(t) == '13.714285714285714 ns' and t < low.duration and t // p.ns == 13\n"
        "assert (t % p.ns) * 7 == 5 * p.ns and abs(-t) == t\n"
        "dev2 = p.quantum_system('transmon_surface17', clock_ghz=1.5)\n"
        "low2 = p.compile(k).lower(dev2.qudits[0])\n"
        "assert low2.duration > 0 * p.ns\n"
    )
    assert _loaded(code, tmp_path, ("fractions", "decimal")) == []
    exact = _PLAIN + "from fractions import Fraction\n"
    exact += "assert (0.1 * p.us).exact_ns == Fraction(100)\n"
    assert _loaded(exact, tmp_path, ("fractions",)) == ["fractions"]


def test_exports_build_no_report(tmp_path):
    code = _PLAIN + "low.export_to_controller(); low.export_to_emulator()\n"
    assert _loaded(code, tmp_path, _REPORTS) == []
    calls = _PROGRAM + "low.export_to_controller(); low.export_to_emulator()\n"
    assert _loaded(calls, tmp_path, _REPORTS) == [
        "cudaq_pulse._classical_report",
        "cudaq_pulse.classical._link",
    ]
    report = _PLAIN + "import cudaq_pulse.controller as c\nc.usage(low)\n"
    assert _loaded(report, tmp_path, _REPORTS) == ["cudaq_pulse._controller_cost"]


def test_exporting_an_emulated_program_loads_no_module(tmp_path):
    # The export lives in the wire format, which emulating loads too.
    code = (
        _PROGRAM + "from cudaq_pulse.classical import emulation\n"
        "emulation.emulate(low, shots_count=2, seed=1)\nbefore = set(sys.modules)\n"
        "low.export_to_controller(); low.export_to_emulator()\n"
        "new = [m for m in set(sys.modules) - before if m.startswith('cudaq_pulse.classical')]\n"
        "assert not new, new\n"
    )
    assert _loaded(code, tmp_path, ()) == []


def test_a_name_with_no_close_match_loads_no_difflib(tmp_path):
    # Only names that share enough letters with the unknown one go to difflib.
    code = (
        "import sys\nimport cudaq_pulse as p\n\n@p.kernel\ndef k(q):\n"
        "    d = get_drive_line(q)\n    drive(d, zzz_not_a_waveform(40))\n\n"
        "try:\n    p.compile(k).lower(p.quantum_system('transmon_surface17').qudits[0])\n"
        "except p.CompilationError as e:\n    assert 'did you mean' not in str(e), e\n"
    )
    assert _loaded(code, tmp_path, ("difflib",)) == []
    near = code.replace("zzz_not_a_waveform", "squar").replace("not in", "in")
    assert _loaded(near, tmp_path, ("difflib",)) == ["difflib"]


def test_not_of_a_negated_measurement_result_hands_nothing_on(tmp_path):
    # The handler of not hands not of a negated value to
    # kernel._conditions.held, which loads kernel._loop_bits only for the
    # truth of a condition on answers; not of a negated measurement result
    # loads nothing more.
    code = (
        "import sys\nimport cudaq_pulse as p\n\n@p.kernel\ndef k(q):\n"
        "    d = get_drive_line(q)\n    r = get_readout_line(q)\n"
        "    m = readout(r, square(500, 0.05))\n    nm = not m\n    x = not nm\n"
        "    if x:\n        drive(d, square(20, 0.1))\n\n"
        "p.compile(k).lower(p.quantum_system('transmon_surface17').qudits[0])\n"
    )
    assert _loaded(code, tmp_path, ("cudaq_pulse.kernel._loop_bits",)) == []


def test_the_doctor_loads_json_only_to_write_json(tmp_path):
    # importlib.metadata, which reads the package's version and wheel tags,
    # imports json itself on Python 3.13 and 3.14. Loaded first, with json
    # then dropped from sys.modules, any later import of json is the doctor's.
    code = (
        "import io, sys\nimport importlib.metadata\n"
        "for m in [m for m in sys.modules if m == 'json' or m.startswith('json.')]:\n"
        "    del sys.modules[m]\n"
        "import cudaq_pulse.doctor as d\nd.main([], out=io.StringIO())\n"
    )
    assert _loaded(code, tmp_path, ("json",)) == []
    report = code.replace("[]", f"['--system', {str(tmp_path / 'none.json')!r}, '--json']")
    assert _loaded(report, tmp_path, ("json",)) == ["json"]


def test_every_dataclass_has_a_docstring():
    # dataclass writes a missing docstring from inspect.signature, which costs
    # more than making the rest of the class.
    root = Path(pulse.__file__).parent
    missing = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.ClassDef)
                and any("dataclass" in ast.unparse(d) for d in node.decorator_list)
                and ast.get_docstring(node) is None
            ):
                missing.append(f"{path.relative_to(root)}:{node.name}")
    assert missing == []


# Describes the classes made dataclasses when first used, after touching each
# first in a different way: as made when used (argv[1] "used"), or made
# dataclasses where defined ("eager"), which must describe them the same.
_DESCRIBE = r"""
import copy, dataclasses, inspect, pickle, re, sys, types

if sys.argv[1] == "eager":
    import importlib.util

    class _Eager:
        def find_spec(self, name, path=None, target=None):
            if name != "cudaq_pulse._errors":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            # Problem, defined beside the decorator, is made where defined.
            source = spec.loader.get_source(name)
            lazy = "_made_when_used = _dataclass_when_used"
            assert lazy in source
            source = source.replace(lazy, "_made_when_used = dataclass")

            def exec_module(module):
                exec(compile(source, spec.origin, "exec"), module.__dict__)
                module._dataclass_when_used = lambda *, frozen: dataclasses.dataclass(frozen=frozen)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Eager())

import cudaq_pulse.controller as c
from cudaq_pulse import Problem
from cudaq_pulse.quantum_systems import ResidualZZ

classes = [ResidualZZ, c.FunctionUsage, c.ProcessorUsage, c.ControllerUsage, c.LimitExceeded,
           c.UsageReport, Problem]
made = [type(vars(cls)["__dataclass_fields__"]) is dict for cls in classes]
assert made == [sys.argv[1] == "eager"] * len(classes), made
out = []


def clean(value):
    return re.sub(r" at 0x[0-9a-f]+", "", repr(value))


def outcome(make):
    try:
        return clean(make())
    except Exception as error:
        return f"{type(error).__name__}: {error}"


if sys.argv[1] == "eager":
    pickled = pickle.dumps(c.LimitExceeded("f", "max_ops", 3.0, 2.0, "ops"))
    print(pickled.hex())
else:
    pickled = bytes.fromhex(sys.argv[2])
# The first use of each: unpickling, fields(), a class attribute, a
# signature, a subclass, a call, is_dataclass.
first = pickle.loads(pickled)
out.append(outcome(lambda: (repr(first), hash(first), first == first, pickle.dumps(first))))
out.append(outcome(lambda: dataclasses.fields(ResidualZZ)))
out.append(outcome(lambda: c.LimitExceeded.over))
out.append(outcome(lambda: inspect.signature(c.FunctionUsage)))


@dataclasses.dataclass(frozen=True)
class Sub(c.ProcessorUsage):
    "A subclass."

    extra: int = 0


out.append(outcome(lambda: c.ControllerUsage(0, "m", ())))
out.append(outcome(lambda: dataclasses.is_dataclass(c.UsageReport)))


class Plain(ResidualZZ):
    pass


def describe(cls):
    rows = [cls.__qualname__, [k.__name__ for k in cls.__mro__], clean(cls.__dataclass_params__)]
    for name, value in sorted(vars(cls).items()):
        if isinstance(value, types.FunctionType):
            code = value.__code__
            rows.append((name, value.__qualname__, value.__module__, code.co_code,
                         code.co_names, code.co_varnames, clean(value.__defaults__),
                         clean(value.__kwdefaults__), clean(value.__annotations__),
                         value.__doc__, hasattr(value, "__wrapped__")))
        else:
            rows.append((name, clean(value)))
    rows.append([clean(f) for f in dataclasses.fields(cls)])
    rows.append(str(inspect.signature(cls)))
    return rows


for cls in classes + [Sub, Plain]:
    out.append(describe(cls))
    obj = cls(*range(len(dataclasses.fields(cls))))
    out.append([outcome(lambda: repr(obj)), outcome(lambda: hash(obj)),
                outcome(lambda: obj == copy.copy(obj)),
                outcome(lambda: obj == dataclasses.replace(obj)),
                outcome(lambda: dataclasses.asdict(obj)), outcome(lambda: dataclasses.astuple(obj)),
                outcome(lambda: setattr(obj, "x", 1)), outcome(lambda: delattr(obj, "x")),
                outcome(lambda: obj.__match_args__), outcome(lambda: copy.deepcopy(obj) == obj)]
               + [outcome(lambda: pickle.dumps(obj, protocol)) for protocol in (2, 4, 5)]
               + [outcome(lambda: pickle.loads(pickle.dumps(obj)) == obj)])
print(repr(out))
"""


def test_a_dataclass_made_when_used_is_the_dataclass_made_where_defined():
    env = dict(os.environ, PYTHONPATH=_ROOT, PYTHONHASHSEED="0")

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-c", _DESCRIBE, *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip().splitlines()

    pickled, eager = run("eager")
    (used,) = run("used", pickled)
    assert used == eager


def test_a_dataclass_made_when_used_shows_no_other_thread_objects_methods():
    # While one thread makes the class, another that compares, hashes or
    # sets an attribute of an instance gets the dataclass's methods (after
    # waiting), never object's: equal instances compare equal and hash
    # alike, and a field cannot be set.
    import dataclasses
    import threading

    from cudaq_pulse._errors import _dataclass_when_used

    def trial() -> list[str]:
        class Row:
            """A row."""

            index: int

            def __init__(self, index: int) -> None:
                object.__setattr__(self, "index", index)

        made = _dataclass_when_used(frozen=True)(Row)
        a, b = made(1), made(1)
        go = threading.Event()
        seen: list[str] = []

        def watch() -> None:
            go.wait()
            for _ in range(300):
                if a != b:
                    seen.append("unequal")
                if hash(a) != hash(b):
                    seen.append("hashed apart")
                try:
                    a.index = 2  # type: ignore[misc]
                    seen.append("set a field")
                except dataclasses.FrozenInstanceError:
                    pass

        watcher = threading.Thread(target=watch)
        watcher.start()
        go.set()
        repr(a)
        watcher.join()
        return seen

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        seen = [what for _ in range(100) for what in trial()]
    finally:
        sys.setswitchinterval(interval)
    assert seen == []


def _awkward_classes() -> dict[str, type]:
    # A class body's __eq__ (which leaves __hash__ None), a default factory
    # whose cells reach itself, and slots of the class's own.
    from dataclasses import field

    def factory():
        def again(n: int = 0) -> list[int]:
            return [] if n > 3 else again(n + 1)

        return again

    class Equal:
        """e"""

        x: int

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Equal) and self.x == other.x

    class Factory:
        """f"""

        a: list[int] = field(default_factory=factory())

    class Slotted:
        """s"""

        __slots__ = ("x",)
        x: int

        def __init__(self, x: int) -> None:
            object.__setattr__(self, "x", x)

    return {"Equal": Equal, "Factory": Factory, "Slotted": Slotted}


@pytest.mark.parametrize("name", ["Equal", "Factory", "Slotted"])
def test_a_dataclass_made_when_used_behaves_as_one_made_where_defined(name):
    import dataclasses
    import pickle

    from cudaq_pulse._errors import _dataclass_when_used

    def behaviour(cls: type) -> list[str]:
        made = cls() if name == "Factory" else cls(1)
        again = cls() if name == "Factory" else cls(1)
        out = []
        for check in (
            lambda: repr(made),
            lambda: made == again,
            lambda: hash(made) == hash(again),
            lambda: setattr(made, "x", 2),
            lambda: [f.name for f in dataclasses.fields(cls)],
            lambda: pickle.loads(pickle.dumps(made)) == made,
        ):
            try:
                out.append(repr(check()))
            except Exception as error:
                out.append(type(error).__name__)
        return out

    eager = behaviour(dataclasses.dataclass(frozen=True)(_awkward_classes()[name]))
    lazy = behaviour(_dataclass_when_used(frozen=True)(_awkward_classes()[name]))
    assert lazy == eager


def test_a_dataclass_made_when_used_has_every_name_a_dataclass_sets():
    from dataclasses import dataclass, field

    from cudaq_pulse._errors import _DATACLASS_NAMES

    class Row:
        """A row."""

        a: int
        b: list[int] = field(default_factory=list)

    before = dict(vars(Row))
    dataclass(frozen=True)(Row)
    changed = {k for k, v in vars(Row).items() if k not in before or before[k] is not v}
    # Python 3.14 and later cache the annotations they evaluate on the class,
    # as here, where this module defers none (the package's modules all do).
    changed.discard("__annotations_cache__")
    assert changed == set(_DATACLASS_NAMES)
    assert "b" in before and "b" not in vars(Row)


def test_classes_most_programs_never_use_are_made_when_used():
    usage = [
        "ControllerUsage",
        "FunctionUsage",
        "LimitExceeded",
        "ProcessorUsage",
        "UsageReport",
    ]
    unmade = sorted(["ResidualZZ", "Problem", *usage])
    code = (
        _PLAIN + "import cudaq_pulse.controller as c\n"
        "low.schedule; low.export_to_controller(); low.export_to_emulator(); c.FunctionCost\n"
        f"names = [(n, getattr(c, n)) for n in {usage!r}]\n"
        "names += [('ResidualZZ', p.quantum_systems.ResidualZZ), ('Problem', p.Problem)]\n"
        "def unmade():\n"
        "    return sorted(n for n, cls in names\n"
        "                  if type(vars(cls)['__dataclass_fields__']) is not dict)\n"
        f"assert unmade() == {unmade!r}, unmade()\n"
        "low.controller_usage\n"
        f"assert unmade() == {[n for n in unmade if n != 'UsageReport']!r}, unmade()\n"
    )
    env = dict(os.environ, PYTHONPATH=_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_copying_a_time_keeps_it():
    # Kernel globals are snapshotted by deepcopy on each definition; a time,
    # being immutable, is its own copy.
    import copy

    t = 40 * pulse.ns
    assert copy.copy(t) is t and copy.deepcopy({"t": t})["t"] is t


def test_the_report_names_resolve_on_first_use():
    code = (
        "import pickle, sys\n"
        "import cudaq_pulse.controller as c\n"
        "from cudaq_pulse.classical import emulation\n"
        "assert 'cudaq_pulse._controller_cost' not in sys.modules\n"
        "assert set(c.__all__) <= set(dir(c)) and set(emulation.__all__) <= set(dir(emulation))\n"
        "from cudaq_pulse.controller import LinkUsage, usage\n"
        "assert c.LinkUsage is LinkUsage and 'usage' in vars(c)\n"
        "assert LinkUsage.__module__ == 'cudaq_pulse.controller'\n"
        "assert pickle.loads(pickle.dumps(LinkUsage)) is LinkUsage\n"
        "from cudaq_pulse.classical import wire\n"
        "assert emulation.export is wire._emulation_export\n"
        "assert emulation.FORMAT == wire._EMULATION_FORMAT\n"
    )
    env = dict(os.environ, PYTHONPATH=_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_simulating_without_shots_loads_no_random_generator(tmp_path):
    # numpy.random takes milliseconds to import, with the hashing it loads;
    # only drawing shots (or a program's calls) uses a generator.
    modules = ("numpy.random", "hashlib")
    assert _loaded(_PLAIN + "p.simulate(low)\n", tmp_path, modules) == []
    shots_count = _PLAIN + "p.simulate(low, shots_count=10, seed=1)\n"
    assert _loaded(shots_count, tmp_path, modules) != []


def test_a_system_without_drift_loads_no_drift_module(tmp_path):
    # Drift is loaded only where a program asks for it.
    modules = ("cudaq_pulse.quantum_systems.drift",)
    code = _PLAIN + "p.simulate(low, shots_count=10, seed=1)\nlow.export_to_controller()\n"
    assert _loaded(code, tmp_path, modules) == []
    drifting = _PLAIN + "from cudaq_pulse.quantum_systems.drift import Drift\n"
    assert _loaded(drifting, tmp_path, modules) == list(modules)


def test_a_system_without_sites_loads_no_sites_module(tmp_path):
    # Sites and zones are loaded only by a system built with them.
    modules = ("cudaq_pulse.quantum_systems._sited", "cudaq_pulse._sites")
    built = (
        "from cudaq_pulse.quantum_systems import PhysicalQudit as Q\n"
        "qs = p.quantum_system(name='q', qudits={0: Q(0, 5e9, 0.0, 0.0)})\n"
        "p.QuantumSystem.from_dict(qs.as_dict())\n"
    )
    code = _PLAIN + built + "p.simulate(low)\nlow.export_to_controller()\n"
    assert _loaded(code, tmp_path, modules) == []
    sited = _PLAIN + (
        "from cudaq_pulse.quantum_systems import PhysicalQudit as Q\n"
        "p.quantum_system(name='q', qudits={0: Q(0, 5e9, 0.0, 0.0, site=0)}, sites=[(0, 0)])\n"
    )
    assert _loaded(sited, tmp_path, modules) == [modules[0]]


def test_a_program_without_atoms_loads_no_neutral_atom_module(tmp_path):
    # The neutral-atom target is loaded only by the code that imports it.
    modules = ("cudaq_pulse.quantum_systems.neutral_atom",)
    code = _PLAIN + "p.simulate(low, shots_count=10, seed=1, readout='model')\n"
    assert _loaded(code + "low.export_to_controller()\n", tmp_path, modules) == []
    imaged = code + "from cudaq_pulse.quantum_systems.neutral_atom import FluorescenceReadout\n"
    assert _loaded(imaged, tmp_path, modules) == list(modules)


def test_simulating_loads_no_numpy_typing(tmp_path):
    # numpy.typing compiles regular expressions on import; the simulator
    # names its types for checkers only.
    assert _loaded(_PLAIN + "p.simulate(low)\n", tmp_path, ("numpy", "numpy.typing")) == ["numpy"]


# The modules of the package a first compile imports, each with a ceiling on
# its size: the nodes of its syntax tree, ``ast.walk`` of ``ast.parse`` of
# its source. The first compile in a process loads all of a module's
# compiled code, so everything added to one of these modules is paid by
# every program, whether or not it runs, and the perf gate's first_compile
# row counts its loading. Code a plain kernel does not run (an error's
# wording, a feature's bookkeeping) belongs in a module imported where it is
# first used, as _emit_errors is; raise a ceiling only for code every
# compile runs.
#
# The nodes are counted, not the bytes of the compiled code, because the
# count is the same for one source on every machine and every CPython the
# package supports (3.12.0 to 3.12.16, 3.13, 3.14 and 3.15 agree), where
# the compiled code of the tracer has four sizes over the releases of 3.12
# alone, 477 bytes apart. A node is about six bytes of compiled code, and
# comments and the text of a docstring are none. Each ceiling is the
# module's count when it was set, so a statement more is seen.
#
# _emitter, 4 nodes: where an arm of an if on a value known only when the
# program runs goes back to a loop's header and the other does not, the arm
# handler asks kernel._loop_exit (loaded there) for the refusal, in place
# of the one sentence it raised: the call takes two arguments more, the
# tracer and the arm's start (2 nodes each).
#
# _emitter: a loop short enough to be written out is tried as one loop first
# when its round has a way out (a break), so that one left on a value known
# only when the program runs is kept one loop: the scan of the round that
# counts its calls also notes a jump past the loop or a return, and is made
# once per loop of a kernel's code, kept by the code and the loop's place, so
# that a compile after the first does not scan again (it ran 100 bytecodes of
# compile_dd_cpmg8's 9,234 per compile). The scan is in kernel/_round_calls.py,
# loaded the first time a trace reaches a loop; here, the cache and the call
# of it on a miss. And less 124: the refusals of custom()'s
# arguments and of an envelope value, unequal durations, kernel calls nested
# too deep, a ** argument, a value known only at run time used while tracing
# or outside its if, a choice of too many values, a loop too long, range()'s
# arity, a starred pulse value, keyword arguments with no signature, an
# unassigned closure variable and an if on a value of another type are
# worded in kernel/_emit_errors.py, loaded when one is raised.
_FIRST_COMPILE = {
    # The test of a value that results chose and the check of what an if
    # can choose are not counted here: they are in _conditions, each behind
    # a name here that gives way to it at its first use.
    # And 4 nodes (31,166 -> 31,170): the call of kernel._loop_exit below.
    # And 20 nodes (31,170 -> 31,190): before its push, the handler of
    # ``not`` of a negation tests whether the bit it pushes is the truth of
    # a condition on answers (10 nodes) and hands that one to
    # kernel._conditions (loaded there), which has the loops that follow
    # looked at (the import and the call, 10 nodes). ``not`` of a negated
    # measurement result runs the test alone: six instructions more on each
    # CPython the package supports. The handler names nothing the tracer's
    # loop did not name, and no jump of that loop takes a second instruction
    # it did not take (the tests of the loop below).
    # And 20 nodes (31,190 -> 31,210): line.tones' first read of a
    # transition's tone gives the tone its transition where the qudit has a
    # carrier per transition (the class attribute per_transition of
    # quantum_systems._carriers.Carriers, read with getattr: no import);
    # a program that reads no such tone runs none of it.
    # And 144 nodes (31,210 -> 31,354): the trace's sites (_sites), one slot
    # of the channel record and its type; the call to Sites.arm_end on the
    # line that refused an arm changing host state, by the class exactly;
    # and, where a loop traced as one body changed a container, the call to
    # _sites.loop_ended and the trace of the round again that it may ask
    # for: only a program that moves a qudit gets there.
    # And 81 nodes (31,354 -> 31,435): where a loop traced as one body is
    # written out once _sites is loaded, the call that writes out only its
    # first rounds when they move qudits elsewhere (_sites.peel); where it
    # is kept and its rounds moved qudits, the call that keeps the outcomes
    # of the results it carries out (Sites.carried).
    # And 27 nodes (31,435 -> 31,462) for get_coupling_line, which a kernel
    # may call by its bare name before kernel._coupling is loaded: the name
    # among the ops a kernel calls (KERNEL_OPS, 1), its function in the map
    # of the functions that are ops (10), and the hand-over of its call to
    # kernel._coupling (16). What traces a coupling line is in
    # kernel._coupling, which also writes what the tracer's tables and its
    # sync say of one when it loads.
    # And 16 nodes (31,462 -> 31,478): an if whose arms end the function
    # tests the names of its arms for the one an arm that returned a value
    # sets, and hands that if to kernel._returned_arms (loaded there), in
    # place of putting the stack back and taking the length of its
    # instructions (12); an arm that returns a value is handed there, in
    # place of the refusal, with the tracer and the value (4). And 6
    # (31,478 -> 31,484): that if hands kernel._returned_arms its arms' names
    # and its test, so that a kernel whose arms return two of its
    # measurements is refused for that, with the measurements to return.
    # And 163 nodes (31,484 -> 31,647): the one table of the kinds of line
    # wait() and sync() take, and take_timed_line, by which kernel/_coupling.py
    # and kernel/_moves.py add theirs when they load (in place of each
    # patching the tracer's tables); get_move_line and move, names of the
    # kernel language that are not in KERNEL_OPS, handed to kernel/_moves.py
    # (loaded there) where a name is neither in the table nor range, and
    # their keywords handed over as one argument. None of it runs in a
    # program that takes neither a coupling line nor a move line.
    # Less 159 nodes (31,647 -> 31,488): the body of a loop of no rounds is
    # not traced, so the code that traced it as one loop's body and bound
    # its names after it is gone.
    # Less 117 nodes (31,488 -> 31,371): unpacking into names a value that is
    # not a tuple or list (a range, a zip, a generator) and the error for one
    # that cannot be are in kernel/_unpack.py, loaded there; the tracer keeps
    # the name its loop calls, which gives way to it at its first use.
    # And 1 node (31,371 -> 31,372): "call" among the ops whose keywords are
    # handed over as one argument, read wherever an op is called with
    # keywords; the call's record and its checks are in
    # kernel/_definition_calls.py, loaded there.
    # And 26 nodes (31,372 -> 31,398): on a line's first fetch, the test of
    # the builder's _arm_lines and, from the first if on, the call of
    # kernel/_arm_lines.first_fetch, loaded there; a kernel without ifs
    # runs the test only.
    # Less 91 nodes (31,398 -> 31,307): the errors for an attribute an IR
    # value does not have and for calling a classical function without
    # submit() are in kernel/_emit_errors.py, loaded there; a submit() a class
    # names as a request (classical._timed, for a function declared with a
    # timeout) is asked of a method's class where its function is at hand.
    # Less 12 nodes (31,307 -> 31,295): the submit() of a subclass of
    # ClassicalFunction is a request too, and ClassicalFunction.submit(f, ...)
    # one; the errors for a Python call given kernel parameters and for one
    # that ran a pulse op, and the count of a kernel call's arguments, are in
    # kernel/_emit_errors.py, loaded there.
    # Less 31 nodes (31,295 -> 31,264): a submit() read off a class of
    # classical function, or overridden, is told where an attribute is kept
    # (kernel/_classical.py, loaded there); a subclass's direct call is
    # refused in the branch for objects called; a custom() envelope's value
    # that is not a float is read in kernel/_emit_errors.py, loaded there.
    # Less 153 nodes (31,264 -> 31,111): _made_in_if, which only
    # kernel/_conditions.py and kernel/_kept.py call, is in _conditions.
    # Less 9 nodes (31,111 -> 31,102): an if drops the channels its arms
    # acquired through the tracer's channels (_branch_journal.JournalLines.
    # drop_acquired), which keeps those of lines first fetched in arms for a
    # fetch after the if (kernel/_arm_lines.py).
    # And 15 nodes (31,102 -> 31,117): a name a kept loop's body binds to a
    # value of a line made before the loop, which the body left as it was
    # (fetched, never driven), is not carried through the loop
    # (_stale_names): carried, it was a second value of the line, and the
    # loops around used the one from before them. The test is one compare
    # more for such a name only. And 25 nodes (31,117 -> 31,142): where two
    # names a kept loop's body left hold one value of a line (``p = d``),
    # the loop carries the line once (kernel/_line_names.py, loaded there):
    # carried for each name, the line had two values in the loop. The test
    # is one compare of two lengths a kept loop, after the names.
    # Less 289 nodes (31,142 -> 30,853; the tracer had 31,128): the loops a
    # trace is writing out now, read off the call stack for the error of a
    # trace past its limit, are in kernel/_unrolled_loops.py, loaded there
    # (721 nodes). Names a kept loop's body rebinds add 446: after a kept
    # loop, a list its body made holds each line's value after the loop, as
    # a name does (run by a kept loop whose body changed a list); a body
    # that changed a list, or is traced again with list places entering on
    # new channels, has its list places looked at in kernel/_kept_slots.py
    # (loaded there); a waveform left by the body, a name an arm binds
    # alone, a choice of too many values and a line both arms fetch are each
    # an import and a call in the branch that meets them
    # (kernel/_kept_waveforms.py, _round_joins.py, _settled.py,
    # _arm_lines.py); a roll undone gives back the rounds its trace counted
    # as written out; and a loop the default threshold writes out, written
    # out kept as its rounds differ, is not traced as one body again (one
    # look per roll at a set that is None until then, and its slot of
    # _Lines). Plus 8 (30,853 -> 30,861) from main: the count of changes
    # a kept loop's ifs compare is kept per trace, in the list the emitters
    # share.
    # And 17 nodes (30,861 -> 30,878): _resolve_global keeps the placeholder
    # for a pulse op's name it does not find (one compare more on each bare
    # op name) and gives any other name to kernel/_undefined.py (loaded
    # there), which refuses its use as Python's NameError (#1286).
    # And 50 nodes (30,878 -> 30,928; the tracer had 30,840): in a rolled
    # body or an arm, the tracer's own reads of an iterator (for, *, in,
    # unpacking, +=) ask kernel/_host_state.check_read, loaded there, whether
    # the body made it. Elsewhere an iterator costs two compares more.
    # Plus 19 (30,928 -> 30,947) from main: the annotations of _Tones that
    # mypy 2.5 reads (#1707).
    # And 21 nodes (30,947 -> 30,968): once a loop is remembered for writing
    # out or retrying, a loop's trace asks kernel/_round_joins.waveform_retry,
    # loaded there, for the names a body reads before it rebinds them.
    "cudaq_pulse.kernel._emitter": 30_968,
    "cudaq_pulse.kernel.bytecode_bridge": 526,
    # The select of a value that results chose is not counted here: it is in
    # _conditions, loaded at the first such value. The record of what an if
    # tests is ("if": operands in the region record, 3 nodes): every if on
    # a measurement result writes it. And the four nodes of one opcode,
    # _STAND_IN: the opcodes of the packed records are read from this module
    # (tools/check-packed-schema.py); the code that writes the record is in
    # kernel/_loop_entries.py.
    # And 19 nodes where a wait whose length is an answer hands its record
    # to kernel/_break_sites.py, which notes its kernel line: the import,
    # the call with the record's five values, and the return.
    # Less 317 nodes (12,522 -> 12,205): the watch on a kernel traced again
    # for a rejected value's line is in kernel/_retrace.py, loaded there.
    # And 62 nodes (12,205 -> 12,267): the record of a tone of a transition
    # (a qudit with a carrier per transition) carries the transition's levels
    # after its frequency and phase, in a branch of its own, so that a tone
    # of a qudit with a ladder writes its three words as before.
    # And 41 nodes (12,267 -> 12,308): a waveform length that float
    # arguments may set is handed, as it is traced, to
    # _waits.WaveformLengthValue, loaded there, which keeps it a value of the
    # module (a duration's and a flat top's import and call, and where the
    # integer of a value would make it static, the test for one).
    # Less 367 nodes (12,308 -> 11,941): what tells the compiler's own code
    # and the standard library's from the kernel's host code (an installed
    # package's included), and the builtins that act outside the trace, are
    # in kernel/_retrace.py with the watch that alone uses them.
    # And 70 nodes (11,941 -> 12,011): a waveform's sigma that float
    # arguments set is handed, as it is traced, to _waits.note_sigma
    # (loaded there), which records it for the check each call makes: the
    # test of its slot, the import and the call, only for a symbolic value;
    # the builder's sigmas (a class attribute, a list once it has one) and
    # their count in a checkpoint, which a rollback cuts them back to.
    # And 4 nodes (12,011 -> 12,015): definition_calls, the class attribute
    # every compile reads to tell a trace that called a definition by name;
    # the record's opcode and the code that writes it are in
    # kernel/_definition_calls.py.
    # And 7 nodes (12,015 -> 12,022): _arm_lines, a class attribute None that
    # an if makes a dict, which tells the tracer to hand a line's first
    # fetch to kernel/_arm_lines.py from the first if on.
    # And 8 nodes (12,022 -> 12,030): the "mark" each if and loop region
    # gets as it opens, an object a checkpoint's copy of the region keeps;
    # an if's is a list of where its record ends, for a line's fetch moved
    # before it (kernel/_arm_lines.py), and a loop's an empty dict, within
    # the same ceiling.
    "cudaq_pulse.kernel.packed_ir_builder": 12_030,
}
# The standard library's modules packed_ir_builder imports with it.
_FIRST_COMPILE_STDLIB = {"array", "struct", "_struct"}
# _PLAIN up to its compile: the kernel and the quantum system.
_PLAIN_KERNEL = _PLAIN.rsplit("low = ", 1)[0]


def test_a_first_compile_imports_only_the_tracer_and_the_packed_builder(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(
        _PLAIN_KERNEL
        + "before = set(sys.modules)\n"
        + "p.compile(k).lower(dev.qudits[0])\n"
        + "print(sorted(set(sys.modules) - before))\n"
    )
    env = dict(os.environ, PYTHONPATH=_ROOT)
    result = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    loaded = set(ast.literal_eval(result.stdout.strip().splitlines()[-1]))
    assert {m for m in loaded if m.startswith("cudaq_pulse")} == set(_FIRST_COMPILE)
    assert loaded - set(_FIRST_COMPILE) <= _FIRST_COMPILE_STDLIB


@pytest.mark.parametrize("module", sorted(_FIRST_COMPILE))
def test_a_module_the_first_compile_imports_stays_under_its_ceiling(module):
    source = Path(importlib.util.find_spec(module).origin).read_text()
    nodes = sum(1 for _ in ast.walk(ast.parse(source)))
    assert nodes <= _FIRST_COMPILE[module], (
        f"{module} has {nodes:,} syntax nodes, over its ceiling of {_FIRST_COMPILE[module]:,}: "
        "move what a plain kernel does not run into a module imported on first use"
    )


# The tracer's main function, ``PulseIREmitter._loop``, is one chain of
# ``elif op is ...`` tests, one per op it handles. Two things there cost
# every trace an instruction more per op for code that only some kernels
# run, with no row of the performance gate moving unless it runs that code:
#
# - A name. The function's names are numbered in the order they first
#   come, an instruction that names one numbered 128 or above takes a second
#   instruction (``EXTENDED_ARG``) each time it runs, and the function has
#   more than 128: a name added before the last ones moves them up by one.
#   The handler of ``not`` hands ``not`` of a negated value to
#   ``kernel._conditions.held`` by an import inside the function, which
#   costs a kernel without such a ``not`` nothing only because
#   ``_conditions`` and ``held`` are names the function has for other uses.
# - A longer handler. The test of an op jumps over its handler to the next
#   test, and a jump over more than 255 units of compiled code takes an
#   ``EXTENDED_ARG`` too, which every op handled further down runs.
#
# So the count of the function's names, of its instructions that name one
# at 128 or above, and of its jumps that take a second instruction are held
# here for each CPython the package supports, with the releases they were
# taken on. Each count is that of the function before ``not`` handed
# anything on, so a handler made longer, or a name added, is seen on the
# interpreter that numbers it so.
#
# The handler of ``not`` is below that limit: the jump over it spans 219
# units on CPython 3.15 (218 on 3.14, 209 on 3.13, 189 on 3.12), and 37
# more units added to it make the tests below fail on 3.15 (three more
# made them fail on 3.14 and 3.15 once). Do not change a count to make them
# pass: put what only some kernels run into ``kernel._conditions.held`` (or
# another function of a module loaded on first use), or make the handler
# shorter elsewhere.
#
# A CPython release can compile the same source to other code. On a release
# the counts were not taken on, a test whose count does not hold is skipped
# with a message rather than failing. Then compile main's
# ``kernel/_emitter.py`` with that release: where main's counts differ from
# the ones here as well, add the release with main's counts (a key with
# its micro version); where they do not, the change made them differ.
_LOOP_COUNTS = {
    # (names, instructions naming one at 128 or above, jumps that take a
    # second instruction), and the micro versions they were taken on
    # One jump more than before a dict keyed by qudit handles could be read
    # with a qudit: the subscript handler's jump back to the read's result,
    # taken only when Python refused the read.
    # Two names, three instructions naming one at 128 or above and, on 3.12
    # and 3.13, one jump more than before an unknown line= of get_drive_line
    # or get_readout_line was worded with the trace's qudits: all in the
    # function's exception handler, which runs only after an op raised. The
    # code before the handler compiles to the same instructions as before.
    (3, 12): ((152, 24, 79), {3, 15, 16}),
    (3, 13): ((152, 24, 68), {18}),
    (3, 14): ((152, 24, 83), {10}),
    (3, 15): ((152, 24, 83), {2}),
}


def _loop_code():
    import dis

    from cudaq_pulse.kernel._emitter import PulseIREmitter

    code = PulseIREmitter._loop.__code__
    return code, list(dis.get_instructions(code))


def _long(instructions, opcodes):
    # The instructions among *opcodes* that take an EXTENDED_ARG.
    return [
        after
        for before, after in zip(instructions, instructions[1:], strict=False)
        if before.opname == "EXTENDED_ARG" and after.opcode in opcodes
    ]


def _counts():
    # The counts of this CPython, and whether they were taken on this release.
    version = sys.version_info
    if version[:3] in _LOOP_COUNTS:
        return _LOOP_COUNTS[version[:3]][0], True
    if version[:2] not in _LOOP_COUNTS:
        pytest.skip(f"no count for CPython {version.major}.{version.minor}")
    counts, taken = _LOOP_COUNTS[version[:2]]
    return counts, version.micro in taken


def _holds(ok, counts_taken_here, message):
    if not ok and not counts_taken_here:
        version = ".".join(str(n) for n in sys.version_info[:3])
        pytest.skip(
            f"CPython {version} is not a release the counts of PulseIREmitter._loop were taken "
            "on, and they do not hold on it: compile main's kernel/_emitter.py with it and, "
            "where main's counts differ as well, add this release with them to _LOOP_COUNTS; "
            f"where they do not, the change made them differ ({message})"
        )
    assert ok, message


def test_the_tracers_main_function_names_what_it_named():
    import dis

    counts, taken_here = _counts()
    code, instructions = _loop_code()
    far = _long(instructions, {dis.opmap["LOAD_ATTR"], dis.opmap["LOAD_GLOBAL"]})
    _holds(
        (len(code.co_names), len(far)) == counts[:2]
        and {"held", "_conditions"} <= set(code.co_names[:128]),
        taken_here,
        "PulseIREmitter._loop has another count of names, or of instructions that take a "
        "second one for the number of their name: a name added to it makes the handlers "
        "after it cost an instruction more in every trace; use one of its names, or code "
        "in a module loaded on first use",
    )


def test_the_test_of_not_in_the_tracers_main_function_jumps_in_one_instruction():
    _, taken_here = _counts()
    _, instructions = _loop_code()
    at = next(
        i
        for i, x in enumerate(instructions)
        if x.argval == "_not" or (isinstance(x.argval, tuple) and "_not" in x.argval)
    )
    jump = next(i for i in range(at, at + 6) if instructions[i].opname.startswith("POP_JUMP"))
    _holds(
        instructions[jump - 1].opname != "EXTENDED_ARG",
        taken_here,
        "the handler of not in PulseIREmitter._loop is longer than one jump reaches: every op "
        "handled after it costs an instruction more in every trace; move code that only some "
        "kernels run into kernel._conditions.held, or make the handler shorter elsewhere",
    )


def test_no_jump_of_the_tracers_main_function_takes_a_second_instruction_it_did_not():
    import dis

    counts, taken_here = _counts()
    _, instructions = _loop_code()
    if sys.version_info < (3, 13):
        jumps = set(dis.hasjrel) | set(dis.hasjabs)
    else:
        jumps = set(dis.hasjump)
    _holds(
        len(_long(instructions, jumps)) == counts[2],
        taken_here,
        "a jump of PulseIREmitter._loop takes another count of second instructions "
        "(EXTENDED_ARG): a handler made longer than one jump reaches makes every op handled "
        "after it cost an instruction more in every trace; move code that only some kernels "
        "run behind one call, or into a module loaded on first use",
    )


_TIMING_BREAKS = (
    "cudaq_pulse.kernel._break_sites",
    "cudaq_pulse._break_errors",
    "cudaq_pulse._timing",
)

_ANSWER_WAIT = """
@p.classical(max_latency_ns=200, link="gpu")
def gap(s: p.Bits) -> float:
    return 40.0 if s[0] else 80.0

@p.kernel
def waits(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(500, 0.05))
    t = gap.submit([m]).result()
    wait(d, t * p.ns, bounds=(20 * p.ns, 100 * p.ns))

waited = p.compile(waits, control_system=system).lower(dev.qudits[0])
assert "pulse.break_line = 0" in waited.mlir()
"""


def test_only_a_wait_whose_length_is_an_answer_loads_what_notes_its_kernel_line(tmp_path):
    # A program with classical calls, compiled and exported, loads nothing
    # of the kernel lines of such waits; the first such wait loads the
    # module that notes them, and neither the errors' nor the report's.
    plain = _PROGRAM + "low.export_to_controller(); low.segments()\n"
    assert _loaded(plain, tmp_path, _TIMING_BREAKS) == []
    assert _loaded(_PROGRAM + _ANSWER_WAIT, tmp_path, _TIMING_BREAKS) == [
        "cudaq_pulse.kernel._break_sites"
    ]
