# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finding controller backends by their entry points, with a dummy backend."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import threading
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends
from cudaq_pulse.controller import ControllerLimitError

from tests._handles import ladder_target

_PLUGINS = Path(__file__).resolve().parent / "plugins"


def _install(tmp_path, monkeypatch, entries: dict[str, str], name: str = "dummy-controller"):
    """A distribution declaring *entries* in the backends group, as if
    installed: its dist-info on sys.path, beside the dummy plugin's module."""
    info = tmp_path / f"{name.replace('-', '_')}-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\n")
    lines = "".join(f"{key} = {value}\n" for key, value in entries.items())
    (info / "entry_points.txt").write_text(f"[{backends.GROUP}]\n{lines}")
    monkeypatch.syspath_prepend(str(_PLUGINS))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(backends, "_loaded", {})


@pytest.fixture
def installed(tmp_path, monkeypatch):
    _install(tmp_path, monkeypatch, {"dummy": "dummy_controller:DummyBackend"})
    yield
    sys.modules.pop("dummy_controller", None)


@pulse.kernel
def drive_and_measure(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, gaussian(40, 0.5, 10.0))
    sync(d, r)
    readout(r, square(200, 0.05))


@pulse.kernel
def two_readouts(q, r):
    ra = get_readout_line(q)
    rb = get_readout_line(r)
    readout(ra, square(40, 0.05))
    readout(rb, square(40, 0.05))


def _device():
    return ladder_target(4, clock_ghz=1.0)


def test_an_installed_backend_is_listed_without_being_imported(installed):
    assert "dummy" in backends.available()
    assert "dummy_controller" not in sys.modules


def test_an_installed_backend_compiles_emits_and_runs(installed):
    backend = backends.get("dummy")
    assert isinstance(backend, backends.Backend) and backend.name == "dummy"
    assert backends.get("dummy") is backend
    dev = _device()
    compiled = pulse.compile(
        drive_and_measure, quantum_system=dev, control_system=backend.control_system()
    )
    artifact = backend.emit(compiled.lower(dev.qudits[0]).export_to_controller())
    assert artifact == [(0, 0, "drive", "gaussian"), (40, 1, "readout", "square")]
    assert backend.run(artifact, shots_count=3)["outcomes"] == [[0], [0], [0]]


def test_the_backends_limits_reject_what_its_controller_cannot_play(installed):
    dev = _device()
    machine = backends.get("dummy").control_system()
    with pytest.raises(ControllerLimitError, match="detector 0"):
        pulse.compile(
            two_readouts, quantum_system=dev, schedule="asap", control_system=machine
        ).lower(dev.qudits[0], dev.qudits[1])
    # Serialized by the scheduler, with the detector's hold time between them.
    machine = dataclasses.replace(machine, line_switch_penalty_cycles=10)
    pulse.compile(two_readouts, quantum_system=dev, schedule="rcp", control_system=machine).lower(
        dev.qudits[0], dev.qudits[1]
    )


def test_an_unknown_backend_names_the_installed_ones(installed):
    with pytest.raises(backends.BackendNotFoundError, match=r"no controller backend 'tape'.*dummy"):
        backends.get("tape")
    assert issubclass(backends.BackendNotFoundError, LookupError)


def test_a_registered_backend_takes_precedence_and_can_be_removed(installed):
    class Other:
        name = "dummy"

        def control_system(self):
            return pulse.ControlSystem()

        def emit(self, program):
            return "other"

        def run(self, artifact, *, shots_count=1):
            return artifact

    backends.register("dummy", Other)
    try:
        assert backends.get("dummy").emit({}) == "other"
        assert "dummy_controller" not in sys.modules
    finally:
        backends.unregister("dummy")
    assert type(backends.get("dummy")).__name__ == "DummyBackend"
    with pytest.raises(ValueError, match="identifier"):
        backends.register("not a name", Other)


class _TextBackend:
    name = "text"

    def control_system(self):
        return pulse.ControlSystem()

    def emit(self, program):
        return "text"

    def run(self, artifact, *, shots_count=1):
        return artifact


def test_a_registered_factory_that_asks_the_registry_does_not_deadlock(installed):
    seen = []

    def factory():
        seen.append(backends.available())
        seen.append(backends.get("text2"))
        return _TextBackend()

    backends.register("text2", _TextBackend)
    backends.register("text", factory)
    try:
        backend = backends.get("text")
        assert type(backend).__name__ == "_TextBackend"
        assert {"text", "text2"} <= set(seen[0])
        assert type(seen[1]).__name__ == "_TextBackend"
    finally:
        backends.unregister("text")
        backends.unregister("text2")


def test_two_threads_getting_a_new_name_receive_the_one_backend(installed):
    started = threading.Event()
    release = threading.Event()
    made = []

    def factory():
        started.set()
        release.wait(5)
        backend = _TextBackend()
        made.append(backend)
        return backend

    backends.register("text", factory)
    got = []
    threads = [threading.Thread(target=lambda: got.append(backends.get("text"))) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        assert started.wait(5)
        release.set()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()
        assert len(got) == 2 and got[0] is got[1] is made[0]
    finally:
        release.set()
        for thread in threads:
            thread.join(5)
        backends.unregister("text")


def test_unregistering_a_name_never_registered_does_nothing(installed):
    available_before = backends.available()

    assert backends.unregister("never_registered") is None
    assert backends.available() == available_before

    # "dummy" is installed but was never registered: unregister leaves it alone.
    assert backends.unregister("dummy") is None
    assert backends.available() == available_before
    assert type(backends.get("dummy")).__name__ == "DummyBackend"


def test_register_and_get_validate_name_and_factory(installed):
    registered_before = dict(backends._registered)
    available_before = backends.available()

    with pytest.raises(pulse.InvalidTypeError, match="callable"):
        backends.register("text", 3)  # type: ignore[arg-type]
    assert "text" not in backends._registered
    assert "text" not in backends.available()

    with pytest.raises(pulse.InvalidTypeError, match="str"):
        backends.register(3, lambda: None)  # type: ignore[arg-type]
    assert backends._registered == registered_before
    assert backends.available() == available_before

    with pytest.raises(pulse.InvalidTypeError, match="str"):
        backends.get(3)  # type: ignore[arg-type]

    with pytest.raises(backends.BackendNotFoundError, match=r"no controller backend 'missing'"):
        backends.get("missing")


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("json", "not a cudaq_pulse.backends.Backend"),
        ("dummy_controller:OldBackend", r"reads cudaq-pulse.controller/0; .* exports"),
        ("no_such_module:Backend", r"failed to load: ModuleNotFoundError"),
    ],
    ids=["not-a-backend", "old-format", "import-error"],
)
def test_an_incompatible_backend_is_refused(tmp_path, monkeypatch, target, message):
    _install(tmp_path, monkeypatch, {"broken": target}, name="broken")
    with pytest.raises(backends.IncompatibleBackendError, match=message) as caught:
        backends.get("broken")
    assert isinstance(caught.value, backends.BackendError)
    assert isinstance(caught.value, TypeError)
    sys.modules.pop("dummy_controller", None)


_PUBLIC = [
    "GROUP",
    "Backend",
    "BackendError",
    "BackendNotFoundError",
    "IncompatibleBackendError",
    "available",
    "get",
    "register",
    "unregister",
    "validate",
]


def test_every_public_name_imports_from_the_backends_module():
    """``import cudaq_pulse.backends``, ``from cudaq_pulse import backends``,
    ``pulse.backends`` and ``from cudaq_pulse.backends import X`` give one
    module and its names, in a fresh interpreter."""
    code = (
        "import json, pickle, cudaq_pulse.backends, cudaq_pulse as pulse\n"
        "from cudaq_pulse import backends\n"
        f"from cudaq_pulse.backends import {', '.join(_PUBLIC)}\n"
        "names = dict(globals())\n"
        "print(json.dumps([backends is cudaq_pulse.backends is pulse.backends, backends.__all__,"
        " [names[n] is getattr(backends, n) for n in backends.__all__],"
        " sorted({getattr(names[n], '__module__', backends.__name__) for n in backends.__all__}),"
        " GROUP, type(pickle.loads(pickle.dumps(BackendNotFoundError('x')))).__qualname__]))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [
        True,
        _PUBLIC,
        [True] * len(_PUBLIC),
        ["cudaq_pulse.backends"],
        "cudaq_pulse.backends",
        "BackendNotFoundError",
    ]


def test_importing_cudaq_pulse_looks_for_no_backend():
    code = (
        "import sys, importlib.metadata as m\n"
        "calls = []\n"
        "real = m.entry_points\n"
        "m.entry_points = lambda **k: calls.append(k) or real(**k)\n"
        "import cudaq_pulse\n"
        "cudaq_pulse.compile\n"
        "print('cudaq_pulse.backends' in sys.modules, 'cudaq_pulse.controller' in sys.modules,"
        " any(k.get('group') == 'cudaq_pulse.backends' for k in calls))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False", "False"]


def _backend_with_formats(formats):
    class Text:
        name = "text"

        def control_system(self):
            return pulse.ControlSystem()

        def emit(self, program):
            return program

        def run(self, artifact, *, shots_count=1):
            return None

    Text.formats = formats
    return Text


_EXAMPLE = '("cudaq-pulse.controller/1",)'


@pytest.mark.parametrize(
    ("formats", "message"),
    [
        (
            "cudaq-pulse.controller/1",
            "backend 'text' gives formats as the string 'cudaq-pulse.controller/1'; "
            f"formats is a list or tuple of format names, as {_EXAMPLE}",
        ),
        (
            1,
            f"backend 'text' gives formats 1; formats is a list or tuple of format names, "
            f"as {_EXAMPLE}",
        ),
        (
            [1, 2],
            f"backend 'text' gives formats [1, 2]; formats is a list or tuple of format names, "
            f"as {_EXAMPLE}",
        ),
    ],
    ids=["str", "not-iterable", "not-str-items"],
)
def test_a_backend_whose_formats_are_not_format_names_is_reported(formats, message):
    backends.register("text", _backend_with_formats(formats))
    try:
        with pytest.raises(backends.IncompatibleBackendError) as error:
            backends.get("text")
        assert str(error.value) == message
    finally:
        backends.unregister("text")


@pytest.mark.parametrize(
    "formats",
    [
        ["cudaq-pulse.controller/1"],
        ("cudaq-pulse.controller/2",),
        {"cudaq-pulse.controller/1", "cudaq-pulse.controller/2"},
        None,
    ],
    ids=["list", "tuple", "set", "absent"],
)
def test_format_names_in_a_list_tuple_or_set_are_read_as_before(formats):
    backends.register("text", _backend_with_formats(formats))
    try:
        assert backends.get("text").name == "text"
    finally:
        backends.unregister("text")


def test_an_empty_formats_still_reads_no_format():
    backends.register("text", _backend_with_formats(()))
    try:
        with pytest.raises(
            backends.IncompatibleBackendError, match="^backend 'text' reads no format; "
        ):
            backends.get("text")
    finally:
        backends.unregister("text")
