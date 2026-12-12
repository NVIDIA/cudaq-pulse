# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibrations as Pulse MLIR: a system file's ``"calibrations"`` block, read
as ``QuantumSystem.mlir_definitions``, and a loaded module's calls of its
definitions by name, each running the function the native callee step
(``cudaq-pulse/Transforms/Definitions.h``) makes of it.

A shot whose calls name the file's definitions, takes their numbers as its
values (``load(values=)``) and branches on the record a readout definition
returns, loads, schedules and simulates as the same shot with each gate's
operations written where it is applied, under every policy. A call keeps
its definition's own timing; the gates here tie their operations with syncs,
so that written in place they keep it too. Under lane limits a callee runs
its copy, named after it. The digest of the callee of ``x`` is the one the
lit test of the step states (``test/Dialect/Pulse/make_callees.mlir``)."""

from __future__ import annotations

import json
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import CompilationError, QuantumSystemDefinitionError
from cudaq_pulse._native import _cudaq_pulse_native as native

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
_TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
_ALIASES = "!d = !pulse.drive_line\n!t = !pulse.tone\n!r = !pulse.readout_line\n"

# A gate: one drive of 40 cycles at the amplitude it takes.
X = (
    _ALIASES
    + """module {
  func.func @x(%amp: f64, %q: !pulse.qudit) TIMED {
    %n = arith.constant 40 : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""".replace("TIMED", _TIMED)
)

# A gate of two qudits: a drive of 96 cycles on each drive line, the two
# lines synced before and after, so that the drives start and end together
# also where the gate is written in place.
CX = (
    _ALIASES
    + """module {
  func.func @cx(%amp: f64, %c: !pulse.qudit, %u: !pulse.qudit) TIMED {
    %n = arith.constant 96 : i64
    %zero = arith.constant 0.0 : f64
    %dc, %tc = pulse.get_drive_line %c : (!pulse.qudit) -> (!d, !t)
    %du, %tu = pulse.get_drive_line %u : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %s:2 = pulse.sync %dc, %du : !d, !d -> !d, !d
    %dc1, %tc1 = pulse.drive %s#0, %w, %tc <{duration_cycles = 96 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    %du1, %tu1 = pulse.drive %s#1, %w, %tu <{duration_cycles = 96 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    %e:2 = pulse.sync %dc1, %du1 : !d, !d -> !d, !d
    return
  }
}""".replace("TIMED", _TIMED)
)

# A readout gate: a readout of 64 cycles on its qudit's readout line, which
# holds the qudit's drive line until its end, and returns its record. The
# callee syncs the two lines before the readout too, so that the readout
# follows the qudit's gates.
MZ = (
    _ALIASES
    + """module {
  func.func @mz(%amp: f64, %q: !pulse.qudit) -> !pulse.measurement TIMED {
    %n = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq
        <{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
        : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
    %e:2 = pulse.sync %d, %r1 : !d, !r -> !d, !r
    return %m : !pulse.measurement
  }
}""".replace("TIMED", _TIMED)
)

DEFINITIONS = {"x": X, "cx": CX, "mz": MZ}

D, T, R, M = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line", "!pulse.measurement"
LINES = "!d, !t, !d, !t, !r, !t"
# The shot's values, the names its module gives its first three arguments.
NAMES = '["q0.x_amplitude", "q0.cx_amplitude", "q1.readout_amplitude"]'
VALUES = {"q0.x_amplitude": 0.25, "q0.cx_amplitude": 0.2, "q1.readout_amplitude": 0.1}
OTHER = {"q0.x_amplitude": 0.31, "q0.cx_amplitude": 0.17, "q1.readout_amplitude": 0.08}
MZ_CALL = (
    "%g1, %h1, %g2, %h2, %m = pulse.call @mz(%ro, %e2, %f2, %xr, %yr)\n"
    "          : (f64, !d, !t, !r, !t) -> (!d, !t, !r, !t, !pulse.measurement)"
)
CX_CALL = "%e1, %f1, %e2, %f2 = pulse.call @cx(%b, %e0, %f0, %x1, %y1)"
_ENTRY = "@shot(%a: f64, %b: f64, %ro: f64, %q0: !pulse.qudit, %q1: !pulse.qudit)"

# Three rounds of x on qudit 0, cx from 0 to 1, and mz on 1, whose record
# decides an x on qudit 0: calls of the definitions by name, not placed,
# their numbers the entry's values.
SHOT = (
    _ALIASES
    + f"""module attributes {{pulse.param_names = {NAMES}}} {{
  func.func {_ENTRY} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %o:6 = scf.for %i = %c0 to %c3 step %c1 iter_args(%x0 = %d0, %y0 = %t0, %x1 = %d1,
        %y1 = %t1, %xr = %r1, %yr = %rt1) -> ({LINES}) {{
      %e0, %f0 = pulse.call @x(%a, %x0, %y0) : (f64, !d, !t) -> (!d, !t)
      {CX_CALL}
          : (f64, !d, !t, !d, !t) -> (!d, !t, !d, !t)
      {MZ_CALL}
      %bit = pulse.is_set %m : !pulse.measurement -> i1
      %k:2 = scf.if %bit -> (!d, !t) {{
        %z0, %z1 = pulse.call @x(%a, %e1, %f1) : (f64, !d, !t) -> (!d, !t)
        scf.yield %z0, %z1 : !d, !t
      }} else {{
        scf.yield %e1, %f1 : !d, !t
      }}
      scf.yield %k#0, %k#1, %g1, %h1, %g2, %h2 : {LINES}
    }}
    return
  }}
}}"""
)

# The same shot with each gate's operations written where it is applied.
IN_PLACE = (
    _ALIASES
    + f"""module attributes {{pulse.param_names = {NAMES}}} {{
  func.func {_ENTRY} {{
    %zero = arith.constant 0.0 : f64
    %n40 = arith.constant 40 : i64
    %n96 = arith.constant 96 : i64
    %n64 = arith.constant 64 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %o:6 = scf.for %i = %c0 to %c3 step %c1 iter_args(%x0 = %d0, %y0 = %t0, %x1 = %d1,
        %y1 = %t1, %xr = %r1, %yr = %rt1) -> ({LINES}) {{
      %w40 = pulse.square %n40, %a, %zero : i64, f64, f64 -> !pulse.waveform
      %e0, %f0 = pulse.drive %x0, %w40, %y0 : !d, !pulse.waveform, !t -> !d, !t
      %w96 = pulse.square %n96, %b, %zero : i64, f64, f64 -> !pulse.waveform
      %s:2 = pulse.sync %e0, %x1 : !d, !d -> !d, !d
      %e1, %f1 = pulse.drive %s#0, %w96, %f0 : !d, !pulse.waveform, !t -> !d, !t
      %e2, %f2 = pulse.drive %s#1, %w96, %y1 : !d, !pulse.waveform, !t -> !d, !t
      %v:2 = pulse.sync %e1, %e2 : !d, !d -> !d, !d
      %w64 = pulse.square %n64, %ro, %zero : i64, f64, f64 -> !pulse.waveform
      %u:2 = pulse.sync %v#1, %xr : !d, !r -> !d, !r
      %g, %h2, %m = pulse.readout %u#1, %w64, %yr, iq : !r, !pulse.waveform, !t
          -> !r, !t, !pulse.measurement
      %k:2 = pulse.sync %u#0, %g : !d, !r -> !d, !r
      %bit = pulse.is_set %m : !pulse.measurement -> i1
      %j:2 = scf.if %bit -> (!d, !t) {{
        %z0, %z1 = pulse.drive %v#0, %w40, %f1 : !d, !pulse.waveform, !t -> !d, !t
        scf.yield %z0, %z1 : !d, !t
      }} else {{
        scf.yield %v#0, %f1 : !d, !t
      }}
      scf.yield %j#0, %j#1, %k#0, %f2, %k#1, %h2 : {LINES}
    }}
    return
  }}
}}"""
)


def block(definitions=DEFINITIONS) -> dict:
    return {"format": "cudaq-pulse.calibrations/1", "definitions": dict(definitions)}


def with_block(system, given) -> dict:
    """The system file of *system* with the calibrations block *given*: of
    format ``cudaq-pulse.system/2``, which a file that holds it states."""
    return system.as_dict() | {"format": "cudaq-pulse.system/2", "calibrations": given}


@pytest.fixture(scope="module")
def plain():
    return pulse.quantum_system("transmon_surface17")


@pytest.fixture(scope="module")
def system(plain):
    return pulse.QuantumSystem.from_dict(with_block(plain, block()))


def events(program) -> list[tuple]:
    return [
        (e["kind"], e["qudit"], e["start_cycles"], e["duration_cycles"], tuple(e["iteration"]))
        for e in program.export_to_controller()["events"]
        if e["kind"] in ("drive", "readout", "wait")
    ]


# ── The block ───────────────────────────────────────────────────────────────


def test_the_block_is_read_as_the_systems_definitions_and_written_back(system, plain, tmp_path):
    assert list(system.mlir_definitions) == ["cx", "mz", "x"]
    assert system.mlir_definitions["x"] == X
    with pytest.raises(TypeError):
        system.mlir_definitions["y"] = X  # type: ignore[index]
    data = system.as_dict()
    assert data["format"] == "cudaq-pulse.system/2"
    assert data["calibrations"] == {
        "format": "cudaq-pulse.calibrations/1",
        "definitions": {name: text.splitlines() for name, text in sorted(DEFINITIONS.items())},
    }
    # Through JSON and a file, the same system.
    again = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert again == system and again.mlir_definitions == system.mlir_definitions
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(data, indent=1))
    assert pulse.QuantumSystem.load(path) == system
    # Kept by replace and pickling; a system without the block has none.
    assert system.replace(clock_ghz=2.0).mlir_definitions == system.mlir_definitions
    assert pickle.loads(pickle.dumps(system)).mlir_definitions == system.mlir_definitions
    assert pickle.loads(pickle.dumps(system)) == system
    assert dict(plain.mlir_definitions) == {}
    assert plain.as_dict()["format"] == "cudaq-pulse.system/1"
    assert "calibrations" not in plain.as_dict()
    # A format newer than the block's is refused, as before.
    with pytest.raises(QuantumSystemDefinitionError, match="newer than this cudaq-pulse reads"):
        pulse.QuantumSystem.from_dict(data | {"format": "cudaq-pulse.system/3"})


def test_systems_with_other_definitions_are_not_equal(system, plain):
    fewer = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X})))
    assert fewer != system and system != plain and fewer != plain
    # A compiled kernel reads no definition: one fingerprint for all three.
    assert fewer.fingerprint == system.fingerprint == plain.fingerprint
    # A definition given as a list of its lines is its text.
    lines = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X.splitlines()})))
    assert lines == fewer


_NOT_SCHEDULED = X.replace(" " + _TIMED, "")
_TWO = X.replace("module {", "module {\n  func.func private @y() {\n    return\n  }")
_FLAG = X.replace("%amp: f64, %q", "%amp: f64, %flag: i1, %q")
_CLOCK = X.replace(
    "module {",
    "module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {",
)
_DEFINITIONS = "calibrations.definitions"


@pytest.mark.parametrize(
    ("given", "path", "message"),
    [
        (["x"], "calibrations", "must be a mapping, got list"),
        (block() | {"entries": []}, "calibrations.entries", "is not a key of a calibrations block"),
        ({"definitions": {}}, "calibrations.format", "is missing"),
        (
            block() | {"format": "cudaq-pulse.calibrations/2"},
            "calibrations.format",
            "is newer than this cudaq-pulse reads",
        ),
        (block() | {"format": "gates/1"}, "calibrations.format", "is not a calibrations block"),
        ({"format": "cudaq-pulse.calibrations/1"}, _DEFINITIONS, "is missing"),
        (block({"2x": X}), f"{_DEFINITIONS}.2x", "is not a name of a definition"),
        (block({"x": 3}), f"{_DEFINITIONS}.x", "must be the definition's Pulse MLIR text"),
        (block({"x": "module {"}), f"{_DEFINITIONS}.x", "is not a module of the Pulse dialect"),
        (block({"x": _TWO}), f"{_DEFINITIONS}.x", "holds two functions"),
        (block({"x": _NOT_SCHEDULED}), f"{_DEFINITIONS}.x", "the definition x is not scheduled"),
        (block({"x": _FLAG}), f"{_DEFINITIONS}.x", "the definition x takes a 'i1'"),
        (
            block({"x": _CLOCK}),
            f"{_DEFINITIONS}.x",
            "is scheduled on a clock of 1 GHz, and the quantum system's program clock is 2 GHz",
        ),
    ],
)
def test_the_block_refuses_by_name(plain, given, path, message):
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(with_block(plain, given))
    found = [p for p in raised.value.problems if p.path == path]
    assert found, [str(p) for p in raised.value.problems]
    assert message in found[0].message


# ── Calls of definitions by name ────────────────────────────────────────────


def test_a_call_by_name_runs_the_callee_of_its_definition_once():
    resolved = native.resolve_definitions(SHOT.encode(), DEFINITIONS).decode()
    callees = sorted(re.findall(r"func\.func private @(\w+)\.([0-9a-f]{8})\(", resolved))
    assert [name for name, _ in callees] == ["cx", "mz", "x"]
    # The digest the lit test of the step states for this x: the same in
    # every process and on every platform.
    assert callees[2] == ("x", "1d093cdc")
    # Both calls of x, in the round and in the branch, run it.
    assert "pulse.call @x(" not in resolved and resolved.count("pulse.call @x.1d093cdc(") == 2
    # A module that calls no definition is given back as it is: empty.
    assert native.resolve_definitions(IN_PLACE.encode(), DEFINITIONS) == b""


def test_calls_of_one_definition_on_other_qudits_share_its_callee():
    text = SHOT.replace(
        CX_CALL,
        "%p1, %p2 = pulse.call @x(%a, %x1, %y1) : (f64, !d, !t) -> (!d, !t)\n"
        "      %e1, %f1, %e2, %f2 = pulse.call @cx(%b, %e0, %f0, %p1, %p2)",
    )
    resolved = native.resolve_definitions(text.encode(), DEFINITIONS).decode()
    assert resolved.count("func.func private @x.") == 1
    assert resolved.count("pulse.call @x.1d093cdc(") == 3


def load(system, text: str, **more):
    return pulse.load(text, entry="shot", qudits=system.qudits[:2], values=VALUES, **more)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_shot_of_definitions_is_the_shot_with_the_gates_in_place(system, policy):
    called = load(system, SHOT, schedule=policy)
    in_place = load(system, IN_PLACE, schedule=policy)
    assert events(called) == events(in_place)
    assert called.export_to_controller() == in_place.export_to_controller()
    assert called.options.schedule == in_place.options.schedule
    a = pulse.simulate(called, levels=2, seed=7)
    b = pulse.simulate(in_place, levels=2, seed=7)
    np.testing.assert_allclose(a.density_matrix, b.density_matrix, atol=1e-12)
    assert [(x.levels, round(x.probability, 12)) for x in a.branches] == [
        (x.levels, round(x.probability, 12)) for x in b.branches
    ]


_WORKERS = """
import os, sys
import cudaq_pulse as pulse
sys.path.insert(0, sys.argv[1])
from tests.test_calibration_definitions import SHOT, VALUES, block, with_block
plain = pulse.quantum_system("transmon_surface17")
system = pulse.QuantumSystem.from_dict(with_block(plain, block()))
for policy in ("asap", "rcp"):
    pulse.load(SHOT, entry="shot", qudits=system.qudits[:2], values=VALUES, schedule=policy)
names = [open(f"/proc/self/task/{t}/comm").read().strip() for t in os.listdir("/proc/self/task")]
print(sum(name.startswith("llvm-worker") for name in names))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_load_of_several_functions_runs_on_the_thread_that_loads():
    # The shot and the callees of its definitions are several functions,
    # which MLIR verifies and schedules side by side on a context's threads:
    # where they ran then decided what memory the load left, and the perf
    # gate's count of a load moved from run to run. A load's context runs
    # that work on the thread that asks for it, and nothing here compiles.
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [sys.executable, "-c", _WORKERS, str(root)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert out.stdout.split() == ["0"], out.stderr


def test_a_shot_of_definitions_takes_its_values_and_is_rebound(system):
    first = load(system, SHOT, schedule="asap")
    assert first.generic.parameters == tuple(VALUES)
    drives = [e for e in first.export_to_controller()["events"] if e["kind"] == "drive"]
    assert drives[0]["waveform"]["params"]["amplitude"] == pytest.approx(0.25)
    # Rebound, every start stays and the numbers are a fresh load's.
    rebound = first.rebind(OTHER)
    fresh = pulse.load(SHOT, entry="shot", qudits=system.qudits[:2], values=OTHER, schedule="asap")
    assert list(rebound.schedule) == list(first.schedule)
    assert rebound.export_to_controller() == fresh.export_to_controller()
    assert rebound.export_to_controller() != first.export_to_controller()


def test_a_readout_of_a_definition_follows_its_qudits_gates_and_hands_out_its_record(system):
    program = load(system, SHOT, schedule="asap")
    first = [e for e in events(program) if e[4] in ((), (0,))]
    cx_on_1 = next(e for e in first if e[:2] == ("drive", 1))
    readout = next(e for e in first if e[0] == "readout")
    # The readout of qudit 1 starts where the cx's drive on qudit 1 ends,
    # not at cycle 0 beside it.
    assert readout[2] == cx_on_1[2] + cx_on_1[3] == 136
    # The x its record decides waits for the record: the readout's end,
    # then the feedback latency, as for a readout written in place.
    corrections = [
        e
        for e in program.export_to_controller()["events"]
        if e["kind"] == "drive" and e["conditions"]
    ]
    assert corrections and corrections[0]["start_cycles"] >= readout[2] + readout[3]


def test_a_callee_over_the_lane_limits_runs_its_copy_named_after_it():
    resolved = native.resolve_definitions(SHOT.encode(), DEFINITIONS).decode()
    (cx,) = re.findall(r"func\.func private @(cx\.[0-9a-f]{8})\(", resolved)
    module = native.MLIRPipeline().parse_to_module(resolved)
    module.schedule("rcp", max_drives=1, max_readouts=1)
    module.run_passes(["pulse-verify"])
    # The cx drives both its lines at once; x and mz keep the limits as they are.
    assert module.scheduled_definitions() == {f"{cx}.limit1.1": (cx, {"lane_limits": (1, 1, 0, 0)})}
    text = module.print()
    assert f"pulse.call @{cx}.limit1.1(" in text and f"pulse.call @{cx}(" not in text


def test_a_call_that_is_no_definition_or_passes_other_lines_is_refused(system, plain):
    unknown = (
        r"shot calls @y, which is neither a function of the module nor a definition of the "
        r"quantum system \(its definitions: cx, mz, x\)"
    )
    with pytest.raises(CompilationError, match=unknown):
        load(system, SHOT.replace("pulse.call @x(", "pulse.call @y("), schedule="asap")
    # A readout definition takes its qudit's drive line too.
    only_readout = SHOT.replace(
        MZ_CALL,
        "%g2, %h2, %m = pulse.call @mz(%ro, %xr, %yr)\n"
        "          : (f64, !r, !t) -> (!r, !t, !pulse.measurement)",
    ).replace("scf.yield %k#0, %k#1, %g1, %h1,", "scf.yield %k#0, %k#1, %e2, %f2,")
    expected = re.escape(
        f"shot calls @mz with (f64, {R}, {T}) and takes ({R}, {T}, {M}) from it; its definition "
        f"runs as @mz.DIGEST, which takes (f64, {D}, {T}, {R}, {T}) and returns "
        f"({D}, {T}, {R}, {T}, {M})"
    ).replace("DIGEST", "[0-9a-f]{8}")
    with pytest.raises(CompilationError, match=expected):
        load(system, only_readout, schedule="asap")
    # A system without definitions resolves no call, as before.
    with pytest.raises(CompilationError, match="calls 'x', which is not a function of this module"):
        load(plain, SHOT, schedule="asap")


@pytest.mark.parametrize("stated", ["cudaq-pulse.system/1", None])
def test_the_block_is_read_only_from_a_file_of_format_2(plain, stated):
    data = with_block(plain, block())
    if stated is None:
        del data["format"]
    else:
        data["format"] = stated
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    (problem,) = [p for p in raised.value.problems if p.path == "calibrations"]
    assert problem.message.startswith(
        "is read only from a system file of format cudaq-pulse.system/2, and this file "
    )
    assert problem.fix == 'state "format": "cudaq-pulse.system/2"'


_STATES_2GHZ = X.replace(
    "module {",
    "module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>} {",
)


def test_a_new_program_clock_is_checked_against_the_definitions(plain):
    stating = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": _STATES_2GHZ})))
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        stating.replace(clock_ghz=1.0)
    (problem,) = raised.value.problems
    assert problem.path == "calibrations.definitions.x"
    assert problem.message == (
        "is scheduled on a clock of 2 GHz, and the quantum system's program clock is 1 GHz"
    )
    # A definition that states no clock counts in the program clock: the
    # variant keeps it and reads back from its own file.
    other = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X}))).replace(clock_ghz=1.0)
    assert pulse.QuantumSystem.from_dict(other.as_dict()) == other


def test_a_module_function_of_a_definitions_name_runs_only_where_it_is_that_definition(system):
    resolved = native.resolve_definitions(SHOT.encode(), DEFINITIONS).decode()
    made = re.search(
        r"  func\.func private @x\.1d093cdc\(.*?\n  \}( loc\(#\w+\))?\n", resolved, re.S
    )
    # Without the locations the module is printed with (aliases at its end).
    made = re.sub(r" loc\(#\w+\)", "", made.group(0))
    own = made.replace("@x.1d093cdc(", "@x(")
    # The function the definition makes, under the definition's name: the
    # calls run it, as they run the definition.
    same = SHOT.replace("  func.func @shot", own + "  func.func @shot", 1)
    assert native.resolve_definitions(same.encode(), DEFINITIONS).count(b"@x(") == 3
    assert events(load(system, same, schedule="asap")) == events(
        load(system, SHOT, schedule="asap")
    )
    # Another function of that name: refused by name.
    other = same.replace("duration_cycles = 40", "duration_cycles = 48").replace(
        "pulse.length_cycles = 40", "pulse.length_cycles = 48"
    )
    with pytest.raises(
        CompilationError,
        match=r"the module holds its own @x, and the quantum system defines x as another "
        r"function; shot calls @x: rename the module's function, or leave it out to run "
        r"the definition",
    ):
        load(system, other, schedule="asap")
    # A flux CZ, whose callee names the definition it was made of
    # (pulse.made_from): the module's own @cz written as the callee is,
    # without that mark, is the definition too.
    from tests import test_load_coupling_definitions as cz

    resolved = native.resolve_definitions(cz.calling().encode(), cz.DEFINITIONS).decode()
    made = re.search(r"  func\.func private @cz\.\w+\(.*?\n  \}( loc\(#\w+\))?\n", resolved, re.S)
    made = re.sub(r" loc\(#\w+\)", "", made.group(0))
    own = re.sub(r"@cz\.\w+\(", "@cz(", made, count=1)
    own = re.sub(r',? ?pulse\.made_from = "cz"', "", own)
    assert "made_from" not in own
    text = cz.calling().replace("  func.func @main", own + "  func.func @main", 1)
    control = cz.control_system()
    flux = cz.quantum_system(control)

    def loaded(text):
        return pulse.load(
            text,
            entry="main",
            qudits=list(flux.qudits),
            control_system=control,
            schedule="asap",
            values=cz.VALUES,
        )

    def rows(program):
        return sorted((e.line, e.start_cycles, e.duration_cycles) for e in program.schedule)

    assert rows(loaded(text)) == rows(loaded(cz.calling()))


# A readout gate that gets only its qudit's readout line.
MR = (
    MZ.replace("func.func @mz(", "func.func @mr(")
    .replace("    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)\n", "")
    .replace("    %e:2 = pulse.sync %d, %r1 : !d, !r -> !d, !r\n", "")
)
_READ_1 = (
    _ALIASES
    + """module attributes {pulse.param_names = ["ro", "amp"]} {
  func.func @shot(%ro: f64, %amp: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.call @x(%amp, %d0, %t0) : (f64, !d, !t) -> (!d, !t)
    %r, %rt = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %r1, %rt1, %m = pulse.call @mr(%ro, %r, %rt) : (f64, !r, !t) -> (!r, !t, !pulse.measurement)
    return
  }
}"""
)


def test_a_callee_takes_the_lines_the_control_system_has_for_its_qudit(plain):
    readout_system = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X, "mr": MR})))
    # Qudit 1 has a readout line and no drive line: the readout gate on it
    # takes its readout line alone.
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[0, 1])]
    )
    program = pulse.load(
        _READ_1,
        entry="shot",
        qudits=readout_system.qudits[:2],
        values={"ro": 0.1, "amp": 0.25},
        control_system=machine,
        schedule="asap",
    )
    assert [(e.kind, e.qudit) for e in program.schedule] == [("drive", 0), ("readout", 1)]
    # The usual readout gate gets the drive line too, only to sync it with
    # the readout: on qudit 1, which has none, it is left out, and the shot
    # loads as the one of the readout gate without it.
    with_mz = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X, "mz": MZ})))
    synced = pulse.load(
        _READ_1.replace("@mr(", "@mz("),
        entry="shot",
        qudits=with_mz.qudits[:2],
        values={"ro": 0.1, "amp": 0.25},
        control_system=machine,
        schedule="asap",
    )
    assert list(synced.schedule) == list(program.schedule)
    assert synced.export_to_controller() == program.export_to_controller()
    # A gate that drives qudit 1 is refused by the line it lacks.
    drives_1 = _READ_1.replace("%q0 : (!pulse.qudit)", "%q1 : (!pulse.qudit)", 1)
    with pytest.raises(
        CompilationError,
        match="the definition x drives its qudit 0, whose controller has no drive line for it",
    ):
        pulse.load(
            drives_1,
            entry="shot",
            qudits=readout_system.qudits[:2],
            values={"ro": 0.1, "amp": 0.25},
            control_system=machine,
            schedule="asap",
        )


def test_a_module_that_does_not_parse_says_where_beside_definitions(system):
    broken = SHOT.replace("%bit = pulse.is_set %m", "%bit = pulse.is_set %nowhere", 1)
    with pytest.raises(CompilationError, match=r'loc\("-":\d+:\d+\): use of undeclared SSA value'):
        load(system, broken, schedule="asap")


# A gate whose drive starts at its cycle 1: off a controller's grid of 4.
LATE = (
    _ALIASES
    + """module {
  func.func @late(%amp: f64, %q: !pulse.qudit) TIMED {
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 1 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""".replace("TIMED", _TIMED)
)
# Qudit 0's lines on a controller of grid 4, qudit 1's on one of grid 3.
_GRIDS = (
    "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = ["
    "#pulse.line<drive, qudits = [0], controller = 0>, "
    "#pulse.line<readout, qudits = [0], controller = 0>, "
    "#pulse.line<drive, qudits = [1], controller = 1>, "
    "#pulse.line<readout, qudits = [1], controller = 1>], "
    "controllers = [#pulse.controller<grid_cycles = 4>, #pulse.controller<grid_cycles = 3>]>"
)


@pytest.mark.parametrize(
    ("policy", "limits", "copies"),
    [
        ("asap", {}, {"late.5c90b2c8.grid4": ("late.5c90b2c8", {"line_grids": (4,)})}),
        (
            "rcp",
            {"max_drives": 1, "max_readouts": 1},
            {
                "cx.2fddadb8.grid4.3.limit1.1": (
                    "cx.2fddadb8",
                    {"lane_limits": (1, 1, 0, 0), "line_grids": (4, 3)},
                ),
                "late.5c90b2c8.grid4.limit1.1": (
                    "late.5c90b2c8",
                    {"lane_limits": (1, 1, 0, 0), "line_grids": (4,)},
                ),
            },
        ),
    ],
)
def test_a_callee_off_its_lines_grids_runs_its_copy_named_after_it(policy, limits, copies):
    """A callee whose schedule does not fit the grids of a call's lines, or
    the lane limits, runs a copy for them, named after the callee (its
    digest included), then the grids, then the limits."""
    text = SHOT.replace("module attributes {", "module attributes {" + _GRIDS + ", ")
    text = text.replace(", %q0: !pulse.qudit, %q1: !pulse.qudit)", ")")
    text = text.replace(
        "    %c0 = arith.constant 0 : index\n",
        "    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit\n"
        "    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit\n"
        "    %c0 = arith.constant 0 : index\n",
        1,
    )
    text = text.replace(
        "      %e0, %f0 = pulse.call @x(%a, %x0, %y0)",
        "      %l0, %l1 = pulse.call @late(%a, %x0, %y0) : (f64, !d, !t) -> (!d, !t)\n"
        "      %e0, %f0 = pulse.call @x(%a, %l0, %l1)",
    )
    resolved = native.resolve_definitions(text.encode(), dict(DEFINITIONS, late=LATE)).decode()
    module = native.MLIRPipeline().parse_to_module(resolved)
    module.schedule(policy, **limits)
    module.run_passes(["pulse-verify"])
    assert module.scheduled_definitions() == copies
    printed = module.print()
    for name, (source, _) in copies.items():
        assert f"pulse.call @{name}(" in printed
        assert f"pulse.call @{source}(" not in printed


def _readout_after(name: str, syncs: str, readout_line: str) -> str:
    """A readout definition of qudit %q that gets %c's drive line and %q's
    own drive line only to order its readout by *syncs*."""
    return (
        _ALIASES
        + f"""module {{
  func.func @{name}(%amp: f64, %c: !pulse.qudit, %q: !pulse.qudit) -> !pulse.measurement TIMED {{
    %n = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %dc, %tc = pulse.get_drive_line %c : (!pulse.qudit) -> (!d, !t)
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
{syncs}    %r1, %rt1, %m = pulse.readout {readout_line}, %w, %rt, iq
        <{{duration_cycles = 64 : i64, start_cycles = 0 : i64}}>
        : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
    return %m : !pulse.measurement
  }}
}}""".replace("TIMED", _TIMED)
    )


# The readout of %q follows what %c's drive line played, tied through %q's
# own drive line by a chain of two syncs, and by one sync of three lines.
MZC = _readout_after(
    "mzc",
    "    %s:2 = pulse.sync %dc, %d : !d, !d -> !d, !d\n"
    "    %u:2 = pulse.sync %s#1, %r : !d, !r -> !d, !r\n",
    "%u#1",
)
MZ3 = _readout_after(
    "mz3", "    %s:3 = pulse.sync %dc, %d, %r : !d, !d, !r -> !d, !d, !r\n", "%s#2"
)
_TIED = (
    _ALIASES
    + """module attributes {pulse.param_names = ["a", "ro"]} {
  func.func @shot(%a: f64, %ro: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
    %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %zero = arith.constant 0.0 : f64
    %n40 = arith.constant 40 : i64
    %n64 = arith.constant 64 : i64
    %w40 = pulse.square %n40, %a, %zero : i64, f64, f64 -> !pulse.waveform
    %w64 = pulse.square %n64, %ro, %zero : i64, f64, f64 -> !pulse.waveform
BODY    return
  }
}"""
)
_TIED_CALLED = (
    "    %e0, %f0 = pulse.call @x(%a, %d0, %t0) : (f64, !d, !t) -> (!d, !t)\n"
    "    %e1, %f1, %g, %h, %m = pulse.call @NAME(%ro, %e0, %f0, %r1, %rt1)\n"
    "        : (f64, !d, !t, !r, !t) -> (!d, !t, !r, !t, !pulse.measurement)\n"
)
# The same readout written in place, where qudit 1 has no drive line.
_TIED_IN_PLACE = (
    "    %e0, %f0 = pulse.drive %d0, %w40, %t0 : !d, !pulse.waveform, !t -> !d, !t\n"
    "    %u:2 = pulse.sync %e0, %r1 : !d, !r -> !d, !r\n"
    "    %g, %h, %m = pulse.readout %u#1, %w64, %rt1, iq\n"
    "        : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement\n"
)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", ["mzc", "mz3"])
def test_a_drive_line_left_out_keeps_the_order_it_gave(plain, name, policy):
    """On qudit 1, which has no drive line, the drive line the definition
    only syncs is left out, and what it ordered stays ordered: the readout
    follows qudit 0's drive, as written in place, in the schedule, both
    exports and the simulated state."""
    tied = pulse.QuantumSystem.from_dict(
        with_block(plain, block({"x": X, name: MZC if name == "mzc" else MZ3}))
    )
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[0, 1])]
    )
    loads = [
        pulse.load(
            _TIED.replace("BODY", body),
            entry="shot",
            qudits=tied.qudits[:2],
            values={"a": 0.25, "ro": 0.1},
            control_system=machine,
            schedule=policy,
        )
        for body in (_TIED_CALLED.replace("NAME", name), _TIED_IN_PLACE)
    ]
    called, in_place = loads
    assert [(e.kind, e.qudit, e.start_cycles) for e in called.schedule] == [
        ("drive", 0, 0),
        ("readout", 1, 40),
    ]
    assert list(called.schedule) == list(in_place.schedule)
    assert called.export_to_controller() == in_place.export_to_controller()
    assert called.export_to_controller(version=2) == in_place.export_to_controller(version=2)
    a = pulse.simulate(called, levels=2, seed=7)
    b = pulse.simulate(in_place, levels=2, seed=7)
    np.testing.assert_allclose(a.density_matrix, b.density_matrix, atol=1e-12)


def test_a_drive_line_left_out_whose_order_cannot_be_kept_is_refused():
    # Between the two syncs qudit 0's drive line plays again: carried to the
    # second sync, its later version would hold the readout longer than the
    # drive line did.
    played = _readout_after(
        "mzp",
        "    %s:2 = pulse.sync %dc, %d : !d, !d -> !d, !d\n"
        "    %dc1, %tc1 = pulse.drive %s#0, %w, %tc"
        " <{duration_cycles = 64 : i64, start_cycles = 0 : i64}>"
        " : !d, !pulse.waveform, !t -> !d, !t\n"
        "    %u:2 = pulse.sync %s#1, %r : !d, !r -> !d, !r\n",
        "%u#1",
    )
    text = _TIED.replace("BODY", _TIED_CALLED.replace("NAME", "mzp"))
    lines = [(True, True), (False, True)]
    with pytest.raises(
        ValueError,
        match=r"the definition mzp gets the drive line of its qudit 1, whose controller has "
        r"none, and syncs it with other lines, and a 'pulse.drive' between two of those syncs "
        r"plays on one of them: without the drive line the order cannot be kept",
    ):
        native.resolve_definitions(text.encode(), {"x": X, "mzp": played}, "shot", lines)


# The readout gate as a probe of 64 cycles with one window, 8 cycles into
# it and 16 long, whose measurement it returns.
MZ_PROBE = MZ.replace(
    "%r1, %rt1, %m = pulse.readout %r, %w, %rt, iq",
    "%c8 = arith.constant 8 : i64\n    %c16 = arith.constant 16 : i64\n"
    "    %one = arith.constant 1.0 : f64\n"
    "    %wt = pulse.square %c16, %one, %zero : i64, f64, f64 -> !pulse.waveform\n"
    "    %r1, %rt1, %p = pulse.probe %r, %w, %rt",
).replace(
    ": !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement",
    ": !r, !pulse.waveform, !t -> !r, !t, !pulse.probe\n"
    "    %m = pulse.acquire %p, %c8, %wt, levels(%zero, %zero, %zero, %one, %zero, %zero)"
    " : i64 -> !pulse.measurement",
)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_branch_on_a_definitions_window_waits_for_the_window(plain, policy):
    """A definition that returns an acquisition's measurement: the shot's
    branch on it starts once the window ends, not when the call starts."""
    probed = plain.replace(mlir_definitions={**DEFINITIONS, "mz": MZ_PROBE})
    program = load(probed, SHOT, schedule=policy)
    detail = program.detail()
    ends = {
        (w.index, w.probe.iteration): w.window_start_cycles + w.window_cycles
        for w in detail.acquisitions
    }
    branched = [e for e in detail.events if getattr(e, "kind", None) == "drive" and e.conditions]
    assert branched
    for drive in branched:
        (condition,) = drive.conditions
        (measured,) = condition["measurements"]
        assert drive.start_cycles >= ends[(measured, drive.iteration)]
