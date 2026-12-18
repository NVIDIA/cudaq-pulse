# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The default step of ``simulate`` against a stated accuracy.

The schedule step is still ``_default_step`` (0.05 ns, or 20 per period of
the fastest frequency). On the CPU a shaped stretch may take a longer step.
Each entry of the default density matrix stays within ``_DEFAULT_ACCURACY``
of a run at a quarter of that schedule step. A passed ``dt_ns`` is not
lengthened, a constant stretch stays exact, and a recurring stretch reuses
the step it kept.
"""

from __future__ import annotations

import math
import os
import runpy
import shutil
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
from cudaq_pulse.runtime import _propagate
from cudaq_pulse.runtime.simulate import (
    _CHOSEN,
    _DEFAULT_ACCURACY,
    _coarsest_step,
    _default_step,
    _reset_stretch_account,
)

from tests._handles import Q
from tests.physics._sim import quantum_system as physics_system
from tests.runtime._lowering import on
from tests.runtime.test_simulate import (
    _rabi,
    _shaped,
    _short_shaped,
    _target,
    conditional_flip,
    measure,
)

pytestmark = pytest.mark.level2

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
# Same slow and GPU-only scripts the example runner sets aside. Each still
# calls ``simulate``; the mechanism tests below cover that call.
_SKIP_EXAMPLES = {
    "21_calibration_protocol.py",
    "24_pipelined_calibration.py",
    "25_precompiled_branches.py",
    "26_drift_following.py",
    "stabilized_cat.py",
    "transmon_surface17_flux_cz.py",
    "transmon_surface17_evolve_gpu.py",
    "27_realtime_decoding.py",
}
# A build tree stages the package in build/<dir>/python and cudaq-pulse-opt in
# build/<dir>/bin; an installation puts the tool on PATH itself.
_BUILD_BIN = Path(pulse.__file__).parent.parent.parent / "bin"


def _issue_program(levels: int):
    qs = pulse.quantum_system("transmon_surface17")

    @pulse.kernel
    def x_pulse(qudit):
        drive(get_drive_line(qudit), gaussian(40 * pulse.ns, 0.1, 10 * pulse.ns))

    lowered = x_pulse.lower(qs.qudits[0])
    return lowered, levels


def _lower(kernel, n=1, system=None):
    dev = system if system is not None else _target(n)
    return on(dev, kernel, *[Q[i] for i in range(n)])


def _assert_accurate(lowered, levels, **options) -> float:
    """The default result against a quarter of the schedule step.

    It stays within ``_DEFAULT_ACCURACY``. Where the schedule step itself is
    already farther than that (the step is never made finer), the default is
    no farther than that schedule step."""
    schedule = _default_step(lowered, levels=levels)
    default = pulse.simulate(lowered, levels=levels, **options).density_matrix
    reference = pulse.simulate(lowered, levels=levels, dt_ns=schedule / 4, **options).density_matrix
    got = float(np.abs(default - reference).max())
    if got <= _DEFAULT_ACCURACY:
        return got
    today = pulse.simulate(lowered, levels=levels, dt_ns=schedule, **options).density_matrix
    today_err = float(np.abs(today - reference).max())
    assert got <= today_err * (1 + 1e-6) + 1e-15, (
        f"default {got:.3e} is past both {_DEFAULT_ACCURACY:.0e} and the schedule "
        f"step's {today_err:.3e}"
    )
    return got


def _schedule_steps(lowered, levels) -> tuple[float, int]:
    schedule = _default_step(lowered, levels=levels)
    result = pulse.simulate(lowered, levels=levels)
    t0, t1 = result.times_ns
    steps = max(1, math.ceil((t1 - t0) / schedule - 1e-9))
    return schedule, steps


@pytest.mark.parametrize("levels", [2, 3])
def test_the_40_ns_gaussian_is_within_tolerance_in_fewer_steps_than_today(levels):
    lowered, levels = _issue_program(levels)
    schedule = _default_step(lowered, levels=levels)
    account = _reset_stretch_account()
    default = pulse.simulate(lowered, levels=levels)
    t0, t1 = default.times_ns
    schedule_steps = max(1, math.ceil((t1 - t0) / schedule - 1e-9))
    assert account.applied_steps < schedule_steps
    assert account.applied_steps > 0
    assert account.step is not None and math.isfinite(account.step)
    assert account.step >= schedule * (1 - 1e-9)
    ceiling = _coarsest_step(
        lowered.quantum_system._description,
        lowered.qudits,
        levels,
        lowered.quantum_system.clock_ghz,
        schedule,
    )
    assert account.step <= ceiling * (1 + 1e-6)
    cycle = 1.0 / lowered.quantum_system.clock_ghz
    per_cycle = cycle / account.step
    assert per_cycle == pytest.approx(round(per_cycle), abs=1e-6)
    reference = pulse.simulate(lowered, levels=levels, dt_ns=schedule / 4).density_matrix
    assert np.abs(default.density_matrix - reference).max() <= _DEFAULT_ACCURACY


def test_a_coherence_is_not_given_a_step_the_ground_state_allowed():
    # Levels 0 and 2 of this pulse already disagree with a quarter of the
    # schedule step by about 2e-6 at 0.05 ns, so the step stays there.
    lowered, _ = _issue_program(3)
    psi = np.zeros(3, dtype=complex)
    psi[0] = psi[2] = 1.0 / math.sqrt(2.0)
    rho = np.outer(psi, psi.conj())
    account = _reset_stretch_account()
    pulse.simulate(lowered, levels=3, initial_state=rho)
    schedule = _default_step(lowered, levels=3)
    assert account.step == pytest.approx(schedule)
    _assert_accurate(lowered, 3, initial_state=rho)


def test_a_constant_stretch_is_exact_and_not_stepped():
    lowered = _lower(_rabi(math.pi / 20))
    schedule = _default_step(lowered, levels=2)
    account = _reset_stretch_account()
    default = pulse.simulate(lowered, levels=2).density_matrix
    assert account.applied_steps == 0
    assert account.estimates == 0
    reference = pulse.simulate(lowered, levels=2, dt_ns=schedule / 4).density_matrix
    assert np.abs(default - reference).max() <= 1e-9


def test_a_given_dt_ns_is_the_step():
    lowered, _ = _issue_program(2)
    account = _reset_stretch_account()
    result = pulse.simulate(lowered, levels=2, dt_ns=0.2)
    assert account.estimates == 0
    assert account.step == pytest.approx(0.2)
    t0, t1 = result.times_ns
    expected = max(1, math.ceil((t1 - t0) / 0.2 - 1e-9))
    # The given step, not a longer one: at most as many RK4 steps as the schedule.
    assert 0 < account.applied_steps <= expected


def test_the_chosen_step_is_reused():
    lowered, _ = _issue_program(2)
    _propagate.clear_cache()
    _CHOSEN.clear()
    account = _reset_stretch_account()
    first = pulse.simulate(lowered, levels=2).density_matrix
    assert account.estimates > 0
    taken = account.applied_steps
    account = _reset_stretch_account()
    second = pulse.simulate(lowered, levels=2).density_matrix
    assert account.estimates == 0
    assert account.applied_steps == taken
    np.testing.assert_array_equal(first, second)


def test_programs_from_the_simulate_suite_stay_within_the_stated_accuracy():
    cases = [
        (_lower(_shaped), 2),
        (_lower(_shaped), 3),
        (_lower(_shaped), 4),
        (_lower(_short_shaped), 2),
        (_lower(_short_shaped), 3),
        (_lower(_short_shaped), 6),
        (_lower(_rabi(math.pi / 40)), 2),
        (_lower(conditional_flip, n=2), 2),
        (_lower(measure), 2),
        (_lower(measure), 3),
    ]
    for lowered, levels in cases:
        _assert_accurate(lowered, levels)


def test_programs_from_the_physics_suite_stay_within_the_stated_accuracy():
    one = physics_system([5.0e9], [-200.0e6])
    lossy = physics_system([5.0e9], [-200.0e6], t1_us=20.0, t2_us=10.0)
    pair = physics_system([5.0e9, 7.1e9], [-180.0e6, -220.0e6], couplings=[(0, 1, 5.0e6)])

    @pulse.kernel
    def shaped(q):
        drive(get_drive_line(q), gaussian(40, 0.05, 10))

    @pulse.kernel
    def dragged(q):
        drive(get_drive_line(q), drag(40, 0.08, 10, -0.3))

    @pulse.kernel
    def square_pair(q0, q1):
        drive(get_drive_line(q0), square(20, 0.02))
        drive(get_drive_line(q1), square(20, 0.02))

    cases = [
        (_lower(shaped, system=one), 2),
        (_lower(shaped, system=one), 3),
        (_lower(dragged, system=one), 3),
        (_lower(shaped, system=lossy), 2),
        (on(pair, square_pair, Q[0], Q[1]), 2),
        (_oscillator_drive(), 4),
        (_one_atom(), 2),
    ]
    for lowered, levels in cases:
        _assert_accurate(lowered, levels)


def _oscillator_drive():
    dev = pulse.quantum_system(
        name="oscillator",
        qudits={
            0: PhysicalQudit(
                0,
                5.0e9,
                0.0,
                0.0,
                anharmonicity_hz=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
    )

    @pulse.kernel
    def displace(q):
        drive(get_drive_line(q), gaussian(30, 0.04, 8))

    return on(dev, displace, Q[0])


def _one_atom():
    from tests.physics.test_neutral_atom_model import _atoms

    dev = _atoms([(0.0, 0.0)])

    @pulse.kernel
    def pulse_atom(q):
        drive(get_drive_line(q), gaussian(40, 0.2, 10))

    return on(dev, pulse_atom, Q[0])


def test_no_program_above_takes_more_steps_than_the_schedule():
    lowered = _lower(_shaped)
    for levels in (2, 3, 4):
        account = _reset_stretch_account()
        schedule, steps = _schedule_steps(lowered, levels)
        # _schedule_steps itself simulated; count a fresh run.
        account = _reset_stretch_account()
        pulse.simulate(lowered, levels=levels)
        assert account.applied_steps <= steps


def test_shipped_examples_that_simulate_stay_within_the_stated_accuracy(monkeypatch):
    checked = []
    real = pulse.simulate

    def wrapped(program, *args, **kwargs):
        result = real(program, *args, **kwargs)
        if kwargs.get("dt_ns") is None and kwargs.get("backend", "cpu") == "cpu":
            lowered = _lowered_call(program, args)
            if lowered is not None:
                schedule = _default_step(lowered, levels=kwargs.get("levels"))
                reference = real(program, *args, dt_ns=schedule / 4, **kwargs)
                diff = float(np.abs(result.density_matrix - reference.density_matrix).max())
                checked.append(diff)
                if diff > _DEFAULT_ACCURACY:
                    today = real(program, *args, dt_ns=schedule, **kwargs)
                    today_err = float(np.abs(today.density_matrix - reference.density_matrix).max())
                    assert diff <= today_err * (1 + 1e-6) + 1e-15, (
                        f"diff={diff:.3e} schedule={today_err:.3e}"
                    )
        return result

    monkeypatch.setattr(pulse, "simulate", wrapped)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    if (_BUILD_BIN / "cudaq-pulse-opt").exists():
        monkeypatch.setenv("PATH", f"{_BUILD_BIN}{os.pathsep}{os.environ.get('PATH', '')}")
    tool = shutil.which("cudaq-pulse-opt") is not None
    scripts = sorted(
        p
        for p in _EXAMPLES.rglob("*.py")
        if p.name not in _SKIP_EXAMPLES
        and "simulate" in p.read_text()
        # An example that runs cudaq-pulse-opt exits when the tool is not
        # there; the example runner covers it where it is.
        and (tool or "cudaq-pulse-opt" not in p.read_text())
    )
    assert scripts
    for path in scripts:
        monkeypatch.syspath_prepend(str(path.parent))
        runpy.run_path(str(path), run_name="__main__")
    assert checked, "no example simulated at the default step"


def _lowered_call(program, args):
    from cudaq_pulse.compiler import ScheduledKernel

    if isinstance(program, ScheduledKernel):
        if args:
            raise AssertionError("a scheduled program was simulated with arguments")
        return program
    return program.lower(*args)
