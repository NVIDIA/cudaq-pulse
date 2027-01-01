# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transmon quantum systems: what ``pulse.systems.transmon_surface17`` and
``pulse.systems.transmon_lattice`` are built from, and what goes with them.

``transmon_surface17`` is the 17-qubit distance-three surface-code quantum system of
Krinner et al., Nature 605, 669 (2022), arXiv:2112.03708, built from the
values the paper publishes (``_transmon_surface17``, with a citation for each).
``CZ_LAYERS`` are the time steps of its CZs, ``transmon_surface17_idle_zz_hz`` its
idle ZZ and ``transmon_surface17_flux_cz`` its CZ as a calibration definition.
"""

from __future__ import annotations

import math
import numbers
import threading
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError, _closest, _hide
from . import _transmon_surface17 as _k
from .base import (
    _DRIVE_GATES,
    Coupling,
    DispersiveReadout,
    DragPulse,
    FluxCZ,
    MicrowaveDrive,
    PhysicalQudit,
    ReadoutPulse,
    _Calibrations,
    _Description,
    _two_state_confusion,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .calibration import Calibration

#: The CZs of one error correction cycle of ``transmon_surface17``, layer by layer
#: (Fig. 3a and the edge labels of Fig. 6c): each layer is three CZs on
#: disjoint pairs, each pair the (auxiliary, data) qudit indices of a
#: coupling. Layers 1-4 measure the Z stabilizers, 5-8 the X stabilizers.
CZ_LAYERS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((13, 0), (14, 4), (15, 2)),  # Z1-D1 Z2-D5 Z3-D3
    ((13, 3), (14, 7), (15, 4)),  # Z1-D4 Z2-D8 Z3-D5
    ((14, 3), (15, 1), (16, 5)),  # Z2-D4 Z3-D2 Z4-D6
    ((14, 6), (15, 5), (16, 8)),  # Z2-D7 Z3-D6 Z4-D9
    ((10, 0), (11, 4), (12, 6)),  # X2-D1 X3-D5 X4-D7
    ((10, 1), (11, 5), (12, 7)),  # X2-D2 X3-D6 X4-D8
    ((9, 2), (10, 4), (11, 8)),  # X1-D3 X2-D5 X3-D9
    ((9, 1), (10, 3), (11, 7)),  # X1-D2 X2-D4 X3-D8
)


# The description ``pulse.systems.transmon_surface17(calibration)`` is built from.
def _described_surface17(calibration: Any = "transmon_surface17") -> _Description:
    if isinstance(calibration, str):
        return _calibrated_surface17(calibration)
    target = _published_surface17()
    return target if calibration is None else calibration._apply(target)


_BUILT: dict[str | None, _Description] = {}
_BUILT_LOCK = threading.Lock()


def _calibrated_surface17(name: str) -> _Description:
    from .calibration import shipped_calibration

    built = _BUILT.get(name)
    if built is None:
        with _BUILT_LOCK:
            built = _BUILT.get(name)
            if built is None:
                built = _BUILT[name] = _build_surface17(shipped_calibration(name))
    return built


def _published_surface17() -> _Description:
    built = _BUILT.get(None)
    if built is None:
        with _BUILT_LOCK:
            built = _BUILT.get(None)
            if built is None:
                built = _BUILT[None] = _build_surface17(None)
    return built


# The published values with *calibration* applied, built once: what
# ``calibration._apply`` of the published description gives, without
# building the published qudits and couplings first, and without their
# tunings and charge couplings: the qudits and couplings of the description
# ``_calibrated_surface17`` keeps read those when first asked
# (``tuning._calibrated_tuning``).
def _build_surface17(calibration: Calibration | None) -> _Description:
    qudits = {}
    drive = MicrowaveDrive()
    x = DragPulse(duration_ns=_k.DRIVE_DURATION_NS, sigma_ns=_k.DRIVE_SIGMA_NS)
    # One calibration mapping per kind of qudit (data, X and Z auxiliaries),
    # built as checked: these values are known to be right.
    calibrations = {
        kind: _Calibrations(
            {
                "x": x,
                "readout": ReadoutPulse(
                    duration_ns=duration_ns,
                    sigma_ns=_k.READOUT_SIGMA_NS,
                    integration_ns=_k.READOUT_INTEGRATION_NS,
                ),
            }
        )
        for kind, duration_ns in _k.READOUT_DURATION_NS.items()
    }
    pulses: Mapping[str, Any] = {}
    made: dict[Any, Any] = {}
    if calibration is not None:
        pulses, idle_exchange = calibration._qudit_pulses(), calibration._idle_exchange
    for index, q in enumerate(_k.QUDITS):
        given = calibrations[q.label[0]]
        confusion = None
        values = pulses.get(q.label)
        if values is not None:
            beta, pulse, errors = values
            if beta is not None or pulse is not None:
                given = _calibrated_pulses(given, beta, pulse, made)
            if errors is not None:
                confusion = _two_state_confusion(*errors)
        qudits[index] = PhysicalQudit(
            index=index,
            frequency_hz=q.idle_frequency_hz,
            anharmonicity_hz=q.anharmonicity_hz,
            t1_us=q.t1_us,
            t2_star_us=q.t2_ramsey_us,
            t2_echo_us=q.t2_echo_us,
            thermal_population=q.thermal_population,
            label=q.label,
            drive=drive,
            readout=DispersiveReadout(
                frequency_hz=q.readout_frequency_hz,
                dispersive_shift_hz=q.dispersive_shift_hz,
                linewidth_hz=q.kappa_eff_hz,
                confusion=confusion,
            ),
            calibrations=given,
        )
    couplings = []
    for e in _k.EDGES:
        a, d = _k.INDEX[e.auxiliary], _k.INDEX[e.data]
        strength = None
        if calibration is not None:
            at_a, at_d = qudits[a].frequency_hz, qudits[d].frequency_hz
            strength = calibration._exchange(idle_exchange, f"{e.auxiliary}-{e.data}", at_a, at_d)
            if strength is None:
                strength = calibration._exchange(
                    idle_exchange, f"{e.data}-{e.auxiliary}", at_d, at_a
                )
        if strength is None:
            strength = _k.coupling_11_20_hz(e.auxiliary, e.data) / math.sqrt(2.0)
        couplings.append(
            Coupling(
                (a, d),
                strength_hz=strength,
                calibrations=_Calibrations(
                    {
                        "cz": FluxCZ(
                            duration_ns=_k.CZ_DURATION_NS,
                            buffer_ns=_k.CZ_BUFFER_NS,
                            interaction_frequency_hz=e.interaction_frequency_hz,
                        )
                    }
                ),
            )
        )
    return _Description(
        name="transmon_surface17",
        qudits=qudits,
        couplings=couplings,
        attribution=_k.CITATION,
    )


# A qudit's calibrations *given* with the values of
# ``Calibration._qudit_pulses``: its drive-line pulses take the DRAG
# coefficient *beta* and the 1-2 ``X`` *pulse* is added. Qudits given
# equal pulses share them through *made*, as a pickle then stores them once.
def _calibrated_pulses(given: Any, beta: Any, pulse: Any, made: dict[Any, Any]) -> Any:
    key = (id(given), beta, pulse)
    calibrated = made.get(key)
    if calibrated is None:
        values = dict(given)
        if beta is not None:
            for gate, found in given.items():
                if found.__class__ is DragPulse and gate in _DRIVE_GATES:
                    try:
                        duration, sigma, amplitude, _, phase = found._values
                    except ValueError:
                        # Given by its rotation (area_rad).
                        found = found.replace(beta_ns=beta * 1e9)
                    else:
                        found = DragPulse(
                            duration_ns=duration,
                            sigma_ns=sigma,
                            amplitude=amplitude,
                            beta_ns=beta * 1e9,
                            phase_rad=phase,
                        )
                    values[gate] = made.setdefault(found._values, found)
        if pulse is not None:
            duration, sigma, amplitude, beta_12 = pulse
            found = DragPulse(
                duration_ns=duration * 1e9,
                sigma_ns=sigma * 1e9,
                amplitude=amplitude * 1e-9,
                beta_ns=beta_12 * 1e9,
            )
            values["x", (1, 2)] = made.setdefault(found._values, found)
        calibrated = made[key] = _Calibrations(values)
    return calibrated


def transmon_surface17_idle_zz_hz(
    calibration: Any = "transmon_surface17",
) -> dict[tuple[int, int], float]:
    """Idle ZZ of each coupled pair of the ``transmon_surface17`` quantum system, keyed by the
    coupling's (auxiliary, data) qudit indices.

    zeta = E_11 - E_10 - E_01 + E_00 of the dressed levels of the
    charge-coupled pair (charge basis, five levels each, no rotating-wave
    approximation) at the idle sweet spots, with the circuits and couplings
    of *calibration*: -4.5 to -7.3 kHz with the shipped ``transmon_surface17``, below
    the paper's "below about 8 kHz". The simulation's Duffing ladder with
    exchange J_qq reproduces it within a few percent.
    """
    from .calibration import shipped_calibration

    if isinstance(calibration, str):
        calibration = shipped_calibration(calibration)
    return {
        (_k.INDEX[e.auxiliary], _k.INDEX[e.data]): calibration.idle_zz_hz(f"{e.auxiliary}-{e.data}")
        for e in _k.EDGES
    }


def transmon_surface17_flux_cz() -> str:
    """The flux CZ of a ``transmon_surface17`` pair as one calibration
    definition, the Pulse MLIR text of a function ``@cz`` that a quantum
    system's ``mlir_definitions`` keeps and a shot calls by name.

    The chip's CZ (Krinner et al., App. C1): the data qubit's coupling line
    (its flux line) drives a net-zero pulse (Negirneac et al., PRL 126,
    220502 (2021)): a smooth ramp up to ``amplitude``, a plateau there,
    transition sections at ``transition`` and its negative, a plateau at
    ``-amplitude`` one cycle shorter (the ramp down starts at the top) and
    a smooth ramp back to 0, so that it integrates to zero. The qubit's
    frequency is even in flux, so both plateaus put it at the pair's
    interaction frequency. The auxiliary's coupling line ramps it to
    ``park``, holds it there and at ``-park`` for the two halves and ramps
    it back, so that its 1-2 transition is at the same frequency. Each ramp
    is a tanh over ``ramp`` cycles (8 of its sigmas), slow enough that the
    qubits' 0-1 states follow the flux and do not swap. Both drive lines
    are held for the gate, and each drive tone turns by its correction
    after it: minus the phase its qubit gathers in the gate.

    The function takes the values ``amplitude``, ``transition``, ``park``,
    ``phase_aux`` and ``phase_data`` (f64, flux quanta and radians), the
    lengths ``plateau``, ``step``, ``ramp`` and ``buffer`` (i64, program
    cycles), then the auxiliary and the data qudit. A call passes each
    qudit's drive line and tone, then the auxiliary's coupling line and the
    data qudit's. Every amplitude, length and phase is a value the call
    passes, so one definition serves every pair.

    Example::

        from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz

        qs = pulse.quantum_system("transmon_surface17").replace(
            mlir_definitions={"cz": transmon_surface17_flux_cz()}
        )
        sorted(qs.mlir_definitions)     # ['cz']

    The transmon tutorial "A Flux CZ in the Calibration Database" loads a
    shot that calls it on X2 and D4, and simulates it.
    """
    from ._transmon_surface17_flux_cz import DEFINITION

    return DEFINITION


# The description ``pulse.systems.transmon_lattice(qudit_count, topology=...)``
# and the name ``"transmon_lattice:N"`` are built from: qudit i at
# 5.0 GHz + i * 100 MHz / (N - 1), anharmonicity -330 MHz, T1 25 us, T2* 15 us,
# neighbours coupled at 3 MHz.
def _described_lattice(qudit_count: int, *, topology: str = "linear") -> _Description:
    if isinstance(qudit_count, bool) or not isinstance(qudit_count, numbers.Integral):
        raise InvalidTypeError(f"qudit_count must be an int, got {qudit_count!r}")
    if qudit_count < 1:
        raise InvalidValueError(f"qudit_count must be >= 1, got {qudit_count}")
    if not isinstance(topology, str):
        raise InvalidTypeError(f"topology is 'linear', 'ring' or 'grid', got {topology!r}")
    topologies = ("linear", "ring", "grid")
    if topology not in topologies:
        close = _closest(topology.lower(), topologies)
        hint = f"; did you mean {close!r}?" if close else ""
        raise InvalidValueError(
            "quantum system 'transmon_lattice' is a line, a ring or a grid "
            f"('transmon_lattice:{qudit_count}', 'transmon_lattice:{qudit_count}:ring' "
            f"or 'transmon_lattice:{qudit_count}:grid'); got {topology!r}{hint}"
        )
    if topology == "ring" and qudit_count < 3:
        raise InvalidValueError(
            f"a ring needs 3 or more qudits, got {qudit_count}; "
            f"use transmon_lattice:{qudit_count} for a chain"
        )
    base_frequency_hz = 5.0e9
    frequency_range_hz = 100e6

    import math as _math

    # X and X90 are given by their rotation, so get_calibration makes the
    # amplitude from the qudit's Rabi rate. 40 ns (sigma 10 ns) is long
    # enough that a Gaussian barely drives |2> at -330 MHz anharmonicity,
    # so no DRAG term is needed, and short against T1 = 25 us: X leaves
    # P(1) = 0.998 at levels=3.
    x = DragPulse(duration_ns=40.0, sigma_ns=10.0, area_rad=_math.pi)
    calibrations = _Calibrations({"x": x, "x90": x.replace(area_rad=_math.pi / 2)})

    qudits = {}
    for i in range(qudit_count):
        qudits[i] = PhysicalQudit(
            index=i,
            frequency_hz=base_frequency_hz + i * frequency_range_hz / max(qudit_count - 1, 1),
            anharmonicity_hz=-330e6,
            t1_us=25.0,
            t2_star_us=15.0,
            label=f"Q{i}",
            calibrations=calibrations,
        )

    edges: list[tuple[int, int]] = []
    if topology == "linear":
        name = f"transmon_lattice:{qudit_count}"
        edges = [(i, i + 1) for i in range(qudit_count - 1)]
    elif topology == "ring":
        name = f"transmon_lattice:{qudit_count}:ring"
        edges = [(i, (i + 1) % qudit_count) for i in range(qudit_count)]
    elif topology == "grid":
        name = f"transmon_lattice:{qudit_count}:grid"
        side = _math.ceil(_math.sqrt(qudit_count))
        for i in range(qudit_count):
            r, c = divmod(i, side)
            if c + 1 < side and i + 1 < qudit_count:
                edges.append((i, i + 1))
            if r + 1 < side and i + side < qudit_count:
                edges.append((i, i + side))
    else:
        raise InvalidValueError(f"Unknown topology {topology!r}. Use 'linear', 'ring', or 'grid'.")

    couplings = [Coupling((a, b), 3.0e6) for a, b in edges]

    return _Description(
        name=name,
        qudits=qudits,
        couplings=couplings,
    )
