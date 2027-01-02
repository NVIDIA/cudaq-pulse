# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shipped quantum systems, one function each, and the names that select them.

Each function builds the system its name gives ``pulse.quantum_system``, from
the same code, and the two are equal (a system file of the one built by the
function holds every value, that of the named one its name)::

    import cudaq_pulse as pulse

    assert pulse.systems.transmon_surface17() == pulse.quantum_system("transmon_surface17")
    assert pulse.systems.transmon_lattice(4) == pulse.quantum_system("transmon_lattice:4")
    assert pulse.systems.cat_chain(3) == pulse.quantum_system("cat_chain:3")
    assert pulse.systems.atom_array(16, grid=True) == pulse.quantum_system("atom_array:16:grid")

``available_quantum_systems()`` lists the names ``pulse.quantum_system`` and
``CUDAQ_PULSE_QUANTUM_SYSTEM`` accept, ``register_quantum_system`` adds one,
and a name that is not registered raises ``UnknownQuantumSystemError``. The
parts a system is built from (``PhysicalQudit``, ``Coupling``,
``Calibration``, the simulation models) are in ``cudaq_pulse.quantum_systems``.

The cat and neutral-atom modules load when ``cat_chain`` or ``atom_array``
is first called, not when this module is imported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._errors import InvalidTypeError, _hide
from .quantum_systems._registry import (
    UnknownQuantumSystemError,
    available_quantum_systems,
    register_quantum_system,
)

if TYPE_CHECKING:
    from ._device import QuantumSystem
    from .quantum_systems.base import _Description

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = [
    "atom_array",
    "cat_chain",
    "transmon_lattice",
    "transmon_surface17",
    "available_quantum_systems",
    "register_quantum_system",
    "UnknownQuantumSystemError",
]


def __dir__() -> list[str]:
    return sorted(__all__)


# The quantum system of *target*, the description the registry builds for the
# name ``target.name`` too, so that the two are equal. Built here, its system
# file holds every value (``as_dict``); named, it holds the name.
def _built(target: _Description, source: str) -> QuantumSystem:
    from ._device import _calibrated

    return _calibrated(target, None, source, None, None)


def transmon_surface17(calibration: Any = "transmon_surface17") -> QuantumSystem:
    """17-qubit surface-code quantum system of Krinner et al., Nature 605, 669 (2022);
    ``pulse.quantum_system("transmon_surface17")``.

    Qudits 0-16 are D1-D9, X1-X4, Z1-Z4, the column order of the paper's
    Tab. I; ``PhysicalQudit.label`` carries the name. The 24 couplings are the
    auxiliary-data pairs of the stabilizers of Tab. II::

        Z1: D1 D4         X1: D2 D3
        Z2: D4 D5 D7 D8   X2: D1 D2 D4 D5
        Z3: D2 D3 D5 D6   X3: D5 D6 D8 D9
        Z4: D6 D9         X4: D7 D8

    Data qubits idle at 3.74-4.14 GHz (their lower sweet spot) and
    auxiliary qubits at 5.89-6.33 GHz (their upper one), with idle
    frequencies, anharmonicities, T1 and Ramsey T2* from Tab. I.

    The paper's device-wide J / 2 pi ~ 7 MHz (Methods A) is the
    ``|11> <-> |20>`` coupling of the CZ at each pair's interaction point (7.4
    MHz measured on X2-D4 at 4.4 GHz, Hellings et al., arXiv:2503.04610).
    *calibration* (a ``Calibration``, the name of a shipped one, or None)
    supplies the system-wide charge coupling g_c (fitted to the X2-D4
    measurement, 3.12 MHz in ``transmon_surface17``), and each coupling is the
    exchange J_qq = g_c ``<0|n_a|1> <0|n_d|1>`` at the qubits' idle points:
    5.67-6.08 MHz with the shipped ``transmon_surface17``. With
    ``calibration=None`` it is the published value over sqrt(2), 4.95 MHz.
    Each coupling's ``CZ`` calibration is a ``FluxCZ``: 98 ns on average,
    with 15 ns buffers, at the pair's interaction frequency of Fig. 6c.
    ``cudaq_pulse.quantum_systems.transmon.CZ_LAYERS`` gives the time steps
    the CZs run in.
    Each qudit's ``X`` is the published 40 ns DRAG pulse with sigma = 10 ns;
    its amplitude is not published, so amplitudes are angular rates in
    rad/ns and ``get_calibration`` gives the pi pulse's. Readout physics is
    that of Tab. I, and the ``READOUT`` pulse that of App. F1. The shipped
    ``transmon_surface17`` calibration fits what the paper does not publish:
    each ``X``'s DRAG coefficient (0.51-0.58 ns), an ``X`` of each qudit's
    1-2 transition (``transition=(1, 2)``, 20 ns) and readout assignment
    errors with which ``readout="model"`` reproduces Tab. I's two-state
    readout errors. ``calibration=None`` leaves them out.

    No residual ZZ is listed: the paper gives no per-pair values, only
    that the calculated idle ZZ is below about 8 kHz. Simulated with three
    or more levels, the couplings produce it;
    ``cudaq_pulse.quantum_systems.transmon.transmon_surface17_idle_zz_hz``
    gives the charge model's value, -4.5 to -7.3 kHz with ``transmon_surface17``.

    Example::

        from cudaq_pulse import systems

        device = systems.transmon_surface17()
        qudit = device.physical_qudits[0]
        print(qudit.label, qudit.frequency_hz)
    """
    if calibration is None:
        from ._device import _calibrated
        from .quantum_systems.transmon import _published_surface17

        return _calibrated(
            _published_surface17(), None, "transmon_surface17(calibration=None)", None, None
        )
    from ._device import quantum_system

    if calibration == "transmon_surface17":
        return quantum_system("transmon_surface17")
    return quantum_system("transmon_surface17", calibration=calibration)


def transmon_lattice(qudit_count: int, *, topology: str = "linear") -> QuantumSystem:
    """A transmon quantum system of *qudit_count* uniform qudits on a chain,
    ring or grid: ``pulse.quantum_system("transmon_lattice:N")``
    (``"transmon_lattice:N:ring"`` or ``":grid"`` for the other topologies).

    Qudit i is at ``5.0 GHz + i * 100 MHz / (N - 1)``, with an anharmonicity
    of -330 MHz, T1 of 25 us and T2* of 15 us; neighbours are coupled at
    3 MHz.

    Parameters
    ----------
    qudit_count : int
        Number of qudits, 1 or more.
    topology : str
        ``"linear"`` (chain), ``"ring"``, or ``"grid"`` (square lattice
        with side length = ceil(sqrt(qudit_count))).


    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import systems

        line = systems.transmon_lattice(4)
        assert line == pulse.quantum_system("transmon_lattice:4")
        ring = systems.transmon_lattice(4, topology="ring")
        print(len(line.couplings), len(ring.couplings))

        @pulse.kernel
        def excite(q):
            drive(get_drive_line(q), square(40 * pulse.ns, 0.3))

        program = excite.lower(line.qudits[0])
        print(program.schedule[0].kind)

    This prints ``3 4`` and ``drive``. Four qudits in a line have three
    couplings. Closing the ring adds one between the last and first qudits.
    """
    from .quantum_systems.transmon import _described_lattice

    return _built(
        _described_lattice(qudit_count, topology=topology), f"transmon_lattice({qudit_count})"
    )


def cat_chain(cat_count: int) -> QuantumSystem:
    """A line of *cat_count* cat qubits: ``pulse.quantum_system("cat_chain:N")``.

    Cat k is a storage (``C{k}``, qudit 2 k) and its buffer (``B{k}``, qudit
    2 k + 1), joined by the two-photon exchange: a coupling whose control is
    the pump, g2 / 2 pi of 1 MHz at amplitude 1. Between cats k and k + 1 is
    a transmon ancilla (``A{k}{k+1}``, after the cats) that each of the two
    storages shifts by 1 MHz per photon, so that it reads their joint
    parity, the repetition code's ``X_k X_(k+1)``. The system has
    ``CatModel`` with cats of 4 photons. The values are illustrative, of
    the order the public literature reports, not those of a device
    (``attribution`` says so). It has no control system: each qudit gets
    the lines of its own, and each cat a coupling line, unless a program
    gives a control system.

    Parameters
    ----------
    cat_count : int
        Number of cats, 1 or more.


    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import systems

        chain = systems.cat_chain(2)
        assert chain == pulse.quantum_system("cat_chain:2")
        print(*(q.label for q in chain.physical_qudits.values()))

        @pulse.kernel
        def displace(storage):
            drive(get_drive_line(storage), square(40 * pulse.ns, 0.1))

        program = displace.lower(chain.qudits[0])
        print(program.schedule[0].kind)

    This prints ``C0 B0 C1 B1 A01`` and ``drive``. Each cat has a storage
    and a buffer. The two cats share the ancilla ``A01``, bringing the
    total to five qudits. The pulse drives the first storage, ``C0``.
    """
    from .quantum_systems.cat import _described_cat_chain

    return _built(_described_cat_chain(cat_count), f"cat_chain({cat_count})")


def atom_array(atom_count: int, *, grid: bool = False) -> QuantumSystem:
    """A neutral-atom quantum system of *atom_count* atoms 5 um apart, in a
    row or on a square grid: ``pulse.quantum_system("atom_array:N")``
    (``"atom_array:N:grid"`` for the grid).

    Each atom is a ``PhysicalQudit`` of two levels, ground 0 and Rydberg 1,
    with no frequency of its own: a line's tone is an offset from its
    ground-Rydberg transition. The system has ``NeutralAtomModel`` with the
    C6 of 87Rb's 70S level, a ``Drive`` of a 2 MHz Rabi rate at amplitude 1,
    a ``FluorescenceReadout`` with errors of 2 % (1 read as 0) and 1 % (0 read
    as 1), a Rydberg lifetime of 150 us and a ground-Rydberg T2* of 4 us, on
    a 1 GHz clock. The values are illustrative, of the order the public
    literature reports, not those of a device (``attribution`` says so).
    It has no control system: each atom gets a drive line and a readout
    line of its own unless a program gives one.

    Parameters
    ----------
    atom_count : int
        Number of atoms, 1 or more.
    grid : bool
        ``False`` for a row along x, atom k at ``(5 k, 0)`` um; ``True`` for a
        square grid of side ``ceil(sqrt(atom_count))``, filled row by row.


    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import systems

        row = systems.atom_array(4)
        assert row == pulse.quantum_system("atom_array:4")
        grid = systems.atom_array(4, grid=True)
        print(row.sites[-1], grid.sites[-1])

        @pulse.kernel
        def excite(atom):
            drive(get_drive_line(atom), square(250 * pulse.ns, 1.0))

        program = excite.lower(row.qudits[0])
        print(program.schedule[0].kind)

    This prints ``(15.0, 0.0) (5.0, 5.0)`` and ``drive``. The coordinates
    give the fourth atom's position in um, first in a row of four atoms
    and then on a two-by-two grid. The pulse drives the first atom in the row.
    """
    if grid is not True and grid is not False:
        raise InvalidTypeError(f"grid must be a bool, got {grid!r}")
    from .quantum_systems.neutral_atom import _described_atom_array

    topology = "grid" if grid else "linear"
    return _built(_described_atom_array(atom_count, topology=topology), f"atom_array({atom_count})")
