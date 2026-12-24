# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control hardware composed from parts, which derives a ``pulse.ControlSystem``.

Parts are the pieces of control electronics: a ``Sequencer``, ``DAC`` and
``ADC`` converters, a ``Tones`` bank, a waveform ``Memory``, a
``FineDelay``, a ``Discriminator``, a ``Reference`` clock, a
``DigitalLink``, and the ``Output`` and ``Input`` made of them. A
``Component`` is a class whose class attributes are parts, declared once and
copied by each ``Cls()``; passing one object to two places shares it, and a
``Wire`` is an edge that carries a measured bit over a ``DigitalLink``. A
``Line`` runs through stages (``Cable``, ``Attenuator``, ``Amplifier``,
``Stage``) from an ``Output`` to a ``QuantumElement``'s drive port, from an
``Output`` to its readout port (the probe of a readout), or from its readout
port to an ``Input`` (the return). A ``System`` of parts, lines, wires and
measured latencies derives the ``pulse.ControlSystem`` a quantum system
compiles against, and says where each number comes from::

    import cudaq_pulse as pulse
    from cudaq_pulse.electronics import (
        ADC, DAC, Component, DigitalLink, Discriminator, Input, Line, Memory, Output,
        QuantumElement, Reference, Sequencer, System, Tones, Wire,
    )

    lab_clock = Reference(0.1)

    class AWGCore(Component):
        sequencer = Sequencer(0.3, reference=lab_clock)
        tones = Tones(4)
        memory = Memory(64_000_000)
        i = DAC(2.4, grid_samples=16)
        q = DAC(2.4, grid_samples=16)
        out = Output(sequencer, (i, q), tones, memory)

    class ReadoutUnit(Component):
        sequencer = Sequencer(0.5, reference=lab_clock)
        tones = Tones(8)
        probe = Output(sequencer, (DAC(2.0),), tones, Memory(1 << 20))
        discriminator = Discriminator(140.0)
        read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, tones)

    core, qa = AWGCore(), ReadoutUnit()
    q0 = QuantumElement(0)
    dio = Wire(qa.read, core.sequencer, via=DigitalLink(100.0))
    system = System(
        parts={"lab_clock": lab_clock, "core": core, "qa": qa},
        lines=[Line(core.out, q0.drive), Line(qa.probe, q0.readout), Line(q0.readout, qa.read)],
        wires=[dio],
        measured={dio: 312.0},
    )
    print(system.explain())
    qs = pulse.quantum_system(..., control_system=system.control_system)

``pulse.electronics`` is loaded on first use: ``import cudaq_pulse`` does
not import it. Its planned MLIR form is a standalone ``electronics``
dialect (ops ``electronics.component``, ``electronics.instance``,
``electronics.line`` and ``electronics.wire``; attributes
``#electronics.*``), which does not depend on Pulse and which Pulse depends
on; a later release adds it.
"""

from __future__ import annotations

from ._parts import (
    ADC,
    DAC,
    Amplifier,
    Attenuator,
    Cable,
    Component,
    DigitalLink,
    Discriminator,
    FineDelay,
    Input,
    Line,
    Memory,
    Output,
    Part,
    Port,
    QuantumElement,
    Reference,
    Sequencer,
    Stage,
    Tones,
    Wire,
    replace,
)
from ._system import System

__all__ = [
    "Part",
    "Component",
    "Port",
    "Reference",
    "Sequencer",
    "DAC",
    "ADC",
    "Tones",
    "Memory",
    "Discriminator",
    "FineDelay",
    "DigitalLink",
    "Output",
    "Input",
    "Wire",
    "Stage",
    "Cable",
    "Attenuator",
    "Amplifier",
    "QuantumElement",
    "Line",
    "System",
    "replace",
]
