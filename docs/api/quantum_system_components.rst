..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0


Quantum system components API
==============================

.. meta::
   :description: API reference for quantum system components: qudits, couplings, decoherence, drive and readout components, gate calibrations and simulation models.

``cudaq_pulse.quantum_systems`` holds what ``pulse.quantum_system(name=...,
qudits=..., couplings=..., model=...)`` builds a quantum system
(:doc:`quantum_systems`) from: its qudits, couplings and decoherence, the
components of their drive and readout, their gate calibrations and the
simulation models. The shipped quantum systems are functions in
``pulse.systems`` (:ref:`shipped-quantum-systems`).

.. autoclass:: cudaq_pulse.quantum_systems.PhysicalQudit(index, frequency_hz, t1_us, t2_star_us, tuning=None, *, anharmonicity_hz=None, label='', drive=None, readout=None, t2_echo_us=None, thermal_population=0.0, calibrations={}, metadata={}, site=None, energies_hz=None)
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.quantum_systems.Offset

Drive and readout
-----------------

A qudit's ``drive`` and ``readout`` are components of their modality: a
``MicrowaveDrive`` and a ``DispersiveReadout`` for a transmon. A drive of
another modality, or of none the system states, is a plain ``Drive``:
``Drive(amplitude_scale_rad_per_ns=s)`` gives the Rabi rate of a pulse of
amplitude 1, which is all the simulator needs of a drive. They hold the
qudit's physics only; the pulses it is tuned for are its calibrations
(below). They are read-only values; ``component.replace(field=value)`` makes
a changed copy.
Simulation picks its model by the component's type and refuses one it has no
model for. In a system file each is a mapping with its ``kind``
(``"microwave"`` or, for a plain ``Drive``, ``"drive"``; ``"dispersive"``)
and its fields.

.. autoclass:: cudaq_pulse.quantum_systems.Drive
   :members:

.. autoclass:: cudaq_pulse.quantum_systems.MicrowaveDrive
   :members:

.. autoclass:: cudaq_pulse.quantum_systems.Readout
   :members:

.. autoclass:: cudaq_pulse.quantum_systems.DispersiveReadout
   :members:

.. autoclass:: cudaq_pulse.quantum_systems.Amplifier
   :members:

Couplings
---------

.. autoclass:: cudaq_pulse.quantum_systems.Coupling(qudits, strength_hz, calibrations={}, operator=None, control=None, charge_coupling_hz=None)
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.quantum_systems.ResidualZZ
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.quantum_systems.ReadoutCrosstalk
   :members:
   :undoc-members:

Tunings and coupling controls
-----------------------------

A qudit's ``tuning`` (``PhysicalQudit(..., tuning=...)``) and a coupling's
``control`` (``Coupling(..., control=...)``) say what a pulse on their
coupling line does: any callable of the amplitude, an offset from the idle
point. A tuning gives the 0-1 frequency in Hz, or the frequency and the
anharmonicity as a pair; a control gives the exchange in Hz, and at
amplitude 0 the coupling's ``strength_hz``. ``Coupling(...,
charge_coupling_hz=...)`` is a pair coupled through charge, whose exchange
its qudits' tunings make. All may be left out (a qudit at a fixed
frequency, a coupling that is always on). The ready-made callables, in
``cudaq_pulse.quantum_systems.tuning``, are what a system file holds:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems.tuning import FluxTuning

   qs = pulse.quantum_system("transmon_surface17")
   tuning = qs.physical_qudits[qs.qudit("D4").index].tuning
   assert isinstance(tuning, FluxTuning)     # its calibrated circuit
   tuning(-0.3)                              # (frequency, anharmonicity) in Hz, 0.3 flux quanta off idle
   tuning.amplitude_for(5.276e9)             # -0.3015

Each records where its values come from in ``source``: on the shipped
system, the calibration entries they are read from, which
``Calibration.entry`` gives with their kind, source and method. A system
file lists them under ``"tunings"`` (entries ``{"qudit": 3, "kind":
"flux", ...}``), ``"controls"`` (entries ``{"qudits": [1, 2], "kind":
"exchange", ...}``) and ``"interactions"`` (``"kind": "charge"``), each
with its fields, written only where a qudit or a coupling has one; a
function is refused at its path. What a calibration gave a system's
qudits and couplings is listed under ``"calibrated"`` when the file does
not name that calibration (a variant, a system built from the qudits), with
the calibration's fingerprint, so the system reads back equal without it.
The circuits and g_c they read are part of the system's fingerprint.

.. autoclass:: cudaq_pulse.quantum_systems.tuning.FluxTuning
   :members:
   :special-members: __call__

.. autoclass:: cudaq_pulse.quantum_systems.tuning.ExchangeControl
   :members:
   :special-members: __call__

.. autoclass:: cudaq_pulse.quantum_systems.tuning.Table
   :members:
   :special-members: __call__

.. autoclass:: cudaq_pulse.quantum_systems.tuning.CouplingPoint
   :members:

Gate calibrations
-----------------

The pulses a quantum system is tuned for are calibrations, by gate
(``pulse.gates``): a qudit's ``calibrations=`` give its ``X`` (and, if
published, ``X90``, ``Y``, ``Y90``) as a ``DragPulse``, its ``READOUT`` as
a ``ReadoutPulse`` and, if published, its ``Z``, ``S`` and ``T`` as a
``VirtualZ``; a coupling's ``calibrations=`` give its ``CZ`` as a ``FluxCZ``. A key
``(gate, (lower, upper))`` holds another transition's. ``get_calibration``
reads them, deriving what is not published; neither a qudit nor a coupling
has another read of them:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import DragPulse, PhysicalQudit, ReadoutPulse

   qubit = PhysicalQudit(
       0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8,
       calibrations={
           pulse.gates.X: DragPulse(duration_ns=40.0, sigma_ns=10.0),
           pulse.gates.READOUT: ReadoutPulse(duration_ns=300.0, integration_ns=400.0),
       },
   )
   qubit.get_calibration(pulse.gates.X90)   # X at half the amplitude of a pi rotation

In a system file a qudit's or coupling's ``calibrations`` is a list of
entries, each its ``gate``, its ``transition`` if not ``[0, 1]``, and its
fields. A qudit's ``metadata`` is the user's own data (JSON values): the
library never reads it, it does not make two quantum systems differ, and system
files keep it.

.. automodule:: cudaq_pulse.gates
   :members: Gate

.. autoclass:: cudaq_pulse.quantum_systems.DragPulse
   :members:

.. autoclass:: cudaq_pulse.quantum_systems.VirtualZ
   :members:

.. autoclass:: cudaq_pulse.quantum_systems.ReadoutPulse
   :members:

.. autoclass:: cudaq_pulse.quantum_systems.FluxCZ
   :members:

Simulation models
-----------------

A quantum system's ``model`` says how the simulator treats its qudits and how many
levels each has. Each model class declares its levels; an instance sets a
qudit's own, keyed by the system's qudit index:

.. code-block:: python

   from cudaq_pulse.quantum_systems import PhysicalQudit, TransmonModel

   qubits = {
       i: PhysicalQudit(index=i, frequency_hz=f, anharmonicity_hz=-2.0e8, t1_us=50.0, t2_star_us=30.0)
       for i, f in enumerate([5.0e9, 5.2e9])
   }
   # Qudit 0 has four levels; qudit 1 has the model's default.
   chip = pulse.quantum_system(name="chip", qudits=qubits, model=TransmonModel(levels={0: 4}))

The model also gives a drive line its transitions: ``line.tones`` has a tone
for each ``(lower, upper)`` pair of the qudit's levels, at the frequency
``transitions_hz`` gives it, and the line's own tone, ``line.tone``, is the
one of ``default_transition``. A model numbers its levels from 0; one whose
levels have names says in its docstring which number each name has.

.. autoclass:: cudaq_pulse.quantum_systems.SimulationModel
   :members: levels, default_transition, levels_of, energies_hz, transitions_hz

.. autoclass:: cudaq_pulse.quantum_systems.OscillatorModel
   :members: energies_hz

.. autoclass:: cudaq_pulse.quantum_systems.TransmonModel
   :members: energies_hz

.. _oscillator-model:

An oscillator of many levels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``OscillatorModel(levels={qudit: n})`` takes one argument: the levels of the
qudits it names, an int of 2 or more by the system's qudit index. The other
qudits have the class's ``levels``, 3. Each qudit is an oscillator cut off
at its highest level; a qudit that gives no ``anharmonicity_hz`` is a linear
mode, such as a resonator or a storage mode, with its levels evenly spaced.
``TransmonModel`` is the same model, but a transmon of three or more levels
must give its anharmonicity.

What the simulator reads of each qudit and coupling of an
``OscillatorModel`` system, with ``a`` the qudit's lowering operator and
``n = a^dagger a`` its photon number:

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Field
     - Unit
     - What the simulator does with it
   * - ``PhysicalQudit.frequency_hz``
     - Hz
     - The 0-1 frequency f01. The qudit is simulated in the reference that
       turns at it, and a drive line's own tone (``line.tone``) is at it, so
       a pulse on that tone is resonant.
   * - ``PhysicalQudit.anharmonicity_hz``
     - Hz
     - Adds (alpha / 2) n (n - 1): level k is at k f01 + k (k - 1) alpha / 2.
       Not given (``None``) or ``0.0``: a linear mode.
   * - ``PhysicalQudit.t1_us``
     - us
     - Single-photon loss: the collapse operator sqrt(1 / T1) a, which
       keeps a coherent state pure and coherent. 0 or less: no loss.
   * - ``PhysicalQudit.t2_star_us`` (``t2_echo_us`` with
       ``simulate(..., dephasing="t2_echo")``)
     - us
     - Pure dephasing at gamma_phi = 1 / T2 - 1 / (2 T1), through the
       collapse operator sqrt(2 gamma_phi) n: the coherence between levels
       j and k decays at gamma_phi (j - k)^2. T2 = 2 T1 adds none.
   * - ``PhysicalQudit.thermal_population``
     - probability
     - The population p of level 1 in the qudit's thermal start, the higher
       levels following the ratio p / (1 - p) per level; with it, loss goes
       down at (1 - p) / T1 and up at p / T1.
   * - ``Drive.amplitude_scale_rad_per_ns`` (of the qudit's ``drive``)
     - rad/ns
     - The Rabi rate s of a pulse of amplitude 1. A pulse of amplitude A
       on the line's tone drives through X = a + a^dagger: held for a time
       T, it takes the vacuum to the coherent state of amplitude
       -i A s T / 2.
   * - ``Coupling.strength_hz``
     - Hz
     - The exchange g (a^dagger b + a b^dagger), g / 2 pi = ``strength_hz``,
       in the rotating-wave approximation. With ``operator=``, g (O +
       O^dagger) of the operator O it gives (see ``Coupling``).
   * - ``ResidualZZ.rate_hz``
     - Hz
     - zeta n_a n_b, zeta / 2 pi = ``rate_hz``: with a two-level qudit, the
       shift by which that qudit reads the oscillator's photon number. With
       ``levels=(i, j)``, the shift of the one pair state ``|i, j>``.
   * - the qudit's ``readout``
     - \-
     - A readout measures the photon number: one outcome per level.

The example :example:`34_driven_oscillator_with_loss.py` drives a linear
mode of 16 levels on resonance while it loses photons:

.. literalinclude:: ../../examples/34_driven_oscillator_with_loss.py
   :language: python
   :start-after: # [start oscillator]
   :end-before: # [end oscillator]

.. code-block:: text
   :class: output

   OscillatorModel(levels={0: 16}) 16 levels

Drive and loss keep the vacuum a coherent state whose mean photon number is
(A s / kappa)^2 (1 - e^(-kappa t / 2))^2, kappa = 1 / T1, and whose level
populations are a Poisson distribution of that mean. The simulated final
state's populations, from ``level_populations()``, are compared with both:

.. literalinclude:: ../../examples/34_driven_oscillator_with_loss.py
   :language: python
   :start-after: # [start drive with loss]
   :end-before: # [end drive with loss]

.. code-block:: text
   :class: output

   t = 1000 ns: <n> = 0.61927 (closed form 0.61927), populations Poisson within 1e-6
   t = 2000 ns: <n> = 1.59831 (closed form 1.59831), populations Poisson within 1e-6
   t = 4000 ns: <n> = 2.99058 (closed form 2.99058), populations Poisson within 1e-6

**Choosing the levels.** The levels are a cut-off you choose: the model's
``levels``, or ``levels`` of ``pulse.simulate``, which overrides the model.
Nothing warns when the highest level holds population. To check that a
cut-off is high enough, simulate again with more levels and compare what you
read, or read the population of the highest level: it should be small next
to the error you accept. Each level more costs more: the simulator evolves
the density matrix, which has (levels)^2 entries for one qudit, and the
product of every simulated qudit's levels, squared, for several. The same
drive, cut off at more and more levels:

.. literalinclude:: ../../examples/34_driven_oscillator_with_loss.py
   :language: python
   :start-after: # [start levels]
   :end-before: # [end levels]

.. code-block:: text
   :class: output

    6 levels ( 36 density-matrix entries): highest level holds 7.7e-02, <n> off by 5.1e-01
    8 levels ( 64 density-matrix entries): highest level holds 1.7e-02, <n> off by 9.1e-02
   12 levels (144 density-matrix entries): highest level holds 1.8e-04, <n> off by 7.2e-04
   16 levels (256 density-matrix entries): highest level holds 4.7e-07, <n> off by 1.5e-06
   20 levels (400 density-matrix entries): highest level holds 4.1e-10, <n> off by 1.1e-09

"Physical Model" in :doc:`../simulation/index` says which closed forms the
library's physics tests compare such a qudit with.

The transmon_surface17 CZs
--------------------------

The shipped quantum systems themselves are functions in ``pulse.systems``
(:ref:`shipped-quantum-systems`). What goes with ``transmon_surface17``:

.. autodata:: cudaq_pulse.quantum_systems.transmon.CZ_LAYERS
   :no-value:

.. autofunction:: cudaq_pulse.quantum_systems.transmon.transmon_surface17_flux_cz
