..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

..
   The one table of what the cat-qubit target can do today. The target
   page, the page of its shipped system, the status page and the
   storage-mode tutorial include it, so it is kept current in this one
   place.

.. list-table:: The cat-qubit target: built today and planned
   :header-rows: 1
   :widths: 40 14 46

   * - Part
     - Today
     - Where it is, or what it needs
   * - A linear mode of many levels: the storage, the buffer
     - Built
     - ``OscillatorModel``: a qudit that gives no ``anharmonicity_hz`` is a
       linear mode with as many levels as the model gives it. Its drive,
       its single-photon loss, its dispersive shift by a transmon, its
       photon-number parity read through an ancilla and its vacuum Rabi
       oscillation are checked against closed forms
       (``tests/physics/test_oscillator.py``).
   * - The photon-number parity, read through a transmon ancilla
     - Built
     - A ``residual_zz`` entry between the storage and the ancilla;
       :example:`cat/photon_number_parity.py`.
   * - ``X`` as a phase change of the storage tone by pi
     - Built, without stabilization
     - ``shift_phase(get_drive_line(storage).tone, math.pi)`` turns every
       later pulse; on a stabilized cat it needs the rows below.
   * - The nonlinear element: a coupling given by an operator,
       ``Coupling((s, b), g2_hz, operator=lambda a, b: a @ a @ b.conj().T)``
     - Built
     - The operator built at each simulated truncation, its Hermitian
       conjugate added; checked against a Lindblad reference in numpy, and
       against two-photon loss where the buffer is fast
       (``tests/physics/test_coupling_operator.py``).
   * - A program on the storage, the buffer and the ancilla compiled for a
       control system: scheduled, checked against its controllers' limits
       and handed to a backend
     - Built
     - The lines of the three qudits, each on the controller that declares
       it; a program past a limit is a ``ControllerLimitError`` naming the
       line. A backend reads the program through
       ``export_to_controller()``; a program that holds a coupling line,
       through the typed walk of the scheduled program, which has no
       public entry point yet.
   * - The pump as a coupling line with a tone of its own, whose phase turns
       the cat
     - Built
     - ``Coupling((s, b), 0.0, operator=..., control=...)`` and
       ``get_coupling_line(s, b)``; ``drive(p, w, tone=p.tone)`` drives it
       at the frequency the operator turns at, and a phase or frequency
       change of the storage's or the buffer's tone is followed on it. It
       compiles, is scheduled and is checked against its controller's
       limits, and ``pulse.simulate`` takes it in the rotating-wave form.
   * - A density matrix where it fits, trajectories beyond, each result with
       its statistical error
     - Built
     - ``CatModel(..., dense_up_to=512)``: a register of at most that many
       levels in all is a density matrix. With the buffer modeled, a larger
       one is simulated by trajectories, state vectors with quantum jumps,
       one per shot; every mean states its error, a bound that holds for
       any distribution of the trajectories' values (see the simulation
       page), programs with a coupling line included
       (``tests/runtime/test_pumped_operator_couplings.py``). With
       ``buffer="eliminated"`` a larger register is refused.
   * - ``expectation(q, operator)`` in a kernel, and
       ``result.code_state(qudit)``
     - Built, outside loops and ifs
     - A kernel statement read only by simulation, with the density matrix
       or trajectories, each mean with its error (see the simulation
       page); in a loop or an arm of an ``if`` it is refused by name, and
       ``result.code_state(storage)`` gives a cat in its code states
       ``|+alpha>`` and ``|-alpha>`` under ``CatModel``.
   * - Idle stretches filled with a hold of each cat
       (``compiled.replace_idle``)
     - Built
     - ``quantum_systems.cat.pump_fill(system)``: a fill that drives the
       pump and the buffer's line in each idle window of a storage whose
       buffer and coupling line idle over it
       (:doc:`/targets/cat_qubits/cat_chain`).
   * - ``CatModel`` and the shipped system ``cat_chain:N``
     - Built
     - ``CatModel(cats={storage: buffer}, photons=...)`` makes each
       storage-buffer coupling the two-photon exchange and builds the code
       states; ``buffer="eliminated"`` simulates the storages alone, with
       the two-photon loss the buffer makes, as a density matrix of at most
       ``dense_up_to`` levels on the CPU, without measurements. A system file holds it (``"kind": "cat"``).
       ``cat_chain:N`` is N cats and N - 1 parity ancillas
       (:doc:`/targets/cat_qubits/cat_chain`); its hold is a kernel with its values passed
       in (:example:`cat/stabilized_cat.py`).
   * - The bias-preserving CNOT
     - Planned
     - Two operator couplings and a phase ramp on the pump's tone.
   * - A shipped system of a published device, and the Toffoli gate
     - Planned
     - Its parameters read from the publication.
