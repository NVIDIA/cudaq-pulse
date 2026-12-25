..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Simulation Dialects
===================

.. meta::
   :description: The qop and cudm MLIR dialects: how a scheduled pulse program is lowered to cuDensityMat calls for simulation on an NVIDIA GPU, level by level.

The ``qop`` and ``cudm`` dialects are the simulation lowering: a scheduled
program in the ``pulse`` dialect is lowered through ``qop`` to ``cudm`` and
then to LLVM calls into the cuDensityMat runtime when it is simulated on a
GPU. A program that goes to control electronics never takes these forms; it
stays in the ``pulse`` and ``classical`` dialects, which
:doc:`dialects` describes. The ``simulation`` dialect holds the statements
of a pulse program that only a simulation answers. "The simulation
lowering, level by level" in :doc:`../simulation/index` shows a kernel at
each level.

.. toctree::
   :maxdepth: 1

   dialects/simulation
   dialects/qop
   dialects/cudm

The lowering
------------

=================  ======================  ========================================
pass               takes                   writes
=================  ======================  ========================================
``pulse-to-qop``   a scheduled ``pulse``   one ``qop.lindblad`` and its ``qop.evolve``
                   module
``qop-to-cudm``    ``qop``                 the ``cudm`` calls that build the
                                           operator and evolve the state
``cudm-to-llvm``   ``cudm``                LLVM calls into the CUDA-Q Pulse
                                           cuDensityMat runtime
=================  ======================  ========================================

The simulation window and integrator are module attributes that
``pulse-to-qop`` writes and ``qop-to-cudm`` reads: ``qop.t_start`` and
``qop.t_end`` in ns, ``qop.step_count`` and ``qop.integrator`` (``rk4`` unless
the module gives another), and ``qop.mode_extents``, the levels of each
simulated mode.

Simulation
----------

``simulation.expectation`` is the kernel statement ``expectation(q,
operator)``: the point of the program where a simulation takes the
expectation value of an operator on one qudit or several. It takes the
qudits' lines and gives each back at the time it came in, so it takes no
time and no line waits for it. A context loads the dialect only for a
program that holds such a statement. The schedule passes place it and
``pulse.simulate`` answers it; the exports to controllers take the program
as if it were not there, and the GPU lowering refuses it for now
(:doc:`../simulation/index`).

.. code-block:: mlir

   %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
   %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
   %n = arith.constant 40 : i64
   %a = arith.constant 0.1 : f64
   %z = arith.constant 0.0 : f64
   %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
   %d1, %t1 = pulse.drive %d0, %w, %t0
       : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
   %d2 = simulation.expectation %d1 {number = 0 : i64, operator_name = "number__0"}
       : !pulse.drive_line -> !pulse.drive_line

QOp
---

Backend-agnostic quantum operator algebra. ``pulse-to-qop`` builds one
``qop.lindblad`` per program: a Hamiltonian of ``qop.make_sum`` terms, each a
``qop.make_product`` of ``qop.spin`` or ``qop.matrix_leaf`` operators with a
``qop.const_scalar`` or, for a drive envelope, a ``qop.callback_scalar``
coefficient, and the collapse operators of the quantum system's T1 and T2.
A ``qop.evolve`` of the Lindbladian ends the program: the operator ops are
pure, and it is the op that writes the state, so standard passes such as
``cse``, ``canonicalize`` and ``inline`` keep everything it uses.

A qubit driven at a constant rate, with a loss:

.. code-block:: mlir

   module attributes {qop.mode_extents = array<i64: 2>, qop.t_start = 0.0 : f64,
                      qop.t_end = 20.0 : f64, qop.step_count = 20 : i64} {
     func.func @main() {
       %c0 = arith.constant 0 : i64
       %x = qop.spin(%c0) {kind = #qop<handler_kind spin_x>} : !qop.handler
       %lower = qop.spin(%c0) {kind = #qop<handler_kind spin_lowering>} : !qop.handler
       %rate = qop.const_scalar {real = 0.3 : f64, imag = 0.0 : f64} : !qop.scalar
       %decay = qop.const_scalar {real = 0.01 : f64, imag = 0.0 : f64} : !qop.scalar
       %drive = qop.make_product(%rate, %x) : !qop.product
       %H = qop.make_sum(%drive) : !qop.op
       %loss = qop.make_product(%decay, %lower) : !qop.product
       %collapse = qop.make_sum(%loss) : !qop.op
       %L = qop.lindblad(%H, %collapse) : !qop.super_op
       qop.evolve %L : !qop.super_op
       return
     }
   }

The types are the levels of an operator: ``!qop.handler`` (a leaf),
``!qop.scalar`` (a coefficient), ``!qop.product``, ``!qop.op`` (a sum of
products) and ``!qop.super_op``.

- Leaves: ``qop.spin``, ``qop.matrix_leaf``, and the bosonic and fermionic
  ``qop.boson`` and ``qop.fermion``.
- Coefficients: ``qop.const_scalar``, ``qop.callback_scalar``.
- Operators: ``qop.make_product``, ``qop.make_sum``, and ``qop.add``,
  ``qop.scale``, ``qop.dagger``, ``qop.commutator``, ``qop.anticommutator``.
- Super-operators and evolution: ``qop.lindblad``, ``qop.evolve``, and
  ``qop.super_left``, ``qop.super_right``, ``qop.super_both``,
  ``qop.super_add``.
- Queries: ``qop.to_matrix``, ``qop.degrees``.

``pulse-to-qop`` writes the leaves it needs, the coefficients,
``qop.make_product``, ``qop.make_sum``, ``qop.lindblad`` and ``qop.evolve``.
The bosonic, fermionic, commutator and super-operator ops and the queries
are planned surface for later backends; nothing produces or lowers them
yet.

CuDensityMat
------------

The cuDensityMat API as IR. ``qop-to-cudm`` turns the Lindbladian into a
handle, states, elementary operators, operator terms and a composite
operator, then a ``cudm.evolve`` with the chosen integrator. The constant
Hamiltonian terms and the dissipators that act on few levels become a few
dense operators, as CUDA-Q builds them: where a group of modes is small
enough, one superoperator on its ket and bra sides; otherwise one operator
per group of modes on each side, which also takes the dissipators'
anticommutators. Time-dependent terms of the same operator become one term
whose envelope callback sums theirs: the pulses played on one qudit make
one term per quadrature, however many there are. On a mode of four or more
levels, an operator with a single nonzero diagonal (a lowering, raising or
number operator, or a sum of diagonal terms) is stored multi-diagonal, by
that diagonal. The pass option ``max-fused-dimension`` (16) bounds the size
of a group; ``operators=banded`` stores operators by their diagonals
without fusing them, and ``operators=dense`` makes every product its own
term of dense operators. ``cudm-to-llvm`` lowers each op to a call into the
CUDA-Q Pulse cuDensityMat runtime (``cudm_init``, ``cudm_evolve`` and so
on), which the JIT links when a program is simulated on the GPU.

The QOp program above becomes, under ``qop-to-cudm``, a handle and two
mixed states (it has a loss), one fused 4 x 4 superoperator on the qubit's
ket and bra sides, and a ``cudm.evolve`` of 20 ``rk4`` steps; the entry of
``cudm.evolve`` holds a program of the same shape. Each value is a handle
of an object the runtime holds: each ``create_*`` op makes one on the
library context and its ``destroy_*`` op releases it.

- Context and memory: ``cudm.init_handle``, ``cudm.destroy_handle``,
  ``cudm.create_workspace``, ``cudm.destroy_workspace``.
- States: ``cudm.create_state``, ``cudm.destroy_state``.
- Operators: ``cudm.create_elementary_op``, ``cudm.destroy_elementary_op``,
  ``cudm.create_op_term``, ``cudm.append_elementary_product``,
  ``cudm.destroy_op_term``, ``cudm.create_operator``,
  ``cudm.operator_append_term``, ``cudm.destroy_operator``.
- Actions: ``cudm.operator_prepare_action``,
  ``cudm.operator_compute_action``.
- Expectations, reserved for observables: ``cudm.create_expectation``,
  ``cudm.expectation_compute``, ``cudm.destroy_expectation``.
- Solvers: ``cudm.evolve``, and the reserved ``cudm.apply_decoherence`` and
  ``cudm.sse_evolve``, which nothing lowers yet.
