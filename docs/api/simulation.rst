..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Simulation API
==============

.. meta::
   :description: API reference for pulse.simulate and its results: populations, density matrices, gate error, leakage, sweeps, measurements and GPU runtime options.

.. warning::

   Simulation is a research-preview interface with no stability or
   numerical-accuracy guarantee. See :doc:`../simulation/index` for the
   physical model and :doc:`../user_guide/gpu_execution` for unsupported
   features.

.. autofunction:: cudaq_pulse.simulate(program, /, *args, levels=None, initial_state=None, shots_count=None, seed=None, backend='cpu', t_end=None, dt_ns=None, integrator='rk4', dephasing='t2_star', handlers=None, readout='ideal', latency_branching=False, quantum_system=None, branches=BranchCoverage.ALL, iq=False)

.. autoclass:: cudaq_pulse.SimulationResult
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.SweepResult
   :members: shape, size, ndim, qudits, dims, density_matrix, level_populations, level_population, gate_error, leakage, pauli_error, records, true_records, returned, errors, counts, times_ns, acceptance, measurements, branches, postselect, code_state, iq, iq_trace

.. autoclass:: cudaq_pulse.BranchCoverage
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.runtime.simulate.Measurement
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.runtime.simulate.Branch
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.runtime.simulate.CallRecord
   :members:
   :undoc-members:

GPU runtime
-----------

The GPU runtime is loaded on first use; its errors are on :doc:`errors`.

.. autofunction:: cudaq_pulse.runtime.require_gpu_runtime

.. autoclass:: cudaq_pulse.runtime.GpuRuntime
   :members:
