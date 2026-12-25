..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0


Visualization API
=================

.. meta::
   :description: API reference for plotting pulse schedules with matplotlib: plot_schedule and the timeline of a compiled pulse kernel, from the viz extra.

Plotting needs matplotlib, from the ``[viz]`` extra:
``pip install "cudaq-pulse[viz]"``. ``ScheduledKernel.timeline(figsize=, title=)``
calls ``plot_schedule`` on a compiled module.

The scheduling guide draws a schedule with
:ref:`program.timeline() <schedule-timeline>`, and
:example:`16_visualization.py` plots a three-qubit schedule under two policies.

.. autofunction:: cudaq_pulse.viz.plot_schedule

.. autofunction:: cudaq_pulse.viz.save_schedule
