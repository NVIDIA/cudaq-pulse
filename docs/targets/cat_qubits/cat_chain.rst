..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The cat_chain Quantum System
============================

``cat_chain`` is the quantum system the cat-qubit target will ship: a line
of cat qubits, each a storage mode and its buffer, with an ancilla between
neighbours. It is planned, so this page has no numbers yet. When the
system is added, this page will show its layout, its modes and their
truncations, its rates, its gates and its couplings, each read from the
system itself, as :doc:`../transmons/transmon_surface17` does for the
transmon target.

Until it ships, a program on the target runs on a quantum system built in
Python: "A program for a controller" on :doc:`target` builds one cat
qubit, its buffer and its ancilla, and compiles a program on them for a
control system.

What the target can do today, and what the shipped system waits for:

.. include:: status.inc

:doc:`target` describes the device, its gates and its errors.
