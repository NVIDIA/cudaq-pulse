..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Calibration database API
========================

.. meta::
   :description: API reference for the calibration database: the Python names, system-file block and attributes that keep and run a device's gates as Pulse MLIR.

This page lists what reads, keeps and runs a device's gates as Pulse MLIR
definitions: the Python names, the system-file block, the attributes of
the functions a call runs, and the C++ step every host shares.
:doc:`../architecture/calibration_database` explains how they fit
together; :doc:`../user_guide/calibrations` shows the block and a shot.

In Python
---------

Each name is documented with its class or module:

- :attr:`cudaq_pulse.QuantumSystem.mlir_definitions`: the definitions of a
  quantum system, each Pulse MLIR text by its name, read-only; empty for a
  system whose file holds no block.
- :meth:`cudaq_pulse.QuantumSystem.load` and
  :meth:`cudaq_pulse.QuantumSystem.from_dict` read a system file with the
  block and check every definition, raising
  :class:`cudaq_pulse.QuantumSystemDefinitionError` with one
  :class:`cudaq_pulse.Problem` per definition refused, at
  ``calibrations.definitions.<name>``.
- :meth:`cudaq_pulse.QuantumSystem.as_dict` writes the block back, in a file
  of format ``cudaq-pulse.system/2``; :meth:`cudaq_pulse.QuantumSystem.replace`
  keeps the definitions, and checks them again when it changes the program
  clock.
- ``QuantumSystem.replace(mlir_definitions=...)`` gives the quantum system
  other definitions, each a kernel or its text (see below).
- :func:`cudaq_pulse.load` runs a definition where the module calls it by
  name and holds no function of that name; ``values=`` gives the values
  the module names in ``pulse.param_names``, and ``schedule=`` places the
  calls of a function that is not scheduled. A call it cannot run is a
  :class:`cudaq_pulse.CompilationError`.
- :meth:`cudaq_pulse.ScheduledKernel.rebind` gives a loaded program new
  numbers for its float values, nothing placed again, and new numbers for
  the values that set a length, scheduled again as a fresh load with them.

Building the definitions
------------------------

``qs.replace(mlir_definitions=definitions)`` is the quantum system *qs* with
*definitions*, all of them, by name: each a ``@pulse.kernel`` or its Pulse
MLIR text. Adding, replacing and removing one are operations on the
mapping ``qs.mlir_definitions`` reads, and ``as_dict()`` gives the system
file to save:

.. code-block:: python
   :class: fragment

   @pulse.kernel
   def x(amplitude: float, q: Qudit):
       drive(get_drive_line(q), square(40, amplitude))


   @pulse.kernel
   def mz(amplitude: float, q: Qudit):
       return readout(get_readout_line(q), square(64, amplitude))


   qs = qs.replace(mlir_definitions={**qs.mlir_definitions, "x": x, "mz": mz})
   qs = qs.replace(mlir_definitions={**qs.mlir_definitions, "x": x_longer})
   qs = qs.replace(
       mlir_definitions={n: t for n, t in qs.mlir_definitions.items() if n != "mz"}
   )
   with open("my_device.json", "w") as file:
       json.dump(qs.as_dict(), file, indent=1)

A kernel is lowered on the new quantum system to the text the system keeps
and ``mlir_definitions`` gives: its ``float`` parameters are the
definition's ``f64`` values and its ``Qudit`` parameters the qudits it acts
on, in order; it is scheduled as it compiles, and what it returns, nothing,
a measurement or a tuple of measurements, are the definition's results.
The function is named after the gate, and the module states the program
clock and the values' names (``pulse.param_names``). A kernel that is not a
definition is a problem at its path: a parameter that is neither ``float``
nor ``Qudit``, a float the kernel needs while it traces (a length, or a
Python ``if``), a return of anything but measurements, and what the check
below refuses of its text, such as a loop it keeps. Text is taken as it is:
a definition from another tool, or one no kernel writes.

Each definition is checked as :meth:`cudaq_pulse.QuantumSystem.load` checks
the block below, against the program clock: what reading the file would
refuse is refused here, with a :class:`cudaq_pulse.QuantumSystemDefinitionError`
that lists each problem at the path the file would give it. Given alone,
the keyword keeps the rest of the quantum system, its calibration and
registered name too, so the result equals the system
:meth:`cudaq_pulse.QuantumSystem.from_dict` reads from its ``as_dict()``.
An empty mapping gives a system without the block. Given with other
changes, the definitions are checked on the variant's program clock. Given
alone, the keyword refuses a quantum system at a drift age: it has the
definitions of the system it drifts from, so give them to that one and drift
it.

The system-file block
---------------------

.. list-table::
   :header-rows: 1

   * - key
     - value
   * - ``"format"`` of the file
     - ``"cudaq-pulse.system/2"``; a file that states
       ``cudaq-pulse.system/1``, or no format, and holds the block is
       refused at ``calibrations``
   * - ``"calibrations"`` ``"format"``
     - ``"cudaq-pulse.calibrations/1"``; a newer one is refused, asking for
       a newer cudaq-pulse
   * - ``"calibrations"`` ``"definitions"``
     - each definition's name (a letter or ``_``, then letters, digits,
       ``_``, ``$`` and ``.``) to its text: a string, or a list of its
       lines

Attributes
----------

The functions a call runs, and the copies the schedule passes make of
them, state these attributes:

.. list-table::
   :header-rows: 1

   * - attribute
     - on
     - what it states
   * - ``pulse.schedule_state``
     - a definition, a callee and a copy
     - that each of its operations states its start and its length;
       a definition states ``#pulse.schedule_state<timed>``, and a copy
       for lines with a delay ``#pulse.schedule_state<placed>``
   * - ``pulse.length_cycles``
     - a callee and a copy
     - its length, the end of its last operation, in program cycles
   * - ``pulse.scheduled_from``
     - a copy
     - the function it was made of, the first one where it was made of
       another copy
   * - ``pulse.lane_limits``
     - a copy under limits
     - ``array<i64: drives, readouts, switch penalty, feedback latency>``
   * - ``pulse.line_grids``
     - a copy for grids
     - the grid of each line argument, in program cycles
   * - ``pulse.line_spreads``
     - a copy under limits on controllers whose starts are not known
       exactly
     - how far apart the starts of the controllers of each two of its
       line arguments may be, each line with itself and with each later
       one, in program cycles
   * - ``pulse.line_delays``
     - a copy for lines with a delay
     - the delay of the line of each line and tone argument (a tone's:
       the line it was fetched with), in program cycles
   * - ``pulse.param_names``
     - the module ``pulse.load`` reads
     - the name of each value argument of the entry, in order

What each name of a callee and a copy says is in
:doc:`../architecture/calibration_database`.

In C++
------

The header ``cudaq-pulse/Transforms/Definitions.h`` declares the step from
a definition to the function a call runs; a host links the object library
``CudaqPulseDefinitions`` (``$<TARGET_OBJECTS:CudaqPulseDefinitions>``)
with ``CudaqPulsePulse``. The header and the library are not installed: a
host builds them in the source tree.

.. code-block:: cpp

   namespace pulse {

   struct QuditLines {
     bool drive = true;
     bool readout = true;
   };

   mlir::FailureOr<mlir::func::FuncOp>
   makeCallee(mlir::func::FuncOp definition, llvm::StringRef name,
              llvm::ArrayRef<QuditLines> lines, mlir::ModuleOp module);

   mlir::FailureOr<mlir::func::FuncOp>
   makeCallee(mlir::func::FuncOp definition, llvm::StringRef name,
              llvm::ArrayRef<QuditLines> lines, mlir::SymbolTable &symbols);

   std::unique_ptr<mlir::Pass> createPulseMakeCalleesPass();

   } // namespace pulse

``QuditLines``
   The lines a qudit has on its controller.

``makeCallee(definition, name, lines, module)``
   The function a ``pulse.call`` runs for *definition*, put at the end of
   *module* once and named ``<name>.<digest>``: a function of that name
   that is the same function is returned instead. *lines* gives, for each
   qudit argument of the definition in order, the lines its controller
   has; empty, each qudit has both. A definition it does not take is
   refused with an error at the definition; it is left as it is either
   way. The header states what a definition may hold and the order of the
   function's arguments and results.

``makeCallee(definition, name, lines, symbols)``
   The same, into the module of the symbol table *symbols*, which the
   function is added to. A host that makes many callees in one module
   builds the table once and passes it to each call.

``createPulseMakeCalleesPass()``
   The pass ``pulse-make-callees`` (:doc:`../architecture/mlir_passes`).

On a call, ``pulse::CallOp`` (the Pulse dialect's ``pulse.call``) gives:

``getCalledFunction()``
   The function the call runs: the function its callee names, a
   definition's or a copy the schedule passes made of one. Null where the
   module has none of that name.

``getDefinition()``
   The function the one the call runs was made of: the function a copy
   names in ``pulse.scheduled_from``, or the called function itself where
   it is no copy. Null where the module has neither.
