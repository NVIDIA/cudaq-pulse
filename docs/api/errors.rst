..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0


Errors
======

.. meta::
   :description: API reference for CUDA-Q Pulse errors: PulseError and its subclasses for compilation, controller limits, backends and unknown quantum systems.

Every error CUDA-Q Pulse raises on purpose derives from ``PulseError``, so
``except cudaq_pulse.PulseError`` catches them all. Each also has the
built-in base of its kind of error, so ``except ValueError`` or ``except
RuntimeError`` catches it as it would the built-in one: ``InvalidValueError``
is a ``ValueError``, ``NotFoundError`` and ``UnknownQuantumSystemError`` are
``KeyError``\ s, ``IndexOutOfRangeError`` is an ``IndexError``, and ``CompilationError`` and ``NoProcessQuantumSystemError`` are
``RuntimeError``\ s.

.. autoexception:: cudaq_pulse.PulseError
   :members: problems, location

An error that finds several problems at once, such as
``QuantumSystemDefinitionError`` or a kernel's
``CompilationError``,
lists each as a ``Problem`` in ``problems``:

.. autoclass:: cudaq_pulse.Problem

Tracebacks
----------

An error that is not a ``PulseError`` keeps its whole traceback, and so
does an ``InternalError``, a bug in cudaq-pulse, whose report needs it. A
``PulseError`` keeps your lines: when it leaves a public call (calling a
kernel, ``lower``, ``compile``, ``simulate`` and its result's
``gate_error``, ``leakage`` and ``pauli_error``, ``emulate``, ``load``,
``quantum_system``, ``export_to_controller``, ``export_to_emulator``), cudaq-pulse's own lines are left out of its
traceback, and so is the ``PulseError`` of cudaq-pulse that caused it when
its message begins or ends with that one's. A kernel's error still names
the kernel line under ``while tracing the kernel:``, and a last line says
how to see everything. For a kernel that reads a calibration its qudit does
not publish:

.. code-block:: text

   Traceback (most recent call last):
     File "my_first_program.py", line 14, in <module>
       print(my_first_kernel(system.qudits[0]))
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
   cudaq_pulse.CompilationError: qudit 0 (C0) publishes no pulse.gates.X calibration; it publishes none
   while tracing the kernel:
     File "my_first_program.py", line 10, in my_first_kernel
       drive(d0, d0.get_calibration(pulse.gates.X))
   (most of cudaq-pulse's own lines are left out; CUDAQ_PULSE_TRACEBACK=full shows them)

Other calls, such as ``bind`` and ``rebind``, raise from a line or two of
cudaq-pulse's code, which plain Python shows. pytest leaves cudaq-pulse's
lines out of a failing test's ``PulseError`` wherever it was raised;
IPython and Jupyter show those lines. IPython may leave out cudaq-pulse's
module-level lines of an error raised while ``cudaq_pulse`` is being
imported: it reads ``__tracebackhide__`` from a line's local names, which
at module level are the module's globals, and takes any value set there as
true.

The last line is a note on the error (``err.__notes__``), not part of its
message: ``str(err)`` is the message alone. pytest's ``match=`` also matches
an error's notes, so a pattern for the exact message should check
``str(excinfo.value)`` instead, or not end with ``$``.

Set the environment variable ``CUDAQ_PULSE_TRACEBACK`` to ``full`` to keep
every line and every chained error, as when reporting a bug:

.. code-block:: bash

   CUDAQ_PULSE_TRACEBACK=full python my_first_program.py

A debugger started after an error that left a public call, ``pdb.pm()``,
``pytest --pdb`` or ``%debug``, lands in your code; set
``CUDAQ_PULSE_TRACEBACK=full`` to reach the line that raised. After an
error from another call, such as ``bind`` or ``rebind``, it lands on
cudaq-pulse's line that raised. An error your own code raises, in a classical
function, a callback or a quantum system factory, keeps your lines. The
error's class shows by its public name, ``cudaq_pulse.CompilationError``,
and pickles by it.

Arguments and names
-------------------

.. autoexception:: cudaq_pulse.InvalidValueError

.. autoexception:: cudaq_pulse.InvalidTypeError

.. autoexception:: cudaq_pulse.NotFoundError

.. autoexception:: cudaq_pulse.IndexOutOfRangeError

.. autoexception:: cudaq_pulse.UnsupportedError

Compiling
---------

.. autoexception:: cudaq_pulse.CompilationError
   :members: code

.. autoexception:: cudaq_pulse.TimingError

.. autoexception:: cudaq_pulse.compiler.UnsupportedInterpreterError

.. _error-codes:

Error codes
~~~~~~~~~~~

Every ``CompilationError`` has a ``code``, an ``ErrorCode``, so a program
or a tool can act on the kind of error without reading the message. The
codes are stable: a code keeps its meaning, and a new kind of error gets a
new code. ``fix`` holds the part of the message that says what to write
instead (empty when the message gives none), ``did_you_mean`` the name to
write in place of a misspelled one, and ``location``, for an error raised
while the kernel is traced, a ``Problem`` with the kernel's ``file``,
``line`` and ``source`` (the text of that line), as ``path`` the name of
the function and, with ``did_you_mean``, as ``value`` the misspelled name.
The message is the same as without them. For a kernel ``k`` that
misspells an operation, and its qudit ``q``:

.. code-block:: python
   :class: fragment

   try:
       pulse.compile(k).lower(q)
   except pulse.CompilationError as error:
       if error.code == pulse.ErrorCode.UNKNOWN_NAME and error.did_you_mean:
           where = error.location
           fixed = where.source.replace(where.value, error.did_you_mean, 1)
           print(f"{where.file}:{where.line}: write {fixed!r}")

=========================== ============================================================
Code                        What it means
=========================== ============================================================
``unknown_name``            A name the kernel calls or reads that nothing in its scope
                            defines; ``did_you_mean`` names a close one.
``unknown_attribute``       An attribute the value does not have; ``did_you_mean``
                            names a close one.
``unassigned_name``         A name read before it is assigned on the path traced.
``wrong_argument``          An argument of the wrong kind, or the wrong number of them.
``unsupported_construct``   Python the kernel language does not trace, such as a
                            ``while`` loop or ``try``.
``runtime_value``           A value known only when the program runs, such as a
                            measurement result, used where tracing needs its value.
``symbolic_parameter``      A ``float`` parameter whose value compiling needs.
``invalid_duration``        A duration that is not a whole number of cycles, or that
                            mixes times with numbers of cycles.
``invalid_waveform``        A waveform that cannot be made.
``calibration``             A calibration that cannot play, or that the trace cannot
                            read.
``limit_exceeded``          A program larger than a limit of the compiler.
``kernel_raised``           An ``assert`` that failed, or a ``raise``, in the kernel.
``python_error``            Python code of the kernel that failed as it would outside
                            one; the message holds Python's error.
``control_system``          A program the control system cannot play as written.
``schedule_block``          A kernel called with its own ``schedule=`` that the program
                            cannot schedule on its own, such as under ``rcp``; ``fix``
                            says whether to compile with ``flatten_schedules=True``.
``timing``                  A missed deadline or length limit (``TimingError``).
``controller_limit``        A limit of the controller exceeded
                            (``ControllerLimitError``).
``other``                   Any other compilation error.
=========================== ============================================================

.. autoclass:: cudaq_pulse.ErrorCode
   :members:
   :undoc-members:

Running
-------

.. autoexception:: cudaq_pulse.ExecutionError

.. autoexception:: cudaq_pulse.InternalError

Quantum systems
---------------------------

.. autoexception:: cudaq_pulse.QuantumSystemDefinitionError

.. autoexception:: cudaq_pulse.NoQuantumSystemError

.. autoexception:: cudaq_pulse.NoProcessQuantumSystemError

.. autoexception:: cudaq_pulse.QuantumSystemMismatchError

.. autoexception:: cudaq_pulse.systems.UnknownQuantumSystemError

GPU simulation
--------------

``pulse.simulate(..., backend="gpu")`` raises one of the three subclasses of
``GpuRuntimeError`` (``cudaq_pulse.GpuRuntimeError``), an ``ExecutionError``,
when GPU simulation cannot run; see :ref:`gpu-errors`.

.. autoexception:: cudaq_pulse.runtime.GpuRuntimeError

.. autoexception:: cudaq_pulse.runtime.GpuSupportNotBuiltError

.. autoexception:: cudaq_pulse.runtime.GpuRuntimeLoadError

.. autoexception:: cudaq_pulse.runtime.GpuDeviceUnavailableError

Controller backends
-------------------

Compiling for a controller whose limits a program exceeds raises
``ControllerLimitError``; finding a backend raises a ``BackendError``. See
:doc:`controller`.

.. autoexception:: cudaq_pulse.controller.ControllerLimitError

.. autoexception:: cudaq_pulse.backends.BackendError

.. autoexception:: cudaq_pulse.backends.BackendNotFoundError

.. autoexception:: cudaq_pulse.backends.IncompatibleBackendError

Warnings
--------

.. autoexception:: cudaq_pulse.PulseWarning

.. autoexception:: cudaq_pulse.UpgradeNotice

.. autoexception:: cudaq_pulse.UnitWarning

See :ref:`unit warnings <unit-warnings>` for what ``unit_warnings=True`` checks.

Three more warnings come from compiling and simulating. Each is a
``PulseWarning`` and a ``RuntimeWarning``, of a class that is not part of the
public API, so filter them by ``PulseWarning`` and the start of their message:

A kernel compiled again for each value of a ``float`` argument
   ``pulse kernel k(): float argument 'width' is used in ... so the kernel is
   compiled again for every new value of 'width'.`` A ``float`` argument sets
   something the kernel needs while it is traced, such as a duration or a loop
   bound, so each new value compiles a new specialization. See
   :ref:`calling-and-compiling-kernels` for which parameters are specialized
   on.

A simulation step too coarse for the program
   ``simulate(dt_ns=...): ... so a step of ... ns takes ... steps per period of
   it.`` The ``dt_ns`` passed to ``simulate`` resolves the fastest frequency of
   the program with too few steps, so the result may be wrong; the message
   suggests a smaller step.

Some qudits of a coupled system simulated without their dressed frequencies
   ``simulate: qudit ... is so near resonance that, simulated without qudit
   ..., no frequencies give it the dressed frequency it has on the whole
   quantum system ...`` A simulation of some of the qudits cannot reproduce
   what their neighbours do to them; the message names the qudits to simulate
   too.

For example, to stop the first of these from being shown while keeping the
others::

   import warnings

   import cudaq_pulse as pulse

   warnings.filterwarnings(
       "ignore",
       message=r"pulse kernel .* is compiled again",
       category=pulse.PulseWarning,
   )

Use ``"error"`` instead of ``"ignore"`` to turn it into an exception.
