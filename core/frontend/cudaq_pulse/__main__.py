# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a script on a quantum system: ``python -m cudaq_pulse --quantum-system NAME script.py``.

Sets ``CUDAQ_PULSE_QUANTUM_SYSTEM`` for the script and runs it as ``__main__``. The
script's own arguments follow its path and are passed through unparsed. With
``-m MODULE`` in place of the path, the launcher runs a module instead, as ``python -m``
does: everything after the module name, dashes included, is the module's own arguments,
so the launcher's options (``--quantum-system``, ``--quiet``) come before ``-m``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import runpy
import sys

from . import __version__
from .quantum_systems._registry import ENV_VAR, available_quantum_systems, make_quantum_system


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cudaq_pulse",
        description="Run a Python script with a cudaq-pulse process quantum system.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"cudaq-pulse {__version__}",
    )
    parser.add_argument(
        "--quantum-system",
        required=True,
        help="registered quantum system name, e.g. NAME or NAME:ARG",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="do not print the quantum system banner"
    )
    parser.add_argument(
        "-m",
        dest="module",
        nargs=argparse.REMAINDER,
        metavar="MODULE",
        help="run a module instead of a script; the arguments after it are the module's",
    )
    parser.add_argument("script", nargs="?", help="path of the script")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments of the script")
    ns = parser.parse_args(argv)
    if ns.module == []:
        parser.error("argument -m: expected a module name")
    if ns.module is None and ns.script is None:
        parser.error("give either a script path or -m MODULE")
    try:
        make_quantum_system(ns.quantum_system)
    except LookupError as e:
        parser.error(Exception.__str__(e))
    except ValueError as e:
        parser.error(f"{e}\navailable quantum systems: {', '.join(available_quantum_systems())}")
    os.environ[ENV_VAR] = ns.quantum_system
    if ns.module is not None:
        # -m stops the launcher's parsing: the rest is the module's. ("-mNAME arg" leaves
        # the first argument in ``script``, so it is put back in front of the others.)
        module, *module_args = ns.module
        if ns.script is not None:
            module_args += [ns.script, *ns.args]
        if module.startswith("."):
            parser.error(f"relative module names are not supported: {module}")
        try:
            spec = importlib.util.find_spec(module)
        except ModuleNotFoundError as e:
            if e.name is not None and (module == e.name or module.startswith(f"{e.name}.")):
                spec = None
            else:
                raise
        if spec is None:
            parser.error(f"no module named {module}")
        if spec.submodule_search_locations is not None:
            if importlib.util.find_spec(f"{module}.__main__") is None:
                parser.error(f"{module!r} is a package and cannot be directly executed")
        argv_target = [module, *module_args]
    else:
        script = ns.script
        if script is None or not os.path.isfile(script):
            parser.error(f"cannot find the script {script}")
        argv_target = [script, *ns.args]
    if not ns.quiet:
        print(f"cudaq-pulse: quantum system {ns.quantum_system} ({ENV_VAR})", file=sys.stderr)
    sys.argv = argv_target
    if ns.module is not None:
        runpy.run_module(argv_target[0], run_name="__main__", alter_sys=True)
    else:
        runpy.run_path(argv_target[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
