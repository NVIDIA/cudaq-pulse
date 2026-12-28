# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a script on a quantum system: ``python -m cudaq_pulse --quantum-system NAME script.py``.

``NAME`` is a registered quantum system or the path of a system file, as
``QuantumSystem.load`` reads one.

Sets ``CUDAQ_PULSE_QUANTUM_SYSTEM`` for the script and runs it as ``__main__``. The
script's own arguments follow its path and are passed through unparsed. The path
may also be a zip file or a directory with a ``__main__.py``, as for ``python``. With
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
from ._errors import PulseError, _hide
from .quantum_systems._registry import (
    ENV_VAR,
    available_quantum_systems,
    current_quantum_system,
    make_quantum_system,
    names_system_file,
    system_directory_error,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# One example of each built-in name that takes an argument after a colon.
_ARGUMENT_EXAMPLES = {"transmon_lattice": "transmon_lattice:4", "atom_array": "atom_array:16"}


def _quantum_system_epilog() -> str:
    """The names ``--quantum-system`` takes, and one example per argument form.

    The names are read when the parser is built, so a quantum system a plugin
    registers is in the help too. An example is shown only for a name that is
    registered, so the help never names one that is not.
    """
    names = available_quantum_systems()
    examples = [example for name, example in _ARGUMENT_EXAMPLES.items() if name in names]
    epilog = "quantum systems:\n  " + "\n  ".join(names)
    if examples:
        epilog += "\n\na name that takes an argument takes it after a colon:\n" + "\n".join(
            f"  --quantum-system {example}" for example in examples
        )
    epilog += (
        "\n\na system file, as QuantumSystem.load reads one, is given by its path:\n"
        "  --quantum-system my_qpu.json"
    )
    return epilog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cudaq_pulse",
        description="Run a Python script with a cudaq-pulse process quantum system.",
        epilog=_quantum_system_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"cudaq-pulse {__version__}",
    )
    parser.add_argument(
        "--quantum-system",
        required=True,
        help="registered quantum system name, e.g. NAME or NAME:ARG, or the path of a system file",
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
    # argparse stops REMAINDER at an attached value (-mNAME). Keep the tail
    # out of its parser even then. After a script path, -m belongs to the script.
    args = sys.argv[1:] if argv is None else argv
    stop = next((i + 1 for i, arg in enumerate(args) if arg.startswith("-m")), len(args))
    ns = parser.parse_args(args[:stop])
    if ns.module is not None:
        ns.module.extend(args[stop:])
    else:
        ns.args.extend(args[stop:])
    if ns.module == []:
        parser.error("argument -m: expected a module name")
    if ns.module is None and ns.script is None:
        parser.error("give either a script path or -m MODULE")
    banner = ns.quantum_system
    dir_error = system_directory_error(ns.quantum_system)
    if dir_error is not None:
        parser.error(dir_error)
    if names_system_file(ns.quantum_system):
        # The whole path, so a process the script starts in another directory
        # finds the file. The system read here is the one the script gets.
        path = os.path.abspath(ns.quantum_system)
        os.environ[ENV_VAR] = path
        try:
            banner = f"{current_quantum_system().name} from {path}"
        except OSError as e:
            parser.error(f"cannot read the system file {path}: {e.strerror or e}")
        except (PulseError, ValueError) as e:
            parser.error(str(e))
    else:
        try:
            make_quantum_system(ns.quantum_system)
        except LookupError as e:
            parser.error(Exception.__str__(e))
        except ValueError as e:
            parser.error(
                f"{e}\navailable quantum systems: {', '.join(available_quantum_systems())}"
            )
        os.environ[ENV_VAR] = ns.quantum_system
    if ns.module is not None:
        module, *module_args = ns.module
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
        # A package runs its __main__ module; without one runpy can only raise.
        if spec.submodule_search_locations is not None and (
            importlib.util.find_spec(f"{module}.__main__") is None
        ):
            parser.error(f"{module!r} is a package and cannot be directly executed")
        argv_target = [module, *module_args]
    else:
        script = ns.script
        if script is None or not (os.path.isfile(script) or os.path.isdir(script)):
            parser.error(f"cannot find the script {script}")
        is_directory = os.path.isdir(script)
        if is_directory and not os.path.isfile(os.path.join(script, "__main__.py")):
            parser.error(f"the directory {script} has no __main__.py to run")
        argv_target = [script, *ns.args]
    if not ns.quiet:
        print(f"cudaq-pulse: quantum system {banner} ({ENV_VAR})", file=sys.stderr)
    sys.argv = argv_target
    if ns.module is not None:
        runpy.run_module(argv_target[0], run_name="__main__", alter_sys=True)
    else:
        # For a file, run_path leaves the working directory from python -m
        # first. Match python script.py, including its -P option. A directory
        # run_path puts first itself, so only the working directory is dropped.
        if not sys.flags.safe_path:
            if is_directory:
                del sys.path[0]
            else:
                sys.path[0] = os.path.dirname(os.path.realpath(argv_target[0]))
        # run_path puts a directory on sys.path as it is given, python in full, so that
        # the directory's modules still import after the script changes directory.
        path = argv_target[0]
        if is_directory:
            path = os.path.abspath(path)
        runpy.run_path(path, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
