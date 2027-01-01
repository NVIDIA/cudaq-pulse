# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bundled, simulator-only starting projects for the shipped Pulse QPU families."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .service import APP_DIR, ApiError
from .workspace import (
    PROJECT_FILE,
    TEXT_LIMIT,
    Workspace,
    WorkspaceError,
    atomic_write,
    content_revision,
    format_json,
    json_object,
    mapping,
    routine_dependencies,
    safe_path,
    string,
)

STARTER_ROOT = APP_DIR / "examples" / "starters"
MARKER = ".pulse-lab-starter"
SOURCE_EXAMPLES_MARKER = ".pulse-lab-starter-sources-v1"
PYTHON_EXAMPLES_MARKER = ".pulse-lab-starter-python-examples-v1"
DEVICE_PROFILES_MARKER = ".pulse-lab-starter-devices-v1"
DEVICE_MODELS_MARKER = ".pulse-lab-starter-devices-v2"
TRANSPORT_MARKER = ".pulse-lab-starter-transport-v1"
CONTROL_LAYOUT_MARKER = ".pulse-lab-starter-control-layout-v1"
STARTER_CONTROL_LAYOUT = "devices/starter.electronics.json"
DEVICE_PROFILE_FIELDS = ("system_file", "target_profile", "device_profile")

# Only migrate byte-for-byte originals from before the bundled device profiles.
LEGACY_RECIPE_REVISIONS = {
    "displacement-cancellation-python.lab.json": (
        "bf5cd19a2629b876f12159fb4072bec8e56960a0d8a5e40f4e29fafeb3f72ebc"
    ),
    "storage-displacement-python.lab.json": (
        "3b19f051e0ba6f47dcaa591e2ed29388efd066d4e2eb069dca166cb218019f04"
    ),
    "storage-displacement.lab.json": (
        "ad05d679c6b4b4558d38fe267959e3145e68bc374d9863b403f8854d13c2297c"
    ),
    "rydberg-rabi-python.lab.json": (
        "3f2932de5e058845d98db36f177163781089a52161ee17229a553ed827d95f5c"
    ),
    "rydberg-ramsey-python.lab.json": (
        "6fda73663f44229d64db9667038683babb737dd9920d3b85eb6173441c4f0b64"
    ),
    "rydberg-rabi.lab.json": "f908fb87961db7d2743a030c1c0265d8bd9e912cae6fe5e36309c0fc1aa61a44",
    "lattice-rabi-python.lab.json": (
        "eb0c56679b9bd2ea8593660bfc4772e3f453366ecc0ff1d70e0ccca587058924"
    ),
    "lattice-ramsey-python.lab.json": (
        "68ea0dbc34adfb0ba3b451ab049c13d360a537746dff748b535499875ed20265"
    ),
    "lattice-rabi.lab.json": "e877b106bf174ec5ab5cdc1dad6763e2e1d1b2bf4e565f64b41b36dae75def1b",
}

# Replace only the simulator examples shipped before the full device models.
PREVIOUS_DEVICE_RECIPE_REVISIONS = {
    "displacement-cancellation-python.lab.json": (
        "b6e5592b618ac3994951850ee5b5f03b1258b3a74b15f025ceda6021aae7f801"
    ),
    "storage-displacement-python.lab.json": (
        "d6c1497b841eb6764f322cc16fb733b8e9068deceb52fe7d10d0ad4a18b2729f"
    ),
    "storage-displacement.lab.json": (
        "071750d6707a216e65846ff759106b9ed03c7f8a56bf1a5db4bc1f376658236c"
    ),
    "rydberg-rabi-python.lab.json": (
        "10da9837b9b9226b23a132f004015fd505cdf7f8b208dfe529a546639fa54332"
    ),
    "rydberg-rabi.lab.json": "2d7a0cd853200783e8a4c111ada84433ad0659421d3c0b9c1133a61373e80ab5",
    "rydberg-ramsey-python.lab.json": (
        "fd1e21f5bbffc6beda9203a6c8d28a3e01090976d7afb4ef837b13edc5c55aea"
    ),
    "lattice-rabi-python.lab.json": (
        "29c6fa1ec9c59431cf227d05c732318d80ab9f6d0d0659b3032a4549982f3b47"
    ),
    "lattice-rabi.lab.json": "cafe6c22ed9061860cdfcfcfae157feca47bf27233389332f22dd748fb8b355d",
    "lattice-ramsey-python.lab.json": (
        "9e007f739919695d815fa3df38a4b27488ac6801e0d0b8e1c6b1cca9cf072272"
    ),
    "surface17-rabi.lab.json": "6a8ca795877edc1b3b0935ed5ce69404e95bfc8f38cd355c50823efcab4baee1",
}

# These exact, unannotated Python sources remain eligible for device upgrades.
UNANNOTATED_ROUTINE_REVISIONS = {
    "routines/displacement-cancellation.py": (
        "a74f31f3b7ef95680219d956fb6cb346e703a246cb18212308739ec023c71acd"
    ),
    "routines/storage-displacement.py": (
        "59603472008035c546f80902e5b7f9c530659235d96da5c62960772e454c0ec7"
    ),
    "routines/rydberg-rabi.py": (
        "002bf378df18aafe6c2f9803ad33a62f3d29c79d7f493ae4c7af68e5133ea214"
    ),
    "routines/rydberg-ramsey.py": (
        "abc60c34a8eab8d5e0c175e6241c2cceda3224dfa9096de8485b7c6040a6d3c1"
    ),
    "routines/transmon-drive.py": (
        "f629ca52f806dd0cbc5721ac5d7e77724976c6fff969c3aabff685ce6d0c1fad"
    ),
    "routines/transmon-ramsey.py": (
        "7162ee96c2f49c169d7c584c9201dcbb3519f780ec8e1edf99de714c2f22df06"
    ),
}


@dataclass(frozen=True)
class Starter:
    id: str
    name: str
    description: str
    experiment: str


STARTERS = (
    Starter(
        "transmons",
        "Transmons",
        "Inspect the Surface-17 chip and sweep one of its 17 transmons.",
        "Surface-17 D1 Rabi · Python",
    ),
    Starter(
        "neutral-atoms",
        "Neutral Atoms",
        "Inspect a 16-site atom chain and sweep a Rydberg transition on one site.",
        "Rydberg Rabi sweep · Python",
    ),
    Starter(
        "cat-qubits",
        "Cat Qubits",
        "Inspect a five-mode cat chain and sweep a drive on one storage mode.",
        "Storage-mode displacement · Python",
    ),
)

TOOLCHAIN_PATHS = ("python", "qec_python", "capi_library")


def read_toolchain(path: Path | None) -> dict:
    if path is None:
        return {}
    source = path.resolve(strict=True)
    with source.open(encoding="utf-8") as stream:
        text = stream.read(TEXT_LIMIT + 1)
    if len(text.encode("utf-8")) > TEXT_LIMIT:
        raise ApiError("The starter toolchain profile exceeds the text limit.", "too_large")
    config = json_object(text, "Starter toolchain profile")
    environment = dict(mapping(config.get("environment"), "Starter toolchain environment"))
    for field in TOOLCHAIN_PATHS:
        if field not in environment:
            continue
        value = string(environment[field], f"Starter environment {field}")
        if field not in ("python", "qec_python") or "/" in value or value.startswith("~"):
            executable = source.parent / Path(value).expanduser()
            # Virtual environments dispatch through their interpreter entry points.
            environment[field] = str(
                executable if field in ("python", "qec_python") else executable.resolve()
            )
    return environment


def _has_starter_marker(root: Path, identifier: str) -> bool:
    marker = root / MARKER
    if marker.is_symlink() or not marker.is_file():
        return False
    expected = (identifier + "\n").encode()
    with marker.open("rb") as stream:
        return stream.read(len(expected) + 1) == expected


def managed_starter(root: Path, parent: Path) -> str | None:
    if (
        root.parent == parent
        and not parent.is_symlink()
        and not root.is_symlink()
        and root.name in {starter.id for starter in STARTERS}
        and _has_starter_marker(root, root.name)
    ):
        return root.name
    return None


def _install_example(root: Path, bundle: Path, relative: str) -> bool:
    """Install an example file if absent and recognize exact files from a partial install."""
    try:
        destination = safe_path(root, relative)
        if destination.exists() and not destination.is_file():
            return False
        source = (bundle / relative).read_bytes()
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".starter-source-", dir=destination.parent) as scratch:
                staged = Path(scratch) / destination.name
                staged.write_bytes(source)
                try:
                    os.link(staged, destination)
                except FileExistsError:
                    pass
        if destination.is_symlink() or not destination.is_file():
            return False
        with destination.open("rb") as stream:
            return stream.read(len(source) + 1) == source
    except (WorkspaceError, FileExistsError, NotADirectoryError):
        return False


def _install_starter_sources(
    root: Path, bundle: Path, marker_name: str, source_folder: str
) -> None:
    """Add source examples once to a managed starter without replacing user files."""
    marker = root / marker_name
    if marker.exists() or marker.is_symlink():
        return
    installed = {}
    for recipe_path in sorted((bundle / "experiments").glob("*.lab.json")):
        recipe = json_object(recipe_path.read_text(encoding="utf-8"), "Bundled starter experiment")
        routine = recipe["routine"]
        if routine["kind"] != "python" or not routine["source"].startswith(f"{source_folder}/"):
            continue
        inputs = [routine["source"], *routine_dependencies(routine)]
        for relative in inputs:
            if relative not in installed:
                installed[relative] = _install_example(root, bundle, relative)
        if all(installed[relative] for relative in inputs):
            _install_example(root, bundle, recipe_path.relative_to(bundle).as_posix())
    try:
        marker.open("xb").close()
    except FileExistsError:
        pass


def _matches_example(root: Path, bundle: Path, relative: str) -> bool:
    source = safe_path(root, relative)
    if not source.is_file():
        return False
    with source.open("rb") as stream:
        raw = stream.read(TEXT_LIMIT + 1)
    if raw == (bundle / relative).read_bytes():
        return True
    previous = UNANNOTATED_ROUTINE_REVISIONS.get(relative)
    return previous is not None and content_revision(raw) == previous


def _install_starter_device_profiles(
    root: Path, bundle: Path, marker_name: str, revisions: dict[str, str]
) -> None:
    marker = root / marker_name
    if marker.exists() or marker.is_symlink():
        return
    installed = {}
    for recipe_path in sorted((bundle / "experiments").glob("*.lab.json")):
        revision = revisions.get(recipe_path.name)
        if revision is None:
            continue
        raw = recipe_path.read_bytes()
        routine = json_object(raw.decode("utf-8"), "Bundled starter experiment")["routine"]
        options = routine["options"]
        inputs = [options[field] for field in DEVICE_PROFILE_FIELDS if field in options]
        try:
            selected = safe_path(root, recipe_path.relative_to(bundle).as_posix())
            if not selected.is_file() or not _matches_example(root, bundle, routine["source"]):
                continue
            with selected.open("rb") as stream:
                previous = stream.read(TEXT_LIMIT + 1)
            if content_revision(previous) != revision:
                continue
            attached = json_object(previous.decode("utf-8"), "Previous starter experiment")[
                "routine"
            ]["options"]
            if any(
                not _matches_example(root, bundle, attached[field])
                for field in DEVICE_PROFILE_FIELDS
                if field in attached
            ):
                continue
        except (WorkspaceError, FileNotFoundError):
            continue
        for relative in inputs:
            if relative not in installed:
                installed[relative] = _install_example(root, bundle, relative)
        if all(installed[relative] for relative in inputs):
            atomic_write(selected, raw)
    try:
        marker.open("xb").close()
    except FileExistsError:
        pass


def _install_transport_example(root: Path, bundle: Path) -> None:
    marker = root / TRANSPORT_MARKER
    if root.name != "neutral-atoms" or marker.exists() or marker.is_symlink():
        return
    inputs = [
        "routines/rydberg-array-transport.pulse.json",
        "devices/rydberg-array16-transport-target.json",
    ]
    if all(_install_example(root, bundle, path) for path in inputs):
        _install_example(root, bundle, "experiments/rydberg-array-transport.lab.json")
    try:
        marker.open("xb").close()
    except FileExistsError:
        pass


def _install_starter_control_layout(root: Path, bundle: Path) -> None:
    marker = root / CONTROL_LAYOUT_MARKER
    if marker.exists() or marker.is_symlink():
        return
    _install_example(root, bundle, STARTER_CONTROL_LAYOUT)
    try:
        marker.open("xb").close()
    except FileExistsError:
        pass


def install_starter_updates(root: Path, parent: Path) -> None:
    if managed_starter(root, parent) is not None:
        bundle = STARTER_ROOT / root.name
        _install_starter_device_profiles(
            root, bundle, DEVICE_PROFILES_MARKER, LEGACY_RECIPE_REVISIONS
        )
        _install_starter_sources(root, bundle, SOURCE_EXAMPLES_MARKER, "routines")
        _install_starter_sources(root, bundle, PYTHON_EXAMPLES_MARKER, "examples")
        _install_starter_device_profiles(
            root, bundle, DEVICE_MODELS_MARKER, PREVIOUS_DEVICE_RECIPE_REVISIONS
        )
        _install_transport_example(root, bundle)
        _install_starter_control_layout(root, bundle)


def starter_workspace(parent: Path, starter: Starter, environment: dict) -> Path:
    parent.mkdir(exist_ok=True)
    if parent.is_symlink() or not parent.is_dir():
        raise ApiError("Starter projects need a local folder in the hub state.", "invalid_path")
    destination = parent / starter.id
    if destination.is_symlink():
        raise ApiError("A starter folder cannot be a symbolic link.", "invalid_path")
    if destination.exists():
        if not _has_starter_marker(destination, starter.id):
            raise ApiError("The starter path already contains a different project.", "conflict")
        install_starter_updates(destination, parent)
        return destination

    with TemporaryDirectory(prefix=".starter-", dir=parent) as scratch:
        prepared = Path(scratch) / "project"
        shutil.copytree(STARTER_ROOT / starter.id, prepared)
        profile = prepared / PROJECT_FILE
        config = json_object(profile.read_text(encoding="utf-8"), "Bundled starter profile")
        config["environment"] = {**config.get("environment", {}), **environment}
        if config.get("hardware_backends"):
            raise ApiError("Bundled starters must use simulation.")
        profile.write_text(format_json(config), encoding="utf-8")
        workspace = Workspace(prepared)
        plan = workspace.validate(config["default_recipe"])
        if plan["execution"]["mode"] != "simulator":
            raise ApiError("Bundled starters must use simulation.")
        (prepared / MARKER).write_text(starter.id + "\n", encoding="utf-8")
        (prepared / SOURCE_EXAMPLES_MARKER).touch()
        (prepared / PYTHON_EXAMPLES_MARKER).touch()
        (prepared / DEVICE_PROFILES_MARKER).touch()
        (prepared / DEVICE_MODELS_MARKER).touch()
        (prepared / CONTROL_LAYOUT_MARKER).touch()
        if starter.id == "neutral-atoms":
            (prepared / TRANSPORT_MARKER).touch()
        prepared.rename(destination)
    return destination
