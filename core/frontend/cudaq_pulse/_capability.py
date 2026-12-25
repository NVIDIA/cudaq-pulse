# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a controller can do (``Controller.supports``)."""

from __future__ import annotations

import enum

from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["Capability"]


class Capability(enum.StrEnum):
    """What a controller can do, for ``Controller.supports``.

    ``play`` a drive; ``readout`` a qudit; ``wait``, of any length: one
    fixed when the program compiles, one a call binds, and one computed
    while the QPU runs; ``sync`` lines; ``call`` a classical function and
    take its ``answer``; ``branch`` on an outcome or an answer;
    ``runtime_frequency``: set a tone's frequency from a value computed
    while the QPU runs; ``runtime_phase``: likewise for a tone's phase (a
    tone that the arms of a measured branch leave apart needs
    ``runtime_phase`` at a later drive, and ``runtime_frequency`` too where
    they leave its frequency apart: its phase then turns at an unknown
    frequency); ``forward_outcome`` of one of its readouts
    to another controller, which branches on it; ``loop``: run a rolled
    loop itself, holding its body once. A controller without ``loop`` plays
    a rolled loop unrolled, so each iteration counts against its
    ``max_pulses``. Unrolling does not change its waveform memory: a
    waveform is stored once per shape however often it plays, so only the
    pulse count goes up. ``loop_exit``: leave a counted loop before its
    last round, at a ``break`` on a value known only while the QPU runs; a
    controller without it needs ``loop_exit=`` on the compilation. A loop
    left this way needs no ``runtime_phase`` for a tone its rounds change:
    the controller's phase register carries each round's change, as it does
    in a loop that runs every round. The same loop compiled with
    ``loop_exit="run_out"`` does: after the place it is left, its rounds
    play in branches of a measured ``if``.
    """

    PLAY = "play"
    READOUT = "readout"
    WAIT = "wait"
    SYNC = "sync"
    CALL = "call"
    ANSWER = "answer"
    BRANCH = "branch"
    RUNTIME_FREQUENCY = "runtime_frequency"
    RUNTIME_PHASE = "runtime_phase"
    FORWARD_OUTCOME = "forward_outcome"
    LOOP = "loop"
    LOOP_EXIT = "loop_exit"
