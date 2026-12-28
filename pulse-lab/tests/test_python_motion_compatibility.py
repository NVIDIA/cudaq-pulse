# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace

from pulselab.python_worker import recorded_motion_rows


class PythonMotionCompatibilityTests(unittest.TestCase):
    def test_legacy_route_replaces_the_corresponding_schedule_event(self):
        program = SimpleNamespace(
            _module=SimpleNamespace(),
            _concrete=lambda: SimpleNamespace(
                site_tree=lambda: (
                    [("move", 0)],
                    [("move", 4, 0, None, 0, 4200, (), None, [1], [1], [2])],
                )
            ),
        )
        move = {"operation": "move", "line": 0, "start_cycles": 0, "duration_cycles": 4200}
        drive = {"operation": "drive"}
        events = [move, drive]
        [(row, motion)] = recorded_motion_rows(program, 1, {}, events)
        self.assertEqual(events, [drive])
        self.assertEqual(motion["moves"], [{"carrier": 1, "from": 1, "to": 2}])
        self.assertEqual(row["duration_ns"], 4200)

        events = [dict(move, line=1), drive]
        original = events[:]
        self.assertEqual(recorded_motion_rows(program, 1, {}, events), ())
        self.assertEqual(events, original)

    def test_legacy_schedule_survives_a_missing_site_tree(self):
        program = SimpleNamespace(_module=SimpleNamespace())
        events = [{"operation": "move", "line": 0, "start_cycles": 0, "duration_cycles": 4200}]
        self.assertEqual(recorded_motion_rows(program, 1, {}, events), ())
        self.assertEqual(len(events), 1)
