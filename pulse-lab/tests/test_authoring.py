# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import unittest

from pulselab.authoring import OPERATIONS, generate_routine


class RoutineNameTests(unittest.TestCase):
    def test_names_the_source_uses_are_reserved(self):
        operations = [{"kind": kind} for kind in OPERATIONS]
        source = ast.parse(generate_routine("python", "routine", operations)["text"])
        used = {node.id for node in ast.walk(source) if isinstance(node, ast.Name)}
        for name in used - {"amplitude", "detuning_hz", "float"}:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "reserved name"):
                    generate_routine("python", name, operations)
                with self.assertRaisesRegex(ValueError, "reserved name"):
                    generate_routine("python", "routine", [{"kind": "phase", "radians": name}])
