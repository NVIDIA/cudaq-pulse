..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Controller format /2 equivalence
================================

The export hook saves each program the Python writer emits as compact JSON,
sorted by key, with the SHA-256 of those bytes as the file name. A fixture
over 64 KiB is stored as gzip. A compressed fixture over 448 KiB uses a
directory of numbered gzip members. The decompressed members in order give
the same canonical bytes. Repeated exports of the same program share a
fixture. To refresh fixtures, run the relevant tests with the Python writer
and ``--export-v2-mode=record``.

.. code-block:: bash

   pytest -p tests.export_v2.plugin --export-v2-mode=record -m 'not gpu' tests
   pytest -p tests.export_v2.plugin --export-v2-mode=record --run-nightly tests/export_v2/test_generated.py
   python -m tests.export_v2.scripts record

Use ``--export-v2-mode=compare`` on a build with the native hook. That
compares the resulting dictionaries, including the types of their numbers,
and verifies the native canonical output against the Python fixture.

The seeded nightly test checks generated programs at several sample rates
against the same fixture catalog. The documentation and example script
runner discovers calls that request format /2 and runs each script in a
fresh process with the export hook installed.

The CI job replays failed tests with the Python writer and uploads their
output as ``export-v2-reference-*`` artifacts. Check that newly recorded
bytes came from the Python writer before adding the fixtures. Record mode
requires that writer, so a later native-only build can still compare
against the catalog.
