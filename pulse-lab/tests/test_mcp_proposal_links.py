# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from pulselab.agent import Proposals, atomic_json
from pulselab.client import Client
from pulselab.mcp import dispatch


class ProposalReviewLinkTest(unittest.TestCase):
    def test_recipe_review_is_scoped_to_workspace_and_experiment(self):
        client = Client("http://127.0.0.1:8765/", workspace="fixture & lab")
        proposal = {"id": "a" * 32, "path": "experiments/rabi sweep.lab.json", "recipe": {}}
        with patch.object(client, "call", return_value=proposal):
            reply = dispatch(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "pulse_lab_agent_status",
                        "arguments": {"id": proposal["id"]},
                    },
                },
                client,
            )
        result = json.loads(reply["result"]["content"][0]["text"])
        link = urlsplit(result["review_url"])
        self.assertEqual(parse_qs(link.query), {"workspace": ["fixture & lab"]})
        self.assertEqual(
            parse_qs(link.fragment.split("?", 1)[1]),
            {
                "proposal": [proposal["id"]],
                "recipe": ["experiments/rabi sweep.lab.json"],
            },
        )
        self.assertNotIn("review_url", proposal)

    def test_source_review_does_not_treat_the_source_as_a_recipe(self):
        client = Client("http://localhost:8765")
        url = client.proposal_review_url(
            {"id": "b" * 32, "path": "routines/main.py", "source_text": ""}
        )
        self.assertEqual(url, f"http://localhost:8765/#/run?proposal={'b' * 32}")

    def test_saved_proposals_list_exposes_summaries_newest_first(self):
        with TemporaryDirectory() as directory:
            proposals = Proposals(None, None, Path(directory))
            old = {
                "id": "a" * 32,
                "path": "routines/main.py",
                "summary": "Original",
                "state": "applied",
                "created_at": 1,
                "diff": "source diff",
            }
            new = {
                **old,
                "id": "b" * 32,
                "summary": "Pending",
                "state": "prepared",
                "created_at": 2,
            }
            for proposal in (old, new):
                atomic_json(Path(directory) / (proposal["id"] + ".json"), proposal)
            self.assertEqual(
                proposals.list(),
                [
                    {field: proposal[field] for field in ("id", "path", "state", "summary")}
                    for proposal in (new, old)
                ],
            )
