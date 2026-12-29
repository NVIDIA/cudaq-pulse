# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from pulselab.codex_chat import Chat, CodexError

RECIPE_PATH = "experiments/rabi.lab.json"
SOURCE_PATH = "routines/drive.py"
RECIPE = {
    "name": "Drive",
    "target": "transmon",
    "backend": "simulator",
    "routine": {"kind": "python", "source": SOURCE_PATH},
    "axes": [{"name": "amplitude"}],
}


class Lab:
    def __init__(self, root):
        self.drafts = []
        self.calls = []
        self.lock = threading.RLock()
        self.workspace = SimpleNamespace(root=root)
        self.recipe = copy.deepcopy(RECIPE)

    def call(self, method, params):
        self.calls.append((method, self.lock._is_owned()))
        if method == "read_recipe":
            return {"recipe": copy.deepcopy(self.recipe), "revision": "original"}
        if method == "read_file":
            return {
                "text": (self.workspace.root / params["path"]).read_text(encoding="utf-8"),
                "revision": "original",
            }
        if method == "get_run":
            return {
                "id": "run",
                "status": "succeeded",
                "environment": {"secret_key": "should not leave the host"},
            }
        if method == "get_point":
            return {"index": params["index"], "metrics": {"population": 0.5}}
        if method in {"agent_prepare", "agent_prepare_source"}:
            self.drafts.append(params)
            return {"id": "prepared", "summary": "Adjusted amplitude"}
        raise AssertionError(f"Unexpected operation {method}")


class Provider:
    account = {"type": "chatgpt", "email": "private@example.test"}
    mcp_status = {
        "data": [{"name": "other", "runtimeStatus": "disabled", "tools": {}}],
        "nextCursor": None,
    }

    def __init__(self, executable, on_event, on_request):
        self.directory = SimpleNamespace(name="/scratch")
        self.event = on_event
        self.tool = on_request
        self.requests = []
        self.responses = []
        self.notifications = []

    def request(self, method, params):
        self.requests.append((method, params))
        if method == "initialize":
            return {}
        if method == "account/read":
            return {"account": self.account}
        if method == "account/login/start":
            return {
                "type": "chatgpt",
                "loginId": "login",
                "authUrl": "https://auth.openai.com/oauth/authorize",
            }
        if method == "config/read":
            return {"config": {"mcp_servers": {"other": {}}}}
        if method == "thread/start":
            return {"thread": {"id": "thread"}, "modelProvider": "openai"}
        if method == "mcpServerStatus/list":
            return self.mcp_status
        if method == "turn/start":
            return {"turn": {"id": "turn"}}
        raise AssertionError(f"Unexpected provider request {method}")

    def send(self, message):
        self.notifications.append(message)

    def reply(self, id, result):
        self.responses.append((id, result))

    def close(self):
        pass


class CodexChatTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for path, text in (
            (RECIPE_PATH, json.dumps(RECIPE)),
            (SOURCE_PATH, "pulse source"),
            ("routines/private.py", "private source"),
            ("pulse-lab.json", "private configuration"),
        ):
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
        self.lab = Lab(self.root)
        self.addCleanup(patch.stopall)
        patch("pulselab.codex_chat.AppServer", Provider).start()

    def tool_call(self, chat, tool, arguments, *, turn="turn"):
        request = {"threadId": "thread", "tool": "pulse_lab_" + tool, "arguments": arguments}
        if turn is not None:
            request["turnId"] = turn
        chat.tool_call(len(chat.server.responses) + 1, "item/tool/call", request)

    def test_managed_account_uses_provider_sign_in_and_redacts_identity(self):
        with patch.object(Provider, "account", {"type": "apiKey"}):
            chat = Chat(self.lab, "codex", RECIPE_PATH, None, None)
        self.assertEqual(chat.snapshot()["phase"], "sign_in")
        chat.sign_in()
        self.assertEqual(chat.snapshot()["sign_in_url"], "https://auth.openai.com/oauth/authorize")
        self.assertIn(("account/login/start", {"type": "chatgpt"}), chat.server.requests)
        chat.event("account/login/completed", {"success": True})
        self.assertEqual(chat.snapshot()["phase"], "ready")
        self.assertIsNone(chat.snapshot()["sign_in_url"])
        chat.send_message("Inspect the experiment.")
        self.assertNotIn("private@example.test", json.dumps(chat.snapshot()))

    def test_provider_isolation_is_checked_before_sending_a_prompt(self):
        chat = Chat(self.lab, "codex", RECIPE_PATH, None, None)
        chat.server.mcp_status = {
            "data": [{"name": "other", "runtimeStatus": "starting", "tools": {}}]
        }
        with self.assertRaisesRegex(CodexError, "could not isolate"):
            chat.send_message("Inspect the experiment.")
        self.assertNotIn("turn/start", [method for method, _ in chat.server.requests])
        self.assertFalse(chat.snapshot()["busy"])

    def test_reopening_after_account_change_requires_a_new_chat(self):
        chat = Chat(self.lab, "codex", RECIPE_PATH, None, None)
        chat.send_message("Inspect the experiment.")
        chat.event(
            "turn/completed", {"threadId": "thread", "turn": {"id": "turn", "status": "completed"}}
        )
        chat.server.account = {"type": "chatgpt", "email": "another@example.test"}
        with self.assertRaisesRegex(CodexError, "account changed"):
            chat.send_message("Continue.")
        self.assertEqual(chat.snapshot()["phase"], "disconnected")
        self.assertEqual([method for method, _ in chat.server.requests].count("turn/start"), 1)

    def test_tools_are_scoped_and_draft_creation_needs_a_human(self):
        chat = Chat(self.lab, "codex", RECIPE_PATH, "run", 0)
        chat.send_message("Set a new sweep range.")

        tools = next(params for method, params in chat.server.requests if method == "thread/start")
        self.assertEqual(tools["modelProvider"], "openai")
        self.assertEqual(tools["sandbox"], "read-only")
        self.assertTrue(tools["ephemeral"])
        self.assertEqual(tools["config"], {"mcp_servers": {"other": {"enabled": False}}})
        names = {tool["name"] for tool in tools["dynamicTools"]}
        self.assertNotIn("pulse_lab_submit", names)
        self.assertNotIn("pulse_lab_agent_apply", names)
        self.assertNotIn("pulse_lab_list_files", names)

        def call(id, tool, arguments):
            chat.tool_call(
                id,
                "item/tool/call",
                {
                    "threadId": "thread",
                    "turnId": "turn",
                    "tool": "pulse_lab_" + tool,
                    "arguments": arguments,
                },
            )

        call(1, "read_file", {"path": "pulse-lab.json"})
        self.assertFalse(chat.server.responses[-1][1]["success"])
        call(2, "get_run", {"id": "someone-elses-run"})
        self.assertFalse(chat.server.responses[-1][1]["success"])
        call(3, "get_run", {"id": "run"})
        self.assertTrue(chat.server.responses[-1][1]["success"])
        self.assertNotIn("secret_key", json.dumps(chat.server.responses[-1]))
        call(
            4,
            "agent_prepare",
            {
                "path": RECIPE_PATH,
                "revision": "original",
                "recipe": {**RECIPE, "backend": "hardware:bench"},
            },
        )
        self.assertFalse(chat.server.responses[-1][1]["success"])
        call(
            45,
            "agent_prepare",
            {"path": RECIPE_PATH, "revision": "original", "recipe": {**RECIPE, "extra": None}},
        )
        self.assertFalse(chat.server.responses[-1][1]["success"])

        arguments = {
            "path": RECIPE_PATH,
            "revision": "original",
            "recipe": {**RECIPE, "axes": [{"name": "amplitude", "count": 5}]},
        }
        call(5, "agent_prepare", arguments)
        self.assertIsNotNone(chat.snapshot()["draft"])
        self.assertEqual(self.lab.drafts, [])
        chat.decide_draft(False)
        self.assertEqual(self.lab.drafts, [])
        call(6, "agent_prepare", arguments)
        chat.decide_draft(True)
        self.assertEqual(self.lab.drafts, [arguments])
        self.assertEqual(
            chat.snapshot()["proposals"], [{"id": "prepared", "summary": "Adjusted amplitude"}]
        )
        chat.event(
            "item/agentMessage/delta",
            {
                "threadId": "thread",
                "turnId": "turn",
                "itemId": "response",
                "delta": "Draft is ready.",
            },
        )
        chat.event(
            "turn/completed", {"threadId": "thread", "turn": {"id": "turn", "status": "completed"}}
        )
        self.assertFalse(chat.snapshot()["busy"])
        self.assertEqual(chat.snapshot()["messages"][-1]["text"], "Draft is ready.")
        with self.assertRaises(CodexError):
            chat.decide_draft(True)

    def test_pins_kind_and_path_while_allowing_edits_and_all_linked_run_points(self):
        chat = Chat(self.lab, "codex", RECIPE_PATH, "run", 0)
        chat.send_message("Inspect the source and measurements.")

        (self.root / SOURCE_PATH).write_text("edited pulse source", encoding="utf-8")
        self.tool_call(chat, "read_file", {"path": SOURCE_PATH})
        _, response = chat.server.responses[-1]
        self.assertTrue(response["success"])
        self.assertIn("edited pulse source", response["contentItems"][0]["text"])

        for kind, path in (("python", "routines/private.py"), ("mlir", SOURCE_PATH)):
            with self.subTest(kind=kind, path=path):
                self.lab.recipe["routine"] = {"kind": kind, "source": path}
                for tool, arguments in (
                    ("read_file", {"path": path}),
                    ("read_recipe", {"path": RECIPE_PATH}),
                ):
                    self.tool_call(chat, tool, arguments)
                    _, response = chat.server.responses[-1]
                    self.assertFalse(response["success"])
                    self.assertIn("Reconnect", response["contentItems"][0]["text"])
        self.tool_call(chat, "get_point", {"id": "run", "index": 4})
        _, response = chat.server.responses[-1]
        self.assertTrue(response["success"])
        self.assertEqual(json.loads(response["contentItems"][0]["text"])["index"], 4)
        self.assertTrue(all(locked for _, locked in self.lab.calls))

    def test_configuration_identity_is_protected_as_recipe_or_source(self):
        config = self.root / "pulse-lab.json"
        hardlink = self.root / "routines" / "linked.py"
        recipe_alias = self.root / "experiments" / "configuration.lab.json"
        os.link(config, hardlink)
        os.link(config, recipe_alias)
        with self.assertRaisesRegex(CodexError, "workspace configuration"):
            Chat(self.lab, "codex", recipe_alias.relative_to(self.root).as_posix(), None, None)

        source_aliases = ["pulse-lab.json", hardlink.relative_to(self.root).as_posix()]
        case_alias = self.root / "PULSE-LAB.JSON"
        if case_alias.exists():
            self.assertTrue(case_alias.samefile(config))
            source_aliases.append(case_alias.name)
        for path in source_aliases:
            with self.subTest(path=path):
                self.lab.recipe["routine"]["source"] = path
                chat = Chat(self.lab, "codex", RECIPE_PATH, None, None)
                chat.send_message("Read the source.")
                self.tool_call(chat, "read_file", {"path": path})
                _, response = chat.server.responses[-1]
                self.assertFalse(response["success"])
                self.assertIn("workspace configuration", response["contentItems"][0]["text"])
                self.assertNotIn("private configuration", response["contentItems"][0]["text"])

    def test_requires_current_turn_and_rechecks_recipe_and_files_on_approval(self):
        chat = Chat(self.lab, "codex", RECIPE_PATH, "run", 0)
        chat.send_message("Prepare a source change.")
        proposal = {"path": SOURCE_PATH, "revision": "original", "text": "edited"}

        for turn in (None, "earlier"):
            self.tool_call(chat, "agent_prepare_source", proposal, turn=turn)
            self.assertFalse(chat.server.responses[-1][1]["success"])
            self.assertIsNone(chat.snapshot()["draft"])
        self.tool_call(chat, "agent_prepare_source", proposal)
        self.assertIsNotNone(chat.snapshot()["draft"])
        self.lab.recipe["routine"]["source"] = "routines/private.py"
        chat.decide_draft(True)
        self.assertFalse(chat.server.responses[-1][1]["success"])
        self.assertEqual(self.lab.drafts, [])
        self.lab.recipe["routine"]["source"] = SOURCE_PATH

        self.tool_call(chat, "agent_prepare_source", proposal)
        source = self.root / SOURCE_PATH
        source.unlink()
        os.link(self.root / "pulse-lab.json", source)
        chat.decide_draft(True)
        self.assertFalse(chat.server.responses[-1][1]["success"])
        self.assertIn(
            "workspace configuration", chat.server.responses[-1][1]["contentItems"][0]["text"]
        )
        self.assertEqual(self.lab.drafts, [])
        source.unlink()
        source.write_text("pulse source", encoding="utf-8")

        self.tool_call(chat, "agent_prepare_source", proposal)
        chat.turn = "newer"
        chat.decide_draft(True)
        self.assertFalse(chat.server.responses[-1][1]["success"])
        self.assertEqual(self.lab.drafts, [])
        self.tool_call(chat, "agent_prepare_source", proposal, turn="newer")
        chat.decide_draft(True)
        self.assertTrue(chat.server.responses[-1][1]["success"])
        self.assertEqual(self.lab.drafts, [proposal])
