#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select a successful same-repository Rust Callgrind artifact on GitHub."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ARTIFACT = "rust-callgrind-linux-x86_64"
STAGING = "staging/rust-frontend"
STANDALONE = ".github/workflows/rust-callgrind.yml"
CI = ".github/workflows/ci.yml"


def gh(endpoint, *params):
    return json.loads(subprocess.check_output(["gh", "api", "--method", "GET", endpoint, *params]))


def verified_run(repository, run_id, head=None, branch=None):
    run = gh(f"repos/{repository}/actions/runs/{run_id}")
    commit = run.get("head_sha", "")
    workflow = run.get("path", "").split("@", 1)[0]
    if (
        run.get("conclusion") != "success"
        or (run.get("repository") or {}).get("full_name") != repository
        or (run.get("head_repository") or {}).get("full_name") != repository
        or workflow not in (STANDALONE, CI)
        or run.get("event") not in ("push", "workflow_dispatch")
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or (head is not None and head != commit)
        or (branch is not None and run.get("head_branch") != branch)
    ):
        return None
    return run_id, commit


def baseline(repository, preferred, requested=None):
    if requested:
        if re.fullmatch(r"[1-9][0-9]*", requested) is None:
            raise ValueError("A baseline must be specified by its numeric workflow run ID")
        return verified_run(repository, int(requested))

    records = gh(
        f"repos/{repository}/actions/artifacts", "-f", f"name={ARTIFACT}", "-F", "per_page=100"
    )["artifacts"]
    records.sort(key=lambda artifact: (artifact["created_at"], artifact["id"]), reverse=True)
    branches = (STAGING,) if preferred == STAGING else ("main", STAGING)
    for branch in branches:
        for artifact in records:
            run = artifact.get("workflow_run") or {}
            if (
                artifact.get("name") == ARTIFACT
                and not artifact.get("expired")
                and run.get("head_branch") == branch
                and type(run.get("id")) is int
                and run.get("head_sha")
                and (selected := verified_run(repository, run["id"], run["head_sha"], branch))
                is not None
            ):
                return selected
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("main", STAGING), required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    selected = baseline(os.environ["GITHUB_REPOSITORY"], args.branch, args.run_id)
    if selected is None:
        raise SystemExit("No successful Rust Callgrind baseline artifact from this repository")
    run_id, commit = selected
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"run_id={run_id}\ncommit={commit}\n")


if __name__ == "__main__":
    main()
