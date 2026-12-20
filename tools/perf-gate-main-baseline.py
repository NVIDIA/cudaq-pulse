#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The perf gate's baseline from main's CI: the perf-gate-baseline artifact
of the newest push to main whose perf gate passed.

Usage: python tools/perf-gate-main-baseline.py OUT [BASE]

Writes the baseline to OUT when it takes one; otherwise writes nothing, and
the gate compares with the committed benchmarks/baselines/perf_gate.json.
Exits 0 either way, and says which it took and why: a failure to reach the
API or a missing artifact falls back to the committed file, never fails.

Which run: the newest completed run of ci.yml that GitHub lists for a push
(event push, branch main) whose head repository is this repository
(GITHUB_REPOSITORY), whose perf gate job (in its latest attempt) succeeded,
and which kept its perf-gate-baseline artifact. A run of a pull request, of
a fork or of any other branch or event is never read. The perf gate job's
conclusion is read, not the run's: main's runs are often cancelled by the
next merge, or failed by an unrelated job, after the gate itself passed,
and the gate's job is what measured and judged the counts.

The artifact is data only: its one file, perf_gate.json, is read from the
zip in memory (never extracted, never run), parsed as JSON and checked: it
must name the same run, a push to main of this repository, and the run's
head commit, and record the same environment as the committed baseline.
The committed baseline is taken instead when the run's commit does not
descend from the last commit that changed it (a baseline committed after
that run, which its run predates however its run id compares), or when
the change itself changes it (BASE, the commit the change was applied
to: a baseline taken on a pull request's branch, on purpose, is its own).
A failure to read the API is a warning on the run's page.

Needs GH_TOKEN with actions: read, and gh.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = "benchmarks/baselines/perf_gate.json"
WORKFLOW = ".github/workflows/ci.yml"
ARTIFACT = "perf-gate-baseline"
GATE_JOB = "perf gate ("
# Runs looked at, newest first: one page of the API.
RUNS = 30
# The largest artifact zip and file read (the baseline is some 60 KB).
MAX_BYTES = 4 << 20

Api = Callable[[str], bytes]


def gh_api(path: str) -> bytes:
    """GET *path* of the REST API with gh (GH_TOKEN), as bytes."""
    return subprocess.run(["gh", "api", path], check=True, capture_output=True).stdout


def main_push_runs(runs: list[dict[str, Any]], repository: str, current: int) -> list[int]:
    """The ids of *runs* (the API's workflow_runs, newest first) that are
    completed pushes to main of ci.yml in *repository*, other than the
    *current* run: never a pull request's, a fork's or another branch's."""
    return [
        run["id"]
        for run in runs
        if isinstance(run.get("id"), int)
        and run["id"] != current
        and run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("status") == "completed"
        and run.get("path") == WORKFLOW
        and (run.get("repository") or {}).get("full_name") == repository
        and (run.get("head_repository") or {}).get("full_name") == repository
    ]


def gate_passed(jobs: list[dict[str, Any]]) -> bool:
    """Whether the perf gate job of a run's latest attempt succeeded."""
    gate = [job for job in jobs if str(job.get("name", "")).startswith(GATE_JOB)]
    return len(gate) == 1 and gate[0].get("conclusion") == "success"


def artifact_id(artifacts: list[dict[str, Any]], run: int) -> int | None:
    """The run's newest unexpired perf-gate-baseline artifact (a re-run of
    the gate uploads another), or None."""
    found = [
        a
        for a in artifacts
        if a.get("name") == ARTIFACT
        and not a.get("expired")
        and isinstance(a.get("id"), int)
        and (a.get("workflow_run") or {}).get("id") == run
        and int(a.get("size_in_bytes") or 0) <= MAX_BYTES
    ]
    if not found:
        return None
    newest = max(found, key=lambda a: (str(a.get("created_at") or ""), a["id"]))
    return int(newest["id"])


def read_baseline(archive: bytes) -> dict[str, Any] | None:
    """The artifact zip's perf_gate.json, parsed, or None: read in memory,
    as data, and only when it is the zip's one file."""
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            members = z.infolist()
            if [m.filename for m in members] != ["perf_gate.json"]:
                return None
            if members[0].file_size > MAX_BYTES:
                return None
            data = json.loads(z.read(members[0]).decode())
    except (
        zipfile.BadZipFile,
        zlib.error,
        NotImplementedError,
        EOFError,
        RuntimeError,
        UnicodeDecodeError,
        ValueError,
    ):
        return None
    return data if isinstance(data, dict) else None


def why_not(
    baseline: dict[str, Any], run: dict[str, Any], repository: str, committed: dict[str, Any]
) -> str | None:
    """Why an artifact's *baseline* is not one to take, or None: it must be
    the measurement of *run* (a push to main of *repository*, at its head
    commit), in the committed baseline's environment."""
    source = baseline.get("source")
    if not isinstance(source, dict):
        return "it names no run"
    expected = {
        "repository": repository,
        "run": run["id"],
        "event": "push",
        "ref": "refs/heads/main",
        "commit": run.get("head_sha"),
    }
    for key, value in expected.items():
        if source.get(key) != value:
            return f"its source.{key} is {source.get(key)!r}, not {value!r}"
    if not isinstance(baseline.get("cases"), dict) or not baseline["cases"]:
        return "it has no cases"
    if "bootstrap" in baseline:
        return "it is in bootstrap mode"
    if baseline.get("environment") != committed.get("environment"):
        return f"its environment differs from {COMMITTED}'s (a new pin: the committed one is its)"
    return None


def measured_after(commit: str, root: Path = ROOT) -> bool:
    """Whether *commit* (a main run's head) descends from the last commit
    that changed the committed baseline, so that its measurement is newer
    than that baseline. Not when git cannot tell (no such commit here)."""
    last = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", COMMITTED],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not last:
        return False
    done = subprocess.run(
        ["git", "merge-base", "--is-ancestor", last, commit], cwd=root, capture_output=True
    )
    return done.returncode == 0


def changes_committed(base: str | None, root: Path = ROOT) -> bool:
    """Whether the change (since *base*) changes the committed baseline;
    also when git cannot compare them."""
    if not base:
        return False
    done = subprocess.run(
        ["git", "diff", "--quiet", base, "HEAD", "--", COMMITTED], cwd=root, capture_output=True
    )
    return done.returncode != 0


def find(
    api: Api,
    repository: str,
    current: int,
    committed: dict[str, Any],
    after: Callable[[str], bool] = measured_after,
) -> tuple[dict[str, Any] | None, str]:
    """Main's newest passing perf gate measurement, and what was taken: none
    when the newest such run predates the committed baseline (*after*)."""
    listing = json.loads(
        api(
            f"repos/{repository}/actions/workflows/ci.yml/runs"
            f"?branch=main&event=push&status=completed&per_page={RUNS}"
        )
    )
    runs = {run["id"]: run for run in listing.get("workflow_runs", []) if "id" in run}
    for run_id in main_push_runs(listing.get("workflow_runs", []), repository, current):
        jobs = json.loads(api(f"repos/{repository}/actions/runs/{run_id}/jobs?per_page=100"))
        if not gate_passed(jobs.get("jobs", [])):
            continue
        artifacts = json.loads(
            api(f"repos/{repository}/actions/runs/{run_id}/artifacts?name={ARTIFACT}")
        )
        artifact = artifact_id(artifacts.get("artifacts", []), run_id)
        if artifact is None:
            continue
        head = str(runs[run_id].get("head_sha") or "")
        if not after(head):
            return None, (
                f"run {run_id} (main at {head[:9]}) predates the last change of {COMMITTED}"
            )
        baseline = read_baseline(api(f"repos/{repository}/actions/artifacts/{artifact}/zip"))
        if baseline is None:
            return None, f"run {run_id}'s {ARTIFACT} artifact is not one perf_gate.json"
        why = why_not(baseline, runs[run_id], repository, committed)
        if why:
            return None, f"run {run_id}'s {ARTIFACT} artifact is not taken: {why}"
        return baseline, f"run {run_id} (main at {str(runs[run_id].get('head_sha'))[:9]})"
    return None, f"no push to main among the last {RUNS} has a passing perf gate and its artifact"


def main(argv: list[str], api: Api = gh_api, after: Callable[[str], bool] = measured_after) -> int:
    if not argv or len(argv) > 2 or argv[0].startswith("-"):
        print(__doc__.split("\n\n")[1])
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    out = Path(argv[0])
    base = argv[1] if len(argv) > 1 else None
    committed = json.loads((ROOT / COMMITTED).read_text())
    fallback = f"compared with the committed {COMMITTED}"
    if changes_committed(base):
        print(f"The change takes a baseline of its own: {fallback}.")
        return 0
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    try:
        current = int(os.environ.get("GITHUB_RUN_ID", "0"))
        baseline, what = find(api, repository, current, committed, after)
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, OSError) as e:
        baseline, what = None, f"main's runs could not be read ({type(e).__name__})"
        print(f"::warning title=Perf gate::{what}; {fallback}")
    if baseline is None:
        print(f"No baseline from main's CI: {what}; {fallback}.")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(baseline, indent=2) + "\n")
    print(f"The baseline is main's CI measurement of {what}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
