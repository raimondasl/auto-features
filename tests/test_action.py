"""The GitHub Action's steps, as far as they can be checked without a runner."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from reporadar.archive import MANIFEST_NAME

ACTION = Path(__file__).resolve().parents[1] / "action.yml"
STEPS: list[dict[str, Any]] = yaml.safe_load(ACTION.read_text(encoding="utf-8"))["runs"]["steps"]


def _named(name: str) -> dict[str, Any]:
    return next(step for step in STEPS if step["name"] == name)


def test_the_published_archive_survives_between_runs() -> None:
    """A runner starts empty and each deployment replaces the site, so the "archive" only ever
    held the edition of the run that published it."""
    archive = _named("Restore the digest archive")
    assert archive["with"]["path"] == "${{ inputs.archive-dir }}"
    assert STEPS.index(archive) < STEPS.index(_named("Archive for GitHub Pages"))
    # A cache is found by its key and its path list together. Adding the archive to the database's
    # step would have cost every user the database they have.
    database = _named("Restore paper DB cache")
    assert database["with"]["path"] == "${{ inputs.cache-path }}"
    assert archive["with"]["key"].split("$")[0] != database["with"]["key"].split("$")[0]
    # Saved under a new key by every run, and found again by the part before the run's number.
    key, restore = archive["with"]["key"], archive["with"]["restore-keys"].strip()
    assert archive["uses"].startswith("actions/cache@")
    assert key.startswith(restore) and "run_id" in key and "run_id" not in restore


def test_a_committed_archive_is_not_replaced_by_a_cached_one() -> None:
    """A cache is unpacked over the checkout, so last week's copy replaced the committed files.
    The database's switch cannot decide this: a repository may commit only one of the two."""
    condition = _named("Restore the digest archive")["if"]
    committed = f"hashFiles(format('{{0}}/{MANIFEST_NAME}', inputs.archive-dir)) == ''"
    assert committed in condition and "cache-db" not in condition


@pytest.mark.skipif(sys.platform == "win32", reason="the runner's shell is bash")
def test_an_issue_that_fails_does_not_fail_the_job(tmp_path: Path) -> None:
    """The steps after it deploy the site, and the caches are saved only when the job succeeds:
    with them goes the record of the issues that were opened."""
    rr = tmp_path / "rr"
    rr.write_text('#!/bin/sh\necho "$@"\nexit 1\n', encoding="utf-8")
    rr.chmod(0o755)
    env = {"CONFIG": "c.yml", "ISSUE_LABELS": "a,b", "ISSUE_TOP": "5"}
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", _named("Open GitHub issues")["run"]],
        env={**env, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "gh-issues --config c.yml --labels a,b --top 5" in done.stdout
    assert "::warning title=RepoRadar::" in done.stdout
