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
CI = ACTION.parent / ".github" / "workflows" / "ci.yml"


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
    assert key.startswith(restore) and "run_id" in key and "run_id" not in restore


def test_each_cache_is_saved_by_the_action_itself() -> None:
    """`actions/cache` saves when the job ends, and only if it succeeded. With a site that could not
    be deployed went the record of the issues that were opened, and the next run opened them
    again. A second attempt at the same run needs a key of its own: a saved cache never changes."""
    for restore, save in (
        ("Restore paper DB cache", "Save paper DB cache"),
        ("Restore the digest archive", "Save the digest archive"),
    ):
        first, last = _named(restore), _named(save)
        assert first["uses"].startswith("actions/cache/restore@")
        assert last["uses"] == first["uses"].replace("/restore@", "/save@")
        assert last["with"] == {name: first["with"][name] for name in ("path", "key")}
        assert "run_attempt" in last["with"]["key"]
        assert STEPS.index(last) > STEPS.index(_named("Open GitHub issues"))
    assert _named("Save paper DB cache")["if"] == _named("Restore paper DB cache")["if"]
    # By then the action has written the file that the first condition looks for.
    restored = _named("Restore the digest archive")["id"]
    assert f"steps.{restored}.outcome == 'success'" in _named("Save the digest archive")["if"]


def test_the_action_sets_uv_up_the_way_ci_does() -> None:
    """There is no moving tag to follow, so CI is what shows that the version named here works."""
    ci = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]["test"]["steps"]
    uses = [step["uses"] for step in ci if "setup-uv" in step.get("uses", "")]
    assert uses == [_named("Set up uv")["uses"]]


def test_a_committed_archive_is_not_replaced_by_a_cached_one() -> None:
    """A cache is unpacked over the checkout, so last week's copy replaced the committed files.
    The database's switch cannot decide this: a repository may commit only one of the two."""
    condition = _named("Restore the digest archive")["if"]
    committed = f"hashFiles(format('{{0}}/{MANIFEST_NAME}', inputs.archive-dir)) == ''"
    assert committed in condition and "cache-db" not in condition


@pytest.mark.skipif(sys.platform == "win32", reason="the runner's shell is bash")
def test_an_issue_that_fails_does_not_fail_the_job(tmp_path: Path) -> None:
    """The steps after it save the caches and deploy the site. Without the first of these the
    record of the issues that were opened is lost."""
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
