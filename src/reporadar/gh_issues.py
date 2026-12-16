"""GitHub Issue export — format and create issues from scored papers."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


def check_gh_available() -> bool:
    """Check if the GitHub CLI (gh) is installed and authenticated."""
    try:
        result = subprocess.run(
            # Only the return code is read here, so this cannot fail today; matched to
            # `create_issue` so that reading `.stdout` later does not reintroduce the bug.
            ["gh", "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def format_issue(
    paper: dict[str, Any],
    enrichment: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Format a paper as a GitHub issue dict with title and body.

    Returns ``{"title": ..., "body": ...}``.
    """
    title = f"[RepoRadar] {paper['title']}"

    lines: list[str] = []
    lines.append(f"**Paper:** [{paper['arxiv_id']}]({paper['url']})")
    lines.append(f"**Score:** {paper.get('score_total', 0):.2f}")
    lines.append(f"**Authors:** {', '.join(paper.get('authors', []))}")
    lines.append(f"**Published:** {paper.get('published', '')[:10]}")
    lines.append("")

    # Abstract excerpt
    abstract = paper.get("abstract", "")
    if abstract:
        excerpt = abstract[:300] + ("..." if len(abstract) > 300 else "")
        lines.append(f"> {excerpt}")
        lines.append("")

    # Enrichment badges
    if enrichment:
        if enrichment.get("has_code"):
            code_urls = enrichment.get("code_urls", [])
            if code_urls:
                lines.append(f"**Code:** {', '.join(code_urls)}")
            else:
                lines.append("**Code:** Available (check paper)")
        if enrichment.get("models"):
            lines.append(f"**Models:** {', '.join(enrichment['models'])}")
        if enrichment.get("datasets"):
            lines.append(f"**Datasets:** {', '.join(enrichment['datasets'])}")
        if enrichment.get("tasks"):
            lines.append(f"**Tasks:** {', '.join(enrichment['tasks'])}")
        if enrichment.get("upvotes"):
            lines.append(f"**HF upvotes:** {enrichment['upvotes']}")
        lines.append("")

    # Suggestions
    suggestions = paper.get("suggestions", [])
    if suggestions:
        lines.append("### Action Ideas")
        for s in suggestions:
            lines.append(f"- {s}")
        lines.append("")

    lines.append("---")
    lines.append("*Created by [RepoRadar](https://github.com/raimondasl/auto-features)*")

    return {"title": title, "body": "\n".join(lines)}


def _gh(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["gh", *args],
        capture_output=True,
        # `gh` emits UTF-8; bare `text=True` decodes with the locale codec instead,
        # and an undecodable byte leaves stdout/stderr unset rather than raising —
        # so the `.strip()` calls below would fail with an AttributeError their except
        # clause does not catch. Paper titles reach `gh` on both the argv and the error
        # paths, and they are not ASCII.
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def create_issue(
    issue: dict[str, str],
    labels: list[str] | None = None,
) -> str | None:
    """Create a GitHub issue using the gh CLI, and its labels if the repository lacks them.

    Returns the issue URL on success, or None on failure.
    """
    cmd = ["issue", "create", "--title", issue["title"], "--body", issue["body"]]
    if labels:
        cmd.extend(["--label", ",".join(labels)])

    try:
        result = _gh(*cmd)
        if labels and result.returncode != 0 and "could not add label" in (result.stderr or ""):
            # A new repository has no `reporadar` label, and `gh` refuses the whole issue for
            # it. It looks labels up before it creates anything, so no issue exists yet and
            # the second attempt cannot open a duplicate.
            for label in labels:
                _gh("label", "create", label)  # fails harmlessly if this one exists
            result = _gh(*cmd)
        if result.returncode == 0:
            url = (result.stdout or "").strip()
            return url if url else None
        logger.warning("gh issue create failed: %s", (result.stderr or "").strip())
        return None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to create issue: %s", exc)
        return None


def create_issues(
    papers: list[dict[str, Any]],
    enrichments: dict[str, dict[str, Any]] | None = None,
    labels: list[str] | None = None,
    dry_run: bool = False,
    on_created: Callable[[str, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Create GitHub issues for a batch of papers.

    *on_created* is called with the arXiv id and the issue URL as each issue opens, so that a
    caller can record it at once: a batch that dies partway must not be opened again.

    Returns a list of ``{"arxiv_id": ..., "issue_url": ..., "status": ...}``
    where status is ``"created"``, ``"failed"``, or ``"dry_run"``.
    """
    results: list[dict[str, Any]] = []
    enrichments = enrichments or {}

    for paper in papers:
        arxiv_id = paper["arxiv_id"]
        enrichment = enrichments.get(arxiv_id)
        issue = format_issue(paper, enrichment)

        if dry_run:
            results.append(
                {
                    "arxiv_id": arxiv_id,
                    "title": issue["title"],
                    "issue_url": None,
                    "status": "dry_run",
                }
            )
            continue

        url = create_issue(issue, labels=labels)
        if url:
            if on_created is not None:
                on_created(arxiv_id, url)
            results.append(
                {
                    "arxiv_id": arxiv_id,
                    "issue_url": url,
                    "status": "created",
                }
            )
        else:
            results.append(
                {
                    "arxiv_id": arxiv_id,
                    "issue_url": None,
                    "status": "failed",
                }
            )

    return results
