"""Repo-aware LLM triage: score whether a paper could genuinely improve THIS repo.

The heuristic ranker surfaces topic-adjacent papers; benchmarking against an
agentic Opus baseline showed the real gap is *precision* — RepoRadar ranks many
non-actionable papers into its top tier. Triage adds an LLM actionability score
(0-3) per candidate, grounded in the repo profile, so the digest can gate its
"Top Picks" on genuine applicability (abstaining when nothing qualifies) instead
of the miscalibrated raw-score threshold.

Failures never fabricate a score: a paper whose LLM call errors or returns a
malformed verdict is simply skipped, so it can't be silently ranked as a 0.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from reporadar.evidence import partition_by_evidence
from reporadar.llm_client import LLMError, LLMUnavailable, RateLimitBreaker, complete
from reporadar.profiler import RepoProfile

logger = logging.getLogger(__name__)

# 0-3 actionability; >= ACTIONABLE_THRESHOLD counts as a genuine "Top Pick".
ACTIONABLE_THRESHOLD = 2

_RUBRIC = """\
You are a senior research engineer deciding whether a paper can be used to
IMPROVE a specific software repository — not merely whether it is on a related
topic. Score it for THIS repository on a 0-3 scale:
  0 = unrelated or not applicable to this repository.
  1 = same general topic, but no concrete, actionable improvement to this code.
  2 = proposes a method/technique that could plausibly be integrated to improve
      this repository, with a concrete implementation path.
  3 = directly addresses a known limitation or core capability of this
      repository with a strong, specific, implementable improvement.

Be strict — reserve 2 and 3 for papers whose METHOD could actually be applied to
this code. A low score is the correct answer when the paper is not useful.
Respond with ONLY a JSON object: {"score": 0|1|2|3, "reason": "<one sentence>"}"""


def repo_context_block(profile: RepoProfile, summary: Any = None) -> str:
    """The repository half of every gate prompt: what it contains, then what it is FOR.

    Extracted so the 0-3 gate (:func:`build_triage_prompt`) and the fine-scale 0-9
    rescore (:mod:`reporadar.finescale`) describe a repo with the *same bytes*. That is
    not tidiness: the fine-scale stage's score→probability map is a frozen two-parameter
    logistic fitted against this exact prompt shape (evals/RESULTS.md, "Ranking the
    score-2 band"), so a repo block that drifted between the two would silently
    invalidate the calibration. `evals/band_testbeds.py` calls this function too, so the
    benchmark cannot drift from the product either.
    """
    anchors = ", ".join(profile.anchors[:12]) if profile.anchors else "none"
    domains = ", ".join(profile.domains[:5]) if profile.domains else "general"
    keywords = ", ".join(term for term, _ in profile.keywords[:12]) or "n/a"
    block = f"Dependencies/libraries: {anchors}\nDomains: {domains}\nKey topics: {keywords}\n"
    detail = summary.as_prompt_block().strip() if summary is not None else ""
    if not detail:
        prose = getattr(profile, "prose", "").strip()
        detail = f"What this project is, in its own words:\n{prose}" if prose else ""
    if detail:
        block += f"\n{detail}\n"
    return block


def build_triage_prompt(
    paper: dict[str, Any],
    profile: RepoProfile,
    summary: Any = None,
    *,
    rubric: str = _RUBRIC,
) -> str:
    """The gate's prompt: the rubric, the repository, then one candidate paper.

    The repository is described by the keyword profile — what it *contains* — plus one
    description of what it is FOR. The keyword half alone regularly misses the point
    (ColBERT profiles as "web APIs" because it depends on flask), and adding any purpose
    statement is worth roughly +20 net@2 on 602 labelled papers.

    Which description barely matters, which is the surprising part. ``profile.prose`` (a
    README prefix) and *summary* (an LLM reading of the docs) measured **tied**: −4,
    P = 0.778. What does matter is that a summary must carry the repo's own *wording* —
    ``as_excerpt_block`` scores +91 while the paraphrasing ``as_prompt_block`` scores +70,
    below even sending no description at all. See repo_summary.py and evals/RESULTS.md.

    *summary* supersedes the prose rather than joining it: they are two answers to the same
    question, and sending both would double the repo half to say one thing twice. Nothing
    in ``rr update`` passes one today — the prefix is the shipped path.

    *rubric* exists so an experiment can vary the SCORING half without rebuilding the
    prompt around it: a harness that assembles its own prompt measures the harness, a
    failure this project has published twice (the mislabelled "README variant", and the
    eval runner's own warning about it). It is keyword-only and defaults to the shipped
    rubric, so every existing caller is byte-identical. The repository half —
    :func:`repo_context_block` — is deliberately NOT parameterised: the fine-scale
    probability map is fitted to those exact bytes, so varying them would silently
    decalibrate a stage two steps downstream.
    """
    return (
        f"{rubric}\n\n"
        f"# Repository\n"
        f"{repo_context_block(profile, summary)}\n"
        f"# Candidate paper\n"
        f"Title: {paper.get('title', 'Unknown')}\n"
        f"Abstract: {paper.get('abstract', '')[:1500]}\n\n"
        f"Score this paper for the repository above."
    )


def _parse_verdict(raw: str) -> tuple[int, str]:
    """Parse {"score", "reason"} from LLM output. Raises on anything malformed."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in triage response: {raw[:150]}")
    data = json.loads(match.group(0))
    if "score" not in data:
        raise ValueError(f"triage response missing 'score': {raw[:150]}")
    score = int(data["score"])
    if score not in (0, 1, 2, 3):
        raise ValueError(f"triage score out of range 0-3: {score}")
    return score, str(data.get("reason", "")).strip()


def score_actionability(
    paper: dict[str, Any],
    profile: RepoProfile,
    llm_cfg: Any,
    summary: Any = None,
    *,
    rubric: str = _RUBRIC,
) -> tuple[int, str]:
    """Return (score 0-3, one-line reason). Raises LLMError/ValueError on failure.

    *llm_cfg* is any object with the LLM transport fields (provider, model,
    timeout) — e.g. the SuggestionsConfig. *summary* is an optional RepoSummary
    (see repo_summary.py); when given it replaces the README-prefix description.
    """
    raw = complete(
        build_triage_prompt(paper, profile, summary, rubric=rubric), llm_cfg, max_tokens=200
    )
    return _parse_verdict(raw)


def rerank_by_actionability(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reorder papers so higher LLM actionability (``llm_score``) comes first.

    The listwise half of triage: the heuristic ranker decides the initial order,
    but a paper it buried can still be the most *actionable* one. Sorting by
    ``llm_score`` (with ``score_total`` as the tiebreak) floats those to the head
    so the Top-Picks window/gate sees them instead of cutting them off. Untriaged
    papers (``llm_score`` missing/None) sort after every scored paper, keeping
    their relative ``score_total`` order. Returns a new list; input is untouched.
    """

    def key(paper: dict[str, Any]) -> tuple[int, float]:
        llm = paper.get("llm_score")
        primary = llm if isinstance(llm, int) else -1
        return (primary, float(paper.get("score_total", 0.0)))

    return sorted(papers, key=key, reverse=True)


def triage_papers(
    papers: list[dict[str, Any]],
    profile: RepoProfile,
    llm_cfg: Any,
    *,
    top_k: int = 15,
    summary: Any = None,
    errors: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Score the top-*top_k* papers. Returns ``{arxiv_id: {llm_score, llm_reason}}``.

    A paper whose scoring fails is omitted (never scored 0), so downstream
    tiering treats "couldn't judge" as "not a confident Top Pick", not as a
    confident rejection.

    **A paper with no abstract is not scored either, for the same reason [NR-42].** The
    prompt describes a candidate by its title and `abstract[:1500]`; with the abstract
    missing the model is answering about a title, and it does answer — 26.5% of OpenAlex
    candidates arrive this way against 0 of 17,511 from Europe PMC, and the ones that reached
    digests were disproportionately the non-actionable ones. Skipping is the same policy as
    for a failed call, applied one step earlier: the difference is only that this absence is
    knowable before spending the call rather than after.

    *summary* is passed to every paper's prompt, so the one repo-summarisation call is
    amortised across the whole batch rather than repeated per paper.

    Each failure's message is appended to *errors*, so a caller left with no scores can say why.

    Stops instead of trying the next paper when the failure would repeat for every one -- no
    credential, a refused key, a retired model, a quota. With nothing scored yet that raises
    :class:`~reporadar.llm_client.LLMUnavailable`, so the caller can say why no gate ran. With
    papers already scored it returns them, because credit runs out in the middle of a run and the
    verdicts before that are paid for. A caller that passes no *errors* could not tell that result
    from a whole one, so for it the exception is raised either way.
    """
    out: dict[str, dict[str, Any]] = {}
    breaker = RateLimitBreaker()
    scoreable, skipped = partition_by_evidence(list(papers[:top_k]))
    if skipped:
        # Loud, not silent. A guard that shortens a list without saying so is how a stage
        # stops running and nobody notices (C-25's six weeks).
        logger.info(
            "Triage skipped %d of %d paper(s) with no abstract: %s",
            len(skipped),
            len(papers[:top_k]),
            ", ".join(str(p.get("arxiv_id")) for p in skipped[:5])
            + ("..." if len(skipped) > 5 else ""),
        )
    for paper in scoreable:
        arxiv_id = paper.get("arxiv_id")
        if not arxiv_id:
            continue
        try:
            score, reason = score_actionability(paper, profile, llm_cfg, summary)
        except (LLMError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Triage failed for %s: %s", arxiv_id, exc)
            if errors is not None:
                # Only an LLMError is worded to be shown. Python's HTTP library quotes a
                # header it refuses, and that header is the API key.
                errors.append(str(exc) if isinstance(exc, LLMError) else type(exc).__name__)
            try:
                breaker.record(exc)
            except LLMUnavailable:
                if errors is None or not out:
                    raise
                break
            continue
        breaker.record(None)
        out[arxiv_id] = {"llm_score": score, "llm_reason": reason}
    return out
