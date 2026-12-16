"""Tests for reporadar.triage (LLM actionability scoring)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from reporadar.llm_client import LLMError
from reporadar.triage import (
    _parse_verdict,
    build_triage_prompt,
    rerank_by_actionability,
    score_actionability,
    triage_papers,
)

_PROFILE = SimpleNamespace(
    keywords=[("retrieval", 0.5), ("ranking", 0.3)],
    anchors=["faiss", "sentence-transformers"],
    domains=["information retrieval"],
)
_PAPER = {
    "arxiv_id": "2401.00001",
    "title": "A Retrieval Method",
    "abstract": "We improve ANN search.",
}


class TestParseVerdict:
    def test_valid(self) -> None:
        assert _parse_verdict('{"score": 2, "reason": "applies to ANN"}') == (2, "applies to ANN")

    def test_embedded_in_prose(self) -> None:
        raw = 'Here is my verdict:\n{"score": 3, "reason": "direct fit"}\nThanks.'
        assert _parse_verdict(raw) == (3, "direct fit")

    def test_missing_score_raises(self) -> None:
        with pytest.raises(ValueError, match="missing 'score'"):
            _parse_verdict('{"reason": "no score here"}')

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            _parse_verdict('{"score": 5, "reason": "too high"}')

    def test_no_json_raises(self) -> None:
        with pytest.raises(ValueError, match="no JSON"):
            _parse_verdict("the paper is great, score 2")


class TestBuildPrompt:
    def test_includes_repo_and_paper(self) -> None:
        prompt = build_triage_prompt(_PAPER, _PROFILE)
        assert "faiss" in prompt
        assert "information retrieval" in prompt
        assert "A Retrieval Method" in prompt
        assert '{"score"' in prompt  # rubric asks for JSON

    def test_carries_the_repo_prose_when_the_profile_has_some(self) -> None:
        """The prose is the only part of the profile that says what the repo is FOR.

        Every other field says what it contains, which is how ColBERT profiles as "web
        APIs" — it depends on flask. If this stops reaching the prompt, the gate is back
        to judging on a term list.
        """
        profile = SimpleNamespace(
            keywords=_PROFILE.keywords,
            anchors=_PROFILE.anchors,
            domains=_PROFILE.domains,
            prose="Late-interaction passage search over BERT embeddings.",
        )
        prompt = build_triage_prompt(_PAPER, profile)
        assert "Late-interaction passage search over BERT embeddings." in prompt
        assert "in its own words" in prompt
        # Additive, not a replacement — dropping the keyword block is a separate question.
        assert "faiss" in prompt
        assert "retrieval, ranking" in prompt

    def test_omits_the_prose_section_entirely_when_there_is_none(self) -> None:
        """A repo with no README must not get a dangling empty header.

        `prose=""` is the normal state for a bare repo and for `profiler.prose_chars: 0`,
        which is the privacy opt-out — an empty labelled section would tell the model the
        project described itself and then said nothing.
        """
        for empty in ("", "   \n  "):
            profile = SimpleNamespace(
                keywords=_PROFILE.keywords,
                anchors=_PROFILE.anchors,
                domains=_PROFILE.domains,
                prose=empty,
            )
            assert "in its own words" not in build_triage_prompt(_PAPER, profile)

    def test_a_profile_without_the_field_at_all_still_builds(self) -> None:
        """`_PROFILE` here has no `prose` attribute, as older callers' objects do not."""
        assert "in its own words" not in build_triage_prompt(_PAPER, _PROFILE)


class TestScoreActionability:
    def test_returns_parsed_verdict(self) -> None:
        with patch("reporadar.triage.complete", return_value='{"score": 2, "reason": "ok"}'):
            assert score_actionability(_PAPER, _PROFILE, SimpleNamespace()) == (2, "ok")


class TestTriagePapers:
    def test_scores_and_skips_failures(self) -> None:
        p1 = {**_PAPER, "arxiv_id": "2401.00001"}
        p2 = {**_PAPER, "arxiv_id": "2401.00002"}
        p3 = {**_PAPER, "arxiv_id": "2401.00003"}

        # Call 1 succeeds; call 2 errors (LLM); call 3 returns malformed output.
        # Only the successful paper should appear — failures are skipped, never 0.
        calls = {"n": 0}

        def by_call(prompt, cfg, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return '{"score": 3, "reason": "great"}'
            if calls["n"] == 2:
                raise LLMError("network down")
            return "not json"

        with patch("reporadar.triage.complete", side_effect=by_call):
            out = triage_papers([p1, p2, p3], _PROFILE, SimpleNamespace(), top_k=10)

        assert set(out) == {"2401.00001"}
        assert out["2401.00001"] == {"llm_score": 3, "llm_reason": "great"}

    def test_only_a_message_meant_to_be_shown_is_passed_on(self) -> None:
        """`http.client` quotes the header it refuses, key included, and these messages reach
        an agent's context."""
        errors: list[str] = []
        refusal = ValueError("Invalid header value b'Bearer sk-not-a-real-key'")
        with patch("reporadar.triage.complete", side_effect=refusal):
            triage_papers([_PAPER], _PROFILE, SimpleNamespace(), errors=errors)
        assert errors == ["ValueError"]

    def test_respects_top_k(self) -> None:
        papers = [{**_PAPER, "arxiv_id": f"2401.{i:05d}"} for i in range(10)]
        with patch("reporadar.triage.complete", return_value='{"score": 2, "reason": "x"}'):
            out = triage_papers(papers, _PROFILE, SimpleNamespace(), top_k=3)
        assert len(out) == 3


class TestRerankByActionability:
    def test_orders_by_llm_score_desc(self) -> None:
        papers = [
            {"arxiv_id": "a", "llm_score": 1, "score_total": 0.9},
            {"arxiv_id": "b", "llm_score": 3, "score_total": 0.1},
            {"arxiv_id": "c", "llm_score": 2, "score_total": 0.5},
        ]
        assert [p["arxiv_id"] for p in rerank_by_actionability(papers)] == ["b", "c", "a"]

    def test_score_total_breaks_ties(self) -> None:
        papers = [
            {"arxiv_id": "a", "llm_score": 2, "score_total": 0.3},
            {"arxiv_id": "b", "llm_score": 2, "score_total": 0.8},
        ]
        assert [p["arxiv_id"] for p in rerank_by_actionability(papers)] == ["b", "a"]

    def test_untriaged_sink_below_scored(self) -> None:
        # A paper with no llm_score sorts below every scored paper — even below a 0 —
        # but still ahead by score_total among other untriaged papers.
        papers = [
            {"arxiv_id": "untriaged_hi", "score_total": 0.99},
            {"arxiv_id": "scored_zero", "llm_score": 0, "score_total": 0.01},
            {"arxiv_id": "scored_two", "llm_score": 2, "score_total": 0.2},
        ]
        assert [p["arxiv_id"] for p in rerank_by_actionability(papers)] == [
            "scored_two",
            "scored_zero",
            "untriaged_hi",
        ]

    def test_does_not_mutate_input(self) -> None:
        papers = [
            {"arxiv_id": "a", "llm_score": 1, "score_total": 0.9},
            {"arxiv_id": "b", "llm_score": 3, "score_total": 0.1},
        ]
        rerank_by_actionability(papers)
        assert [p["arxiv_id"] for p in papers] == ["a", "b"]  # original order intact
