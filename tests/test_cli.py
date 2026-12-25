"""Tests for reporadar.cli — integration tests for all CLI commands."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner

from reporadar.archive import MANIFEST_NAME
from reporadar.cli import (
    _FOUNDATIONAL_LOOKBACK,
    _apply_foundational,
    _format_size,
    _parse_since,
    cli,
)
from reporadar.config import ArxivConfig, RankingConfig
from reporadar.store import PaperStore

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _setup_repo(tmp_path: Path) -> Path:
    """Create a minimal repo with config and README."""
    shutil.copy(FIXTURES_DIR / "sample_readme.md", tmp_path / "README.md")
    config_file = tmp_path / ".reporadar.yml"
    config_file.write_text(
        f"repo_path: {tmp_path}\n"
        "arxiv:\n"
        "  categories: [cs.CL]\n"
        "  max_results_per_query: 10\n"
        "  lookback_days: 14\n"
        "queries:\n"
        "  seed: []\n"
        "  exclude: []\n"
        "ranking:\n"
        "  w_keyword: 1.0\n"
        "  w_category: 0.5\n"
        "  w_recency: 0.3\n"
        # Enrichment defaults to the live HF Papers API, and `rr update` runs it as
        # stage 9 — so without this every update test made real HTTP calls (and paid
        # three retries with backoff each once the network guard blocked them).
        "enrichment:\n"
        "  provider: 'off'\n"
        # Likewise the integrity check, which defaults ON and queries arXiv for
        # withdrawal comments. Tests that exercise it patch fetch_comments instead.
        "signals:\n"
        "  integrity: false\n"
        "output:\n"
        f"  digest_path: {tmp_path / 'digest.md'}\n"
        "  top_n: 15\n",
        encoding="utf-8",
    )
    return tmp_path


def _community_paper(arxiv_id: str) -> dict:
    """A minimal arXiv-shaped paper for the community-signal tests."""
    return {
        "arxiv_id": arxiv_id,
        "title": f"Paper {arxiv_id}",
        "authors": ["A"],
        "abstract": "language model evaluation",
        "categories": ["cs.CL"],
        "published": datetime.now(UTC).isoformat(),
        "updated": None,
        "url": f"http://arxiv.org/abs/{arxiv_id}",
        "pdf_url": None,
    }


def _seed_db(tmp_path: Path) -> None:
    """Create a populated DB with papers, a run, and scores."""
    db_path = tmp_path / ".reporadar" / "papers.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with PaperStore(db_path) as store:
        papers = [
            {
                "arxiv_id": "2401.00001v1",
                "title": "Test Paper on RAG",
                "authors": ["Alice"],
                "abstract": "Retrieval augmented generation with transformers.",
                "categories": ["cs.CL"],
                "published": datetime.now(UTC).isoformat(),
                "updated": None,
                "url": "http://arxiv.org/abs/2401.00001v1",
                "pdf_url": "http://arxiv.org/pdf/2401.00001v1",
            },
            {
                "arxiv_id": "2401.00002v1",
                "title": "Low Score Paper",
                "authors": ["Bob"],
                "abstract": "Something unrelated.",
                "categories": ["cs.CV"],
                "published": "2020-01-01T00:00:00+00:00",
                "updated": None,
                "url": "http://arxiv.org/abs/2401.00002v1",
                "pdf_url": None,
            },
        ]
        store.upsert_papers(papers)
        run_id = store.record_run(["all:test"], papers_new=2, papers_seen=0)
        store.save_scores(
            run_id,
            [
                {
                    "arxiv_id": "2401.00001v1",
                    "score_total": 0.85,
                    "keyword_score": 0.5,
                    "category_score": 0.2,
                    "recency_score": 0.15,
                    "matched_query": "all:test",
                },
                {
                    "arxiv_id": "2401.00002v1",
                    "score_total": 0.1,
                    "keyword_score": 0.05,
                    "category_score": 0.0,
                    "recency_score": 0.05,
                    "matched_query": "all:test",
                },
            ],
        )


class TestSearchCommand:
    def test_text_output_finds_matching_paper(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(tmp_path)
        result = CliRunner().invoke(
            cli,
            ["search", "retrieval augmented generation", "--config", str(repo / ".reporadar.yml")],
        )
        assert result.exit_code == 0
        assert "Test Paper on RAG" in result.output
        assert "2401.00001v1" in result.output

    def test_json_output(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(tmp_path)
        result = CliRunner().invoke(
            cli,
            ["search", "retrieval", "--config", str(repo / ".reporadar.yml"), "--format", "json"],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert any(p["arxiv_id"] == "2401.00001v1" for p in data)
        assert all({"arxiv_id", "title", "search_score"} <= set(p) for p in data)

    def test_no_match_message(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(tmp_path)
        result = CliRunner().invoke(
            cli, ["search", "zzzznomatchxyz", "--config", str(repo / ".reporadar.yml")]
        )
        assert result.exit_code == 0
        assert "No matches" in result.output

    def test_missing_db_errors(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)  # no _seed_db → no papers.db
        result = CliRunner().invoke(cli, ["search", "x", "--config", str(repo / ".reporadar.yml")])
        assert result.exit_code == 1

    def test_rejects_non_positive_limit(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(tmp_path)
        result = CliRunner().invoke(
            cli, ["search", "retrieval", "--config", str(repo / ".reporadar.yml"), "-n", "0"]
        )
        assert result.exit_code == 2  # click IntRange rejects 0 as a usage error

    def test_semantic_without_embeddings_errors(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(tmp_path)
        with patch("reporadar.embeddings.EMBEDDINGS_AVAILABLE", False):
            result = CliRunner().invoke(
                cli, ["search", "x", "--config", str(repo / ".reporadar.yml"), "--semantic"]
            )
        assert result.exit_code == 1
        assert "embeddings extra" in result.output


class TestDedupId:
    def test_version_strips_only_arxiv_ids(self) -> None:
        from reporadar.cli import _dedup_id

        assert _dedup_id("2401.12345v3") == "2401.12345"
        assert _dedup_id("2401.12345") == "2401.12345"
        # a 'v' inside a DBLP key must NOT be treated as a version suffix
        assert _dedup_id("dblp:conf/vldb/Smith25") == "dblp:conf/vldb/Smith25"


class TestParseSince:
    def test_valid_days(self) -> None:
        assert _parse_since("7d") == 7
        assert _parse_since("14d") == 14
        assert _parse_since("1d") == 1
        assert _parse_since("  30d  ") == 30

    def test_invalid_format(self) -> None:
        with pytest.raises(click.BadParameter):
            _parse_since("7")
        with pytest.raises(click.BadParameter):
            _parse_since("abc")
        with pytest.raises(click.BadParameter):
            _parse_since("7w")
        with pytest.raises(click.BadParameter):
            _parse_since("xd")


class TestFoundational:
    def test_sets_relevance_alltime_and_drops_recency(self) -> None:
        arxiv, ranking = _apply_foundational(
            ArxivConfig(sort_by="submitted", lookback_days=14),
            RankingConfig(w_recency=0.3, w_keyword=1.0, w_category=0.5),
        )
        assert arxiv.sort_by == "relevance"
        assert arxiv.lookback_days == _FOUNDATIONAL_LOOKBACK
        assert ranking.w_recency == 0.0
        # other ranking weights are preserved
        assert ranking.w_keyword == 1.0
        assert ranking.w_category == 0.5

    def test_does_not_mutate_inputs(self) -> None:
        arxiv_in = ArxivConfig(sort_by="submitted", lookback_days=14)
        ranking_in = RankingConfig(w_recency=0.3)
        _apply_foundational(arxiv_in, ranking_in)
        assert arxiv_in.sort_by == "submitted" and arxiv_in.lookback_days == 14
        assert ranking_in.w_recency == 0.3


class TestInitCommand:
    def test_creates_config_and_dir(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["init", "--path", str(tmp_path)])

        assert result.exit_code == 0
        assert (tmp_path / ".reporadar.yml").exists()
        assert (tmp_path / ".reporadar").is_dir()
        assert "RepoRadar initialized" in result.output

    def test_idempotent(self, tmp_path: Path) -> None:
        runner = CliRunner()
        runner.invoke(cli, ["init", "--path", str(tmp_path)])
        result = runner.invoke(cli, ["init", "--path", str(tmp_path)])

        assert result.exit_code == 0
        assert "Config already exists" in result.output
        assert "Storage directory already exists" in result.output

    def test_config_is_valid_yaml(self, tmp_path: Path) -> None:
        runner = CliRunner()
        runner.invoke(cli, ["init", "--path", str(tmp_path)])

        import yaml

        content = (tmp_path / ".reporadar.yml").read_text(encoding="utf-8")
        data = yaml.safe_load(content)
        assert data["repo_path"] == "."
        assert "arxiv" in data

    def test_the_default_says_how_weak_it_is(self, tmp_path: Path) -> None:
        """The number is large enough that a user who never opens the config should still
        hear it. Silence here is how the product came to differ from every number
        published about it."""
        result = CliRunner().invoke(cli, ["init", "--path", str(tmp_path)])
        # The measured pair, not the July four-case figure this used to quote (C-17).
        assert "-8.12" in result.output
        # What `--measured` writes today, not the +5.72 that needed the retired rescore [NR-73].
        assert "+4.20" in result.output
        assert "rr init --measured" in result.output
        # On its own that command leaves the file it finds, which is the one just written.
        assert "move .reporadar.yml" in result.output
        assert "move this file aside" in (tmp_path / ".reporadar.yml").read_text(encoding="utf-8")

    def test_measured_writes_the_measured_config_and_its_prerequisites(
        self, tmp_path: Path
    ) -> None:
        import yaml

        result = CliRunner().invoke(cli, ["init", "--path", str(tmp_path), "--measured"])
        assert result.exit_code == 0
        data = yaml.safe_load((tmp_path / ".reporadar.yml").read_text(encoding="utf-8"))
        assert data["triage"]["enabled"] is True
        # Its model is switched off on 2027-01-14, so a new setup must not depend on it.
        assert data["triage"]["finescale"]["enabled"] is False
        assert data["hyde"]["enabled"] is True
        assert data["ranking"]["hybrid"] is True
        assert data["suggestions"]["provider"] == "claude"
        # Telling somebody to enable paid stages without naming the bill is worse
        # than not telling them at all.
        for needed in ("ANTHROPIC_API_KEY", "OpenAI key", "rr sync-index", "$0.05"):
            assert needed in result.output, f"init --measured never mentions {needed}"
        assert "rescore stage off" in result.output

    def test_measured_over_an_existing_config_does_not_describe_a_file_it_did_not_write(
        self, tmp_path: Path
    ) -> None:
        """An older config has the rescore on, and re-running this is an obvious thing to try."""
        config = tmp_path / ".reporadar.yml"
        config.write_text("repo_path: .\n", encoding="utf-8")
        result = CliRunner().invoke(cli, ["init", "--path", str(tmp_path), "--measured"])
        assert "Config already exists" in result.output and "left as it is" in result.output
        assert "rescore stage off" not in result.output
        assert config.read_text(encoding="utf-8") == "repo_path: .\n"

    def test_the_measured_config_loads_with_every_stage_but_the_rescore(
        self, tmp_path: Path
    ) -> None:
        """A recommended config that does not round-trip through the real loader is a
        suggestion nobody has run."""
        from reporadar.config import load_config

        CliRunner().invoke(cli, ["init", "--path", str(tmp_path), "--measured"])
        cfg = load_config(tmp_path / ".reporadar.yml")
        assert cfg.triage.enabled and not cfg.triage.finescale.enabled
        assert cfg.hyde.enabled and cfg.ranking.hybrid
        assert cfg.suggestions.provider == "claude"
        assert cfg.output.top_n == 15
        assert cfg.triage.top_k == 50
        # 1.5 since 2026-08-16, and it is 1.5 here because the HEADLINE was re-measured
        # there, not because the template already said so. The authority for this line is
        # BENCHMARK_HEADLINE, which audit_product_divergence.py checks field by field; this
        # assertion is the cheap smoke test that the preset still parses to it.
        assert cfg.ranking.w_embedding == 1.5

    def test_the_two_configs_are_actually_different_files(self, tmp_path: Path) -> None:
        """Mutation guard: if --measured silently fell back to the default template, every
        assertion above about stages would fail, but a future refactor could make them
        both write the measured one and nothing would notice."""
        from reporadar.config import default_config_yaml, measured_config_yaml

        assert default_config_yaml() != measured_config_yaml()
        assert "enabled: true" not in default_config_yaml()
        assert "enabled: true" in measured_config_yaml()


class TestProfileCommand:
    def test_prints_keywords(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        runner = CliRunner()
        result = runner.invoke(cli, ["profile", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "Keywords (TF-IDF):" in result.output
        assert "Anchors (packages):" in result.output
        assert "Inferred domains:" in result.output

    def test_empty_repo(self, tmp_path: Path) -> None:
        config_file = tmp_path / ".reporadar.yml"
        config_file.write_text(f"repo_path: {tmp_path}\n", encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(cli, ["profile", "--config", str(config_file)])

        assert result.exit_code == 0
        assert "(none found)" in result.output

    def test_suggests_a_domain_source_for_a_bio_repo(self, tmp_path: Path) -> None:
        (tmp_path / "README.md").write_text(
            "# scRNA tooling\n\nSingle-cell RNA sequencing and genome analysis.\n",
            encoding="utf-8",
        )
        (tmp_path / "requirements.txt").write_text("scanpy\nanndata\n", encoding="utf-8")
        config_file = tmp_path / ".reporadar.yml"
        config_file.write_text(f"repo_path: {tmp_path}\nsources: [arxiv]\n", encoding="utf-8")

        result = CliRunner().invoke(cli, ["profile", "--config", str(config_file)])

        assert result.exit_code == 0
        assert "Consider adding 'europepmc'" in result.output
        # The measured COST travels with the suggestion, not only the benefit.
        assert "competes for digest slots" in result.output
        # A suggestion, not an activation: the config is untouched.
        assert "europepmc" not in config_file.read_text(encoding="utf-8")

    def test_no_suggestion_when_the_source_is_already_enabled(self, tmp_path: Path) -> None:
        (tmp_path / "README.md").write_text(
            "# scRNA tooling\n\nSingle-cell RNA sequencing and genome analysis.\n",
            encoding="utf-8",
        )
        (tmp_path / "requirements.txt").write_text("scanpy\nanndata\n", encoding="utf-8")
        config_file = tmp_path / ".reporadar.yml"
        config_file.write_text(
            f"repo_path: {tmp_path}\nsources: [arxiv, europepmc]\n", encoding="utf-8"
        )

        result = CliRunner().invoke(cli, ["profile", "--config", str(config_file)])

        assert result.exit_code == 0
        assert "Consider adding" not in result.output


class TestUpdateCommand:
    @patch("reporadar.pipeline.collect_papers")
    def test_full_pipeline(self, mock_collect: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        now = datetime.now(UTC).isoformat()
        mock_collect.return_value = [
            {
                "arxiv_id": "2401.99999v1",
                "title": "Mock Paper",
                "authors": ["Test Author"],
                "abstract": "A test abstract about retrieval.",
                "categories": ["cs.CL"],
                "published": now,
                "updated": None,
                "url": "http://arxiv.org/abs/2401.99999v1",
                "pdf_url": None,
                "matched_query": "all:test",
            },
        ]

        runner = CliRunner()
        result = runner.invoke(cli, ["update", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "Profiling repo:" in result.output
        assert "Fetching papers" in result.output
        assert "Scoring papers" in result.output
        assert "Done!" in result.output
        assert (repo / ".reporadar" / "papers.db").exists()

        # The list is the ranking. With a gate it can name a paper that the gate has rejected.
        assert "Top papers:" in result.output
        with (repo / ".reporadar.yml").open("a", encoding="utf-8") as config:
            config.write("triage: {enabled: true}\n")
        gated = runner.invoke(cli, ["update", "--config", str(repo / ".reporadar.yml")])
        assert "Highest-ranked, before the gate:" in gated.output
        assert "Top papers:" not in gated.output

    @patch("reporadar.pipeline.collect_papers")
    @patch("reporadar.citations.fetch_references")
    def test_citation_proximity_wiring(
        self, mock_refs: MagicMock, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        # Pins the versioned(citing)-vs-base(cited) id contract end-to-end through
        # the update -> fetch_references -> find_citation_links -> save_citations chain.
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "  w_recency: 0.3\n", "  w_recency: 0.3\n  w_citation_proximity: 5.0\n"
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db) as store:
            store.star_paper("2401.00099v1")  # the seed

        mock_collect.return_value = [
            {
                "arxiv_id": "2402.00001v1",
                "title": "Extends It",
                "authors": ["A"],
                "abstract": "builds on prior work",
                "categories": ["cs.CL"],
                "published": datetime.now(UTC).isoformat(),
                "updated": None,
                "url": "http://arxiv.org/abs/2402.00001v1",
                "pdf_url": None,
                "matched_query": "all:test",
            }
        ]
        mock_refs.return_value = {"2402.00001v1": ["2401.00099"]}

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "cite work you starred" in result.output
        with PaperStore(db) as store:
            assert store.get_citations_for(["2402.00001v1"]) == {"2402.00001v1": ["2401.00099"]}

    @patch("reporadar.pipeline.collect_papers")
    @patch("reporadar.sources.s2_recommendations.fetch_recommendations")
    def test_recommendations_wiring(
        self, mock_recs: MagicMock, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        # Pins the seed contract: stars/high ratings are positives, low ratings are
        # negatives, and a low rating beats an implicit star for the same paper.
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8") + "recommendations:\n  enabled: true\n",
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db) as store:
            store.save_rating("2401.00010v1", 5)  # positive
            store.save_rating("2401.00011v1", 1)  # negative
            store.star_paper("2401.00012v1")  # positive (starred)
            store.star_paper("2401.00011v1")  # starred AND disliked -> negative wins

        mock_collect.return_value = [
            {
                "arxiv_id": "2402.00001v1",
                "title": "Fetched",
                "authors": ["A"],
                "abstract": "retrieval",
                "categories": ["cs.CL"],
                "published": datetime.now(UTC).isoformat(),
                "updated": None,
                "url": "http://arxiv.org/abs/2402.00001v1",
                "pdf_url": None,
                "matched_query": "all:test",
            }
        ]
        mock_recs.return_value = [
            {
                "arxiv_id": "2403.00002v1",
                "title": "Recommended",
                "authors": ["B"],
                "abstract": "retrieval augmented generation",
                "categories": [],
                "published": datetime.now(UTC).isoformat(),
                "updated": None,
                "url": "http://arxiv.org/abs/2403.00002v1",
                "pdf_url": None,
                "matched_query": "recommendation",
            }
        ]

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        mock_recs.assert_called_once()
        positives, negatives = mock_recs.call_args[0][0], mock_recs.call_args[0][1]
        assert "2401.00010v1" in positives and "2401.00012v1" in positives
        assert "2401.00011v1" in negatives
        assert "2401.00011v1" not in positives  # low rating beats the star
        # The recommended paper is stored and scored alongside the fetched one.
        with PaperStore(db) as store:
            assert store.get_paper("2403.00002v1") is not None

    @patch("reporadar.pipeline.collect_papers")
    @patch("reporadar.specter.fetch_specter_vectors")
    def test_specter_wiring(
        self, mock_vectors: MagicMock, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        import numpy as np

        from reporadar.specter import SPECTER_DIM

        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "  w_recency: 0.3\n", "  w_recency: 0.3\n  w_specter: 5.0\n"
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        seed_paper = {
            "arxiv_id": "2401.00050v1",
            "title": "Seed",
            "authors": ["A"],
            "abstract": "seed",
            "categories": ["cs.CL"],
            "published": datetime.now(UTC).isoformat(),
            "updated": None,
            "url": "http://arxiv.org/abs/2401.00050v1",
            "pdf_url": None,
        }
        with PaperStore(db) as store:
            store.upsert_paper(seed_paper)
            store.star_paper("2401.00050v1")  # the liked paper -> query centroid

        def _vec(first: float, second: float) -> np.ndarray:
            out = np.zeros(SPECTER_DIM, dtype=np.float32)
            out[0], out[1] = first, second
            return out

        # At least _MIN_POOL papers with a real spread — below that the component
        # is intentionally dropped rather than amplifying noise.
        near = {**seed_paper, "arxiv_id": "2402.00001v1", "title": "Near"}
        mid = {**seed_paper, "arxiv_id": "2402.00003v1", "title": "Mid"}
        far = {**seed_paper, "arxiv_id": "2402.00002v1", "title": "Far"}
        mock_collect.return_value = [near, mid, far]
        shapes = {
            "2402.00001v1": _vec(1.0, 0.0),
            "2402.00003v1": _vec(1.0, 0.6),
            "2402.00002v1": _vec(0.0, 1.0),
        }
        mock_vectors.side_effect = lambda ids, api_key=None: {
            aid: shapes.get(aid, _vec(1.0, 0.0)) for aid in ids
        }

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "SPECTER2" in result.output
        with PaperStore(db) as store:
            run_id = store.get_last_run()["run_id"]
            by_id = {s["arxiv_id"]: s for s in store.get_scores_for_run(run_id)}
            # The paper aligned with the starred seed scores 1.0; the other 0.0.
            assert by_id["2402.00001v1"]["specter_score"] == 1.0
            assert by_id["2402.00002v1"]["specter_score"] == 0.0

    @patch("reporadar.pipeline.collect_papers")
    def test_community_wiring_uses_cached_upvotes(
        self, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        # _setup_repo already sets enrichment.provider to "off", which is the point:
        # ranking reads upvotes cached by an *earlier* run, since enrichment (stage 9)
        # happens after ranking (stage 8).
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "  w_recency: 0.3\n", "  w_recency: 0.3\n  w_community: 5.0\n"
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        popular, quiet, unseen = (
            _community_paper("2402.00001v1"),
            _community_paper("2402.00002v1"),
            _community_paper("2402.00003v1"),
        )
        with PaperStore(db) as store:
            for paper in (popular, quiet):
                store.upsert_paper(paper)
            store.save_enrichments(
                {
                    "2402.00001v1": {"arxiv_id": "2402.00001v1", "upvotes": 200},
                    "2402.00002v1": {"arxiv_id": "2402.00002v1", "upvotes": 2},
                }
            )
        mock_collect.return_value = [popular, quiet, unseen]

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "Community signal" in result.output
        with PaperStore(db) as store:
            run_id = store.get_last_run()["run_id"]
            by_id = {s["arxiv_id"]: s for s in store.get_scores_for_run(run_id)}
        assert by_id["2402.00001v1"]["community_score"] == 1.0  # the run's leader
        assert 0.0 < by_id["2402.00002v1"]["community_score"] < 1.0
        # Never enriched -> absent signal, not a zero, so it outranks the paper
        # HF *did* see but that barely anyone upvoted.
        assert by_id["2402.00003v1"]["community_score"] is None
        assert by_id["2402.00003v1"]["score_total"] > by_id["2402.00002v1"]["score_total"]

    @patch("reporadar.pipeline.collect_papers")
    def test_feedback_tuning_preserves_non_learned_weights(
        self, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        """Feedback tuning must not silently disable the optional components.

        The weight rebuild used to enumerate fields by hand, so each newly added
        component was dropped exactly when ratings existed to tune on.

        Asserts on *score ordering*, not on the recorded ``community_score``: that
        value is stored whenever the signal exists, regardless of the weight, so an
        assertion on it would pass with the bug reinstated (verified — reverting to
        the hand-written rebuild leaves such an assertion green).
        """
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "  w_recency: 0.3\n",
                "  w_recency: 0.3\n  w_community: 5.0\n"
                "feedback:\n  enabled: true\n  min_ratings: 2\n",
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        upvoted, quiet = _community_paper("2402.00001v1"), _community_paper("2402.00002v1")
        with PaperStore(db) as store:
            store.upsert_paper(upvoted)
            store.upsert_paper(quiet)
            # Two enriched papers with different counts: the weight has to be in the
            # weighted sum for their totals to differ at all.
            store.save_enrichments(
                {
                    "2402.00001v1": {"arxiv_id": "2402.00001v1", "upvotes": 500},
                    "2402.00002v1": {"arxiv_id": "2402.00002v1", "upvotes": 1},
                }
            )
            # Enough ratings to trip feedback.min_ratings and rebuild the config.
            for i, rating in enumerate((5, 1, 4), start=10):
                aid = f"2401.000{i}v1"
                store.upsert_paper(_community_paper(aid))
                prev_run = store.record_run(["q"], 1, 0)
                store.save_scores(
                    prev_run, [{"arxiv_id": aid, "score_total": 0.5, "keyword_score": 0.5}]
                )
                store.save_rating(aid, rating)
        mock_collect.return_value = [upvoted, quiet]

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path), "-v"])

        assert result.exit_code == 0
        # -v proves the rebuild actually happened; without it this test would pass
        # vacuously whenever feedback tuning silently bailed out.
        assert "adjusted ranking weights" in result.output
        with PaperStore(db) as store:
            run_id = store.get_last_run()["run_id"]
            by_id = {s["arxiv_id"]: s for s in store.get_scores_for_run(run_id)}
        # Same title/abstract/date, so every other component ties: the totals can
        # only differ if w_community survived the feedback rebuild.
        assert by_id["2402.00001v1"]["community_score"] == 1.0
        assert by_id["2402.00002v1"]["community_score"] < 1.0
        assert by_id["2402.00001v1"]["score_total"] > by_id["2402.00002v1"]["score_total"]

    @patch("reporadar.signals.integrity.fetch_comments")
    @patch("reporadar.pipeline.collect_papers")
    def test_integrity_demotes_and_records_a_withdrawn_paper(
        self, mock_collect: MagicMock, mock_comments: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "signals:\n  integrity: false\n", "signals:\n  integrity: true\n"
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        withdrawn, clean = _community_paper("2607.00001v1"), _community_paper("2607.00002v1")
        mock_collect.return_value = [withdrawn, clean]
        mock_comments.return_value = {
            "2607.00001v1": "Withdrawn by the authors due to an error in Theorem 2",
            "2607.00002v1": "10 pages, 3 figures",
        }

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "withdrawn by their authors" in result.output.lower()
        with PaperStore(db) as store:
            run_id = store.get_last_run()["run_id"]
            by_id = {s["arxiv_id"]: s for s in store.get_scores_for_run(run_id)}
            signals = store.get_signals(["2607.00001v1", "2607.00002v1"], "withdrawn")
        # Same title/abstract/date, so only the penalty can separate them.
        assert by_id["2607.00001v1"]["score_total"] < by_id["2607.00002v1"]["score_total"]
        assert signals["2607.00001v1"]["value"] == "comment"
        # The clean paper is recorded as checked-with-no-notice (a NULL value), so the
        # next run can skip it — that is not the same as being flagged.
        assert signals["2607.00002v1"]["value"] is None

    @patch("reporadar.signals.integrity.fetch_comments")
    @patch("reporadar.pipeline.collect_papers")
    def test_integrity_failure_does_not_break_the_run(
        self, mock_collect: MagicMock, mock_comments: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "signals:\n  integrity: false\n", "signals:\n  integrity: true\n"
            ),
            encoding="utf-8",
        )
        mock_collect.return_value = [_community_paper("2607.00001v1")]
        mock_comments.side_effect = RuntimeError("arXiv unreachable")

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "Integrity check failed" in result.output

    @patch("reporadar.signals.integrity.fetch_comments")
    @patch("reporadar.pipeline.collect_papers")
    def test_an_arxiv_outage_is_reported_not_hidden(
        self, mock_collect: MagicMock, mock_comments: MagicMock, tmp_path: Path
    ) -> None:
        """fetch_comments swallows per-batch failures and returns what it got.

        So an outage returns {} without raising, and the run would otherwise print a
        clean "no withdrawn papers" while having checked nothing.
        """
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "signals:\n  integrity: false\n", "signals:\n  integrity: true\n"
            ),
            encoding="utf-8",
        )
        mock_collect.return_value = [_community_paper("2607.00001v1")]
        mock_comments.return_value = {}  # what an outage looks like from here

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "could not reach arXiv" in result.output

    @patch("reporadar.signals.integrity.fetch_comments")
    @patch("reporadar.pipeline.collect_papers")
    def test_local_fallback_flags_a_paper_arxiv_cannot_resolve(
        self, mock_collect: MagicMock, mock_comments: MagicMock, tmp_path: Path
    ) -> None:
        # A notice in the stored abstract needs no network, so it must cover papers
        # from non-arXiv sources too — whose synthetic ids the API cannot resolve.
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "signals:\n  integrity: false\n", "signals:\n  integrity: true\n"
            ),
            encoding="utf-8",
        )
        paper = _community_paper("ss:987654")
        paper["abstract"] = "This paper has been withdrawn by the authors."
        mock_collect.return_value = [paper]
        mock_comments.return_value = {}

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "withdrawn by their authors" in result.output.lower()
        # A synthetic id must not be queued for a lookup it can never satisfy.
        mock_comments.assert_not_called()

    @patch("reporadar.signals.integrity.fetch_comments")
    @patch("reporadar.pipeline.collect_papers")
    def test_integrity_skips_recently_checked_papers(
        self, mock_collect: MagicMock, mock_comments: MagicMock, tmp_path: Path
    ) -> None:
        """The recheck must be bounded by checked_at, not re-run over everything.

        arXiv wants 3s between requests, so an unbounded pass over a --foundational
        store would spend minutes per run on a signal that fires for under 1% of
        papers. A stored (clean) result from today means no lookup at all.
        """
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "signals:\n  integrity: false\n", "signals:\n  integrity: true\n"
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        paper = _community_paper("2607.00001v1")
        with PaperStore(db) as store:
            store.upsert_paper(paper)
            store.save_signals([("2607.00001v1", "withdrawn", None, None)])  # checked, clean
        mock_collect.return_value = [paper]

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        mock_comments.assert_not_called()
        assert "0 looked up" in result.output

    @patch("reporadar.signals.integrity.fetch_comments")
    @patch("reporadar.pipeline.collect_papers")
    def test_a_previously_flagged_paper_stays_demoted_without_a_refetch(
        self, mock_collect: MagicMock, mock_comments: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "signals:\n  integrity: false\n", "signals:\n  integrity: true\n"
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        flagged, clean = _community_paper("2607.00001v1"), _community_paper("2607.00002v1")
        with PaperStore(db) as store:
            store.upsert_paper(flagged)
            store.upsert_paper(clean)
            store.save_signals(
                [
                    ("2607.00001v1", "withdrawn", "comment", None),
                    ("2607.00002v1", "withdrawn", None, None),
                ]
            )
        mock_collect.return_value = [flagged, clean]

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        mock_comments.assert_not_called()
        with PaperStore(db) as store:
            run_id = store.get_last_run()["run_id"]
            by_id = {s["arxiv_id"]: s for s in store.get_scores_for_run(run_id)}
        assert by_id["2607.00001v1"]["score_total"] < by_id["2607.00002v1"]["score_total"]

    @patch("reporadar.signals.hn.fetch_attention")
    @patch("reporadar.pipeline.collect_papers")
    def test_hackernews_wiring(
        self, mock_collect: MagicMock, mock_attention: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8")
            .replace("  w_recency: 0.3\n", "  w_recency: 0.3\n  w_attention: 5.0\n")
            .replace("  integrity: false\n", "  integrity: false\n  hackernews: true\n"),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        discussed, quiet = _community_paper("2607.00001v1"), _community_paper("2607.00002v1")
        mock_collect.return_value = [discussed, quiet]
        mock_attention.return_value = {
            "2607.00001v1": {
                "points": 1351,
                "comments": 1056,
                "story_url": "https://news.ycombinator.com/item?id=42823568",
                "title": "A Story",
                "submissions": 1,
            }
        }

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path)])

        assert result.exit_code == 0
        assert "Hacker News" in result.output
        with PaperStore(db) as store:
            run_id = store.get_last_run()["run_id"]
            by_id = {s["arxiv_id"]: s for s in store.get_scores_for_run(run_id)}
            signals = store.get_signals(["2607.00001v1"], "hn")
        assert by_id["2607.00001v1"]["attention_score"] == 1.0
        # Never discussed -> absent signal, so it must not be scored 0 and sink.
        assert by_id["2607.00002v1"]["attention_score"] is None
        assert by_id["2607.00001v1"]["score_total"] > by_id["2607.00002v1"]["score_total"]
        assert signals["2607.00001v1"]["value"] == "1351"
        assert signals["2607.00001v1"]["detail"].endswith("42823568")

    @patch("reporadar.pipeline.collect_papers")
    def test_no_papers_found(self, mock_collect: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        mock_collect.return_value = []

        runner = CliRunner()
        result = runner.invoke(cli, ["update", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "No new papers found" in result.output

    @patch("reporadar.pipeline.collect_papers")
    def test_collection_error(self, mock_collect: MagicMock, tmp_path: Path) -> None:
        from reporadar.collector import CollectionError

        repo = _setup_repo(tmp_path)
        mock_collect.side_effect = CollectionError("network down")

        runner = CliRunner()
        result = runner.invoke(cli, ["update", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 1
        assert "Failed to fetch papers" in result.output

    @patch("reporadar.pipeline.collect_papers")
    def test_explain_flag(self, mock_collect: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        now = datetime.now(UTC).isoformat()
        mock_collect.return_value = [
            {
                "arxiv_id": "2401.99999v1",
                "title": "Mock Paper on Retrieval",
                "authors": ["Test Author"],
                "abstract": "A test abstract about retrieval and transformers.",
                "categories": ["cs.CL"],
                "published": now,
                "updated": None,
                "url": "http://arxiv.org/abs/2401.99999v1",
                "pdf_url": None,
                "matched_query": "all:test",
            },
        ]

        runner = CliRunner()
        result = runner.invoke(
            cli, ["update", "--config", str(repo / ".reporadar.yml"), "--explain"]
        )

        assert result.exit_code == 0
        assert "Score explanations:" in result.output
        assert "keyword" in result.output
        assert "category" in result.output
        assert "recency" in result.output

    @patch("reporadar.pipeline.collect_papers")
    def test_explain_uses_the_feedback_tuned_weights(
        self, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        # With feedback on, the scores come from adjusted weights; explaining them
        # with the file's weights printed contributions that didn't sum to the total.
        repo = _setup_repo(tmp_path)
        cfg_path = repo / ".reporadar.yml"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace(
                "  w_recency: 0.3\n",
                "  w_recency: 0.3\nfeedback:\n  enabled: true\n  min_ratings: 2\n",
            ),
            encoding="utf-8",
        )
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        target = _community_paper("2402.00001v1")
        with PaperStore(db) as store:
            store.upsert_paper(target)
            for i, rating in enumerate((5, 1, 4), start=10):
                aid = f"2401.000{i}v1"
                store.upsert_paper(_community_paper(aid))
                prev_run = store.record_run(["q"], 1, 0)
                store.save_scores(
                    prev_run, [{"arxiv_id": aid, "score_total": 0.5, "keyword_score": 0.5}]
                )
                store.save_rating(aid, rating)
        mock_collect.return_value = [target]

        result = CliRunner().invoke(cli, ["update", "--config", str(cfg_path), "--explain", "-v"])

        assert result.exit_code == 0
        assert "adjusted ranking weights" in result.output  # tuning really ran
        # The untuned weights are 1.00/0.50/0.30; the tuned ones differ, so the
        # explanation must not be printing the config's defaults.
        explanation = result.output[result.output.index("Score explanations:") :]
        assert "1.00 *" not in explanation

    @patch("reporadar.pipeline.collect_papers")
    def test_score_distribution_shown(self, mock_collect: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        now = datetime.now(UTC).isoformat()
        mock_collect.return_value = [
            {
                "arxiv_id": "2401.99999v1",
                "title": "Mock Paper",
                "authors": ["Test Author"],
                "abstract": "A test abstract about retrieval.",
                "categories": ["cs.CL"],
                "published": now,
                "updated": None,
                "url": "http://arxiv.org/abs/2401.99999v1",
                "pdf_url": None,
                "matched_query": "all:test",
            },
        ]

        runner = CliRunner()
        result = runner.invoke(cli, ["update", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "Score stats:" in result.output
        assert "mean=" in result.output
        assert "median=" in result.output

    @patch("reporadar.pipeline.collect_papers")
    def test_no_queries(self, mock_collect: MagicMock, tmp_path: Path) -> None:
        # Empty repo with no README — profiler finds no keywords
        config_file = tmp_path / ".reporadar.yml"
        config_file.write_text(
            f"repo_path: {tmp_path}\narxiv:\n  categories: []\nqueries:\n  seed: []\n",
            encoding="utf-8",
        )

        runner = CliRunner()
        result = runner.invoke(cli, ["update", "--config", str(config_file)])

        assert result.exit_code == 0
        assert "No queries to run" in result.output


class TestDigestCommand:
    def test_generates_digest(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(cli, ["digest", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "Digest written to" in result.output
        assert (repo / "digest.md").exists()

        content = (repo / "digest.md").read_text(encoding="utf-8")
        assert "RepoRadar Digest" in content
        assert "Test Paper on RAG" in content

    def test_html_format(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "digest",
                "--config",
                str(repo / ".reporadar.yml"),
                "--format",
                "html",
            ],
        )

        assert result.exit_code == 0
        assert (repo / "digest.html").exists()

    def test_custom_output(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)
        out = tmp_path / "custom" / "output.md"

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "digest",
                "--config",
                str(repo / ".reporadar.yml"),
                "-o",
                str(out),
            ],
        )

        assert result.exit_code == 0
        assert out.exists()

    def test_diff_flag(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "digest",
                "--config",
                str(repo / ".reporadar.yml"),
                "--diff",
            ],
        )

        assert result.exit_code == 0
        assert "Digest written to" in result.output
        content = (repo / "digest.md").read_text(encoding="utf-8")
        # All papers should be [NEW] since there's only one run
        assert "[NEW]" in content

    def test_no_database(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)

        runner = CliRunner()
        result = runner.invoke(cli, ["digest", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 1
        assert "No database found" in result.output

    def test_no_runs(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        # Create empty DB with no runs
        db_path = repo / ".reporadar" / "papers.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db_path):
            pass

        runner = CliRunner()
        result = runner.invoke(cli, ["digest", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 1
        assert "No runs found" in result.output


class TestOpenCommand:
    @patch("reporadar.cli.webbrowser.open")
    def test_opens_papers(self, mock_open: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "open",
                "--config",
                str(repo / ".reporadar.yml"),
                "-n",
                "1",
            ],
        )

        assert result.exit_code == 0
        assert "Opening:" in result.output
        assert "Opened 1 papers" in result.output
        mock_open.assert_called_once()

    @patch("reporadar.cli.webbrowser.open")
    def test_default_top_5(self, mock_open: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "open",
                "--config",
                str(repo / ".reporadar.yml"),
            ],
        )

        assert result.exit_code == 0
        assert mock_open.call_count == 2  # only 2 papers in seeded DB

    def test_no_database(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)

        runner = CliRunner()
        result = runner.invoke(cli, ["open", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 1
        assert "No database found" in result.output

    def test_no_runs(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        db_path = repo / ".reporadar" / "papers.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db_path):
            pass

        runner = CliRunner()
        result = runner.invoke(cli, ["open", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 1
        assert "No runs found" in result.output


class TestOpenFollowsTheDigest:
    """Opening a paper stars it, and a star steers later runs. The command took the run's raw
    order, so it opened and starred papers the gate had rejected."""

    @staticmethod
    def _opened(repo: Path, *args: str) -> tuple[list[str], str, set[str]]:
        with patch("reporadar.cli.webbrowser.open"):
            result = CliRunner().invoke(
                cli, ["open", "--config", str(repo / ".reporadar.yml"), *args]
            )
        assert result.exit_code == 0, result.output
        titles = [
            line.removeprefix("Opening: ")
            for line in result.output.splitlines()
            if line.startswith("Opening: ")
        ]
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            starred = set(store.get_starred_papers())
        return titles, result.output, starred

    def test_with_the_gate_on_it_opens_top_picks(self, tmp_path: Path) -> None:
        titles, output, starred = self._opened(TestGhIssuesAreTopPicks()._repo(tmp_path))
        assert titles == ["Useful", "Cleared the rescore"]
        assert starred == {"2401.00006v1", "2401.00005v1"}
        assert "Opened 2 papers" in output

    def test_top_is_a_limit(self, tmp_path: Path) -> None:
        titles, _, _ = self._opened(TestGhIssuesAreTopPicks()._repo(tmp_path), "--top", "1")
        assert titles == ["Useful"]

    @pytest.mark.parametrize("top", ["0", "-1"])
    def test_a_limit_below_one_is_refused(self, tmp_path: Path, top: str) -> None:
        """Zero said that there were no Top Picks, and -1 opened all but the last."""
        repo = TestGhIssuesAreTopPicks()._repo(tmp_path)
        with patch("reporadar.cli.webbrowser.open") as browser:
            result = CliRunner().invoke(
                cli, ["open", "--config", str(repo / ".reporadar.yml"), "--top", top]
            )
        assert result.exit_code == 2
        browser.assert_not_called()

    def test_without_a_gate_the_lower_tiers_follow(self, tmp_path: Path) -> None:
        """Only a lower score separates them then. Withdrawn and cited papers stay out."""
        repo = TestGhIssuesAreTopPicks()._repo(tmp_path, gate=False)
        config = repo / ".reporadar.yml"
        config.write_text(
            config.read_text(encoding="utf-8").replace("top_n: 4", "top_n: 15"), encoding="utf-8"
        )
        titles, _, _ = self._opened(repo, "--top", "15")
        assert titles == [
            *("Rejected", "Held back by the rescore", "Cleared the rescore"),
            *("Useful", "Below the cut"),
        ]

    def test_a_gate_that_never_ran_opens_nothing_and_says_why(self, tmp_path: Path) -> None:
        tests = TestGhIssuesAreTopPicks()
        repo = tests._repo(tmp_path)
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            tests._store_run(store, gate=False)
        titles, output, starred = self._opened(repo)
        assert (titles, starred) == ([], set())
        assert "gate scored no papers" in output


class TestAnIdWithoutItsVersion:
    """arXiv papers are stored with a version. The README's example leaves it out, and so does
    everybody who types an id."""

    def test_rate(self, tmp_path: Path) -> None:
        config = str(_setup_repo(tmp_path) / ".reporadar.yml")
        _seed_db(tmp_path)
        result = CliRunner().invoke(cli, ["rate", "2401.00001", "5", "--config", config])
        assert result.exit_code == 0, result.output
        assert "Rated 2401.00001v1 = 5/5" in result.output
        with PaperStore(tmp_path / ".reporadar" / "papers.db") as store:
            assert store.get_all_ratings() == {"2401.00001v1": 5}

    @pytest.mark.parametrize("arxiv_id", ["2401.00001", "2401.00001v1"])
    def test_why_knows_a_paper_from_an_earlier_run(self, tmp_path: Path, arxiv_id: str) -> None:
        """It said "not in the store at all" of papers that were in the store."""
        config = str(_setup_repo(tmp_path) / ".reporadar.yml")
        _seed_db(tmp_path)
        with PaperStore(tmp_path / ".reporadar" / "papers.db") as store:
            later = store.record_run(["all:later"], papers_new=0, papers_seen=1)
            score = {"arxiv_id": "2401.00002v1", "score_total": 0.5, "matched_query": "all:later"}
            store.save_scores(later, [score])
        result = CliRunner().invoke(cli, ["why", arxiv_id, "--config", config])
        assert "not in this run's candidate pool" in result.output


class TestStatusCommand:
    def test_status_with_db_and_runs(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(cli, ["status", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "Repo path:" in result.output
        assert "Categories:" in result.output
        assert "DB size:" in result.output
        assert "Papers:" in result.output
        assert "Last run:" in result.output
        assert "New/seen:" in result.output

    def test_status_no_db(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)

        runner = CliRunner()
        result = runner.invoke(cli, ["status", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "No database found" in result.output

    def test_status_db_no_runs(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        db_path = repo / ".reporadar" / "papers.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db_path):
            pass

        runner = CliRunner()
        result = runner.invoke(cli, ["status", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "No runs yet" in result.output


class TestHistoryCommand:
    def test_history_with_runs(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(cli, ["history", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "Run" in result.output
        assert "New" in result.output

    def test_history_no_db(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)

        runner = CliRunner()
        result = runner.invoke(cli, ["history", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 1
        assert "No database found" in result.output

    def test_history_no_runs(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        db_path = repo / ".reporadar" / "papers.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db_path):
            pass

        runner = CliRunner()
        result = runner.invoke(cli, ["history", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "No runs found" in result.output

    def test_history_limit_flag(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        db_path = repo / ".reporadar" / "papers.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db_path) as store:
            for i in range(5):
                store.record_run([f"q{i}"], i, 0)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "history",
                "--config",
                str(repo / ".reporadar.yml"),
                "--limit",
                "2",
            ],
        )

        assert result.exit_code == 0
        # Should show header + separator + 2 data rows
        lines = [line for line in result.output.strip().split("\n") if line.strip()]
        # header + separator + 2 runs = 4 lines
        assert len(lines) == 4


class TestQueriesCommand:
    def test_shows_queries(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)

        runner = CliRunner()
        result = runner.invoke(cli, ["queries", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert "queries" in result.output.lower()

    def test_no_queries_message(self, tmp_path: Path) -> None:
        config_file = tmp_path / ".reporadar.yml"
        config_file.write_text(
            f"repo_path: {tmp_path}\narxiv:\n  categories: []\nqueries:\n  seed: []\n",
            encoding="utf-8",
        )

        runner = CliRunner()
        result = runner.invoke(cli, ["queries", "--config", str(config_file)])

        assert result.exit_code == 0
        assert "No queries generated" in result.output


class TestGhIssuesCommand:
    @patch("reporadar.gh_issues.check_gh_available", return_value=True)
    @patch("reporadar.gh_issues.create_issue")
    def test_dry_run_shows_preview(
        self, mock_create: MagicMock, mock_gh: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["gh-issues", "--config", str(repo / ".reporadar.yml"), "--dry-run"],
        )

        assert result.exit_code == 0
        assert "DRY RUN" in result.output
        mock_create.assert_not_called()

    @patch("reporadar.gh_issues.check_gh_available", return_value=True)
    @patch("reporadar.gh_issues.create_issue")
    def test_skips_already_exported(
        self, mock_create: MagicMock, mock_gh: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        # Mark all papers as already exported
        db_path = repo / ".reporadar" / "papers.db"
        with PaperStore(db_path) as store:
            store.record_export("2401.00001v1", "github_issue", "url1")
            store.record_export("2401.00002v1", "github_issue", "url2")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["gh-issues", "--config", str(repo / ".reporadar.yml")],
        )

        assert result.exit_code == 0
        assert "already been exported" in result.output
        mock_create.assert_not_called()

    @patch("reporadar.gh_issues.check_gh_available", return_value=False)
    def test_gh_not_available(self, mock_gh: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["gh-issues", "--config", str(repo / ".reporadar.yml")],
        )

        assert result.exit_code == 1
        assert "gh" in result.output.lower()


class TestGhIssuesAreTopPicks:
    """The Action promises "a GitHub Issue per new top pick". The command took the run's raw
    order instead, so it opened issues for papers the gate had scored 0, for withdrawn ones
    and for papers the repository already cites, and it opened five even when the digest
    recommended nothing."""

    # (id, title, heuristic score, gate score, fine-scale probability), best heuristic first.
    # `top_n` is 4, so "Useful" reaches the digest only if the gate's order is applied, and
    # the last one passes the gate but falls below the digest's cut.
    PAPERS = (
        ("2401.00001v1", "Rejected", 0.90, 0, None),
        ("2401.00002v1", "Withdrawn", 0.85, 3, None),
        ("2401.00003v1", "Already cited", 0.80, 3, None),
        ("2401.00004v1", "Held back by the rescore", 0.75, 2, 0.1),
        ("2401.00005v1", "Cleared the rescore", 0.70, 2, 0.9),
        ("2401.00006v1", "Useful", 0.30, 3, None),
        ("2401.00007v1", "Below the cut", 0.20, 2, 0.95),
    )

    def _repo(self, tmp_path: Path, *, gate: bool = True) -> Path:
        repo = _setup_repo(tmp_path)
        config = repo / ".reporadar.yml"
        text = config.read_text(encoding="utf-8").replace("top_n: 15", "top_n: 4")
        if gate:
            text += (
                "suggestions:\n  provider: openai\n  openai_api_key: test\n"
                "triage:\n  enabled: true\n"
            )
        config.write_text(text, encoding="utf-8")
        with (repo / "README.md").open("a", encoding="utf-8") as readme:
            readme.write("\nBuilds on https://arxiv.org/abs/2401.00003\n")
        (repo / ".reporadar").mkdir()
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            self._store_run(store, gate=gate)
        return repo

    def _store_run(self, store: PaperStore, *, gate: bool = True, version: str = "v1") -> None:
        papers = [(a.replace("v1", version), *rest) for a, *rest in self.PAPERS]
        store.upsert_papers(
            [
                {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "authors": ["A"],
                    "abstract": "An abstract.",
                    "categories": ["cs.CL"],
                    "published": datetime.now(UTC).isoformat(),
                    "updated": None,
                    "url": f"http://arxiv.org/abs/{arxiv_id}",
                    "pdf_url": None,
                }
                for arxiv_id, title, *_ in papers
            ]
        )
        store.save_signals([(f"2401.00002{version}", "withdrawn", "comment", None)])
        run_id = store.record_run(["q"], papers_new=len(papers), papers_seen=0)
        store.save_scores(
            run_id,
            [
                {
                    "arxiv_id": arxiv_id,
                    "score_total": score,
                    "keyword_score": score,
                    "category_score": 0.0,
                    "recency_score": 0.0,
                    "matched_query": "q",
                }
                for arxiv_id, _title, score, *_ in papers
            ],
        )
        if gate:
            store.save_llm_scores(
                run_id, {a: {"llm_score": llm, "llm_reason": "r"} for a, _t, _s, llm, _p in papers}
            )
            store.save_finescale_scores(
                run_id,
                {a: {"finescale": 9 * p, "finescale_p": p} for a, _t, _s, _l, p in papers if p},
            )

    @staticmethod
    def _issues(repo: Path, *args: str) -> tuple[list[str], str]:
        """Titles of the issues the command opens, and what it prints."""
        with (
            patch("reporadar.gh_issues.check_gh_available", return_value=True),
            patch(
                "reporadar.gh_issues.create_issue", return_value="https://example.test/1"
            ) as create,
        ):
            result = CliRunner().invoke(
                cli, ["gh-issues", "--config", str(repo / ".reporadar.yml"), *args]
            )
        assert result.exit_code == 0, result.output
        titles = [c.args[0]["title"].removeprefix("[RepoRadar] ") for c in create.call_args_list]
        return titles, result.output

    @pytest.mark.parametrize(
        ("gate", "expected"),
        [
            (True, ["Useful", "Cleared the rescore"]),
            # The default configuration: no gate and no LLM provider.
            (False, ["Rejected", "Held back by the rescore", "Cleared the rescore"]),
        ],
    )
    def test_they_are_the_papers_rr_digest_recommends(
        self, tmp_path: Path, gate: bool, expected: list[str]
    ) -> None:
        repo = self._repo(tmp_path, gate=gate)
        with patch(
            "reporadar.llm_suggestions.generate_llm_suggestions", return_value=["idea"]
        ) as model:
            rendered = CliRunner().invoke(
                cli, ["digest", "--config", str(repo / ".reporadar.yml"), "--format", "json"]
            )
        assert rendered.exit_code == 0, rendered.output
        assert model.called is gate
        if gate:
            assert model.call_args.args[1].prose, "the prompt needs the full profile"
        digest = json.loads((repo / "digest.json").read_text(encoding="utf-8"))

        titles, _ = self._issues(repo)
        assert titles == [p["title"] for p in digest["top_picks"]]
        assert titles == expected
        assert [p["title"] for p in digest["already_cited"]] == ["Already cited"]

    def test_citations_are_read_without_parsing_the_project(self, tmp_path: Path) -> None:
        """Rendering a stored run needs no manifests, so a broken one must not stop it."""
        repo = self._repo(tmp_path, gate=False)
        (repo / "pyproject.toml").write_text("not [toml", encoding="utf-8")
        rendered = CliRunner().invoke(cli, ["digest", "--config", str(repo / ".reporadar.yml")])
        assert rendered.exit_code == 0, rendered.output
        assert "Already cited" in (repo / "digest.md").read_text(encoding="utf-8")

    def test_rr_archive_counts_the_same_top_picks(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path, gate=False)
        archived = CliRunner().invoke(
            cli,
            [
                *("archive", "--config", str(repo / ".reporadar.yml")),
                *("--archive-dir", str(tmp_path / "archive")),
            ],
        )
        assert archived.exit_code == 0, archived.output
        manifest = json.loads((tmp_path / "archive" / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert [entry["top_picks"] for entry in manifest] == [len(self._issues(repo)[0])] == [3]

    def test_top_takes_the_best_of_them(self, tmp_path: Path) -> None:
        titles, _ = self._issues(self._repo(tmp_path), "--top", "1")
        assert titles == ["Useful"]

    def test_a_second_call_opens_nothing_weaker(self, tmp_path: Path) -> None:
        """Skipping exported papers used to walk further down the ranking on every call."""
        repo = self._repo(tmp_path)
        self._issues(repo)
        titles, output = self._issues(repo)
        assert titles == []
        assert "already been exported" in output

    def test_a_new_version_of_a_paper_is_not_a_new_paper(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        self._issues(repo)
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            self._store_run(store, version="v2")
        titles, _ = self._issues(repo)
        assert titles == []

    def test_each_issue_is_recorded_as_it_opens(self, tmp_path: Path) -> None:
        """Recording the batch at the end lost all of it when the run died partway, and the next
        run opened the same issues again."""
        repo = self._repo(tmp_path)
        with (
            patch("reporadar.gh_issues.check_gh_available", return_value=True),
            patch(
                "reporadar.gh_issues.create_issue",
                side_effect=["https://example.test/1", KeyboardInterrupt],
            ),
        ):
            CliRunner().invoke(cli, ["gh-issues", "--config", str(repo / ".reporadar.yml")])
        titles, _ = self._issues(repo)
        assert titles == ["Cleared the rescore"]

    def test_an_issue_that_could_not_be_created_is_a_failure(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        with (
            patch("reporadar.gh_issues.check_gh_available", return_value=True),
            patch("reporadar.gh_issues.create_issue", side_effect=["https://example.test/1", None]),
        ):
            result = CliRunner().invoke(
                cli, ["gh-issues", "--config", str(repo / ".reporadar.yml")]
            )
        assert result.exit_code == 1
        assert "1 of 2 issues could not be created" in result.output
        titles, _ = self._issues(repo)
        assert titles == ["Cleared the rescore"], "the next run tries it again, and only it"

    @pytest.mark.parametrize("top", ["0", "-1"])
    def test_top_must_be_positive(self, tmp_path: Path, top: str) -> None:
        """-1 opened all but the last one."""
        repo = self._repo(tmp_path)
        result = CliRunner().invoke(
            cli, ["gh-issues", "--config", str(repo / ".reporadar.yml"), "--dry-run", "--top", top]
        )
        assert result.exit_code == 2

    def test_a_run_with_no_top_picks_opens_no_issues(self, tmp_path: Path) -> None:
        """Without the gate too: the digest's own threshold decides, not "the best five"."""
        repo = self._repo(tmp_path, gate=False)
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            run_id = store.record_run(["q"], papers_new=0, papers_seen=1)
            store.save_scores(
                run_id,
                [
                    {
                        "arxiv_id": "2401.00001v1",
                        "score_total": 0.45,
                        "keyword_score": 0.45,
                        "category_score": 0.0,
                        "recency_score": 0.0,
                        "matched_query": "q",
                    }
                ],
            )
        titles, output = self._issues(repo)
        assert titles == []
        assert "No Top Picks in this run" in output

    def test_a_gate_that_never_ran_is_not_reported_as_a_verdict(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            self._store_run(store, gate=False)
        titles, output = self._issues(repo)
        assert titles == []
        assert "gate scored no papers" in output

    def test_a_gate_that_rejected_everything_is(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            self._store_run(store, gate=False)
            last_run = store.get_last_run()
            assert last_run is not None
            store.save_llm_scores(
                last_run["run_id"], {a: {"llm_score": 0} for a, *_ in self.PAPERS}
            )
        titles, output = self._issues(repo)
        assert titles == []
        assert "No Top Picks in this run" in output


class TestNotifyCommand:
    @patch("reporadar.notify.dispatch_notification", return_value=True)
    def test_success(self, mock_dispatch: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["notify", "--config", str(repo / ".reporadar.yml"), "--channel", "shell"],
        )

        assert result.exit_code == 0
        assert "Notification sent" in result.output

    def test_no_database(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["notify", "--config", str(repo / ".reporadar.yml"), "--channel", "shell"],
        )

        assert result.exit_code == 1
        assert "No database found" in result.output

    def test_no_runs(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        db_path = repo / ".reporadar" / "papers.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with PaperStore(db_path):
            pass

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["notify", "--config", str(repo / ".reporadar.yml"), "--channel", "shell"],
        )

        assert result.exit_code == 1
        assert "No runs found" in result.output

    @patch("reporadar.notify.dispatch_notification", return_value=False)
    def test_failure_exits_1(self, mock_dispatch: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(repo)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["notify", "--config", str(repo / ".reporadar.yml"), "--channel", "shell"],
        )

        assert result.exit_code == 1
        assert "failed" in result.output


class TestRedirectedOutput:
    def test_a_character_the_code_page_lacks_does_not_end_the_command(self) -> None:
        """Windows gives redirected output a legacy code page. `rr init --help` has a minus sign
        outside it, and `rr update > log` died on the first Greek letter in a title."""
        env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
        done = subprocess.run(
            [sys.executable, "-c", "from reporadar.cli import cli; cli()", "init", "--help"],
            capture_output=True,
            env=env,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr.decode("cp1252", "replace")
        assert b"mean net@2 ?8.12" in b" ".join(done.stdout.split())

    def test_the_commands_own_help_needs_no_replacement(self) -> None:
        """Click prints it before the group's code runs, so nothing there can save it. The
        Japanese code page has no long dash."""
        done = subprocess.run(
            [sys.executable, "-c", "from reporadar.cli import cli; cli()", "--help"],
            capture_output=True,
            env={**os.environ, "PYTHONIOENCODING": "cp932"},
            timeout=120,
        )
        assert done.returncode == 0, done.stderr.decode("cp932", "replace")


class TestScheduleCommand:
    @patch("reporadar.scheduler.add_schedule", return_value=True)
    def test_add_success(self, mock_add: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["schedule", "--config", str(repo / ".reporadar.yml"), "--cron", "0 9 * * 1"],
        )
        assert result.exit_code == 0
        assert "Schedule registered" in result.output

    @patch("reporadar.scheduler.add_schedule", return_value=True)
    def test_it_runs_where_it_was_registered(
        self, mock_add: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _setup_repo(tmp_path)
        monkeypatch.chdir(repo)
        for args in ([], ["--config", ".reporadar.yml"]):
            CliRunner().invoke(cli, ["schedule", "--cron", "0 9 * * 1", *args])
            _cron, config, workdir = mock_add.call_args.args
            assert (Path(config), Path(workdir)) == (Path.cwd() / ".reporadar.yml", Path.cwd())

    @patch("reporadar.scheduler.add_schedule", return_value=False)
    def test_add_failure(self, mock_add: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["schedule", "--config", str(repo / ".reporadar.yml"), "--cron", "0 9 * * 1"],
        )
        assert result.exit_code == 1
        assert "Failed" in result.output

    @patch("reporadar.scheduler.list_schedules", return_value=[])
    def test_list_empty(self, mock_list: MagicMock) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["schedule", "--list"])
        assert result.exit_code == 0
        assert "No schedules" in result.output

    @patch("reporadar.scheduler.list_schedules")
    def test_list_with_tasks(self, mock_list: MagicMock) -> None:
        from reporadar.scheduler import ScheduledTask

        mock_list.return_value = [
            ScheduledTask(cron_expr="0 9 * * 1", command="rr update", platform="unix")
        ]
        runner = CliRunner()
        result = runner.invoke(cli, ["schedule", "--list"])
        assert result.exit_code == 0
        assert "0 9 * * 1" in result.output
        assert "unix" in result.output

    @patch("reporadar.scheduler.remove_schedule", return_value=True)
    def test_remove_success(self, mock_rm: MagicMock) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["schedule", "--remove"])
        assert result.exit_code == 0
        assert "Schedule removed" in result.output

    @patch("reporadar.scheduler.remove_schedule", return_value=False)
    def test_remove_not_found(self, mock_rm: MagicMock) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["schedule", "--remove"])
        assert result.exit_code == 0
        assert "No schedule found" in result.output

    def test_no_option_error(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["schedule"])
        assert result.exit_code == 1

    def test_invalid_cron(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["schedule", "--config", str(repo / ".reporadar.yml"), "--cron", "bad"],
        )
        assert result.exit_code == 1
        assert "Invalid cron" in result.output


class TestWorkspaceCommands:
    @patch("reporadar.workspace.WORKSPACE_DIR")
    @patch("reporadar.workspace.WORKSPACE_DB")
    def test_init(self, mock_db: MagicMock, mock_dir: MagicMock, tmp_path: Path) -> None:
        mock_dir.__truediv__ = lambda self, x: tmp_path / x
        mock_db.__fspath__ = lambda self: str(tmp_path / "workspace.db")

        # Directly test with a custom db_path to avoid home directory side effects
        with (
            patch(
                "reporadar.workspace.open_workspace_store",
                return_value=PaperStore(tmp_path / "workspace.db"),
            ),
            patch("reporadar.workspace.ensure_workspace_dir", return_value=tmp_path),
        ):
            runner = CliRunner()
            result = runner.invoke(cli, ["workspace", "init"])

        assert result.exit_code == 0
        assert "Workspace initialized" in result.output

    def test_add_list_remove(self, tmp_path: Path) -> None:
        ws_db = tmp_path / "workspace.db"
        repo_dir = tmp_path / "myrepo"
        repo_dir.mkdir()

        with patch(
            "reporadar.workspace.open_workspace_store",
            return_value=PaperStore(ws_db),
        ):
            runner = CliRunner()

            # Add
            result = runner.invoke(
                cli,
                ["workspace", "add", "myrepo", "--path", str(repo_dir)],
            )
            assert result.exit_code == 0
            assert "Added repo" in result.output

        with patch(
            "reporadar.workspace.open_workspace_store",
            return_value=PaperStore(ws_db),
        ):
            # List
            result = runner.invoke(cli, ["workspace", "list"])
            assert result.exit_code == 0
            assert "myrepo" in result.output

        with patch(
            "reporadar.workspace.open_workspace_store",
            return_value=PaperStore(ws_db),
        ):
            # Remove
            result = runner.invoke(cli, ["workspace", "remove", "myrepo"])
            assert result.exit_code == 0
            assert "Removed" in result.output

    def test_list_empty(self, tmp_path: Path) -> None:
        ws_db = tmp_path / "workspace.db"
        with patch(
            "reporadar.workspace.open_workspace_store",
            return_value=PaperStore(ws_db),
        ):
            runner = CliRunner()
            result = runner.invoke(cli, ["workspace", "list"])
        assert result.exit_code == 0
        assert "No repos registered" in result.output

    # `reporadar.cli.collect_papers`, NOT the pipeline's: `rr workspace update` is the one
    # collector still implemented in `cli.py`, because one shared pool across many member
    # repos is a different shape from one-repo-one-run. If this ever needs retargeting,
    # the workspace path has been unified too and `stages.py` should say so.
    @patch("reporadar.cli.collect_papers")
    def test_update_pipeline(self, mock_collect: MagicMock, tmp_path: Path) -> None:
        ws_db = tmp_path / "workspace.db"
        repo_dir = _setup_repo(tmp_path)

        mock_collect.return_value = [
            {
                "arxiv_id": "2401.99999v1",
                "title": "Mock Paper",
                "authors": ["Test"],
                "abstract": "Test abstract.",
                "categories": ["cs.CL"],
                "published": datetime.now(UTC).isoformat(),
                "updated": None,
                "url": "http://arxiv.org/abs/2401.99999v1",
                "pdf_url": None,
                "matched_query": "all:test",
            },
        ]

        store = PaperStore(ws_db)
        store.add_workspace_repo("testrepo", str(repo_dir), str(repo_dir / ".reporadar.yml"))
        store.close()

        with patch(
            "reporadar.workspace.open_workspace_store",
            return_value=PaperStore(ws_db),
        ):
            runner = CliRunner()
            result = runner.invoke(cli, ["workspace", "update"])

        assert result.exit_code == 0

    def test_digest_no_runs(self, tmp_path: Path) -> None:
        ws_db = tmp_path / "workspace.db"
        with patch(
            "reporadar.workspace.open_workspace_store",
            return_value=PaperStore(ws_db),
        ):
            runner = CliRunner()
            result = runner.invoke(cli, ["workspace", "digest"])
        assert result.exit_code == 1
        assert "No runs found" in result.output


class TestWatchCommand:
    @patch("reporadar.watcher.watch_loop")
    def test_basic_invocation(self, mock_loop: MagicMock, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        mock_loop.side_effect = KeyboardInterrupt()

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["watch", "--config", str(repo / ".reporadar.yml"), "--interval", "1m"],
        )
        assert result.exit_code == 0
        assert "Watch stopped" in result.output

    def test_invalid_interval(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["watch", "--config", str(repo / ".reporadar.yml"), "--interval", "bad"],
        )
        assert result.exit_code == 1
        assert "Invalid interval" in result.output


class TestFormatSize:
    def test_bytes(self) -> None:
        assert _format_size(500) == "500 B"

    def test_kilobytes(self) -> None:
        result = _format_size(2048)
        assert "KB" in result

    def test_megabytes(self) -> None:
        result = _format_size(5 * 1024 * 1024)
        assert "MB" in result


class TestEvalCommand:
    def _repo_with_ratings(self, tmp_path: Path, n: int = 24) -> Path:
        repo = _setup_repo(tmp_path)
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        on_topic = "retrieval augmented generation with transformers"
        off_topic = "combinatorial scheduling heuristics on graphs"
        with PaperStore(db) as store:
            for i in range(n):
                arxiv_id = f"2607.{i:05d}v1"
                on = i % 2 == 0
                store.upsert_paper(
                    {
                        "arxiv_id": arxiv_id,
                        "title": f"Paper {i}",
                        "authors": ["A"],
                        "abstract": on_topic if on else off_topic,
                        "categories": ["cs.CL"],
                        "published": datetime.now(UTC).isoformat(),
                        "updated": None,
                        "url": f"http://arxiv.org/abs/{arxiv_id}",
                        "pdf_url": None,
                    }
                )
                store.save_rating(arxiv_id, 5 if on else 1)
        return repo

    def test_reports_metrics(self, tmp_path: Path) -> None:
        repo = self._repo_with_ratings(tmp_path)
        result = CliRunner().invoke(cli, ["eval", "--config", str(repo / ".reporadar.yml")])
        assert result.exit_code == 0
        assert "nDCG@10" in result.output
        assert "Judged papers: 24" in result.output

    def test_json_output_is_machine_readable(self, tmp_path: Path) -> None:
        repo = self._repo_with_ratings(tmp_path)
        result = CliRunner().invoke(
            cli, ["eval", "--config", str(repo / ".reporadar.yml"), "--format", "json"]
        )
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert {"ndcg@k", "precision@k", "recall@k", "mrr", "n_judged"} <= set(payload)
        # Internal keys must not leak into the machine-readable contract.
        assert not any(key.startswith("_") for key in payload)

    def test_no_ratings_explains_what_to_do(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        _seed_db(tmp_path)  # papers and scores, but no ratings or stars
        result = CliRunner().invoke(cli, ["eval", "--config", str(repo / ".reporadar.yml")])
        assert result.exit_code == 1
        assert "rr rate" in result.output

    def test_missing_db_errors(self, tmp_path: Path) -> None:
        repo = _setup_repo(tmp_path)
        result = CliRunner().invoke(cli, ["eval", "--config", str(repo / ".reporadar.yml")])
        assert result.exit_code == 1
        assert "rr update" in result.output

    def test_compare_detects_a_regression(self, tmp_path: Path) -> None:
        repo = self._repo_with_ratings(tmp_path, n=30)
        good = repo / ".reporadar.yml"
        bad = repo / "bad.yml"
        bad.write_text(
            good.read_text(encoding="utf-8").replace("  w_keyword: 1.0\n", "  w_keyword: 0.0\n"),
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            cli, ["eval", "--config", str(good), "--compare", str(good), str(bad)]
        )
        assert result.exit_code == 0
        assert "interval excludes zero" in result.output
        assert "A is better" in result.output

    def test_baseline_is_recorded_and_listed(self, tmp_path: Path) -> None:
        repo = self._repo_with_ratings(tmp_path)
        cfg_path = str(repo / ".reporadar.yml")
        recorded = CliRunner().invoke(
            cli, ["eval", "--config", cfg_path, "--baseline", "--label", "before"]
        )
        assert recorded.exit_code == 0
        assert "Recorded baseline #1 (before)" in recorded.output

        listed = CliRunner().invoke(cli, ["eval", "--config", cfg_path, "--history"])
        assert listed.exit_code == 0
        assert "before" in listed.output

    def test_history_without_snapshots_is_not_an_error(self, tmp_path: Path) -> None:
        repo = self._repo_with_ratings(tmp_path)
        result = CliRunner().invoke(
            cli, ["eval", "--config", str(repo / ".reporadar.yml"), "--history"]
        )
        assert result.exit_code == 0
        assert "No baselines recorded yet" in result.output

    def test_baseline_stores_the_weights_that_produced_it(self, tmp_path: Path) -> None:
        # A snapshot without its config cannot be compared to anything later.
        repo = self._repo_with_ratings(tmp_path)
        CliRunner().invoke(cli, ["eval", "--config", str(repo / ".reporadar.yml"), "--baseline"])
        with PaperStore(repo / ".reporadar" / "papers.db") as store:
            snapshot = store.get_metric_snapshots()[0]
        assert snapshot["config"]["w_keyword"] == 1.0
        assert snapshot["metrics"]["ndcg@k"] > 0


class TestEvalRegressionGate:
    """`--against` is what makes --baseline a CI gate rather than a diary."""

    def _repo(self, tmp_path: Path, n: int = 30) -> Path:
        repo = _setup_repo(tmp_path)
        db = repo / ".reporadar" / "papers.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        on_topic = "retrieval augmented generation with transformers"
        off_topic = "combinatorial scheduling heuristics on graphs"
        with PaperStore(db) as store:
            for i in range(n):
                arxiv_id = f"2607.{i:05d}v1"
                on = i % 2 == 0
                store.upsert_paper(
                    {
                        "arxiv_id": arxiv_id,
                        "title": f"Paper {i}",
                        "authors": ["A"],
                        "abstract": on_topic if on else off_topic,
                        "categories": ["cs.CL"],
                        "published": datetime.now(UTC).isoformat(),
                        "updated": None,
                        "url": f"http://arxiv.org/abs/{arxiv_id}",
                        "pdf_url": None,
                    }
                )
                store.save_rating(arxiv_id, 5 if on else 1)
        return repo

    def test_a_regression_exits_nonzero(self, tmp_path: Path) -> None:
        # Exit status is the whole point: a CI job gates the build on it.
        repo = self._repo(tmp_path)
        good = repo / ".reporadar.yml"
        bad = repo / "bad.yml"
        bad.write_text(
            good.read_text(encoding="utf-8").replace("  w_keyword: 1.0\n", "  w_keyword: 0.0\n"),
            encoding="utf-8",
        )
        runner = CliRunner()
        runner.invoke(cli, ["eval", "--config", str(good), "--baseline", "--label", "good"])
        result = runner.invoke(cli, ["eval", "--config", str(bad), "--against", "latest"])
        assert result.exit_code == 1
        assert "REGRESSION" in result.output

    def test_an_unchanged_config_passes(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        cfg_path = str(repo / ".reporadar.yml")
        runner = CliRunner()
        runner.invoke(cli, ["eval", "--config", cfg_path, "--baseline"])
        result = runner.invoke(cli, ["eval", "--config", cfg_path, "--against", "latest"])
        assert result.exit_code == 0
        assert "no regression" in result.output

    def test_against_a_specific_snapshot_id(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        cfg_path = str(repo / ".reporadar.yml")
        runner = CliRunner()
        runner.invoke(cli, ["eval", "--config", cfg_path, "--baseline", "--label", "first"])
        result = runner.invoke(cli, ["eval", "--config", cfg_path, "--against", "1"])
        assert result.exit_code == 0
        assert "first" in result.output

    def test_missing_baseline_is_an_error_not_a_silent_pass(self, tmp_path: Path) -> None:
        # A CI job gating on exit 0 must not be told "fine" when nothing was compared.
        repo = self._repo(tmp_path)
        result = CliRunner().invoke(
            cli, ["eval", "--config", str(repo / ".reporadar.yml"), "--against", "latest"]
        )
        assert result.exit_code == 1
        assert "No recorded baseline" in result.output

    def test_compare_plus_against_warns_rather_than_ignoring(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        cfg_path = str(repo / ".reporadar.yml")
        result = CliRunner().invoke(
            cli,
            ["eval", "--config", cfg_path, "--compare", cfg_path, cfg_path, "--against", "latest"],
        )
        assert result.exit_code == 0
        assert "do nothing with --compare" in result.output

    def test_history_shows_the_cutoff_each_snapshot_used(self, tmp_path: Path) -> None:
        # Snapshots taken at different k are not comparable; hiding k hides that.
        repo = self._repo(tmp_path)
        cfg_path = str(repo / ".reporadar.yml")
        runner = CliRunner()
        runner.invoke(cli, ["eval", "--config", cfg_path, "-k", "5", "--baseline"])
        result = runner.invoke(cli, ["eval", "--config", cfg_path, "--history"])
        assert result.exit_code == 0
        assert " k " in result.output or "k " in result.output.splitlines()[0]


class TestScanSourceReachesEveryPipeline:
    """`profiler.scan_source` must mean the same thing in every command that profiles.

    `profile_repo`'s `profiler_cfg` is optional and defaults to None, and `profiler.py`
    gates source scanning on `getattr(profiler_cfg, "scan_source", False)` — so omitting
    the argument silently turns the feature off rather than failing. Three call sites had
    done exactly that, which meant `rr workspace update` and `rr watch` built and
    transmitted a *different* query set than `rr update` would for the same repo.
    """

    def _repo(self, tmp_path: Path, name: str = "repo") -> Path:
        repo = tmp_path / name
        repo.mkdir()
        (repo / "README.md").write_text(
            "# Internal Search\n\nAn internal search service for document ranking.\n",
            encoding="utf-8",
        )
        # The identifiers only a source scan can reach.
        (repo / "engine.py").write_text(
            "def blackbriar_rerank(docs):\n    return docs\n\n\n"
            "class BlackbriarPipeline:\n    pass\n",
            encoding="utf-8",
        )
        (repo / ".reporadar.yml").write_text(
            f"repo_path: {repo.as_posix()}\n"
            "profiler:\n  scan_source: true\n"
            "arxiv:\n  categories: [cs.IR]\n"
            "enrichment:\n  provider: 'off'\n"
            "signals:\n  integrity: false\n",
            encoding="utf-8",
        )
        return repo

    def _expected_queries(self, repo: Path) -> list[str]:
        """What `rr update` would transmit — the reference every other path must match."""
        from reporadar.collector import build_queries
        from reporadar.config import load_config
        from reporadar.profiler import profile_repo

        cfg = load_config(repo / ".reporadar.yml")
        profile = profile_repo(repo, profiler_cfg=cfg.profiler)
        return build_queries(profile, cfg.queries, cfg.arxiv)

    def test_the_fixture_actually_exercises_source_scanning(self, tmp_path: Path) -> None:
        # If this stops holding, every assertion below becomes vacuous.
        repo = self._repo(tmp_path)
        expected = self._expected_queries(repo)
        assert any("blackbriar" in q.lower() for q in expected), expected

        from reporadar.collector import build_queries
        from reporadar.config import load_config
        from reporadar.profiler import profile_repo

        cfg = load_config(repo / ".reporadar.yml")
        without = build_queries(profile_repo(repo), cfg.queries, cfg.arxiv)
        assert not any("blackbriar" in q.lower() for q in without), (
            "omitting profiler_cfg no longer changes the queries, so these tests prove nothing"
        )

    def test_workspace_update_collects_the_same_queries_as_update(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        expected = self._expected_queries(repo)

        collected: list[list[str]] = []

        def fake_collect(queries: list[str], arxiv_cfg: object) -> list[dict]:
            collected.append(list(queries))
            return []

        ws_db = tmp_path / "workspace.db"
        store = PaperStore(ws_db)
        store.add_workspace_repo("myrepo", str(repo), str(repo / ".reporadar.yml"))

        with (
            patch("reporadar.workspace.open_workspace_store", return_value=PaperStore(ws_db)),
            patch("reporadar.cli.collect_papers", side_effect=fake_collect),
        ):
            result = CliRunner().invoke(cli, ["workspace", "update"])

        assert result.exit_code == 0, result.output
        assert collected, "workspace update never reached collection"
        assert collected[0] == expected

    def test_workspace_scoring_profiles_the_same_way_it_collected(self, tmp_path: Path) -> None:
        """Collecting and scoring must agree, or the run misranks what it just fetched.

        Fixing only the collection half would leave `workspace update` matching papers
        against source identifiers and then ranking them against a docs-only profile.
        """
        from reporadar.config import load_config
        from reporadar.profiler import profile_repo
        from reporadar.workspace import score_papers_for_repo

        repo = self._repo(tmp_path)
        cfg = load_config(repo / ".reporadar.yml")

        seen: list[object] = []
        real_profile_repo = profile_repo

        def spy(path, profiler_cfg=None):  # type: ignore[no-untyped-def]
            seen.append(profiler_cfg)
            return real_profile_repo(path, profiler_cfg=profiler_cfg)

        with patch("reporadar.profiler.profile_repo", side_effect=spy):
            score_papers_for_repo("myrepo", str(repo), [], cfg)

        assert seen, "score_papers_for_repo never profiled the repo"
        assert seen[0] is cfg.profiler, (
            "scoring profiled without the repo's profiler config, so it disagrees with collection"
        )

    def test_watch_cycle_builds_the_same_queries_as_update(self, tmp_path: Path) -> None:
        from reporadar.watcher import run_update_cycle

        repo = self._repo(tmp_path)
        expected = self._expected_queries(repo)

        collected: list[list[str]] = []

        def fake_collect(queries: list[str], arxiv_cfg: object) -> list[dict]:
            collected.append(list(queries))
            return []

        # `reporadar.pipeline.collect_papers`, because the watch cycle now runs the shared
        # pipeline rather than its own copy -- which is the whole point of this test's
        # sibling above: both entry points must build the SAME queries.
        with patch("reporadar.pipeline.collect_papers", side_effect=fake_collect):
            run_update_cycle(str(repo / ".reporadar.yml"))

        assert collected, "the watch cycle never reached collection"
        assert collected[0] == expected


class TestNoNewProfilerCfgOmissions:
    def test_every_profile_repo_call_passes_profiler_cfg(self) -> None:
        """A static guard, because this bug is invisible at runtime.

        `profiler_cfg` defaults to None and the scan is gated on `getattr(..., False)`,
        so an omission does not raise, log, or change any test that does not set
        `scan_source` — it just quietly narrows what the tool searches for. Three call
        sites drifted this way before anyone noticed. Fail the build instead.
        """
        src = Path(__file__).resolve().parent.parent / "src" / "reporadar"
        offenders: list[str] = []
        for path in src.rglob("*.py"):
            if path.name == "profiler.py":  # the definition itself
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if "profile_repo(" not in line or "profiler_cfg" in line:
                    continue
                if "import" in line or line.lstrip().startswith("#"):
                    continue
                offenders.append(f"{path.relative_to(src)}:{n}: {line.strip()}")

        assert not offenders, (
            "these call `profile_repo` without `profiler_cfg`, which silently disables "
            "`profiler.scan_source` for that code path:\n  " + "\n  ".join(offenders)
        )


class TestCrossSourceDedupIsVersionAware:
    """arXiv ids carry a version suffix; a raw-equality merge lets the same paper in twice.

    arXiv returns `2401.12345` where Semantic Scholar, OpenAlex or bioRxiv may return
    `2401.12345v2`. `_dedup_id` version-strips exactly for this, and DBLP and
    recommendations already went through it — these three merges had been left on raw
    equality, so a versioned duplicate reached the digest as a second entry.
    """

    def test_every_source_merge_uses_the_version_stripping_helper(self) -> None:
        """A static check, because the runtime symptom is a duplicate digest row.

        Nothing raises, no test fails, and the run looks fine — you just see the same
        paper twice. Three merges drifted this way, so assert the shape directly.
        """
        src = Path(__file__).resolve().parent.parent / "src" / "reporadar" / "cli.py"
        offenders: list[str] = []
        for n, line in enumerate(src.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if not stripped.startswith(("existing_ids =", "new_from_")):
                continue
            if 'p["arxiv_id"]' in stripped and "_dedup_id" not in stripped:
                offenders.append(f"cli.py:{n}: {stripped}")
        assert not offenders, (
            "these cross-source merges compare raw arXiv ids, so a versioned duplicate "
            "of a paper already collected will be added again:\n  " + "\n  ".join(offenders)
        )

    def test_dedup_id_strips_the_version(self) -> None:
        # Guards the helper the merges rely on; if this changed, the merges would still
        # "use _dedup_id" while no longer deduping.
        from reporadar.cli import _dedup_id

        assert _dedup_id("2401.12345v2") == _dedup_id("2401.12345")
        assert _dedup_id("2401.12345v2") == "2401.12345"

    def test_non_arxiv_ids_are_left_alone(self) -> None:
        from reporadar.cli import _dedup_id

        # Synthetic and legacy ids must pass through untouched, or unrelated papers
        # would start colliding with each other.
        assert _dedup_id("oa:W123") == "oa:W123"
        assert _dedup_id("10.1101/2024.01.01.123456") == "10.1101/2024.01.01.123456"


class TestDoctorNamesWhatEachGapCosts:
    """Every gap it reports fails SILENTLY at run time. `hyde.enabled: true` without the index
    is a run with no dense discovery and no error; `w_embedding: 1.5` without
    sentence-transformers is an inert weight. `rr init --measured` says so once, in prose that
    scrolls past and is never seen again."""

    @staticmethod
    def _cfg(tmp_path, **over):  # noqa: ANN001, ANN205
        from reporadar.config import measured_config_yaml

        body = measured_config_yaml().replace("repo_path: .", f"repo_path: {tmp_path.as_posix()}")
        for k, v in over.items():
            body = body.replace(k, v)
        p = tmp_path / ".reporadar.yml"
        p.write_text(body, encoding="utf-8")
        return p

    def _run(self, tmp_path, monkeypatch, shards=0, embeddings=True, **over):  # noqa: ANN001, ANN202
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cfg = self._cfg(tmp_path, **over)
        with (
            patch("reporadar.hyde.index_shards", return_value=list(range(shards))),
            patch("reporadar.embeddings.EMBEDDINGS_AVAILABLE", embeddings),
        ):
            return CliRunner().invoke(cli, ["doctor", "--config", str(cfg)])

    def test_a_measured_config_with_nothing_installed_fails_loudly(
        self, tmp_path, monkeypatch
    ) -> None:  # noqa: ANN001
        r = self._run(tmp_path, monkeypatch)
        assert r.exit_code == 1, "a plugin or CI step must be able to gate on this"
        assert "no index synced" in r.output and "sync-index" in r.output
        assert "ANTHROPIC_API_KEY" in r.output

    def test_a_gate_with_a_key_and_no_switch_is_a_gap(self, tmp_path, monkeypatch) -> None:  # noqa: ANN001
        """The key was there, so it said that nothing was wrong, and no paper was ever judged."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        satisfied = {"[cs.LG, cs.CL]": "[cs.DB]"}
        off = {"triage:\n  enabled: true": "triage:\n  enabled: false"}
        for body, code in ((satisfied, 0), ({**satisfied, **off}, 1)):
            cfg = self._cfg(tmp_path, **body)
            with (
                patch("reporadar.hyde.index_shards", return_value=[1, 2, 3]),
                patch("reporadar.delegate.hyde_importable", return_value=True),
                patch("reporadar.embeddings.EMBEDDINGS_AVAILABLE", True),
            ):
                r = CliRunner().invoke(cli, ["doctor", "--config", str(cfg)])
            assert r.exit_code == code, r.output
            assert ("triage.enabled is false" in r.output) is bool(code)

    def test_it_quantifies_rather_than_only_naming(self, tmp_path, monkeypatch) -> None:  # noqa: ANN001
        """A warning that does not say what it costs gets dismissed."""
        r = self._run(tmp_path, monkeypatch)
        assert "1.36" in r.output, "the HyDE gap must carry its measured cost"
        assert "15 of 48" in r.output, "and that it is the ONLY channel for those"

    def test_an_inert_embedding_weight_is_reported_as_inert(self, tmp_path, monkeypatch) -> None:  # noqa: ANN001
        r = self._run(tmp_path, monkeypatch, embeddings=False)
        assert "INERT" in r.output.upper()

    def test_a_satisfied_config_exits_zero(self, tmp_path, monkeypatch) -> None:  # noqa: ANN001
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        cfg = self._cfg(tmp_path, **{"[cs.LG, cs.CL]": "[cs.DB]"})
        with (
            patch("reporadar.hyde.index_shards", return_value=[1, 2, 3]),
            patch("reporadar.delegate.hyde_importable", return_value=True),
            patch("reporadar.embeddings.EMBEDDINGS_AVAILABLE", True),
        ):
            r = CliRunner().invoke(cli, ["doctor", "--config", str(cfg)])
        assert r.exit_code == 0, r.output
        assert "Nothing configured that cannot run" in r.output

    def test_an_index_without_the_extra_is_a_gap(self, tmp_path, monkeypatch) -> None:  # noqa: ANN001
        """The index is shared by every install on the machine, and the plugin syncs it through a
        throwaway one. Its presence says nothing about this install."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        cfg = self._cfg(tmp_path, **{"[cs.LG, cs.CL]": "[cs.DB]"})
        with (
            patch("reporadar.hyde.index_shards", return_value=[1, 2, 3]),
            patch("reporadar.delegate.hyde_importable", return_value=False),
            patch("reporadar.embeddings.EMBEDDINGS_AVAILABLE", True),
        ):
            r = CliRunner().invoke(cli, ["doctor", "--config", str(cfg)])
        assert r.exit_code == 1 and "reporadar-papers[hyde]" in r.output

    def test_the_default_categories_are_flagged_as_a_guess(self, tmp_path, monkeypatch) -> None:  # noqa: ANN001
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        cfg = self._cfg(tmp_path)
        with (
            patch("reporadar.hyde.index_shards", return_value=[1]),
            patch("reporadar.embeddings.EMBEDDINGS_AVAILABLE", True),
        ):
            r = CliRunner().invoke(cli, ["doctor", "--config", str(cfg)])
        assert r.exit_code == 1 and "cs.LG/cs.CL default" in r.output


class TestAConfigThatStillRunsOnAModelBeingSwitchedOff:
    """What earlier releases wrote: the rescore on, with gpt-4o-mini. OpenAI switches that model
    off on 2027-01-14, so every command that loads such a config now has something to say."""

    @staticmethod
    def _old_config(tmp_path: Path, gate: str = "provider: claude") -> Path:
        _seed_db(tmp_path)
        path = tmp_path / ".reporadar.yml"
        path.write_text(
            f"repo_path: {tmp_path.as_posix()}\n"
            f"suggestions: {{{gate}}}\n"
            "triage: {enabled: true, finescale: {enabled: true, openai_model: gpt-4o-mini}}\n",
            encoding="utf-8",
        )
        return path

    @pytest.mark.parametrize(
        "command",
        [
            ["search", "retrieval", "--format", "json"],
            ["why", "2401.00001", "--json"],
            ["eval", "--format", "json"],
            ["audit", "--json"],
        ],
    )
    def test_the_warning_stays_out_of_json(self, tmp_path: Path, command: list[str]) -> None:
        """Printed above the document it makes the document unparseable, from the day of the
        upgrade and not from the day of the shutdown."""
        config = self._old_config(tmp_path)
        with PaperStore(tmp_path / ".reporadar" / "papers.db") as store:
            store.save_rating("2401.00001v1", 5)
            store.save_rating("2401.00002v1", 1)
        result = CliRunner().invoke(cli, [*command, "--config", str(config)])
        assert "2027-01-14" in result.stderr
        json.loads(result.stdout)

    def _doctor(self, config: Path, monkeypatch: pytest.MonkeyPatch, today: str):  # noqa: ANN202
        import datetime as dt

        from reporadar import config as config_module

        class _Day(dt.date):
            @classmethod
            def today(cls) -> dt.date:
                return dt.date.fromisoformat(today)

        monkeypatch.setattr(config_module, "date", _Day)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-aaaaaaaaaa")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-bbbbbbbbbb")
        return CliRunner().invoke(cli, ["doctor", "--config", str(config)])

    def test_doctor_passes_the_day_before_and_fails_from_the_day(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A key is present either way, so checking the key alone certifies a stage that cannot
        run. Failing early would break a CI step over something that still works."""
        config = self._old_config(tmp_path, "provider: openai, openai_model: gpt-4o-mini")
        before = self._doctor(config, monkeypatch, "2027-01-13").output
        assert "has shut this model down" not in before and "shuts down on 2027-01-14" in before
        after = self._doctor(config, monkeypatch, "2027-01-14")
        assert after.exit_code == 1
        assert after.output.count("has shut this model down") == 2, "the gate and the rescore"
        assert "openai_model: gpt-5.6-luna" in after.output


def test_version_option_names_the_distribution_not_the_import_package() -> None:
    """`package_name` must be pyproject's `name`, which is not the import package.

    The two diverge: PyPI refused `reporadar` as too similar to an unrelated `repo-radar`,
    so the distribution is `reporadar-papers` while the import package stays `reporadar`.
    This cannot be caught by invoking the CLI — click >= 8.4.2 quietly recovers from a wrong
    value by resolving it as an import name, so `rr --version` keeps working on a modern
    click — but the declared floor is click>=8.0, where the same mistake raises RuntimeError
    in the user's face. So compare the decorator against pyproject directly.
    """
    import re
    import tomllib

    root = Path(__file__).resolve().parent.parent
    declared = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    expected = declared["project"]["name"]

    source = (root / "src" / "reporadar" / "cli.py").read_text(encoding="utf-8")
    found = re.search(r'version_option\(package_name="([^"]+)"\)', source)
    assert found is not None, "version_option(package_name=...) not found in cli.py"
    assert found.group(1) == expected, (
        f"cli.py declares package_name={found.group(1)!r} but pyproject name is {expected!r}"
    )


def test_the_mcp_extra_excludes_the_sdk_major_that_cannot_run() -> None:
    """`mcp` must stay upper-bounded while mcp_server imports `mcp.server.fastmcp`.

    mcp 2.x renamed FastMCP to MCPServer and dropped that module, so an unbounded
    `mcp>=1.0` resolves to a version where `rr mcp` cannot start at all. No runtime test
    can catch this: `uv.lock` pins a working 1.x, so the dev venv and CI never do the
    fresh resolve a user does — which is exactly how a published plugin that could not
    start for anyone passed a green suite. Compare the declared specifier instead.
    """
    import tomllib

    root = Path(__file__).resolve().parent.parent
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    specs = data["project"]["optional-dependencies"]["mcp"]
    spec = next(s for s in specs if s.split(">")[0].split("<")[0].split("[")[0].strip() == "mcp")
    assert "<2" in spec.replace(" ", ""), (
        f"the mcp extra is {spec!r}; it must exclude 2.x while "
        "reporadar.mcp_server imports mcp.server.fastmcp"
    )

    # And retire yourself when the port lands, rather than silently holding the ceiling.
    source = (root / "src" / "reporadar" / "mcp_server.py").read_text(encoding="utf-8")
    assert "mcp.server.fastmcp" in source, (
        "mcp_server no longer imports mcp.server.fastmcp: if it is ported to MCPServer, "
        "lift the <2 bound in pyproject.toml and delete this test"
    )


class TestUpdateCanNarrateItselfToAParentProcess:
    """`--progress-json`, which is how a delegated collection's progress reaches an MCP
    client.

    RepoRadar's server cannot run dense discovery — it installs the light `[mcp]` extra, and
    sentence-transformers would put torch in every installation — so with HyDE enabled it
    runs the pipeline as a `uvx` subprocess instead (see `reporadar.delegate`). That only
    works if the child narrates itself: a tool call silent for the minutes collection takes
    is a tool call Copilot CLI cancels.
    """

    @patch("reporadar.pipeline.collect_papers")
    def test_the_stream_carries_progress_warnings_and_the_closing_counts(
        self, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        repo = _setup_repo(tmp_path)
        mock_collect.return_value = [
            {
                "arxiv_id": "2402.00001v1",
                "title": "Fetched",
                "authors": ["A"],
                "abstract": "retrieval",
                "categories": ["cs.CL"],
                "published": datetime.now(UTC).isoformat(),
                "updated": None,
                "url": "http://arxiv.org/abs/2402.00001v1",
                "pdf_url": None,
                "matched_query": "all:test",
            }
        ]

        result = CliRunner().invoke(
            cli,
            ["update", "--config", str(repo / ".reporadar.yml"), "--progress-json"],
        )

        assert result.exit_code == 0, result.output
        records = [
            json.loads(line) for line in result.stderr.splitlines() if line.startswith('{"event"')
        ]
        assert records, f"no JSON records on stderr: {result.stderr[:400]}"
        assert any(r["event"] == "info" for r in records)

        closing = [r for r in records if r["event"] == "result"]
        assert len(closing) == 1, "exactly one result record ends the stream"
        assert closing[0]["papers"] == 1
        assert set(closing[0]) >= {"run_id", "stopped", "queries", "papers", "scored"}

    @patch("reporadar.pipeline.collect_papers")
    def test_a_run_that_stops_early_still_reports_a_result(
        self, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        """The pipeline returns early when there is nothing to collect. A parent that got
        progress and then silence cannot tell that from a child that died, and the two call
        for opposite responses — so the record is emitted before the early return."""
        repo = _setup_repo(tmp_path)
        mock_collect.return_value = []

        result = CliRunner().invoke(
            cli,
            ["update", "--config", str(repo / ".reporadar.yml"), "--progress-json"],
        )

        assert result.exit_code == 0, result.output
        closing = [
            json.loads(line)
            for line in result.stderr.splitlines()
            if line.startswith('{"event": "result"')
        ]
        assert len(closing) == 1
        assert closing[0]["stopped"]
        assert closing[0]["papers"] == 0

    @patch("reporadar.pipeline.collect_papers")
    def test_without_the_flag_nothing_changes(
        self, mock_collect: MagicMock, tmp_path: Path
    ) -> None:
        """The stream is additive. Every existing caller — the GitHub Action, `rr watch`,
        anyone reading the terminal — must see exactly what it always saw."""
        repo = _setup_repo(tmp_path)
        mock_collect.return_value = []

        result = CliRunner().invoke(cli, ["update", "--config", str(repo / ".reporadar.yml")])

        assert result.exit_code == 0
        assert '{"event"' not in result.stderr
        assert '{"event"' not in result.output
