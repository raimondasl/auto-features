"""Tests for reporadar.store."""

from __future__ import annotations

from datetime import UTC
from pathlib import Path

import pytest

from reporadar.store import CURRENT_SCHEMA_VERSION, PaperStore, StoreError


def _make_paper(**overrides) -> dict:
    """Create a sample paper dict with sensible defaults."""
    base = {
        "arxiv_id": "2401.12345v1",
        "title": "Test Paper on Retrieval Augmented Generation",
        "authors": ["Alice Smith", "Bob Jones"],
        "abstract": "We propose a novel approach to RAG using long context transformers.",
        "categories": ["cs.CL", "cs.LG"],
        "published": "2024-01-20T00:00:00+00:00",
        "updated": "2024-01-21T00:00:00+00:00",
        "url": "http://arxiv.org/abs/2401.12345v1",
        "pdf_url": "http://arxiv.org/pdf/2401.12345v1",
    }
    base.update(overrides)
    return base


class TestGetRun:
    def test_returns_matching_run_and_none_for_missing(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            r1 = store.record_run(["all:alpha"], papers_new=3, papers_seen=1)
            r2 = store.record_run(["all:beta"], papers_new=9, papers_seen=2)

            got1 = store.get_run(r1)
            assert got1 is not None
            assert got1["queries_used"] == ["all:alpha"]
            assert got1["papers_new"] == 3

            got2 = store.get_run(r2)
            assert got2 is not None
            assert got2["queries_used"] == ["all:beta"]

            assert store.get_run(9999) is None


class TestEmbeddingCache:
    def test_save_get_blobs_and_count(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.upsert_paper(_make_paper(arxiv_id="2401.2v1"))
            store.save_paper_embedding("2401.1v1", "m", 4, b"\x00\x01\x02\x03")
            store.save_paper_embedding("2401.2v1", "m", 4, b"\x04\x05\x06\x07")

            blobs = store.get_embedding_blobs("m")
            assert blobs["2401.1v1"] == b"\x00\x01\x02\x03"
            assert store.embedding_count("m") == 2
            assert set(store.get_embedding_blobs("m", ["2401.1v1"])) == {"2401.1v1"}
            # model isolation
            assert store.get_embedding_blobs("other") == {}
            assert store.embedding_count("other") == 0
            assert store.embedding_count() == 2  # total across models

    def test_replace_on_conflict(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.save_paper_embedding("2401.1v1", "m", 2, b"\x00\x01")
            store.save_paper_embedding("2401.1v1", "m", 2, b"\x02\x03")  # same (id, model)
            assert store.get_embedding_blobs("m")["2401.1v1"] == b"\x02\x03"
            assert store.embedding_count("m") == 1

    def test_batch_save(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.upsert_paper(_make_paper(arxiv_id="2401.2v1"))
            store.save_paper_embeddings(
                [("2401.1v1", "m", 2, b"\x00\x01"), ("2401.2v1", "m", 2, b"\x02\x03")]
            )
            assert store.embedding_count("m") == 2
            store.save_paper_embeddings([])  # no-op
            assert store.embedding_count("m") == 2

    def test_clear_embeddings(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.save_paper_embedding("2401.1v1", "m1", 2, b"\x00\x01")
            store.save_paper_embedding("2401.1v1", "m2", 2, b"\x02\x03")
            assert store.embedding_count() == 2
            assert store.clear_embeddings("m1") == 1  # only m1 removed
            assert store.embedding_count("m1") == 0 and store.embedding_count("m2") == 1
            assert store.clear_embeddings() == 1  # clears the rest
            assert store.embedding_count() == 0


class TestSpecterScorePersistence:
    def test_round_trips(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            run_id = store.record_run(["q"], 1, 0)
            store.save_scores(
                run_id,
                [{"arxiv_id": "2401.1v1", "score_total": 0.7, "specter_score": 0.42}],
            )
            got = store.get_scores_for_run(run_id)[0]
        assert got["specter_score"] == 0.42


class TestCommunityScorePersistence:
    def test_round_trips(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            run_id = store.record_run(["q"], 1, 0)
            store.save_scores(
                run_id,
                [{"arxiv_id": "2401.1v1", "score_total": 0.7, "community_score": 0.61}],
            )
            got = store.get_scores_for_run(run_id)[0]
        assert got["community_score"] == 0.61

    def test_absent_score_stays_null(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.2v1"))
            run_id = store.record_run(["q"], 1, 0)
            store.save_scores(run_id, [{"arxiv_id": "2401.2v1", "score_total": 0.5}])
            got = store.get_scores_for_run(run_id)[0]
        assert got["community_score"] is None


class TestPaperSignals:
    def test_round_trips_one_signal(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.save_signals([("2401.1v1", "withdrawn", "comment", "Withdrawn by author")])
            got = store.get_signals(["2401.1v1"], "withdrawn")
        assert got["2401.1v1"]["value"] == "comment"
        assert got["2401.1v1"]["detail"] == "Withdrawn by author"
        assert got["2401.1v1"]["checked_at"]

    def test_groups_by_signal_when_unfiltered(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.save_signals(
                [("2401.1v1", "withdrawn", "comment", None), ("2401.1v1", "hn", "1351", "u")]
            )
            got = store.get_signals(["2401.1v1"])
        assert set(got["2401.1v1"]) == {"withdrawn", "hn"}

    def test_upsert_replaces_a_stale_value(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.save_signals([("2401.1v1", "hn", "12", "u")])
            store.save_signals([("2401.1v1", "hn", "340", "u")])
            got = store.get_signals(["2401.1v1"], "hn")
        assert got["2401.1v1"]["value"] == "340"

    def test_orphan_rows_are_skipped_not_fatal(self, tmp_path: Path) -> None:
        # A foreign-key error would abort the whole batch — the failure mode that
        # once made one bad DBLP field kill an entire update.
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.save_signals([("2401.1v1", "hn", "10", None), ("9999.9v1", "hn", "20", None)])
            got = store.get_signals(["2401.1v1", "9999.9v1"])
        assert set(got) == {"2401.1v1"}

    def test_unknown_ids_and_empty_input(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            assert store.get_signals([]) == {}
            assert store.get_signals(["nope"]) == {}
            store.save_signals([])  # must not raise

    def test_clear_signal_removes_only_that_signal(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            store.save_signals(
                [("2401.1v1", "withdrawn", "comment", None), ("2401.1v1", "hn", "5", None)]
            )
            assert store.clear_signal("hn") == 1
            assert set(store.get_signals(["2401.1v1"])["2401.1v1"]) == {"withdrawn"}


class TestAttentionScorePersistence:
    def test_round_trips(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.1v1"))
            run_id = store.record_run(["q"], 1, 0)
            store.save_scores(
                run_id, [{"arxiv_id": "2401.1v1", "score_total": 0.7, "attention_score": 0.88}]
            )
            got = store.get_scores_for_run(run_id)[0]
        assert got["attention_score"] == 0.88

    def test_absent_score_stays_null(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.2v1"))
            run_id = store.record_run(["q"], 1, 0)
            store.save_scores(run_id, [{"arxiv_id": "2401.2v1", "score_total": 0.5}])
            got = store.get_scores_for_run(run_id)[0]
        assert got["attention_score"] is None


class TestCitationEdges:
    def test_save_and_get(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.save_citations([("A", "s1"), ("A", "s2"), ("B", "s1")])
            got = store.get_citations_for(["A", "B", "C"])
            assert sorted(got["A"]) == ["s1", "s2"]
            assert got["B"] == ["s1"]
            assert "C" not in got

    def test_empty(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.save_citations([])  # no-op
            assert store.get_citations_for([]) == {}
            assert store.get_citations_for(["X"]) == {}


class TestPaperStoreInit:
    def test_creates_db_file(self, tmp_path: Path) -> None:
        db_path = tmp_path / "sub" / "papers.db"
        with PaperStore(db_path):
            pass
        assert db_path.exists()

    def test_creates_tables(self, tmp_path: Path) -> None:
        db_path = tmp_path / "papers.db"
        with PaperStore(db_path) as store:
            tables = store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            table_names = [t["name"] for t in tables]

        assert "papers" in table_names
        assert "runs" in table_names
        assert "paper_scores" in table_names

    def test_idempotent_init(self, tmp_path: Path) -> None:
        db_path = tmp_path / "papers.db"
        with PaperStore(db_path) as store:
            store.upsert_paper(_make_paper())
        # Re-open — should not lose data
        with PaperStore(db_path) as store:
            assert store.paper_count() == 1


class TestCorruptDb:
    def test_corrupt_file_raises_store_error(self, tmp_path: Path) -> None:
        db_path = tmp_path / "corrupt.db"
        db_path.write_bytes(b"this is not a valid sqlite database!!")

        with pytest.raises(StoreError, match="Cannot open database"):
            PaperStore(db_path)


class TestUpsertPaper:
    def test_insert_new_paper(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            is_new = store.upsert_paper(_make_paper())
            assert is_new is True
            assert store.paper_count() == 1

    def test_update_existing_paper(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper())
            is_new = store.upsert_paper(_make_paper(title="Updated Title"))
            assert is_new is False
            assert store.paper_count() == 1

            paper = store.get_paper("2401.12345v1")
            assert paper is not None
            assert paper["title"] == "Updated Title"

    def test_different_ids_are_separate(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.11111v1"))
            store.upsert_paper(_make_paper(arxiv_id="2401.22222v1"))
            assert store.paper_count() == 2


class TestUpsertPapers:
    def test_batch_insert(self, tmp_path: Path) -> None:
        papers = [
            _make_paper(arxiv_id="2401.00001v1"),
            _make_paper(arxiv_id="2401.00002v1"),
            _make_paper(arxiv_id="2401.00003v1"),
        ]
        with PaperStore(tmp_path / "papers.db") as store:
            new, seen = store.upsert_papers(papers)
            assert new == 3
            assert seen == 0

    def test_batch_mixed(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))

            papers = [
                _make_paper(arxiv_id="2401.00001v1"),  # existing
                _make_paper(arxiv_id="2401.00002v1"),  # new
            ]
            new, seen = store.upsert_papers(papers)
            assert new == 1
            assert seen == 1


class TestGetPaper:
    def test_get_existing(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper())
            paper = store.get_paper("2401.12345v1")

        assert paper is not None
        assert paper["title"] == "Test Paper on Retrieval Augmented Generation"
        assert paper["authors"] == ["Alice Smith", "Bob Jones"]
        assert paper["categories"] == ["cs.CL", "cs.LG"]

    def test_get_nonexistent(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            assert store.get_paper("9999.99999v1") is None


class TestFindPaper:
    def test_the_version_does_not_matter(self, tmp_path: Path) -> None:
        """The README rates `2501.12948`. The store holds `2501.12948v1`."""
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_papers(
                [_make_paper(arxiv_id=i) for i in ("2401.12345v2", "2401.12345v10", "cs/0602007v1")]
            )

            def found(arxiv_id: str) -> str | None:
                paper = store.find_paper(arxiv_id)
                return paper and paper["arxiv_id"]

            assert found("2401.12345v2") == "2401.12345v2"  # the exact one, if it is there
            assert found("2401.12345") == found(" 2401.12345v3 ") == "2401.12345v10"
            assert found("cs/0602007") == "cs/0602007v1"

    def test_another_paper_is_never_the_answer(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_papers([_make_paper(arxiv_id=i) for i in ("ss:abcvd", "2401.12345v1")])
            for arxiv_id in ("ss:abc", "ss:ab", "2401.1234", "%", "2401_12345", ""):
                assert store.find_paper(arxiv_id) is None, arxiv_id


class TestSaveRating:
    def test_a_paper_has_one_rating_whatever_version_it_was_given_to(self, tmp_path: Path) -> None:
        """Rated as v1, and again after v2 arrived, it was liked and disliked at once."""
        with PaperStore(tmp_path / "papers.db") as store:
            store.save_rating("2401.12345v1", 1)
            store.save_rating("2401.1234v1", 2)  # another paper
            store.save_rating("2401.12345v2", 5)
            assert store.get_all_ratings() == {"2401.12345v2": 5, "2401.1234v1": 2}


class TestGetAllPapers:
    def test_returns_all(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_papers(
                [
                    _make_paper(arxiv_id="2401.00001v1"),
                    _make_paper(arxiv_id="2401.00002v1"),
                ]
            )
            papers = store.get_all_papers()
        assert len(papers) == 2

    def test_empty_db(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            assert store.get_all_papers() == []


class TestGetPapersSince:
    def test_filters_by_first_seen(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))

            # Papers inserted now should be found when searching from an hour ago
            from datetime import datetime, timedelta

            one_hour_ago = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
            papers = store.get_papers_since(one_hour_ago)
            assert len(papers) == 1
            assert papers[0]["arxiv_id"] == "2401.00001v1"

    def test_excludes_old_papers(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))

            from datetime import datetime, timedelta

            future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
            papers = store.get_papers_since(future)
            assert len(papers) == 0

    def test_empty_db(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            papers = store.get_papers_since("2020-01-01T00:00:00+00:00")
            assert papers == []


class TestRecordRun:
    def test_records_and_retrieves(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            run_id = store.record_run(
                queries_used=["all:transformers", "all:RAG"],
                papers_new=5,
                papers_seen=2,
            )
            assert run_id is not None

            runs = store.get_runs()
            assert len(runs) == 1
            assert runs[0]["papers_new"] == 5
            assert runs[0]["papers_seen"] == 2
            assert runs[0]["queries_used"] == ["all:transformers", "all:RAG"]

    def test_get_last_run(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.record_run(["q1"], 1, 0)
            store.record_run(["q2"], 2, 1)

            last = store.get_last_run()
            assert last is not None
            assert last["papers_new"] == 2

    def test_no_runs(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            assert store.get_last_run() is None

    def test_get_runs_with_limit(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            for i in range(5):
                store.record_run([f"q{i}"], i, 0)

            all_runs = store.get_runs()
            assert len(all_runs) == 5

            limited = store.get_runs(limit=2)
            assert len(limited) == 2
            # Should be most recent first
            assert limited[0]["papers_new"] == 4
            assert limited[1]["papers_new"] == 3


class TestPreviousRunAndScoredIds:
    def test_get_previous_run_id(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            r1 = store.record_run(["q1"], 1, 0)
            r2 = store.record_run(["q2"], 2, 0)
            r3 = store.record_run(["q3"], 3, 0)

            assert store.get_previous_run_id(r3) == r2
            assert store.get_previous_run_id(r2) == r1
            assert store.get_previous_run_id(r1) is None

    def test_get_scored_paper_ids_for_run(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.upsert_paper(_make_paper(arxiv_id="2401.00002v1"))
            run_id = store.record_run(["q1"], 2, 0)
            store.save_scores(
                run_id,
                [
                    {
                        "arxiv_id": "2401.00001v1",
                        "score_total": 0.8,
                        "keyword_score": 0.5,
                        "category_score": 0.2,
                        "recency_score": 0.1,
                    },
                    {
                        "arxiv_id": "2401.00002v1",
                        "score_total": 0.4,
                        "keyword_score": 0.3,
                        "category_score": 0.1,
                        "recency_score": 0.0,
                    },
                ],
            )

            ids = store.get_scored_paper_ids_for_run(run_id)
            assert ids == {"2401.00001v1", "2401.00002v1"}

    def test_get_scored_paper_ids_empty(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            run_id = store.record_run(["q1"], 0, 0)
            ids = store.get_scored_paper_ids_for_run(run_id)
            assert ids == set()


class TestScores:
    def test_save_and_retrieve(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.upsert_paper(_make_paper(arxiv_id="2401.00002v1"))
            run_id = store.record_run(["q1"], 2, 0)

            scores = [
                {
                    "arxiv_id": "2401.00001v1",
                    "score_total": 0.85,
                    "keyword_score": 0.5,
                    "category_score": 0.2,
                    "recency_score": 0.15,
                    "matched_query": "q1",
                },
                {
                    "arxiv_id": "2401.00002v1",
                    "score_total": 0.42,
                    "keyword_score": 0.3,
                    "category_score": 0.1,
                    "recency_score": 0.02,
                    "matched_query": "q1",
                },
            ]
            store.save_scores(run_id, scores)

            retrieved = store.get_scores_for_run(run_id)
            assert len(retrieved) == 2
            # Should be ordered by score descending
            assert retrieved[0]["score_total"] == 0.85
            assert retrieved[1]["score_total"] == 0.42
            # Should include joined paper data
            assert "title" in retrieved[0]
            assert "authors" in retrieved[0]

    def test_rrf_score_drives_order_when_present(self, tmp_path: Path) -> None:
        # Hybrid retrieval: rrf_score is stored and get_scores_for_run orders by it
        # (COALESCE), so it can invert the score_total order.
        with PaperStore(tmp_path / "papers.db") as store:
            for aid in ("a", "b", "c"):
                store.upsert_paper(_make_paper(arxiv_id=aid))
            run_id = store.record_run(["q1"], 3, 0)
            # a is top by score_total but bottom by rrf; c is the reverse.
            store.save_scores(
                run_id,
                [
                    {"arxiv_id": "a", "score_total": 0.9, "rrf_score": 0.01},
                    {"arxiv_id": "b", "score_total": 0.8, "rrf_score": 0.02},
                    {"arxiv_id": "c", "score_total": 0.7, "rrf_score": 0.03},
                ],
            )
            assert [s["arxiv_id"] for s in store.get_scores_for_run(run_id)] == ["c", "b", "a"]

    def test_falls_back_to_score_total_without_rrf(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            for aid in ("a", "b"):
                store.upsert_paper(_make_paper(arxiv_id=aid))
            run_id = store.record_run(["q1"], 2, 0)
            store.save_scores(
                run_id,
                [
                    {"arxiv_id": "a", "score_total": 0.3},
                    {"arxiv_id": "b", "score_total": 0.9},
                ],
            )
            assert [s["arxiv_id"] for s in store.get_scores_for_run(run_id)] == ["b", "a"]


class TestSchemaVersion:
    def test_fresh_db_has_correct_version(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION

    def test_reopened_db_skips_migration(self, tmp_path: Path) -> None:
        db_path = tmp_path / "papers.db"
        with PaperStore(db_path) as store:
            store.upsert_paper(_make_paper())

        with PaperStore(db_path) as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION
            assert store.paper_count() == 1

    def test_legacy_db_gets_bootstrapped(self, tmp_path: Path) -> None:
        import sqlite3

        db_path = tmp_path / "legacy.db"
        # Create a legacy DB with tables but no schema_version
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""\
            CREATE TABLE papers (
                arxiv_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                authors TEXT NOT NULL, abstract TEXT NOT NULL,
                categories TEXT NOT NULL, published TEXT NOT NULL,
                updated TEXT, url TEXT NOT NULL, pdf_url TEXT,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
            );
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_time TEXT NOT NULL, queries_used TEXT NOT NULL,
                papers_new INTEGER NOT NULL, papers_seen INTEGER NOT NULL
            );
            CREATE TABLE paper_scores (
                arxiv_id TEXT NOT NULL, run_id INTEGER NOT NULL,
                score_total REAL NOT NULL, keyword_score REAL,
                category_score REAL, recency_score REAL,
                matched_query TEXT, PRIMARY KEY (arxiv_id, run_id)
            );
        """)
        conn.close()

        with PaperStore(db_path) as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION


class TestSchemaMigrationV3:
    def test_v2_db_gets_migrated(self, tmp_path: Path) -> None:
        import sqlite3

        db_path = tmp_path / "v2.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""\
            CREATE TABLE papers (
                arxiv_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                authors TEXT NOT NULL, abstract TEXT NOT NULL,
                categories TEXT NOT NULL, published TEXT NOT NULL,
                updated TEXT, url TEXT NOT NULL, pdf_url TEXT,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
            );
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_time TEXT NOT NULL, queries_used TEXT NOT NULL,
                papers_new INTEGER NOT NULL, papers_seen INTEGER NOT NULL
            );
            CREATE TABLE paper_scores (
                arxiv_id TEXT NOT NULL, run_id INTEGER NOT NULL,
                score_total REAL NOT NULL, keyword_score REAL,
                category_score REAL, recency_score REAL,
                embedding_score REAL, citation_score REAL,
                matched_query TEXT, PRIMARY KEY (arxiv_id, run_id)
            );
            CREATE TABLE schema_version (version INTEGER NOT NULL);
            INSERT INTO schema_version (version) VALUES (2);
        """)
        conn.close()

        with PaperStore(db_path) as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION
            # Verify paper_enrichments table exists
            tables = store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            table_names = [t["name"] for t in tables]
            assert "paper_enrichments" in table_names
            assert "paper_exports" in table_names


class TestEnrichments:
    def test_save_and_get_enrichment(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.save_enrichment(
                {
                    "arxiv_id": "2401.00001v1",
                    "pwc_id": "test-paper",
                    "has_code": True,
                    "code_urls": ["https://github.com/foo/bar"],
                    "datasets": ["ImageNet"],
                    "tasks": ["Image Classification"],
                }
            )
            enrichments = store.get_enrichments(["2401.00001v1"])
            assert len(enrichments) == 1
            e = enrichments["2401.00001v1"]
            assert e["has_code"] is True
            assert e["code_urls"] == ["https://github.com/foo/bar"]
            assert e["datasets"] == ["ImageNet"]
            assert e["tasks"] == ["Image Classification"]

    def test_save_enrichments_batch(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.upsert_paper(_make_paper(arxiv_id="2401.00002v1"))
            store.save_enrichments(
                {
                    "2401.00001v1": {
                        "arxiv_id": "2401.00001v1",
                        "pwc_id": "p1",
                        "has_code": True,
                        "code_urls": [],
                        "datasets": [],
                        "tasks": [],
                    },
                    "2401.00002v1": {
                        "arxiv_id": "2401.00002v1",
                        "pwc_id": "p2",
                        "has_code": False,
                        "code_urls": [],
                        "datasets": ["CIFAR-10"],
                        "tasks": [],
                    },
                }
            )
            enrichments = store.get_enrichments(["2401.00001v1", "2401.00002v1"])
            assert len(enrichments) == 2

    def test_get_enrichments_empty(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            result = store.get_enrichments([])
            assert result == {}

    def test_hf_enrichment_models_and_upvotes_round_trip(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.save_enrichment(
                {
                    "arxiv_id": "2401.00001v1",
                    "hf_id": "2401.00001",
                    "has_code": True,
                    "code_urls": ["https://github.com/foo/bar"],
                    "datasets": ["ImageNet"],
                    "tasks": [],
                    "models": ["org/model-a", "org/model-b"],
                    "upvotes": 42,
                }
            )
            e = store.get_enrichments(["2401.00001v1"])["2401.00001v1"]
            assert e["models"] == ["org/model-a", "org/model-b"]
            assert e["upvotes"] == 42
            assert e["pwc_id"] == "2401.00001"  # hf_id stored in the pwc_id column

    def test_scores_include_enrichment_data(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.save_enrichment(
                {
                    "arxiv_id": "2401.00001v1",
                    "pwc_id": "test-paper",
                    "has_code": True,
                    "code_urls": ["https://github.com/foo/bar"],
                    "datasets": ["ImageNet"],
                    "tasks": ["Image Classification"],
                }
            )
            run_id = store.record_run(["q1"], 1, 0)
            store.save_scores(
                run_id,
                [
                    {
                        "arxiv_id": "2401.00001v1",
                        "score_total": 0.8,
                        "keyword_score": 0.5,
                        "category_score": 0.2,
                        "recency_score": 0.1,
                    }
                ],
            )
            scores = store.get_scores_for_run(run_id)
            assert scores[0]["has_code"] is True
            assert scores[0]["code_urls"] == ["https://github.com/foo/bar"]
            assert scores[0]["datasets"] == ["ImageNet"]
            assert scores[0]["tasks"] == ["Image Classification"]

    def test_scores_include_hf_models_and_upvotes(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.save_enrichment(
                {
                    "arxiv_id": "2401.00001v1",
                    "hf_id": "2401.00001",
                    "has_code": False,
                    "code_urls": [],
                    "datasets": [],
                    "tasks": [],
                    "models": ["org/model-a"],
                    "upvotes": 7,
                }
            )
            run_id = store.record_run(["q1"], 1, 0)
            store.save_scores(
                run_id,
                [
                    {
                        "arxiv_id": "2401.00001v1",
                        "score_total": 0.8,
                        "keyword_score": 0.5,
                        "category_score": 0.2,
                        "recency_score": 0.1,
                    }
                ],
            )
            scores = store.get_scores_for_run(run_id)
            assert scores[0]["models"] == ["org/model-a"]
            assert scores[0]["upvotes"] == 7

    def test_scores_without_enrichment(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            run_id = store.record_run(["q1"], 1, 0)
            store.save_scores(
                run_id,
                [
                    {
                        "arxiv_id": "2401.00001v1",
                        "score_total": 0.8,
                        "keyword_score": 0.5,
                        "category_score": 0.2,
                        "recency_score": 0.1,
                    }
                ],
            )
            scores = store.get_scores_for_run(run_id)
            assert scores[0]["has_code"] is False
            assert scores[0]["datasets"] == []
            assert scores[0]["tasks"] == []


class TestPaperExports:
    def test_record_and_get_exported_ids(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.record_export(
                "2401.00001v1", "github_issue", "https://github.com/foo/bar/issues/1"
            )
            exported = store.get_exported_ids("github_issue")
            assert "2401.00001v1" in exported

    def test_dedup_exports(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.record_export("2401.00001v1", "github_issue", "url1")
            store.record_export("2401.00001v1", "github_issue", "url2")
            exported = store.get_exported_ids("github_issue")
            assert len(exported) == 1

    def test_different_export_types(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.record_export("2401.00001v1", "github_issue", "url1")
            store.record_export("2401.00001v1", "slack", "url2")
            gh_exported = store.get_exported_ids("github_issue")
            slack_exported = store.get_exported_ids("slack")
            assert len(gh_exported) == 1
            assert len(slack_exported) == 1

    def test_empty_exports(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            exported = store.get_exported_ids("github_issue")
            assert exported == set()


class TestSchemaMigrationV4:
    def test_v3_db_gets_migrated(self, tmp_path: Path) -> None:
        import sqlite3

        db_path = tmp_path / "v3.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""\
            CREATE TABLE papers (
                arxiv_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                authors TEXT NOT NULL, abstract TEXT NOT NULL,
                categories TEXT NOT NULL, published TEXT NOT NULL,
                updated TEXT, url TEXT NOT NULL, pdf_url TEXT,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
            );
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_time TEXT NOT NULL, queries_used TEXT NOT NULL,
                papers_new INTEGER NOT NULL, papers_seen INTEGER NOT NULL
            );
            CREATE TABLE paper_scores (
                arxiv_id TEXT NOT NULL, run_id INTEGER NOT NULL,
                score_total REAL NOT NULL, keyword_score REAL,
                category_score REAL, recency_score REAL,
                embedding_score REAL, citation_score REAL,
                matched_query TEXT, PRIMARY KEY (arxiv_id, run_id)
            );
            CREATE TABLE paper_enrichments (
                arxiv_id TEXT PRIMARY KEY,
                pwc_id TEXT, has_code INTEGER NOT NULL DEFAULT 0,
                code_urls TEXT, datasets TEXT, tasks TEXT,
                fetched_at TEXT NOT NULL
            );
            CREATE TABLE paper_exports (
                arxiv_id TEXT NOT NULL, export_type TEXT NOT NULL,
                export_ref TEXT, exported_at TEXT NOT NULL,
                PRIMARY KEY (arxiv_id, export_type)
            );
            CREATE TABLE schema_version (version INTEGER NOT NULL);
            INSERT INTO schema_version (version) VALUES (3);
        """)
        conn.close()

        with PaperStore(db_path) as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION
            tables = store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            table_names = [t["name"] for t in tables]
            assert "workspace_repos" in table_names
            assert "repo_paper_scores" in table_names


class TestSchemaMigrationV6:
    def test_v5_db_gains_models_and_upvotes(self, tmp_path: Path) -> None:
        import sqlite3

        db_path = tmp_path / "v5.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""\
            CREATE TABLE papers (
                arxiv_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                authors TEXT NOT NULL, abstract TEXT NOT NULL,
                categories TEXT NOT NULL, published TEXT NOT NULL,
                updated TEXT, url TEXT NOT NULL, pdf_url TEXT,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
            );
            CREATE TABLE paper_enrichments (
                arxiv_id TEXT PRIMARY KEY,
                pwc_id TEXT, has_code INTEGER NOT NULL DEFAULT 0,
                code_urls TEXT, datasets TEXT, tasks TEXT,
                fetched_at TEXT NOT NULL
            );
            CREATE TABLE paper_scores (
                arxiv_id TEXT NOT NULL, run_id INTEGER NOT NULL,
                score_total REAL NOT NULL, keyword_score REAL, category_score REAL,
                recency_score REAL, embedding_score REAL, citation_score REAL,
                matched_query TEXT, PRIMARY KEY (arxiv_id, run_id)
            );
            CREATE TABLE schema_version (version INTEGER NOT NULL);
            INSERT INTO schema_version (version) VALUES (5);
        """)
        conn.close()

        with PaperStore(db_path) as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION
            cols = {
                r["name"]
                for r in store._conn.execute("PRAGMA table_info(paper_enrichments)").fetchall()
            }
            assert "models" in cols
            assert "upvotes" in cols

            # Enrichment writes/reads work after migration.
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.save_enrichment(
                {
                    "arxiv_id": "2401.00001v1",
                    "has_code": False,
                    "models": ["org/m"],
                    "upvotes": 3,
                }
            )
            e = store.get_enrichments(["2401.00001v1"])["2401.00001v1"]
            assert e["models"] == ["org/m"]
            assert e["upvotes"] == 3


class TestSchemaMigrationV7:
    def test_v6_db_gains_paper_llm_scores(self, tmp_path: Path) -> None:
        import sqlite3

        db_path = tmp_path / "v6.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""\
            CREATE TABLE papers (
                arxiv_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                authors TEXT NOT NULL, abstract TEXT NOT NULL,
                categories TEXT NOT NULL, published TEXT NOT NULL,
                updated TEXT, url TEXT NOT NULL, pdf_url TEXT,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
            );
            CREATE TABLE paper_scores (
                arxiv_id TEXT NOT NULL, run_id INTEGER NOT NULL,
                score_total REAL NOT NULL, keyword_score REAL, category_score REAL,
                recency_score REAL, embedding_score REAL, citation_score REAL,
                matched_query TEXT, PRIMARY KEY (arxiv_id, run_id)
            );
            CREATE TABLE schema_version (version INTEGER NOT NULL);
            INSERT INTO schema_version (version) VALUES (6);
        """)
        conn.close()

        with PaperStore(db_path) as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION
            tables = {
                r["name"]
                for r in store._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert "paper_llm_scores" in tables


class TestLLMScores:
    def test_save_and_join_llm_scores(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            store.upsert_paper(_make_paper(arxiv_id="2401.00002v1"))
            run_id = store.record_run(["q1"], 2, 0)
            store.save_scores(
                run_id,
                [
                    _score("2401.00001v1", 0.4),
                    _score("2401.00002v1", 0.3),
                ],
            )
            # Only the first paper is triaged.
            store.save_llm_scores(
                run_id, {"2401.00001v1": {"llm_score": 3, "llm_reason": "great fit"}}
            )

            scores = {s["arxiv_id"]: s for s in store.get_scores_for_run(run_id)}
            assert scores["2401.00001v1"]["llm_score"] == 3
            assert scores["2401.00001v1"]["llm_reason"] == "great fit"
            # Untriaged paper carries no LLM score.
            assert scores["2401.00002v1"]["llm_score"] is None


def _score(arxiv_id: str, total: float) -> dict:
    return {
        "arxiv_id": arxiv_id,
        "score_total": total,
        "keyword_score": total,
        "category_score": 0.0,
        "recency_score": 0.0,
    }


class TestWorkspaceRepoOps:
    def test_add_and_list(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.add_workspace_repo("myrepo", "/path/to/repo", "/path/config.yml")
            repos = store.get_workspace_repos()
        assert len(repos) == 1
        assert repos[0]["repo_id"] == "myrepo"
        assert repos[0]["repo_path"] == "/path/to/repo"

    def test_remove(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.add_workspace_repo("myrepo", "/path")
            assert store.remove_workspace_repo("myrepo") is True
            assert store.get_workspace_repos() == []

    def test_remove_nonexistent(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            assert store.remove_workspace_repo("nope") is False


class TestRepoScores:
    def test_save_and_retrieve(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.add_workspace_repo("repo1", "/p1")
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            run_id = store.record_run(["q1"], 1, 0)
            store.save_repo_scores(
                "repo1",
                run_id,
                [
                    {
                        "arxiv_id": "2401.00001v1",
                        "score_total": 0.8,
                        "keyword_score": 0.5,
                        "category_score": 0.2,
                        "recency_score": 0.1,
                    },
                ],
            )
            scores = store.get_repo_scores_for_run(run_id, repo_id="repo1")
            assert len(scores) == 1
            assert scores[0]["score_total"] == 0.8
            assert scores[0]["title"] == "Test Paper on Retrieval Augmented Generation"

    def test_multiple_repos(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.add_workspace_repo("r1", "/p1")
            store.add_workspace_repo("r2", "/p2")
            store.upsert_paper(_make_paper(arxiv_id="2401.00001v1"))
            run_id = store.record_run(["q1"], 1, 0)
            store.save_repo_scores("r1", run_id, [{"arxiv_id": "2401.00001v1", "score_total": 0.8}])
            store.save_repo_scores("r2", run_id, [{"arxiv_id": "2401.00001v1", "score_total": 0.5}])
            all_scores = store.get_repo_scores_for_run(run_id)
            assert len(all_scores) == 2


class TestSchemaMigrationV2:
    def test_v1_db_gets_migrated(self, tmp_path: Path) -> None:
        import sqlite3

        db_path = tmp_path / "v1.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""\
            CREATE TABLE papers (
                arxiv_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                authors TEXT NOT NULL, abstract TEXT NOT NULL,
                categories TEXT NOT NULL, published TEXT NOT NULL,
                updated TEXT, url TEXT NOT NULL, pdf_url TEXT,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL
            );
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_time TEXT NOT NULL, queries_used TEXT NOT NULL,
                papers_new INTEGER NOT NULL, papers_seen INTEGER NOT NULL
            );
            CREATE TABLE paper_scores (
                arxiv_id TEXT NOT NULL, run_id INTEGER NOT NULL,
                score_total REAL NOT NULL, keyword_score REAL,
                category_score REAL, recency_score REAL,
                matched_query TEXT, PRIMARY KEY (arxiv_id, run_id)
            );
            CREATE TABLE schema_version (version INTEGER NOT NULL);
            INSERT INTO schema_version (version) VALUES (1);
        """)
        conn.close()

        with PaperStore(db_path) as store:
            assert store.schema_version() == CURRENT_SCHEMA_VERSION
            # Verify the new columns exist by inserting data with them
            store.upsert_paper(_make_paper())
            run_id = store.record_run(["q1"], 1, 0)
            store.save_scores(
                run_id,
                [
                    {
                        "arxiv_id": "2401.12345v1",
                        "score_total": 0.8,
                        "keyword_score": 0.5,
                        "category_score": 0.2,
                        "recency_score": 0.1,
                        "embedding_score": 0.75,
                        "citation_score": 0.3,
                    },
                ],
            )
            scores = store.get_scores_for_run(run_id)
            assert scores[0]["embedding_score"] == 0.75
            assert scores[0]["citation_score"] == 0.3

    def test_save_scores_with_embedding_and_citation(self, tmp_path: Path) -> None:
        with PaperStore(tmp_path / "papers.db") as store:
            store.upsert_paper(_make_paper())
            run_id = store.record_run(["q1"], 1, 0)
            store.save_scores(
                run_id,
                [
                    {
                        "arxiv_id": "2401.12345v1",
                        "score_total": 0.9,
                        "keyword_score": 0.6,
                        "category_score": 0.3,
                        "recency_score": 0.1,
                        "embedding_score": 0.85,
                        "citation_score": None,
                    },
                ],
            )
            scores = store.get_scores_for_run(run_id)
            assert len(scores) == 1
            assert scores[0]["embedding_score"] == 0.85
            assert scores[0]["citation_score"] is None
