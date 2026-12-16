"""S1's rules, pinned on fixtures before any score exists. [PREREG-s1-same-pool-adoption]

Every test here uses synthetic scores. The registration fixes the analysis before the data, so
the analysis must be shown to do what the registration says on inputs whose answer is known by
hand, not on the real scores.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest
import s1_adoption as s1

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------------------
# Section 2: the population
# ---------------------------------------------------------------------------------------
_after = s1.adopted_after_rescorer_cutoff


class TestPrimaryPopulation:
    @staticmethod
    def _row(**kw: object) -> dict:
        row = {"cohort": "walked", "reverse_page": False, "excluded_repo": False}
        row.update({"own_work": False, "adoption_date": "2022-01-01"} | kw)
        return row

    def test_the_primary_is_every_usable_external_walked_adoption(self) -> None:
        flags = s1.population_flags(self._row())
        assert flags == {"walked_usable": True, "after_rescorer_cutoff": False, "primary": True}

    def test_own_work_and_unknown_own_work_are_out(self) -> None:
        assert not s1.population_flags(self._row(own_work=True))["primary"]
        assert not s1.population_flags(self._row(own_work=None))["primary"]

    def test_reverse_pages_excluded_repositories_and_the_benchmark_are_out(self) -> None:
        for kw in ({"reverse_page": True}, {"excluded_repo": True}, {"cohort": "benchmark"}):
            assert s1.population_flags(self._row(**kw)) == {
                "walked_usable": False,
                "after_rescorer_cutoff": False,
                "primary": False,
            }

    def test_an_adoption_commit_after_the_cutoff_is_in(self) -> None:
        assert _after({"adoption_date": "2023-10-01", "t0_commit_date": "2019-01-01"})

    def test_an_adoption_commit_before_the_cutoff_is_out_whatever_t0_says(self) -> None:
        assert not _after({"adoption_date": "2023-09-30", "t0_commit_date": "2024-01-01"})

    def test_no_adoption_date_falls_back_to_t0(self) -> None:
        assert _after({"adoption_date": None, "t0_commit_date": "2024-09-14"})
        assert not _after({"adoption_date": None, "t0_commit_date": "2022-10-11"})

    def test_unknown_never_counts_as_after(self) -> None:
        assert not _after({"adoption_date": None, "t0_commit_date": None})
        assert not _after({})

    def test_paper_date_reads_the_identifier(self) -> None:
        assert s1.paper_after_rescorer_cutoff("2310.00001")
        assert s1.paper_after_rescorer_cutoff("2401.12345v2")
        assert not s1.paper_after_rescorer_cutoff("2309.99999")
        assert not s1.paper_after_rescorer_cutoff("hep-th/9901001")


class TestTheCommittedCohort:
    """The cohort file must hold the counts the registration states, or one of them is wrong."""

    @pytest.fixture(scope="class")
    def cohort(self) -> dict:
        return json.loads((ROOT / "evals" / "s1" / "cohort.json").read_text(encoding="utf-8"))

    def test_counts_are_the_registered_ones(self, cohort: dict) -> None:
        c = {k: (v["adoptions"], v["repositories"]) for k, v in cohort["counts"].items()}
        assert c["walked"] == (157, 52)
        assert c["benchmark"] == (31, 8)
        assert c["reverse_page"] == (9, 3)
        assert c["walked_usable"] == (148, 50)
        assert c["walked_usable_own_work"] == (53, 28)
        assert c["primary"] == (95, 33)
        assert c["primary_after_rescorer_cutoff"] == (61, 24)
        assert c["primary_paper_after_cutoff"] == (33, 12)
        assert c["primary_after_gate_cutoff"] == (26, 12)

    def test_own_work_is_known_for_every_adoption(self, cohort: dict) -> None:
        assert cohort["own_work_known"]
        assert all(isinstance(r["own_work"], bool) for r in cohort["rows"])

    def test_flags_follow_the_rules(self, cohort: dict) -> None:
        for row in cohort["rows"]:
            assert row["reverse_page"] == s1.reverse_page_only(row["paths"])
            flags = s1.population_flags(row)
            assert all(row[k] == v for k, v in flags.items())
            assert row["half_year"] == s1.half_year(row["id"])
            assert row["paper_after_rescorer_cutoff"] == s1.paper_after_rescorer_cutoff(row["id"])
            assert row["after_gate_cutoff"] == s1.adopted_on_or_after(row, s1.GATE_CUTOFF_NEXT)

    def test_the_overrides_only_correct_matches_and_say_why(self) -> None:
        data = json.loads((ROOT / "evals" / "s1" / "own_work_overrides.json").read_text("utf-8"))
        assert data["overrides"]
        for decision in data["overrides"].values():
            assert isinstance(decision["own_work"], bool) and len(decision["reason"]) > 40
            assert "@" not in decision["reason"]

    def test_no_url_is_written(self, cohort: dict) -> None:
        text = json.dumps(cohort)
        assert "github.com" not in text
        assert "http" not in text

    def test_each_repository_has_one_t0(self, cohort: dict) -> None:
        recs = s1.repositories(cohort["rows"])
        assert len(recs) == 60


# ---------------------------------------------------------------------------------------
# Section 5: half-years and the control window
# ---------------------------------------------------------------------------------------
class TestHalfYear:
    @pytest.mark.parametrize(
        ("pid", "year", "half"),
        [
            ("2401.00001", 2024, 0),
            ("2406.99999", 2024, 0),
            ("2407.00001", 2024, 1),
            ("2412.12345v3", 2024, 1),
            ("0704.0001", 2007, 0),
            ("hep-th/9901001", 1999, 0),
            ("math.GT/0309136", 2003, 1),
            ("cs/0602007v4", 2006, 0),
        ],
    )
    def test_reads_year_and_half(self, pid: str, year: int, half: int) -> None:
        assert s1.half_year(pid) == 2 * year + half

    @pytest.mark.parametrize("pid", ["", "not-an-id", "2413.00001", "2400.00001"])
    def test_refuses_what_it_cannot_date(self, pid: str) -> None:
        with pytest.raises(ValueError):
            s1.half_year(pid)


class TestWindowControls:
    def test_exact_half_year_when_it_holds_four(self) -> None:
        cands = [("a", 10), ("b", 10), ("c", 10), ("d", 10), ("e", 11), ("f", 9)]
        got, radius = s1.window_controls(10, cands)
        assert sorted(got) == ["a", "b", "c", "d"]
        assert radius == 0

    def test_every_candidate_in_the_window_is_used_not_four(self) -> None:
        cands = [(str(i), 10) for i in range(7)]
        got, radius = s1.window_controls(10, cands)
        assert len(got) == 7 and radius == 0

    def test_widens_symmetrically_one_step_at_a_time(self) -> None:
        cands = [("a", 10), ("b", 11), ("c", 9), ("d", 12), ("e", 8), ("f", 15)]
        got, radius = s1.window_controls(10, cands)
        assert radius == 2
        assert sorted(got) == ["a", "b", "c", "d", "e"]

    def test_stops_at_every_candidate_when_fewer_than_four_exist(self) -> None:
        cands = [("a", 3), ("b", 20)]
        got, radius = s1.window_controls(10, cands)
        assert sorted(got) == ["a", "b"]
        assert radius == 10

    def test_no_candidate_is_unmatched(self) -> None:
        assert s1.window_controls(10, []) == ([], -1)


# ---------------------------------------------------------------------------------------
# Section 3: the category rule
# ---------------------------------------------------------------------------------------
class TestCategories:
    def test_most_frequent_first_at_most_three(self) -> None:
        primary = {
            "1": "cs.LG",
            "2": "cs.LG",
            "3": "cs.LG",
            "4": "stat.ML",
            "5": "stat.ML",
            "6": "cs.CV",
            "7": "cs.AI",
        }
        cats, counts = s1.categories_from(primary)
        assert cats == ["cs.LG", "stat.ML", "cs.AI"]
        assert counts == {"cs.LG": 3, "stat.ML": 2, "cs.AI": 1, "cs.CV": 1}

    def test_ties_break_alphabetically(self) -> None:
        cats, _ = s1.categories_from({"1": "q-bio.GN", "2": "cs.DS", "3": "cs.AI", "4": "z.X"})
        assert cats == ["cs.AI", "cs.DS", "q-bio.GN"]

    def test_unresolved_categories_are_ignored(self) -> None:
        cats, _ = s1.categories_from({"1": "", "2": "cs.CL"})
        assert cats == ["cs.CL"]


# ---------------------------------------------------------------------------------------
# Section 7: matched AUC and its bootstrap
# ---------------------------------------------------------------------------------------
class TestBeatShare:
    def test_counts_wins_and_half_ties(self) -> None:
        assert s1.beat_share(5.0, [4.0, 5.0, 6.0, 1.0]) == pytest.approx((1 + 0.5 + 0 + 1) / 4)

    def test_composite_orders_by_gate_then_rescore(self) -> None:
        assert s1.beat_share((3, 1.0), [(2, 9.0)]) == 1.0
        assert s1.beat_share((2, 5.0), [(2, 4.0), (2, 6.0)]) == 0.5
        assert s1.beat_share((2, 5.0), [(2, 5.0)]) == 0.5

    def test_refuses_no_controls(self) -> None:
        with pytest.raises(ValueError):
            s1.beat_share(1.0, [])


def _units(values: dict[str, list[float]]) -> list[dict]:
    return [{"cluster": c, "value": v} for c, vs in values.items() for v in vs]


class TestBootstrap:
    def test_point_is_the_mean_over_adoptions_not_over_repositories(self) -> None:
        out = s1.bootstrap_units(_units({"a": [1.0, 1.0, 1.0], "b": [0.0]}), iters=200)
        assert out["estimate"] == 0.75
        assert out["n_adoptions"] == 4 and out["n_clusters"] == 2
        assert out["largest_cluster_share"] == 0.75
        assert out["effective_clusters"] == pytest.approx(16 / 10, abs=0.05)

    def test_is_deterministic_under_its_seed(self) -> None:
        units = _units({"a": [0.9, 0.7], "b": [0.4], "c": [0.6, 0.8, 0.5]})
        assert s1.bootstrap_units(units, iters=500) == s1.bootstrap_units(units, iters=500)

    def test_refuses_one_repository(self) -> None:
        out = s1.bootstrap_units(_units({"a": [0.9, 0.8]}), iters=100)
        assert "_refused" in out

    def test_resamples_repositories_not_adoptions(self) -> None:
        """Concentration must widen the interval; a paper-level resample would not see it."""
        spread = _units({f"r{i}": [0.9 if i % 2 else 0.3] for i in range(40)})
        lumped = _units({f"r{i}": [0.9 if i % 2 else 0.3] * 10 for i in range(4)})
        w_spread = s1.bootstrap_units(spread, iters=2000)
        w_lumped = s1.bootstrap_units(lumped, iters=2000)
        assert (w_lumped["hi"] - w_lumped["lo"]) > 2 * (w_spread["hi"] - w_spread["lo"])


class TestSignFlip:
    """Section 7's registered test."""

    def test_a_clear_effect_passes_and_a_null_does_not(self) -> None:
        strong = _units({f"r{i}": [0.8, 0.75] for i in range(30)})
        out = s1.signflip_test(strong, iters=2000)
        assert out["passes"] is True and out["below"] is False
        mixed = _units({f"r{i}": [0.9 if i % 2 else 0.1] for i in range(30)})
        out = s1.signflip_test(mixed, iters=2000)
        assert out["passes"] is False and out["below"] is False

    def test_below_is_reported_as_below(self) -> None:
        weak = _units({f"r{i}": [0.2, 0.25] for i in range(30)})
        out = s1.signflip_test(weak, iters=2000)
        assert out["below"] is True and out["passes"] is False

    def test_the_null_is_a_parameter_for_the_shown_rate_difference(self) -> None:
        gap = _units({f"r{i}": [0.3, 0.2] for i in range(20)})
        assert s1.signflip_test(gap, null=0.0, iters=2000)["passes"] is True
        assert s1.signflip_test(gap, null=0.5, iters=2000)["below"] is True

    def test_refuses_one_repository(self) -> None:
        assert "_refused" in s1.signflip_test(_units({"a": [0.9]}), iters=10)

    def test_holds_its_size_on_the_cohort_shape(self) -> None:
        """Under a true null the test must not pass more often than its nominal 2.5 percent.

        Cluster sizes are the committed primary population's, with values drawn symmetric
        about 0.5. The review measured the percentile interval at about 3 percent here.
        """
        rows = json.loads((ROOT / "evals" / "s1" / "cohort.json").read_text(encoding="utf-8"))
        sizes = list(Counter(r["key"] for r in rows["rows"] if r["primary"]).values())
        rng = random.Random(7)
        trials, passes = 300, 0
        for t in range(trials):
            units = []
            for c, n in enumerate(sizes):
                shift = rng.uniform(-0.15, 0.15)  # a repository effect, symmetric about zero
                units += [
                    {"cluster": f"r{c}", "value": 0.5 + shift + rng.uniform(-0.3, 0.3)}
                    for _ in range(n)
                ]
            passes += s1.signflip_test(units, iters=400, seed=t)["passes"]
        assert passes / trials < 0.06


# ---------------------------------------------------------------------------------------
# Section 1 and 5: the label and eligibility rules S1 adds
# ---------------------------------------------------------------------------------------
class TestAddedRules:
    def test_reverse_pages_are_the_three_this_cohort_holds(self) -> None:
        for path in (
            "docs/papers_using_aeon.md",
            "docs/general/papers.md",
            "docs/ngclearn_papers.md",
        ):
            assert s1.reverse_page_only([path])
        assert not s1.reverse_page_only(["README.md"])
        assert not s1.reverse_page_only(["docs/papers_using_aeon.md", "README.md"])
        assert not s1.reverse_page_only([])

    def test_the_minimum_age_is_the_label_s(self) -> None:
        import mine_adoptions

        assert s1.MIN_PAPER_AGE_DAYS == mine_adoptions.MIN_PAPER_AGE_DAYS

    def test_availability_matches_the_label_rule(self) -> None:
        from datetime import UTC, datetime

        import mine_adoptions as ma

        head = "2026-09-01"
        for pid in ("2602.00001", "2603.00001", "2604.00001", "2402.00001", "2611.00001"):
            too_new = ma._too_new(ma._posted(pid), datetime(2026, 9, 1, tzinfo=UTC))
            assert s1.available_by_head(pid, head) is (not too_new)

    def test_availability_dates_old_style_identifiers(self) -> None:
        assert s1.available_by_head("hep-th/9901001", "2026-09-01")

    def test_withdrawn_notices(self) -> None:
        assert s1.is_withdrawn("This paper has been withdrawn by the author due to an error.")
        assert s1.is_withdrawn("Withdrawn by the authors.")
        assert not s1.is_withdrawn("We study how withdrawn users behave on social networks.")

    def test_title_key_folds_case_and_punctuation(self) -> None:
        assert s1.title_key("Mamba: Linear-Time Sequence Modeling") == s1.title_key(
            "mamba  linear time sequence modeling"
        )


class TestScoreItems:
    def _pool(self, ids: list[str]) -> dict:
        return {"t0_ids": ["2001.00001"], "top": [{"arxiv_id": i} for i in ids]}

    def _fetch(self, papers: dict[str, dict]):
        calls: list[list[str]] = []

        def fetch(ids: list[str]) -> list[dict]:
            calls.append(list(ids))
            return [{"arxiv_id": f"{i}v2", **papers[i]} for i in ids if i in papers]

        return fetch, calls

    def test_applies_every_rule_before_any_call(self) -> None:
        rec = {"key": "k", "case": "k", "head_date": "2026-09-01"}
        ids = [
            "2001.00001",  # cited at T0
            "2101.00001",  # cited at HEAD
            "2611.00001",  # posted after HEAD
            "2101.00002",  # no abstract
            "2101.00003",  # withdrawn
            "2101.00004",  # same title as the adoption
            "2101.00005",  # eligible
            "2101.00005",  # duplicate
            "2101.00006",  # no metadata
        ]
        papers = {
            "2101.00002": {"title": "B", "abstract": ""},
            "2101.00003": {"title": "C", "abstract": "This paper has been withdrawn."},
            "2101.00004": {"title": "The  Adopted Paper", "abstract": "x y"},
            "2101.00005": {"title": "E", "abstract": "a\n b"},
            "2201.00001": {"title": "the adopted paper", "abstract": "z"},
        }
        fetch, calls = self._fetch(papers)
        out = s1.score_items(
            rec, [{"id": "2201.00001"}], self._pool(ids), {"2101.00001", "2201.00001"}, fetch
        )
        arms = {(i["arm"], i["arxiv_id"]) for i in out["items"]}
        assert arms == {("adopted", "2201.00001"), ("control", "2101.00005")}
        assert out["excluded"] == {
            "cited at T0 or HEAD": 2,
            "duplicate id": 1,
            "no abstract": 1,
            "no metadata": 1,
            "not available by HEAD": 1,
            "same title as an adoption": 1,
            "withdrawn": 1,
        }
        control = next(i for i in out["items"] if i["arm"] == "control")
        assert control["abstract"] == "a b"  # normalised the same way for both arms
        assert len(calls) == 2 and calls[1] == ["2101.00006"]  # one retry for dropped ids

    def test_a_missing_adoption_is_listed_not_dropped_silently(self) -> None:
        rec = {"key": "k", "case": "k", "head_date": "2026-09-01"}
        fetch, _ = self._fetch({})
        out = s1.score_items(rec, [{"id": "2201.00009"}], self._pool([]), set(), fetch)
        assert out["missing"] == ["2201.00009"] and out["items"] == []


# ---------------------------------------------------------------------------------------
# Section 2: own work
# ---------------------------------------------------------------------------------------
class TestOwnWork:
    @pytest.mark.parametrize(
        ("author", "name", "email", "rule"),
        [
            ("Ada Lovelace", "Ada Lovelace", "x@y.z", "name"),
            ("Ada Lovelace", "Lovelace Ada", "x@y.z", "name"),
            ("Ada Lovelace", "lovelaceada", "x@y.z", "handle"),
            ("Ada Lovelace", "AE-fan", "ada.lovelace@example.invalid", "e-mail local part"),
            ("José García", "Jose Garcia", "x@y.z", "name"),
            ("J. Smith", "John Smith", "x@y.z", None),  # an initial is not a name
            ("J. Smith", "Smith", "x@y.z", None),  # one token left is too weak to match on
            ("Yu Wang", "Yue Wang", "x@y.z", None),
            ("Plato", "Plato", "x@y.z", None),
            ("Ada King Lovelace Byron", "adakinglovelacebyron", "x@y.z", None),  # 4 tokens
        ],
    )
    def test_author_matching(self, author: str, name: str, email: str, rule: str | None) -> None:
        assert s1.match_rule(author, name, email) == rule
        assert s1.author_matches(author, name, email) is (rule is not None)

    def test_evidence_names_names_and_never_an_email(self) -> None:
        people = [{"name": "Ada Lovelace", "email": "ada@private.example", "commits": 12}]
        paper = {
            "title": "T",
            "abstract": "Code: github.com/AnalyticalEngine/notes",
            "authors": ["Ada Lovelace", "C. Babbage"],
        }
        ev = s1.own_work_evidence(paper, "analyticalengine", people)
        assert ev["own_work"] and ev["owner_link"]
        assert ev["author_matches"] == ["Ada Lovelace = Ada Lovelace (12 commits; name)"]
        assert "private.example" not in json.dumps(ev)

    def test_no_evidence_is_external(self) -> None:
        ev = s1.own_work_evidence({"title": "T", "abstract": "A", "authors": ["X Y"]}, "o", [])
        assert ev["own_work"] is False


# ---------------------------------------------------------------------------------------
# Section 6: the scoring loop, with stub scorers
# ---------------------------------------------------------------------------------------
class TestScorePass:
    def _state(self, n: int) -> dict:
        return {"items": [{"arxiv_id": f"2101.{i:05d}", "abstract": "a"} for i in range(n)]}

    def test_a_parseable_score_is_never_asked_for_again(self) -> None:
        state = self._state(3)
        calls: Counter[str] = Counter()

        def gate(item: dict) -> tuple[int, str]:
            calls["g" + item["arxiv_id"]] += 1
            if item["arxiv_id"].endswith("1") and calls["g" + item["arxiv_id"]] == 1:
                raise ValueError("bad json")
            return 2, "r"

        def rescore(item: dict) -> tuple[float, float]:
            calls["e" + item["arxiv_id"]] += 1
            return 6.0, 0.7

        budget = s1.Budget(100)
        for abort in (True, False):
            s1.score_pass(
                "k", state, None, gate, rescore, budget, lambda: None, abort_on_streak=abort
            )
        assert all(i["g"] == 2 and i["e"] == 6.0 for i in state["items"])
        assert calls["g2101.00001"] == 2  # failed once, retried once
        assert calls["g2101.00000"] == 1 and calls["e2101.00000"] == 1
        assert state["items"][1]["g_attempts"] == 2 and "g_error" not in state["items"][1]

    def test_a_streak_of_failures_stops_everything_in_the_first_pass(self) -> None:
        state = self._state(20)

        def gate(item: dict) -> tuple[int, str]:
            raise TimeoutError("provider down")

        budget = s1.Budget(100)
        with pytest.raises(SystemExit, match="consecutive failures"):
            s1.score_pass("k", state, None, gate, gate, budget, lambda: None, abort_on_streak=True)
        assert budget.stop.is_set()
        with pytest.raises(SystemExit, match="stopped"):
            budget.take()

    def test_the_retry_pass_records_failures_and_does_not_abort(self) -> None:
        state = self._state(20)

        def gate(item: dict) -> tuple[int, str]:
            raise ValueError("unparseable")

        s1.score_pass(
            "k", state, None, gate, gate, s1.Budget(100), lambda: None, abort_on_streak=False
        )
        assert all("g_error" in i for i in state["items"])

    def test_the_call_cap_stops_the_run(self) -> None:
        state = self._state(10)
        budget = s1.Budget(5)
        with pytest.raises(SystemExit, match="cap"):
            s1.score_pass(
                "k",
                state,
                None,
                lambda i: (2, "r"),
                lambda i: (5.0, 0.5),
                budget,
                lambda: None,
                abort_on_streak=True,
            )

    def test_no_call_is_made_after_the_deadline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(s1, "DEADLINE", s1.datetime(2020, 1, 1, tzinfo=s1.UTC))
        calls: list[str] = []
        with pytest.raises(SystemExit, match="deadline"):
            s1.score_pass(
                "k",
                self._state(2),
                None,
                lambda i: calls.append("g") or (2, "r"),
                lambda i: calls.append("e") or (5.0, 0.5),
                s1.Budget(100),
                lambda: None,
                abort_on_streak=True,
            )
        assert calls == []

    def test_skips_items_that_cannot_be_scored(self) -> None:
        state = {"items": [{"arxiv_id": "2101.00001", "abstract": "", "error": "no abstract"}]}
        s1.score_pass(
            "k",
            state,
            None,
            lambda i: 1 / 0,
            lambda i: 1 / 0,
            s1.Budget(1),
            lambda: None,
            abort_on_streak=True,
        )
        assert "g" not in state["items"][0]

    def test_the_committed_record_carries_no_text(self) -> None:
        state = {
            "key": "k",
            "repo": "o/r",
            "cohort": "walked",
            "t0": "t",
            "head_date": "2026-01-01",
            "gate_model": "g",
            "rescore_model": "r",
            "pool_sha256": "p",
            "repo_block_sha256": "b",
            "excluded": {},
            "missing": [],
            "code_commit": "c",
            "started_at": "s",
            "items": [
                {
                    "arm": "adopted",
                    "arxiv_id": "2101.00001",
                    "half_year": 4042,
                    "title": "Code at github.com/o/r",
                    "abstract": "see github.com/o/r",
                    "g": 2,
                    "g_reason": "mentions github.com/o/r",
                    "e": 7.0,
                    "p": 0.7,
                },
                {
                    "arm": "control",
                    "arxiv_id": "2101.00002",
                    "half_year": 4042,
                    "title": "T",
                    "abstract": "A",
                    "g_error": "ValueError: no JSON object in the reply: see github.com/o/r",
                    "e_error": "TimeoutError: read timed out",
                },
            ],
        }
        record = s1.committed_record(state, 2 / 3)
        assert "github.com" not in json.dumps(record)
        assert record["items"][0]["shown"] is True
        assert record["items"][0]["error"] is None
        assert record["items"][1]["error"] == "g: ValueError; e: TimeoutError"

    def test_every_run_reaches_the_score_files_and_the_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(s1, "SCORES", tmp_path / "scores")
        monkeypatch.setattr(s1, "MANIFEST", tmp_path / "manifest.json")
        monkeypatch.setattr(s1, "PARTIAL", tmp_path / "partial")
        state = {
            "key": "k",
            "repo": "o/r",
            "cohort": "walked",
            "t0": "t",
            "head_date": "2026-01-01",
            "gate_model": "g",
            "rescore_model": "r",
            "pool_sha256": "p",
            "repo_block_sha256": "b",
            "excluded": {},
            "missing": [],
            "code_commit": "c",
            "started_at": "s",
            "items": [
                {
                    "arm": "adopted",
                    "arxiv_id": "2101.00001",
                    "half_year": 4042,
                    "title": "T",
                    "abstract": "A",
                    "g": 2,
                }
            ],
        }
        s1.write_scores({"k": state}, 2 / 3, "t1", 7, "stopped: the deadline", covers_all=True)
        partial = json.loads((tmp_path / "partial" / "k.json").read_text(encoding="utf-8"))
        assert partial == state  # the partial file is never behind the score file
        (tmp_path / "scores" / "forged.json").write_text("{}", encoding="utf-8")
        s1.write_scores({"k": state}, 2 / 3, "t2", 3, "", covers_all=False)
        manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert [r["model_calls"] for r in manifest["runs"]] == [7, 3]
        assert manifest["runs"][0]["stopped"] == "stopped: the deadline"
        assert [r["covers_all"] for r in manifest["runs"]] == [True, False]
        assert manifest["runs"][1]["items_without_both_scores"] == 1
        assert manifest["runs"][1]["retriable"] == 1
        assert manifest["sha256"]["k"] == s1.file_sha256(tmp_path / "scores" / "k.json")
        assert "forged" not in manifest["sha256"]  # a run hashes only the files it wrote

    def test_scores_are_written_under_each_repositorys_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading
        import time

        for name in ("SCORES", "PARTIAL"):
            monkeypatch.setattr(s1, name, tmp_path / name.lower())
        monkeypatch.setattr(s1, "MANIFEST", tmp_path / "manifest.json")
        state = {
            "key": "k", "repo": "o/r", "cohort": "walked", "t0": "t", "head_date": "2026-01-01",
            "gate_model": "g", "rescore_model": "r", "pool_sha256": "p",
            "repo_block_sha256": "b", "excluded": {}, "missing": [], "code_commit": "c",
            "started_at": "s",
            "items": [{"arm": "adopted", "arxiv_id": "2101.00001", "half_year": 4042,
                       "title": "T", "abstract": "A"}],
        }  # fmt: skip
        lock = threading.Lock()
        held = threading.Event()

        def worker() -> None:  # a worker that records a score while holding the lock
            with lock:
                held.set()
                time.sleep(0.3)
                state["items"][0].update(g=2, e=5.0, p=0.5)

        t = threading.Thread(target=worker)
        t.start()
        assert held.wait(5)
        s1.write_scores({"k": state}, 2 / 3, "t", 1, "", covers_all=True, locks={"k": lock})
        t.join()
        score = json.loads((tmp_path / "scores" / "k.json").read_text(encoding="utf-8"))
        partial = json.loads((tmp_path / "partial" / "k.json").read_text(encoding="utf-8"))
        assert score["items"][0]["e"] == 5.0 and partial["items"][0]["e"] == 5.0

    def test_a_stop_reason_carries_no_model_reply(self) -> None:
        def gate(item: dict) -> tuple[int, str]:
            raise ValueError("no JSON object in triage response: see github.com/o/r")

        def rescore(item: dict) -> tuple[float, float]:
            raise TimeoutError("read timed out")

        budget = s1.Budget(100)
        with pytest.raises(SystemExit, match="consecutive failures"):
            s1.score_pass(
                "k",
                self._state(20),
                None,
                gate,
                rescore,
                budget,
                lambda: None,
                abort_on_streak=True,
            )
        assert "github.com" not in budget.reason
        assert budget.reason.endswith("last e: TimeoutError")


class TestRunPasses:
    """Section 6: the two passes, a fatal stop, and an interrupt."""

    @staticmethod
    def _recs(n: int) -> list[dict]:
        return [{"key": f"r{i}"} for i in range(n)]

    def test_both_passes_run_when_nothing_stops(self) -> None:
        import threading

        seen: list[tuple[str, bool]] = []
        lock = threading.Lock()

        def job(rec: dict, abort_on_streak: bool) -> None:
            with lock:
                seen.append((rec["key"], abort_on_streak))

        s1.run_passes(self._recs(5), job, s1.Budget(10), 2)
        assert sorted(seen) == sorted((f"r{i}", a) for i in range(5) for a in (True, False))

    def test_a_fatal_job_stops_the_run_and_is_named_by_type(self) -> None:
        def job(rec: dict, abort_on_streak: bool) -> None:
            if rec["key"] == "r1":
                raise RuntimeError("boom, see github.com/o/r")

        budget = s1.Budget(10)
        with pytest.raises(SystemExit, match="score stopped"):
            s1.run_passes(self._recs(3), job, budget, 1)
        assert budget.reason == "RuntimeError"

    # Before 3.13, an interrupt that lands inside `Thread.join` makes Python record a running thread
    # as stopped: the handler added for bpo-45274 takes the lock the thread still holds for its own.
    # The runner's last wait trusts that record, so it can return while a repository is still being
    # scored, and this test then fails or passes by timing. The runner stays as registered. Its one
    # scoring run was not interrupted (the manifest's stop reason is empty), and scoring has ended.
    @pytest.mark.skipif(
        sys.version_info < (3, 13),
        reason="Python marks a running thread as stopped on an interrupt",
    )
    @pytest.mark.parametrize("delay", [0.0, 0.3])  # in a worker's start-up, and mid-pass
    def test_an_interrupt_halts_and_waits_for_running_repositories(self, delay: float) -> None:
        import _thread
        import threading
        import time

        started: list[str] = []
        done: list[str] = []
        lock = threading.Lock()

        def job(rec: dict, abort_on_streak: bool) -> None:
            with lock:
                started.append(rec["key"])
            if rec["key"] == "r0":
                time.sleep(delay)
                _thread.interrupt_main()
            time.sleep(0.5)
            with lock:
                done.append(rec["key"])

        budget = s1.Budget(10)
        with pytest.raises(KeyboardInterrupt):
            s1.run_passes(self._recs(10), job, budget, 2)
        assert budget.stop.is_set() and budget.reason == "interrupted"
        assert sorted(done) == sorted(started)  # nothing still running when it returns
        assert len(started) < 10  # and the rest never started


# ---------------------------------------------------------------------------------------
# Units built from score files
# ---------------------------------------------------------------------------------------
def _item(arm: str, pid: str, g: int | None, e: float | None, shown: bool | None = None) -> dict:
    return {
        "arm": arm,
        "arxiv_id": pid,
        "half_year": s1.half_year(pid),
        "g": g,
        "e": e,
        "shown": shown,
    }


class TestMatchedUnits:
    @pytest.fixture
    def scores(self) -> dict:
        items = [
            _item("adopted", "2401.00001", 2, 6.0, True),
            _item("adopted", "2401.00002", 1, 2.0, False),
            _item("adopted", "2401.00003", None, None),
            _item("control", "2402.00001", 2, 5.0, False),
            _item("control", "2403.00001", 2, 7.0, True),
            _item("control", "2404.00001", 1, 3.0, False),
            _item("control", "2405.00001", 0, 1.0, False),
            _item("control", "2406.00001", 3, None),  # unscored: never a control
            _item("control", "1901.00001", 3, 9.0, True),  # far away in time
        ]
        return {"k": {"cohort": "walked", "items": items, "missing": []}}

    def _rows(self) -> list[dict]:
        return [
            {"key": "k", "id": pid, "half_year": s1.half_year(pid)}
            for pid in ("2401.00001", "2401.00002", "2401.00003", "2401.00009")
        ]

    def test_shares_against_the_matched_window_only(self, scores: dict) -> None:
        units, dropped = s1.matched_units(self._rows(), scores, s1.auc_value(s1._rescore))
        by_id = {u["id"]: u for u in units}
        assert by_id["2401.00001"]["n_controls"] == 4
        assert by_id["2401.00001"]["value"] == pytest.approx(3 / 4)
        assert by_id["2401.00002"]["value"] == pytest.approx(1 / 4)
        assert by_id["2401.00001"]["radius"] == 0
        assert by_id["2401.00001"]["offset_years"] == 0.0
        assert dropped["unscored"] == ["k/2401.00003", "k/2401.00009"]
        assert dropped["unmatched"] == [] and dropped["filtered"] == []

    def test_a_repository_without_scores_counts_as_unscored(self, scores: dict) -> None:
        rows = [{"key": "gone", "id": "2401.00001", "half_year": 4048}]
        _, dropped = s1.matched_units(rows, scores, s1.auc_value(s1._rescore))
        assert dropped["unscored"] == ["gone/2401.00001"]

    def test_composite_and_shown_gap(self, scores: dict) -> None:
        units, _ = s1.matched_units(self._rows()[:1], scores, s1.auc_value(s1._composite))
        assert units[0]["value"] == pytest.approx(3 / 4)
        units, _ = s1.matched_units(self._rows()[:1], scores, s1.shown_gap)
        assert units[0]["value"] == pytest.approx(1 - 1 / 4)

    def test_filters_act_before_the_window(self, scores: dict) -> None:
        band = lambda i: i["g"] == 2  # noqa: E731
        units, dropped = s1.matched_units(
            self._rows()[:2], scores, s1.auc_value(s1._rescore), adoption_ok=band, control_ok=band
        )
        assert [u["id"] for u in units] == ["2401.00001"]
        assert units[0]["n_controls"] == 2  # the band holds 5.0 and 7.0 only
        assert dropped["filtered"] == ["k/2401.00002"]

    def test_secondary_3_keeps_pre_cutoff_controls_out(self) -> None:
        items = [
            _item("adopted", "2310.00001", 2, 6.0),
            *[_item("control", f"2309.0000{i}", 2, 9.0) for i in range(1, 5)],
            *[_item("control", f"2311.0000{i}", 2, 1.0) for i in range(1, 5)],
        ]
        scores = {"k": {"cohort": "walked", "items": items, "missing": []}}
        rows = [{"key": "k", "id": "2310.00001", "half_year": s1.half_year("2310.00001")}]
        everything, _ = s1.matched_units(rows, scores, s1.auc_value(s1._rescore))
        post, _ = s1.matched_units(
            rows,
            scores,
            s1.auc_value(s1._rescore),
            control_ok=lambda c: s1.paper_after_rescorer_cutoff(c["arxiv_id"]),
        )
        assert everything[0]["value"] == pytest.approx(0.5)
        assert post[0]["value"] == 1.0 and post[0]["n_controls"] == 4

    def test_unscored_fraction_counts_missing_and_failed(self, scores: dict) -> None:
        scores["k"]["missing"] = ["2401.00009"]
        assert s1.unscored_fraction(scores, "walked") == pytest.approx(3 / 10)


class TestShownDecision:
    def test_follows_the_product_rule(self) -> None:
        t = 2 / 3
        assert s1.shown(3, 0.1, t) is True
        assert s1.shown(2, 0.67, t) is True
        assert s1.shown(2, 0.66, t) is False
        assert s1.shown(1, 0.99, t) is False
        assert s1.shown(None, 0.9, t) is None


# ---------------------------------------------------------------------------------------
# Section 3 and the header: the system and the registration gate
# ---------------------------------------------------------------------------------------
class TestTheMeasuredConfiguration:
    def test_parses_to_the_measured_run(self) -> None:
        args = s1.measured_args()
        assert args.sources == ["arxiv"]
        assert args.rr_all_time and args.rr_hyde and args.rr_hybrid and args.rr_rerank
        assert args.rr_triage and args.rr_finescale
        assert (args.rr_pool, args.rr_window, args.rr_w_embedding) == (50, 15, 1.5)
        assert (args.rr_hyde_hypotheses, args.rr_hyde_top_k) == (4, 100)
        assert args.rr_hyde_hypotheses_file is None
        assert args.rr_bigrams == "verified"
        assert (args.rr_prose_chars, args.rr_prose_anchor) == (300, "start")
        assert args.rr_triage_model == "claude-haiku-4-5"
        assert args.rr_gate_model in ("", None)
        assert args.rr_gate_provider == "claude"
        assert args.rr_min_actionable == 2
        assert args.rr_finescale_model == "gpt-4o-mini"
        assert args.rr_finescale_threshold == pytest.approx(2 / 3)
        assert not args.rr_scan_source and not args.rr_typed_anchors
        assert Path(args.rr_hyde_index).is_absolute()

    def test_the_registration_lists_the_same_flags(self) -> None:
        prereg = (ROOT / "evals" / "PREREG-s1-same-pool-adoption.md").read_text(encoding="utf-8")
        block = re.search(r"```\n(--sources.*?)```", prereg, re.S)
        assert block is not None
        assert block.group(1).split() == list(s1.MEASURED_ARGV[2:])


class TestTheRegistrationText:
    """Every count the registration states is the committed cohort's, so neither can drift."""

    @pytest.fixture(scope="class")
    def text(self) -> str:
        return (ROOT / "evals" / "PREREG-s1-same-pool-adoption.md").read_text(encoding="utf-8")

    @pytest.fixture(scope="class")
    def rows(self) -> list[dict]:
        path = ROOT / "evals" / "s1" / "cohort.json"
        return list(json.loads(path.read_text(encoding="utf-8"))["rows"])

    @staticmethod
    def _shape(rows: list[dict], pred: object) -> tuple[int, int, float, int]:
        sizes = Counter(r["key"] for r in rows if pred(r))  # type: ignore[operator]
        n = sum(sizes.values())
        return (
            n,
            len(sizes),
            round(n * n / sum(v * v for v in sizes.values()), 1),
            max(sizes.values()),
        )

    def test_the_population_table(self, text: str, rows: list[dict]) -> None:
        table = text.split("Counted on 2026-12-10")[1].split("Effective repositories is")[0]
        stated = {
            m.group(1).strip(): tuple(c.strip() for c in m.group(2).split("|"))
            for m in re.finditer(r"^\| ([^|]+) \| (.+) \|$", table, re.M)
        }
        populations = {
            "walked, usable": lambda r: r["walked_usable"],
            "primary": lambda r: r["primary"],
            "secondary 1: adopted on or after 2023-10-01": lambda r: (
                r["primary"] and r["after_rescorer_cutoff"]
            ),
            "secondaries 2 and 4: adopted on or after 2025-08-01": lambda r: (
                r["primary"] and r["after_gate_cutoff"]
            ),
            "secondary 3: paper first submitted on or after 2023-10-01": lambda r: (
                r["primary"] and r["paper_after_rescorer_cutoff"]
            ),
            "benchmark": lambda r: r["cohort"] == "benchmark",
        }
        for label, pred in populations.items():
            n, k, eff, top = self._shape(rows, pred)
            assert stated[label] == (str(n), str(k), str(eff), str(top)), label
        own = Counter(r["key"] for r in rows if r["walked_usable"] and r["own_work"])
        assert stated["of which own work"][:2] == (str(sum(own.values())), str(len(own)))

    def test_the_cohort_table_and_the_counts_in_the_prose(
        self, text: str, rows: list[dict]
    ) -> None:
        def shape(pred: object) -> tuple[int, int]:
            n, k, _, _ = self._shape(rows, pred)
            return n, k

        prose = " ".join(text.split())
        n, k = shape(lambda r: r["cohort"] == "walked")
        assert f"| walked | {k} | {n} |" in text
        n, k = shape(lambda r: r["cohort"] == "benchmark")
        assert f"| benchmark | {k} | {n} |" in text
        n, k = shape(lambda r: r["reverse_page"])
        assert f"drops {n} walked adoptions in {k} repositories" in prose
        n, k = shape(lambda r: r["primary"] and not r["after_rescorer_cutoff"])
        assert f"Of the 95 primary adoptions, {n} (in {k}" in prose
        primary = {r["key"] for r in rows if r["primary"]}
        usable = {r["key"] for r in rows if r["walked_usable"]}
        assert f"In {len(usable - primary)} walked repositories every usable" in prose
        before = [r for r in rows if r["primary"] and not r["after_rescorer_cutoff"]]
        dated = [r for r in before if r.get("adoption_date")]
        assert all(str(r["adoption_date"]) < s1.RESCORER_CUTOFF for r in dated)
        assert f"Of those, {len(dated)} were committed before it." in prose
        exposed = [
            r
            for r in rows
            if r["primary"]
            and r["after_rescorer_cutoff"]
            and str(r.get("t0_commit_date") or "") < s1.RESCORER_CUTOFF
        ]
        assert f"For {len(exposed)} more, in {len({r['key'] for r in exposed})} repositories" in (
            prose
        )
        bench_own = sum(1 for r in rows if r["cohort"] == "benchmark" and r["own_work"])
        assert f"The rules mark {bench_own} of them as own work" in prose
        later = [
            r
            for r in rows
            if r["primary"]
            and s1.id_year_month(r["id"])
            > tuple(int(x) for x in str(r["t0_commit_date"])[:7].split("-"))
        ]
        assert f"{len(later)} were first submitted in a later month than their T0" in prose

    def test_the_expected_volume(self, text: str, rows: list[dict]) -> None:
        import judge_validity_pool as jvp

        recs = s1.repositories(rows)
        heads = jvp.head_ids_for([r["case"] for r in recs])
        eligible = 0
        for rec in recs:
            pool = json.loads((s1.POOLS / f"{rec['key']}.json").read_text(encoding="utf-8"))
            cited = set(pool["t0_ids"]) | heads[rec["case"]]
            ids = dict.fromkeys(e["arxiv_id"] for e in pool["top"])
            eligible += sum(
                1 for p in ids if p not in cited and s1.available_by_head(p, rec["head_date"])
            )
        prose = " ".join(text.split())
        assert f"the {len(rows)} adoption rows and the {eligible:,} top-50 candidates" in prose
        total = len(rows) + eligible
        assert f"at most about {round(total, -1):,} items" in prose
        assert f"At most about {round(2 * total, -2):,} calls" in prose

    def test_the_power_table_follows_its_stated_approximation(self, text: str) -> None:
        from statistics import NormalDist

        norm = NormalDist()
        table = text.split("## 8. Power")[1].split("## 9.")[0]
        for line in re.findall(r"^\| (0\.\d\d) \| (.+) \|$", table, re.M):
            auc = float(line[0])
            for n, stated in zip((95, 61, 33), line[1].split("|"), strict=True):
                se = 0.042 * (95 / n) ** 0.5
                power = 1 - norm.cdf(norm.inv_cdf(0.975) - (auc - 0.5) / se)
                assert f"{power:.2f}" == stated.strip(), (auc, n)


class TestTheRegistrationGate:
    def test_draft_anywhere_is_not_binding(self) -> None:
        assert not s1.registration_is_binding("File: `x`. Status: DRAFT, 2026-12-10.\n")
        assert not s1.registration_is_binding("<!-- DRAFT -->\nFile: `x`. Status: REGISTERED.\n")

    def test_without_draft_it_binds(self) -> None:
        assert s1.registration_is_binding("File: `x`. Status: REGISTERED 2026-12-17.\n")

    def test_no_status_line_is_not_binding(self) -> None:
        assert not s1.registration_is_binding("no status here\n")

    def test_score_refuses_while_anything_is_unbound(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(s1, "binding_problems", lambda: ["the registration is a DRAFT"])
        with pytest.raises(SystemExit, match="DRAFT"):
            s1.run_score(None, 1)

    def test_the_committed_registration_binds(self) -> None:
        assert s1.registration_is_binding()

    def test_a_draft_is_a_binding_problem(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(s1, "registration_is_binding", lambda text=None: False)
        assert "the registration still contains the word DRAFT" in s1.binding_problems()

    def test_score_refuses_after_the_deadline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from datetime import UTC, datetime

        monkeypatch.setattr(s1, "DEADLINE", datetime(2020, 1, 1, tzinfo=UTC))
        with pytest.raises(SystemExit, match="deadline"):
            s1.run_score(None, 1)


# ---------------------------------------------------------------------------------------
# Section 7 end to end: `analyze` over synthetic files
# ---------------------------------------------------------------------------------------
def _write(path: Path, payload: object) -> str:
    return s1.write_json(path, payload)


@pytest.fixture
def synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Twelve walked repositories and two benchmark ones; adoptions outscore their controls."""
    for name in ("COHORT", "POOLS", "SCORES", "MANIFEST", "EXCLUDED_REPOS"):
        monkeypatch.setattr(s1, name, tmp_path / name.lower())
    rows, manifest = [], {}
    for r in range(14):
        cohort = "walked" if r < 12 else "benchmark"
        key = f"o__r{r}"
        controls = [f"24{m:02d}.{10000 + r * 10 + m}" for m in range(1, 7)]
        adopted = [f"24{m:02d}.{20000 + r * 10 + m}" for m in (2, 3)]
        items = []
        for i, pid in enumerate(adopted):
            row = {
                "cohort": cohort,
                "case": key,
                "key": key,
                "repo": f"o/r{r}",
                "id": pid,
                "half_year": s1.half_year(pid),
                "t0": "t",
                "reverse_page": False,
                "excluded_repo": False,
                "own_work": i == 1 and r == 0,
                "paper_after_rescorer_cutoff": True,
                "after_gate_cutoff": i == 1,
            }
            row["walked_usable"] = cohort == "walked"
            row["after_rescorer_cutoff"] = cohort == "walked" and not (r == 1 and i == 0)
            row["primary"] = row["walked_usable"] and row["own_work"] is False
            rows.append(row)
            items.append(_item("adopted", pid, 2, 6.0 + i, True))
        for j, pid in enumerate(controls):
            items.append(_item("control", pid, 2 if j % 2 else 1, float(j), j == 5))
        pool_sha = _write(
            tmp_path / "pools" / f"{key}.json",
            {
                "top": [{"arxiv_id": c} for c in controls[:3] + adopted[:1]],
                "candidate_ids": controls + adopted,
            },
        )
        manifest[key] = _write(
            tmp_path / "scores" / f"{key}.json",
            {"cohort": cohort, "items": items, "missing": [], "pool_sha256": pool_sha},
        )
    _write(
        tmp_path / "manifest", {"sha256": manifest, "runs": [{"repositories": sorted(manifest)}]}
    )
    _write(tmp_path / "cohort", {"rows": rows})
    return tmp_path


class TestAnalyzeEndToEnd:
    def test_reports_every_registered_endpoint(self, synthetic: Path) -> None:
        out = s1.analyze()
        p = out["primary"]
        assert p["n_adoptions"] == 23 and p["n_clusters"] == 12  # r0's own work is out
        assert p["estimate"] == 1.0 and p["test"]["passes"] is True
        assert out["verdict"] == "pass"
        sec = out["secondary"]
        assert list(sec) == [
            "rescore_auc_adopted_after_rescorer_cutoff",
            "composite_auc_after_gate_cutoff",
            "rescore_auc_paper_after_cutoff",
            "shown_rate_difference_after_gate_cutoff",
        ]
        assert sec["rescore_auc_adopted_after_rescorer_cutoff"]["n_adoptions"] == 22
        assert sec["composite_auc_after_gate_cutoff"]["n_adoptions"] == 11
        gap = sec["shown_rate_difference_after_gate_cutoff"]["estimate"]
        assert gap == pytest.approx(1 - 1 / 6, abs=1e-4)
        desc = out["descriptive"]
        assert desc["rescore_auc_including_own_work"]["n_adoptions"] == 24
        assert desc["benchmark_rescore_auc"]["n_adoptions"] == 4
        assert desc["reach_primary"]["n"] == 23

    def test_only_the_primary_and_the_secondaries_carry_a_test(self, synthetic: Path) -> None:
        out = s1.analyze()
        assert "test" in out["primary"]
        assert all("test" in v for v in out["secondary"].values())
        assert not any("test" in v for v in out["descriptive"].values() if isinstance(v, dict))

    def test_a_scored_repository_cannot_be_excluded(self, synthetic: Path) -> None:
        _write(synthetic / "excluded_repos", {"o__r3": "late exclusion"})
        with pytest.raises(SystemExit, match="never excluded"):
            s1.analyze()

    def test_the_benchmark_cohort_never_enters_the_primary(self, synthetic: Path) -> None:
        out = s1.analyze()
        assert "o__r12" not in json.dumps(out["primary"])

    def test_stops_when_too_much_is_unscored(self, synthetic: Path) -> None:
        path = synthetic / "scores" / "o__r0.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["missing"] = [f"x{i}" for i in range(20)]
        manifest = json.loads((synthetic / "manifest").read_text(encoding="utf-8"))
        manifest["sha256"]["o__r0"] = _write(path, data)
        _write(synthetic / "manifest", manifest)
        out = s1.analyze()
        assert "_refused" in out["primary"] and out["verdict"] == "refused"
        assert "_refused" not in out["descriptive"]["benchmark_rescore_auc"]

    def test_stops_when_too_many_adoptions_are_lost(self, synthetic: Path) -> None:
        for r in range(3):
            path = synthetic / "scores" / f"o__r{r}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            for it in data["items"]:
                if it["arm"] == "adopted":
                    it["e"] = None
            manifest = json.loads((synthetic / "manifest").read_text(encoding="utf-8"))
            manifest["sha256"][f"o__r{r}"] = _write(path, data)
            _write(synthetic / "manifest", manifest)
        out = s1.analyze()
        assert "more than 10 percent of the primary" in out["primary"]["_refused"]
        assert out["verdict"] == "refused"
        assert set(out["primary"]) == {"_refused", "dropped"}  # no numbers to quote
        assert all("_refused" in v for v in out["secondary"].values())
        desc = out["descriptive"]
        for name in (
            "rescore_auc_band_only",
            "rescore_auc_including_own_work",
            "rescore_auc_radius_at_most_1",
        ):
            assert set(desc[name]) == {"_refused"}, name
        assert "_refused" not in desc["benchmark_rescore_auc"]
        assert s1.stop_shares()["primary adoptions lost"] > s1.ADOPTION_STOP

    def test_refuses_a_score_file_the_manifest_does_not_know(self, synthetic: Path) -> None:
        path = synthetic / "scores" / "o__r3.json"
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with pytest.raises(SystemExit, match="manifest"):
            s1.analyze()

    def test_refuses_scores_made_from_another_pool(self, synthetic: Path) -> None:
        _write(synthetic / "pools" / "o__r3.json", {"top": [], "candidate_ids": []})
        with pytest.raises(SystemExit, match="different pool"):
            s1.analyze()

    def test_refuses_a_missing_score_file(self, synthetic: Path) -> None:
        (synthetic / "scores" / "o__r3.json").unlink()
        with pytest.raises(SystemExit, match="unscored"):
            s1.analyze()

    def test_an_excluded_repository_is_not_required(self, synthetic: Path) -> None:
        (synthetic / "scores" / "o__r13.json").unlink()
        manifest = json.loads((synthetic / "manifest").read_text(encoding="utf-8"))
        manifest["sha256"].pop("o__r13")
        manifest["runs"][0]["repositories"].remove("o__r13")
        _write(synthetic / "manifest", manifest)
        _write(synthetic / "excluded_repos", {"o__r13": "clone failed"})
        out = s1.analyze()
        assert out["excluded_repositories"] == {"o__r13": "clone failed"}

    def test_a_logged_repository_cannot_be_excluded(self, synthetic: Path) -> None:
        (synthetic / "scores" / "o__r13.json").unlink()
        _write(synthetic / "excluded_repos", {"o__r13": "deleted after scoring"})
        with pytest.raises(SystemExit, match="never excluded"):
            s1.analyze()

    def test_refuses_a_score_file_no_run_wrote(self, synthetic: Path) -> None:
        manifest = json.loads((synthetic / "manifest").read_text(encoding="utf-8"))
        manifest["runs"][0]["repositories"].remove("o__r5")
        _write(synthetic / "manifest", manifest)
        with pytest.raises(SystemExit, match="no logged run"):
            s1.analyze()

    def test_refuses_uncommitted_scores(
        self, synthetic: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import subprocess

        monkeypatch.setattr(s1, "ROOT", synthetic)  # the score files now sit inside the tree
        monkeypatch.setattr(
            s1,
            "_root_git",
            lambda *a, **k: subprocess.CompletedProcess(a, 0, "?? scores/o__r0.json\n", ""),
        )
        with pytest.raises(SystemExit, match="commit the score files"):
            s1.analyze()

    def test_a_failing_git_stops_the_analysis(
        self, synthetic: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import subprocess

        def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            # Untracked and ignored files must both be listed, whatever git's settings say.
            assert "--untracked-files=all" in args and "--ignored" in args
            if check:
                raise RuntimeError("git status failed: not a git repository")
            return subprocess.CompletedProcess(args, 128, "", "fatal: not a git repository")

        monkeypatch.setattr(s1, "ROOT", synthetic)
        monkeypatch.setattr(s1, "_root_git", git)
        with pytest.raises(RuntimeError, match="git status failed"):
            s1.analyze()

    def test_status_reads_the_stops_without_the_scores(self, synthetic: Path) -> None:
        out = s1.analyze()
        shares = s1.stop_shares()
        assert shares["walked items unscored"] == pytest.approx(out["unscored_fraction"]["walked"])
        assert shares["primary adoptions lost"] == 0.0
