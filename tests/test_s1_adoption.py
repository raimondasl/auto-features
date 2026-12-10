"""S1's rules, pinned on fixtures before any score exists. [PREREG-s1-same-pool-adoption]

Every test here uses synthetic scores. The registration fixes the analysis before the data, so
the analysis must be shown to do what the registration says on inputs whose answer is known by
hand, not on the real scores.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import s1_adoption as s1

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------------------
# Section 2: the population
# ---------------------------------------------------------------------------------------
class TestPrimaryPopulation:
    def test_an_adoption_commit_after_the_cutoff_is_in(self) -> None:
        assert s1.in_primary({"adoption_date": "2023-10-01", "t0_commit_date": "2019-01-01"})

    def test_an_adoption_commit_before_the_cutoff_is_out_whatever_t0_says(self) -> None:
        assert not s1.in_primary({"adoption_date": "2023-09-30", "t0_commit_date": "2024-01-01"})

    def test_no_adoption_date_falls_back_to_t0(self) -> None:
        assert s1.in_primary({"adoption_date": None, "t0_commit_date": "2024-09-14"})
        assert not s1.in_primary({"adoption_date": None, "t0_commit_date": "2022-10-11"})

    def test_unknown_never_counts_as_after(self) -> None:
        assert not s1.in_primary({"adoption_date": None, "t0_commit_date": None})
        assert not s1.in_primary({})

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

    def test_counts_match_the_registration(self, cohort: dict) -> None:
        prereg = (ROOT / "evals" / "PREREG-s1-same-pool-adoption.md").read_text(encoding="utf-8")
        c = cohort["counts"]
        assert (c["walked"]["adoptions"], c["walked"]["repositories"]) == (157, 52)
        assert (c["benchmark"]["adoptions"], c["benchmark"]["repositories"]) == (31, 8)
        assert (c["primary"]["adoptions"], c["primary"]["repositories"]) == (110, 41)
        assert "110 adoptions in 41 repositories" in prereg
        pac = c["primary_paper_after_cutoff"]
        assert (pac["adoptions"], pac["repositories"]) == (75, 30)
        assert "75 adoptions in 30 repositories" in " ".join(prereg.split())
        gate = c["walked_after_gate_cutoff"]
        assert (gate["adoptions"], gate["repositories"]) == (39, 19)
        assert "39 in 19 repositories" in prereg

    def test_flags_follow_the_rules(self, cohort: dict) -> None:
        for row in cohort["rows"]:
            assert row["primary"] == (row["cohort"] == "walked" and s1.in_primary(row))
            assert row["half_year"] == s1.half_year(row["id"])
            assert row["paper_after_rescorer_cutoff"] == s1.paper_after_rescorer_cutoff(row["id"])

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

    def test_is_deterministic_under_its_seed(self) -> None:
        units = _units({"a": [0.9, 0.7], "b": [0.4], "c": [0.6, 0.8, 0.5]})
        assert s1.bootstrap_units(units, iters=500) == s1.bootstrap_units(units, iters=500)

    def test_a_clear_effect_passes_and_a_null_does_not(self) -> None:
        strong = _units({f"r{i}": [0.8, 0.75] for i in range(30)})
        assert s1.bootstrap_units(strong, iters=500)["passes"] is True
        mixed = _units({f"r{i}": [0.9 if i % 2 else 0.1] for i in range(30)})
        out = s1.bootstrap_units(mixed, iters=500)
        assert out["passes"] is False and out["below"] is False
        assert out["lo"] < 0.5 < out["hi"]

    def test_below_is_reported_as_below(self) -> None:
        weak = _units({f"r{i}": [0.2, 0.25] for i in range(30)})
        out = s1.bootstrap_units(weak, iters=500)
        assert out["below"] is True and out["passes"] is False

    def test_the_null_is_a_parameter_for_the_shown_rate_difference(self) -> None:
        gap = _units({f"r{i}": [0.3, 0.2] for i in range(20)})
        assert s1.bootstrap_units(gap, iters=300, null=0.0)["passes"] is True

    def test_refuses_one_repository(self) -> None:
        out = s1.bootstrap_units(_units({"a": [0.9, 0.8]}), iters=100)
        assert "_refused" in out

    def test_resamples_repositories_not_adoptions(self) -> None:
        """Concentration must widen the interval; a paper-level resample would not see it."""
        spread = _units({f"r{i}": [0.9 if i % 2 else 0.3] * 1 for i in range(40)})
        lumped = _units({f"r{i}": [0.9 if i % 2 else 0.3] * 10 for i in range(4)})
        w_spread = s1.bootstrap_units(spread, iters=2000)
        w_lumped = s1.bootstrap_units(lumped, iters=2000)
        assert (w_lumped["hi"] - w_lumped["lo"]) > 2 * (w_spread["hi"] - w_spread["lo"])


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
        # The 2024-H1 window holds four scored controls: 5, 7, 3, 1. The 2019 paper and the
        # unscored one are not controls.
        assert by_id["2401.00001"]["n_controls"] == 4
        assert by_id["2401.00001"]["value"] == pytest.approx(3 / 4)
        assert by_id["2401.00002"]["value"] == pytest.approx(1 / 4)
        assert by_id["2401.00001"]["radius"] == 0
        assert dropped["unscored"] == ["k/2401.00003", "k/2401.00009"]
        assert dropped["unmatched"] == []

    def test_composite_and_shown_gap(self, scores: dict) -> None:
        units, _ = s1.matched_units(self._rows()[:1], scores, s1.auc_value(s1._composite))
        # (2, 6.0) beats (2, 5.0), (1, 3.0), (0, 1.0); loses to (2, 7.0).
        assert units[0]["value"] == pytest.approx(3 / 4)
        units, _ = s1.matched_units(self._rows()[:1], scores, s1.shown_gap)
        assert units[0]["value"] == pytest.approx(1 - 1 / 4)

    def test_unscored_fraction_counts_missing_and_failed(self, scores: dict) -> None:
        scores["k"]["missing"] = ["2401.00009"]
        # 9 items + 1 missing; unscored: 2401.00003, 2406.00001, and the missing one.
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
# Section 3 and section 0: the system and the registration gate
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
        listed = block.group(1).split()
        assert listed == list(s1.MEASURED_ARGV[2:])


class TestTheRegistrationGate:
    def test_draft_is_not_binding(self) -> None:
        assert not s1.registration_is_binding("File: `x`. Status: DRAFT, 2026-12-10.\n")

    def test_without_draft_it_binds(self) -> None:
        assert s1.registration_is_binding("File: `x`. Status: REGISTERED 2026-12-17.\n")

    def test_no_status_line_is_not_binding(self) -> None:
        assert not s1.registration_is_binding("no status here\n")

    def test_score_refuses_while_draft(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(s1, "registration_is_binding", lambda text=None: False)
        with pytest.raises(SystemExit, match="DRAFT"):
            s1.run_score(None, 1)


# ---------------------------------------------------------------------------------------
# Section 7 end to end: `analyze` over synthetic files
# ---------------------------------------------------------------------------------------
def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Twelve walked repositories and two benchmark ones; adoptions outscore their controls."""
    monkeypatch.setattr(s1, "COHORT", tmp_path / "cohort.json")
    monkeypatch.setattr(s1, "POOLS", tmp_path / "pools")
    monkeypatch.setattr(s1, "SCORES", tmp_path / "scores")
    rows, n = [], 0
    for r in range(14):
        cohort = "walked" if r < 12 else "benchmark"
        key = f"o__r{r}"
        controls = [f"24{m:02d}.{10000 + r * 10 + m}" for m in range(1, 7)]
        adopted = [f"24{m:02d}.{20000 + r * 10 + m}" for m in (2, 3)]
        items = []
        for i, pid in enumerate(adopted):
            n += 1
            rows.append(
                {
                    "cohort": cohort,
                    "case": key,
                    "key": key,
                    "repo": f"o/r{r}",
                    "id": pid,
                    "half_year": s1.half_year(pid),
                    "t0": "t",
                    "primary": cohort == "walked" and i == 0,
                    "paper_after_rescorer_cutoff": True,
                    "after_gate_cutoff": i == 1,
                }
            )
            items.append(_item("adopted", pid, 2, 6.0 + i, True))
        for j, pid in enumerate(controls):
            items.append(_item("control", pid, 2 if j % 2 else 1, float(j), j == 5))
        score_file = {"cohort": cohort, "items": items, "missing": []}
        _write(tmp_path / "scores" / f"{key}.json", score_file)
        _write(
            tmp_path / "pools" / f"{key}.json",
            {
                "top": [{"arxiv_id": c} for c in controls[:3] + adopted[:1]],
                "candidate_ids": controls + adopted,
            },
        )
    _write(tmp_path / "cohort.json", {"rows": rows})
    return tmp_path


class TestAnalyzeEndToEnd:
    def test_reports_every_registered_endpoint(self, synthetic: Path) -> None:
        out = s1.analyze()
        p = out["primary"]
        assert p["n_adoptions"] == 12 and p["n_clusters"] == 12
        # Adoption e = 6.0 against controls e = 0..5: it beats all six.
        assert p["estimate"] == 1.0 and p["passes"] is True
        assert out["verdict"] == "pass"
        sec = out["secondary"]
        assert set(sec) == {
            "composite_auc_primary",
            "rescore_auc_all_walked",
            "rescore_auc_paper_after_cutoff",
            "shown_rate_difference_primary",
        }
        assert sec["rescore_auc_all_walked"]["n_adoptions"] == 24
        gap = sec["shown_rate_difference_primary"]["estimate"]
        assert gap == pytest.approx(1 - 1 / 6, abs=1e-4)
        desc = out["descriptive"]
        assert desc["benchmark_rescore_auc"]["n_adoptions"] == 4
        assert desc["composite_auc_after_gate_cutoff"]["n_adoptions"] == 12
        assert desc["reach_primary"] == {
            "n": 12,
            "in_top": 12,
            "in_pool": 12,
            "share_in_top": 1.0,
            "share_in_pool": 1.0,
        }

    def test_the_benchmark_cohort_never_enters_the_primary(self, synthetic: Path) -> None:
        out = s1.analyze()
        assert "o__r12" not in json.dumps(out["primary"])
        assert out["primary"]["n_clusters"] == 12

    def test_stops_when_too_much_is_unscored(self, synthetic: Path) -> None:
        path = synthetic / "scores" / "o__r0.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["missing"] = [f"x{i}" for i in range(20)]
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(SystemExit, match="10% stop"):
            s1.analyze()

    def test_refuses_a_missing_score_file(self, synthetic: Path) -> None:
        (synthetic / "scores" / "o__r3.json").unlink()
        with pytest.raises(SystemExit, match="unscored"):
            s1.analyze()
