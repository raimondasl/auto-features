"""Pin the score of the configuration `rr init --measured` writes (evals/rescore_off.py) [NR-73].

The README, the config template and `rr init` all print +4.20 and -8.12 side by side, so +4.20 has
to come from a tracked file. The artifact holds counts per repository. These tests recompute every
published figure from those counts, and rebuild the artifact from the run files where they exist,
which is the development tree and not CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import rescore_off as r

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = json.loads((ROOT / "evals" / "rescore_off.json").read_text(encoding="utf-8"))
SUMMARY = r.summaries(ARTIFACT["rows"], ARTIFACT["other_rows"])


def paper(pid: str, gate: int, judge: int | None) -> dict[str, object]:
    return {"arxiv_id": pid, "llm_score": gate, "judge_score": judge}


def entry(listed: list[dict[str, object]], shown: list[dict[str, object]]) -> dict[str, object]:
    return {
        "case": "x",
        "digest_window": 15,
        "returned": {"reporadar_top10": listed, "reporadar_toppicks": shown},
    }


class TestCaseRow:
    def test_switching_the_stage_off_shows_what_it_held_back(self) -> None:
        three, kept, held, out = (
            paper("a", 3, 2),
            paper("b", 2, 3),
            paper("c", 2, 0),
            paper("d", 1, 3),
        )
        row = r.case_row(entry([three, kept, held, out], [three, kept]))
        assert (row["shown_on"], row["useful_on"]) == (2, 2)
        assert (row["shown_off"], row["useful_off"]) == (3, 2), "the score-1 paper stays out"

    def test_it_refuses_a_digest_the_stage_could_not_have_made(self) -> None:
        """A score-3 paper is never rescored, so one missing from the digest means the two lists
        do not describe the same run."""
        three, two = paper("a", 3, 2), paper("b", 2, 3)
        with pytest.raises(SystemExit, match="something other"):
            r.case_row(entry([three, two], [two]))
        with pytest.raises(SystemExit, match="something other"):
            r.case_row(entry([two], [two, paper("z", 2, 2)]))

    def test_it_refuses_an_unjudged_paper(self) -> None:
        """Counting it as useless would understate the configuration it is measuring."""
        with pytest.raises(SystemExit, match="no primary-judge score"):
            r.case_row(entry([paper("a", 2, None)], []))


class TestThePublishedFigures:
    @pytest.mark.parametrize(
        ("view", "arm", "net2", "useful", "shown", "negative"),
        [
            ("headline25", "on", 5.72, 189, 212, 0),
            ("headline25", "off", 4.20, 211, 264, 9),
            ("all37", "on", 5.38, 269, 304, 2),
            ("all37", "off", 5.49, 337, 404, 5),
            ("all37_sonnet", "on", -2.49, 172, 304, 23),
            ("all37_sonnet", "off", -5.86, 197, 404, 26),
            ("same25", "on", 5.68, 178, 196, 1),
            ("same25", "off", 5.60, 220, 260, 4),
        ],
    )
    def test_each_arm(
        self, view: str, arm: str, net2: float, useful: int, shown: int, negative: int
    ) -> None:
        got = SUMMARY[view][arm]
        assert round(got["mean_net2"], 2) == net2
        assert (got["useful"], got["shown"], got["negative_cases"]) == (useful, shown, negative)

    @pytest.mark.parametrize(
        ("view", "expected"),
        [
            ("headline25", [1.52, 0.56, 2.60]),
            ("all37", [-0.11, -1.05, 0.84]),
            ("all37_sonnet", [3.38, 2.08, 4.73]),
            ("same25", [0.08, -1.12, 1.28]),
        ],
    )
    def test_what_the_stage_was_worth(self, view: str, expected: list[float]) -> None:
        d = SUMMARY[view]["on_minus_off"]
        assert [round(x, 2) for x in (d["mean"], *d["ci95"])] == expected

    def test_the_gain_held_in_august_and_not_after(self) -> None:
        """The record gives the range over eleven runs. These are the ones not listed above."""
        other = SUMMARY["other_runs"]
        early = [d for stamp, d in other.items() if stamp < "20260820"]
        late = [d for stamp, d in other.items() if stamp > "20260820"]
        assert (len(early), len(late)) == (4, 5)
        assert [round(f(d["mean"] for d in early), 2) for f in (min, max)] == [0.96, 1.44]
        assert all(d["ci95"][0] > 0 for d in early)
        assert [round(f(d["mean"] for d in late), 2) for f in (min, max)] == [0.04, 0.68]
        assert all(d["ci95"][0] < 0 < d["ci95"][1] for d in late)

    def test_against_the_agent(self) -> None:
        """The line a reader must not miss: without the stage, under Sonnet, the interval is
        below zero. With it, no interval excluded zero."""
        s = SUMMARY
        got = {
            (view, arm): [
                round(x, 2)
                for x in (
                    s[view][arm]["minus_agent"]["mean"],
                    *s[view][arm]["minus_agent"]["ci95"],
                )
            ]
            for view in ("all37", "all37_sonnet")
            for arm in ("on", "off")
        }
        assert got == {
            ("all37", "on"): [0.19, -1.89, 2.32],
            ("all37", "off"): [0.30, -2.03, 2.59],
            ("all37_sonnet", "on"): [-3.86, -7.46, 0.14],
            ("all37_sonnet", "off"): [-7.24, -11.24, -2.70],
        }

    def test_the_stored_summary_is_the_one_the_rows_give(self) -> None:
        assert ARTIFACT["summary"] == SUMMARY

    def test_what_a_new_user_is_told_matches(self) -> None:
        """The numbers are printed in several places and measured in one."""
        from reporadar.config import default_config_yaml, measured_config_yaml

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        assert "| 235 / 89 | 264 / 211 | 212 / 189 |" in readme
        assert "**−7.24** [−11.24, −2.70] under Claude Sonnet 5" in readme
        assert "-7.24 [-11.24, -2.70]" in measured_config_yaml()
        for text in (readme, default_config_yaml(), measured_config_yaml()):
            assert "+4.20" in text


@pytest.mark.skipif(
    not all((r.RESULTS / run[0]).exists() for run in r.RUNS.values())
    or not (r.EVALS / ".work" / "second_judge").exists(),
    reason="the run files and the Sonnet verdicts are local and git-ignored",
)
def test_the_artifact_rebuilds_from_the_run_files() -> None:
    assert r.build() == ARTIFACT
