"""What the measured configuration scores without its rescore stage. Post hoc and $0.

The rescore runs on gpt-4o-mini, which OpenAI shuts down on 2027-01-14, so `rr init --measured`
now writes it off. The published +5.72 was measured with it on. This recomputes the same run as
if it were off, so the README can print a number for the configuration it tells people to use.

Nothing is rerun and nothing is estimated. The rescore is applied after the digest is cut to its
15 papers, in the product (`reporadar.digest.categorize_papers`) and in the benchmark alike. So
switching it off fetches no new paper: the score-2 papers it held back are shown instead. Every
one of them was already judged, because the benchmark judges the whole 15.

Two runs, both gated by claude-haiku-4-5 and labelled by GPT-5.5:

* `headline25`, the 25-repository run behind +5.72.
* `all37`, the shipped gate's run over all 37 repositories (band H of NR-65). Claude Sonnet 5 has
  a stored verdict on every paper this run shows, with the stage or without it, so this run is read
  under both judges and set against Claude Opus 5 with web search, whose scores under each judge
  are NR-52's (`rung1_second_judge.json`).

`same25` reads the 25 headline repositories out of the later run, and `other_runs` reads them out of
nine more stored runs at the same settings. They are there because the runs disagree about what the
stage is worth on those repositories.

Gemini 3.8 Flash judged too few of the held-back papers here to be read. What the stage is worth
under it is in `third_judge_followups.json` [NR-69].

    uv run python evals/rescore_off.py      # offline; reads local run files, writes the JSON
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rung1_second_judge import cached_sonnet, son_of  # noqa: E402

EVALS = Path(__file__).resolve().parent
RESULTS = EVALS / "results"
OUT = EVALS / "rescore_off.json"
AGENT = EVALS / "rung1_second_judge.json"
# our judge name -> the label that file scores Claude Opus 5 under
AGENT_LABELS = {"gpt": "gpt", "sonnet": "sonnet_only"}

ACTIONABLE = 2
WINDOW = 15
BOOTSTRAP_N = 4000
BOOTSTRAP_SEED = 20261215

_STEM = "judge-gpt-5.5-frozenpool-bigrams_verified-wemb1.5-"
# name -> (run file, cases, papers shown with the stage, net@2 with the stage as published)
RUNS = {
    "headline25": (f"{_STEM}20260815T225831Z.json", 25, 212, 5.72),
    "all37": (f"{_STEM}20260908T063132Z.json", 37, 304, 5.38),
}


# Every other stored run over the 25 repositories at window 15, gate depth 50, fusion on and
# w_embedding 1.5, in date order. A few carry one further experimental flag.
OTHER_RUNS = (
    "20260815T170226Z",
    "20260815T184616Z",
    "20260817T052517Z",
    "20260817T064457Z",
    "20260827T213701Z",
    "20260830T034455Z",
    "20260901T040926Z",
    "20260901T062305Z",
    "20260901T072059Z",
)


def case_row(
    entry: dict[str, Any], sonnet: dict[tuple[str, str], int] | None = None
) -> dict[str, Any]:
    """One repository's digest with the stage and without it, as counts."""
    case = entry["case"]
    if entry.get("digest_window") != WINDOW:
        raise SystemExit(f"{case}: digest_window {entry.get('digest_window')}, not {WINDOW}")
    listed = entry["returned"]["reporadar_top10"]
    if len(listed) > WINDOW:
        raise SystemExit(f"{case}: {len(listed)} papers listed, more than {WINDOW}")
    off = [p for p in listed if (p.get("llm_score") or 0) >= ACTIONABLE]
    on = entry["returned"]["reporadar_toppicks"]
    if any(p.get("judge_score") is None for p in off):
        raise SystemExit(f"{case}: an admitted paper has no primary-judge score")
    off_ids = {p["arxiv_id"] for p in off}
    on_ids = {p["arxiv_id"] for p in on}
    threes = {p["arxiv_id"] for p in off if p["llm_score"] > ACTIONABLE}
    if not threes <= on_ids <= off_ids:
        raise SystemExit(f"{case}: the stage did something other than hold back score-2 papers")
    row = {
        "case": case,
        "shown_on": len(on),
        "useful_on": sum(p["judge_score"] >= ACTIONABLE for p in on),
        "shown_off": len(off),
        "useful_off": sum(p["judge_score"] >= ACTIONABLE for p in off),
    }
    if sonnet is not None:
        for arm, papers in (("on", on), ("off", off)):
            verdicts = [son_of(sonnet, case, p["arxiv_id"]) for p in papers]
            if any(v is None for v in verdicts):
                raise SystemExit(f"{case}: a shown paper has no Sonnet verdict")
            row[f"sonnet_useful_{arm}"] = sum((v or 0) >= ACTIONABLE for v in verdicts)
    return row


def net(shown: int, useful: int) -> int:
    """net@2: +1 per useful paper, -2 per other."""
    return useful - 2 * (shown - useful)


def paired(diffs: list[int]) -> dict[str, Any]:
    """Mean difference per repository, with a percentile bootstrap over repositories."""
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(BOOTSTRAP_N))
    return {
        "mean": statistics.fmean(diffs),
        "ci95": [means[int(0.025 * BOOTSTRAP_N)], means[int(0.975 * BOOTSTRAP_N) - 1]],
        "wins": sum(d > 0 for d in diffs),
        "losses": sum(d < 0 for d in diffs),
    }


def summarise(rows: list[dict[str, Any]], judge: str = "gpt") -> dict[str, Any]:
    prefix = "" if judge == "gpt" else f"{judge}_"
    out: dict[str, Any] = {"cases": len(rows)}
    nets: dict[str, list[int]] = {}
    for arm in ("on", "off"):
        nets[arm] = [net(r[f"shown_{arm}"], r[f"{prefix}useful_{arm}"]) for r in rows]
        shown = sum(r[f"shown_{arm}"] for r in rows)
        useful = sum(r[f"{prefix}useful_{arm}"] for r in rows)
        out[arm] = {
            "shown": shown,
            "useful": useful,
            "precision": useful / shown,
            "mean_net2": statistics.fmean(nets[arm]),
            "negative_cases": sum(n < 0 for n in nets[arm]),
        }
    out["on_minus_off"] = paired([a - b for a, b in zip(nets["on"], nets["off"], strict=True)])
    if f"agent_{judge}" in rows[0]:
        for arm in ("on", "off"):
            out[arm]["minus_agent"] = paired(
                [n - r[f"agent_{judge}"] for n, r in zip(nets[arm], rows, strict=True)]
            )
    return out


def summaries(
    blocks: dict[str, list[dict[str, Any]]], other: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Every figure the record quotes, from the rows alone."""
    headline = {r["case"] for r in blocks["headline25"]}
    return {
        "other_runs": {stamp: summarise(rows)["on_minus_off"] for stamp, rows in other.items()},
        "headline25": summarise(blocks["headline25"]),
        "all37": summarise(blocks["all37"]),
        "all37_sonnet": summarise(blocks["all37"], "sonnet"),
        "same25": summarise([r for r in blocks["all37"] if r["case"] in headline]),
    }


def build() -> dict[str, Any]:
    agent = json.loads(AGENT.read_text(encoding="utf-8"))["labels"]
    sonnet = cached_sonnet()
    blocks: dict[str, list[dict[str, Any]]] = {}
    for name, (filename, cases, shown, published) in RUNS.items():
        path = RESULTS / filename
        if not path.exists():
            raise SystemExit(f"{path} is not here. Run files are local and git-ignored.")
        run = json.loads(path.read_text(encoding="utf-8"))
        rows = [case_row(e, sonnet if name == "all37" else None) for e in run]
        if name == "all37":
            for row in rows:
                for judge, label in AGENT_LABELS.items():
                    row[f"agent_{judge}"] = agent[label]["per_case"][row["case"]]["opus5"]
        summary = summarise(rows)
        got = (len(rows), summary["on"]["shown"], round(summary["on"]["mean_net2"], 2))
        if got != (cases, shown, published):
            raise SystemExit(f"{name}: {got} is not the published {(cases, shown, published)}")
        blocks[name] = rows
    headline = {r["case"] for r in blocks["headline25"]}
    other: dict[str, list[dict[str, Any]]] = {}
    for stamp in OTHER_RUNS:
        (path,) = RESULTS.glob(f"judge-gpt-5.5-*-{stamp}.json")
        run = json.loads(path.read_text(encoding="utf-8"))
        settings = {(e["gate_depth"], e["hybrid"], e["w_embedding"]) for e in run}
        other[stamp] = [case_row(e) for e in run if e["case"] in headline]
        if settings != {(50, True, 1.5)} or len(other[stamp]) != len(headline):
            raise SystemExit(f"{path.name}: {settings}, {len(other[stamp])} of the 25 repositories")
    return {
        "runs": {name: run[0] for name, run in RUNS.items()},
        "summary": summaries(blocks, other),
        "rows": blocks,
        "other_rows": other,
    }


def main() -> None:
    result = build()
    OUT.write_bytes((json.dumps(result, indent=1) + "\n").encode("utf-8"))
    for stamp, d in result["summary"].pop("other_runs").items():
        print(f"{stamp}: {d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
    for name, s in result["summary"].items():
        print(f"{name}: {s['cases']} repositories")
        for arm, label in (("on", "with the rescore"), ("off", "without it")):
            a = s[arm]
            print(
                f"  {label:<17} net@2 {a['mean_net2']:+.2f}  {a['useful']}/{a['shown']} useful "
                f"({a['precision']:.3f})  negative in {a['negative_cases']}"
            )
            if m := a.get("minus_agent"):
                print(
                    f"  {'':<17} minus Opus 5 {m['mean']:+.2f} [{m['ci95'][0]:+.2f}, "
                    f"{m['ci95'][1]:+.2f}]  {m['wins']} w / {m['losses']} l"
                )
        d = s["on_minus_off"]
        print(f"  difference {d['mean']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
