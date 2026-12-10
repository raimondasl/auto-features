"""S1: does the published system score later adoptions above its own candidates?

The design is registered in `evals/PREREG-s1-same-pool-adoption.md`. This file implements it and
nothing else. One subcommand per runbook step:

    cohort    the adoptions with their population flags          no network
    pools     T0 checkout, categories, hypotheses, ranked top 50  no scorer is called
    score     one gate call and one rescore call per item         the paid step
    analyze   matched AUC with a repository bootstrap             no network
    status    what exists so far

The analysis half (`half_year`, `window_controls`, `beat_share`, `bootstrap_units`) is pure and is
tested on fixtures in `tests/test_s1_adoption.py`, before any score exists.

The measured configuration is not restated here. `measured_args` parses `MEASURED_ARGV` with
`run_judge_eval`'s own parser, so every default comes from the harness that produced the paper's
numbers, and every stage is called through the function that harness calls.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

EVALS = Path(__file__).resolve().parent
ROOT = EVALS.parent
sys.path.insert(0, str(EVALS))
sys.path.insert(0, str(EVALS / "frame"))
sys.path.insert(0, str(ROOT / "src"))

from reporadar.paper_id import dedup_id  # noqa: E402

PREREG = EVALS / "PREREG-s1-same-pool-adoption.md"
S1_DIR = EVALS / "s1"
COHORT = S1_DIR / "cohort.json"
POOLS = S1_DIR / "pools"
SCORES = S1_DIR / "scores"
MANIFEST = S1_DIR / "scores_manifest.json"
RESULT = S1_DIR / "result.json"
WORK = EVALS / ".work"
CLONES = WORK / "s1-clones"
FULL_POOLS = WORK / "s1-fullpools"

RESCORER_CUTOFF = "2023-10-01"  # gpt-4o-mini's published knowledge cutoff (section 2)
PAPER_CUTOFF_PREFIX = "2310"  # the same date, read from an arXiv identifier
GATE_CUTOFF_NEXT = "2025-08-01"  # first day after claude-haiku-4-5's training data
MIN_CONTROLS = 4  # section 5
MAX_CATEGORIES = 3  # section 3
BOOTSTRAP_ITERS = 10_000  # section 7
BOOTSTRAP_SEED = 20261210
UNSCORED_STOP = 0.10  # section 6
CONSECUTIVE_FAILURE_ABORT = 12
GATE_SHOW = 3
GATE_BAND = 2

# The measured runs' command line (evals/RESULTS.md, the `pool-cut100` arms), minus the two
# things that only exist for benchmark repositories: the pinned hypothesis file and the frozen
# pool directory. Section 3 says how S1 replaces each.
MEASURED_ARGV: tuple[str, ...] = (
    "--baseline",
    "none",
    "--sources",
    "arxiv",
    "--rr-all-time",
    "--rr-bigrams",
    "verified",
    "--rr-hyde",
    "--rr-hyde-index",
    "evals/.work/hyde_index",
    "--rr-hyde-hypotheses",
    "4",
    "--rr-hyde-top-k",
    "100",
    "--rr-triage",
    "--rr-rerank",
    "--rr-hybrid",
    "--rr-finescale",
    "--rr-pool",
    "50",
    "--rr-window",
    "15",
    "--rr-w-embedding",
    "1.5",
    "--rr-prose-chars",
    "300",
    "--rr-triage-model",
    "claude-haiku-4-5",
)

_NEW_ID = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}$")
_OLD_ID = re.compile(r"^[a-z][a-z\-]*(?:\.[A-Za-z\-]+)?/(\d{2})(\d{2})\d{3}$")


# ---------------------------------------------------------------------------------------
# Pure rules: population, half-years, categories, control windows, matched AUC
# ---------------------------------------------------------------------------------------
def in_primary(row: dict[str, Any]) -> bool:
    """Section 2: the adoption commit follows the rescorer's cutoff.

    With no recovered adoption commit, only a T0 that itself follows the cutoff will do, since
    the whole window then lies after it. Unknown never counts as after.
    """
    adopted = row.get("adoption_date")
    if adopted:
        return str(adopted) >= RESCORER_CUTOFF
    t0_date = row.get("t0_commit_date")
    return bool(t0_date) and str(t0_date) >= RESCORER_CUTOFF


def half_year(pid: str) -> int:
    """`2 * year + (0 for January to June, 1 for July to December)`, from the identifier.

    An arXiv identifier encodes the month of first submission, so both arms are dated by one
    rule that needs no metadata. Old-style identifiers (`hep-th/9901001`) carry the same YYMM.
    """
    base = dedup_id(str(pid))
    match = _NEW_ID.match(base) or _OLD_ID.match(base)
    if not match:
        raise ValueError(f"cannot date arXiv identifier {pid!r}")
    yy, mm = int(match.group(1)), int(match.group(2))
    if not 1 <= mm <= 12:
        raise ValueError(f"arXiv identifier {pid!r} has month {mm}")
    year = 1900 + yy if yy >= 91 else 2000 + yy
    return 2 * year + (0 if mm <= 6 else 1)


def paper_after_rescorer_cutoff(pid: str) -> bool:
    base = dedup_id(str(pid))
    return bool(_NEW_ID.match(base)) and base[:4] >= PAPER_CUTOFF_PREFIX


def categories_from(primary_by_id: dict[str, str]) -> tuple[list[str], dict[str, int]]:
    """Section 3: the most frequent primary categories of the T0 bibliography, at most three.

    Ties go alphabetically, so the rule has no free choice left in it.
    """
    counts = Counter(c for c in primary_by_id.values() if c)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [c for c, _ in ranked[:MAX_CATEGORIES]], dict(ranked)


def window_controls(
    adoption_half: int, candidates: list[tuple[str, int]], minimum: int = MIN_CONTROLS
) -> tuple[list[str], int]:
    """Section 5: the controls for one adoption, and the window radius that produced them.

    The window starts at the adoption's own half-year and widens by one half-year on each side
    until it holds *minimum* candidates or every candidate. Every candidate inside it is a
    control. Returns `([], -1)` when there is no candidate at all.
    """
    if not candidates:
        return [], -1
    span = max(abs(h - adoption_half) for _, h in candidates)
    for radius in range(span + 1):
        inside = [pid for pid, h in candidates if abs(h - adoption_half) <= radius]
        if len(inside) >= minimum or radius == span:
            return inside, radius
    raise AssertionError("unreachable: the last radius holds every candidate")


def beat_share(positive: Any, controls: list[Any]) -> float:
    """The share of *controls* the adoption beats, a tie counting one half.

    Scores compare with Python's ordering, so a tuple score is lexicographic: the composite
    `(gate, rescore)` orders by the gate first and lets the rescore break its ties.
    """
    if not controls:
        raise ValueError("an adoption with no controls has no share")
    wins = sum(1.0 if positive > c else 0.5 if positive == c else 0.0 for c in controls)
    return wins / len(controls)


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation between order statistics, as numpy's default does."""
    if not sorted_values:
        raise ValueError("no values")
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_units(
    units: list[dict[str, Any]],
    *,
    iters: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
    null: float = 0.5,
) -> dict[str, Any]:
    """Section 7: the mean of the per-adoption values, with a repository bootstrap.

    Each unit is one adoption: `{"cluster": repository, "value": float}`. A resampled repository
    brings all its adoptions. The interval is the 2.5th and 97.5th percentiles of the resampled
    means. `passes` is the registered test against *null*: the lower end above it.
    """
    if not units:
        return {"n_adoptions": 0, "_refused": "no adoptions"}
    by_cluster: dict[str, list[float]] = {}
    for unit in units:
        by_cluster.setdefault(str(unit["cluster"]), []).append(float(unit["value"]))
    clusters = sorted(by_cluster)
    sums = [sum(by_cluster[c]) for c in clusters]
    counts = [len(by_cluster[c]) for c in clusters]
    point = sum(sums) / sum(counts)
    out: dict[str, Any] = {
        "estimate": round(point, 4),
        "n_adoptions": sum(counts),
        "n_clusters": len(clusters),
        "largest_cluster_share": round(max(counts) / sum(counts), 4),
    }
    if len(clusters) < 2:
        out["_refused"] = "fewer than two repositories; nothing to resample"
        return out
    rng = random.Random(seed)
    k = len(clusters)
    draws: list[float] = []
    for _ in range(iters):
        s = n = 0.0
        for _ in range(k):
            j = rng.randrange(k)
            s += sums[j]
            n += counts[j]
        draws.append(s / n)
    draws.sort()
    lo, hi = _percentile(draws, 0.025), _percentile(draws, 0.975)
    mean = sum(draws) / len(draws)
    se = (sum((d - mean) ** 2 for d in draws) / (len(draws) - 1)) ** 0.5
    out.update(
        lo=round(lo, 4),
        hi=round(hi, 4),
        se=round(se, 4),
        passes=lo > null,
        below=hi < null,
        iters=iters,
        seed=seed,
    )
    return out


def shown(g: int | None, p: float | None, threshold: float) -> bool | None:
    """The product's decision (section 6): shown if the gate gives 3, or 2 and p clears."""
    if g is None or p is None:
        return None
    return g >= GATE_SHOW or (g == GATE_BAND and p >= threshold)


# ---------------------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------------------
def write_json(path: Path, payload: Any) -> str:
    """Write deterministically and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    data = text.encode("utf-8")
    path.write_bytes(data)  # bytes, so the file holds LF on Windows and the hash is of it
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def code_commit() -> str:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


def registration_is_binding(text: str | None = None) -> bool:
    """True once the registration's status line no longer says DRAFT."""
    body = text if text is not None else PREREG.read_text(encoding="utf-8")
    status = [line for line in body.splitlines() if line.startswith("File: ")]
    return bool(status) and "DRAFT" not in status[0]


def measured_args() -> argparse.Namespace:
    """The measured configuration, parsed by the harness's own parser (section 3)."""
    import run_judge_eval as rje

    args = rje.finalize_args(rje.build_parser().parse_args(list(MEASURED_ARGV)))
    index = Path(args.rr_hyde_index)
    args.rr_hyde_index = str(index if index.is_absolute() else ROOT / index)
    return args


def api_keys() -> dict[str, str]:
    import run_judge_eval as rje

    rje.load_dotenv(EVALS / ".env")
    return {k: os.environ[k] for k in rje.ENV_KEYS if os.environ.get(k)}


def repo_from_live(url: str) -> str:
    """`owner/name` from a benchmark `live_repo`. No URL is ever written to an S1 artefact."""
    parts = url.rstrip("/").removesuffix(".git").split("/")
    return f"{parts[-2]}/{parts[-1]}"


# ---------------------------------------------------------------------------------------
# Step 1: cohort
# ---------------------------------------------------------------------------------------
def build_cohort() -> dict[str, Any]:
    import judge_validity_pool as jvp
    from harness import load_benchmark

    seed = jvp.pool_seed(verify=False)
    selected = jvp.analysis_set(seed)
    live = {c["name"]: c.get("live_repo", "") for c in load_benchmark()["cases"]}
    rows: list[dict[str, Any]] = []
    for stratum, cohort in (("pool", "walked"), ("legacy", "benchmark")):
        for r in selected["by_stratum"][stratum]:
            case = str(r["case"])
            pid = dedup_id(str(r["id"]))
            repo = case if cohort == "walked" else repo_from_live(live[case])
            rows.append(
                {
                    "cohort": cohort,
                    "case": case,
                    "key": jvp.case_key(case),
                    "repo": repo,
                    "id": pid,
                    "half_year": half_year(pid),
                    "t0": r["t0"],
                    "t0_commit_date": r.get("t0_commit_date"),
                    "head": r.get("head"),
                    "head_date": r.get("head_date"),
                    "adoption_date": r.get("adoption_date"),
                    "primary": cohort == "walked" and in_primary(r),
                    "paper_after_rescorer_cutoff": paper_after_rescorer_cutoff(pid),
                    "after_gate_cutoff": bool(r.get("adoption_date"))
                    and str(r["adoption_date"]) >= GATE_CUTOFF_NEXT,
                }
            )
    rows.sort(key=lambda r: (r["cohort"], r["key"], r["id"]))

    def count(pred: Callable[[dict[str, Any]], bool]) -> dict[str, int]:
        sel = [r for r in rows if pred(r)]
        return {"adoptions": len(sel), "repositories": len({r["key"] for r in sel})}

    return {
        "_comment": (
            "S1 cohort (evals/PREREG-s1-same-pool-adoption.md section 2). Built by "
            "evals/s1_adoption.py cohort from judge_validity_pool.analysis_set; no network."
        ),
        "counts": {
            "walked": count(lambda r: r["cohort"] == "walked"),
            "benchmark": count(lambda r: r["cohort"] == "benchmark"),
            "primary": count(lambda r: r["primary"]),
            "primary_paper_after_cutoff": count(
                lambda r: r["primary"] and r["paper_after_rescorer_cutoff"]
            ),
            "walked_after_gate_cutoff": count(
                lambda r: r["cohort"] == "walked" and r["after_gate_cutoff"]
            ),
        },
        "rows": rows,
    }


def load_cohort() -> list[dict[str, Any]]:
    if not COHORT.is_file():
        raise SystemExit(f"{COHORT} is missing; run `cohort` first")
    rows: list[dict[str, Any]] = read_json(COHORT)["rows"]
    return rows


def repositories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per repository, with the T0 every one of its rows agrees on."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        rec = out.setdefault(
            r["key"],
            {"key": r["key"], "case": r["case"], "repo": r["repo"], "cohort": r["cohort"]},
        )
        if rec.setdefault("t0", r["t0"]) != r["t0"]:
            raise SystemExit(f"{r['key']}: adoption rows disagree about T0")
    return [out[k] for k in sorted(out)]


# ---------------------------------------------------------------------------------------
# Step 2: pools
# ---------------------------------------------------------------------------------------
def _git(path: Path, *args: str, timeout: float = 600) -> str:
    import walk_pool

    res = subprocess.run(
        ["git", "-c", "core.longpaths=true", "-C", str(path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=walk_pool.noninteractive_git_env(),
    )
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {res.stderr.strip()[-300:]}")
    return res.stdout


def checkout_t0(repo: str, key: str, t0: str) -> Path:
    """A working tree at exactly T0. Blobless clone, then a detached checkout of T0."""
    import walk_pool

    path = CLONES / key
    if not (path / ".git").exists():
        CLONES.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [
                "git",
                "-c",
                "core.longpaths=true",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--quiet",
                walk_pool.github_url(repo),
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
            env=walk_pool.noninteractive_git_env(),
        )
        if res.returncode != 0:
            raise RuntimeError(f"clone failed: {res.stderr.strip()[-300:]}")
    _git(path, "config", "core.longpaths", "true")
    _git(path, "checkout", "--quiet", "--force", "--detach", t0, timeout=1800)
    at = _git(path, "rev-parse", "HEAD").strip()
    if at != t0:
        raise RuntimeError(f"checked out {at}, wanted T0 {t0}")
    return path


def t0_commit_date(path: Path, t0: str) -> str:
    """The commit's date as the walk records it: committer time, in UTC."""
    ts = _git(path, "log", "-1", "--format=%ct", t0).strip()
    return datetime.fromtimestamp(int(ts), tz=UTC).date().isoformat()


@functools.cache
def _cached_encoder(model_name: str) -> Any:
    return _ORIGINAL_LOAD_ENCODER(model_name)


_ORIGINAL_LOAD_ENCODER: Any = None


def share_hyde_encoder() -> None:
    """Load the HyDE encoder once per process instead of once per repository.

    `hyde.discover` loads it on every call, about 40 s on this machine. Reusing the loaded
    model changes no output; `discover` still verifies it against the index every time.
    """
    global _ORIGINAL_LOAD_ENCODER
    from reporadar import hyde

    if _ORIGINAL_LOAD_ENCODER is None:
        _ORIGINAL_LOAD_ENCODER = hyde.load_encoder
        hyde.load_encoder = _cached_encoder


def build_pool(rec: dict[str, Any], args: argparse.Namespace, keys: dict[str, str]) -> Path:
    import mine_adoptions as ma
    import run_judge_eval as rje

    from reporadar import hyde
    from reporadar.collector import collect_by_ids
    from reporadar.triage import repo_context_block

    key, t0 = rec["key"], rec["t0"]
    out = POOLS / f"{key}.json"
    started = now()
    path = checkout_t0(rec["repo"], key, t0)

    t0_ids = sorted({dedup_id(i) for i in ma.ids_at(path, t0, "v2", timeout=900)})
    if not t0_ids:
        raise RuntimeError("no arXiv identifier at T0; the cohort rule says there are at least 3")
    meta = collect_by_ids(t0_ids)
    primary = {dedup_id(p["arxiv_id"]): str(p.get("primary_category") or "") for p in meta}
    categories, category_counts = categories_from(primary)
    if not categories:
        raise RuntimeError("no T0 identifier resolved to a category; refusing a default")

    retrieval_profile = rje.case_profile(
        path, scan_source=args.rr_scan_source, typed_anchors=args.rr_typed_anchors
    )
    llm_cfg = SimpleNamespace(
        provider="claude",
        claude_api_key=keys.get("ANTHROPIC_API_KEY", ""),
        claude_model=args.rr_triage_model,
        timeout=120,
    )
    hypotheses = hyde.generate_hypotheses(
        retrieval_profile, llm_cfg, n=args.rr_hyde_hypotheses, goal=None
    )
    if len(hypotheses) != args.rr_hyde_hypotheses:
        raise RuntimeError(f"expected {args.rr_hyde_hypotheses} hypotheses, got {len(hypotheses)}")

    hyde_cfg = rje._hyde_cfg(args)
    if hyde_cfg is None:
        raise RuntimeError("the measured configuration has HyDE on; _hyde_cfg returned None")
    hyde_cfg["pinned"] = hypotheses
    hyde_cfg["index_dir"] = Path(args.rr_hyde_index)
    failures_before = len(rje.HYDE_FAILURES)
    candidates = rje.collect_candidates(
        path,
        categories,
        args.sources,
        keys,
        all_time=args.rr_all_time,
        hyde_cfg=hyde_cfg,
        bigrams=args.rr_bigrams,
        scan_source=args.rr_scan_source,
        typed_anchors=args.rr_typed_anchors,
    )
    if len(rje.HYDE_FAILURES) > failures_before:
        # The harness continues on the keyword pool alone. Here that would be a pool the
        # measured configuration never builds, so it is a failure to retry, not a result.
        raise RuntimeError(f"HyDE degraded: {rje.HYDE_FAILURES[-1]}")
    ranked = rje.rank_candidates(
        path,
        candidates,
        categories,
        top_n=args.rr_pool,
        all_time=args.rr_all_time,
        hybrid=args.rr_hybrid,
        absent_category=args.rr_absent_category,
        scan_source=args.rr_scan_source,
        typed_anchors=args.rr_typed_anchors,
        w_embedding=args.rr_w_embedding,
    )
    if len(ranked) < args.rr_pool:
        print(f"    ! {key}: only {len(ranked)} ranked candidates, fewer than {args.rr_pool}")
    gate_profile = rje.case_profile(
        path,
        scan_source=args.rr_scan_source,
        typed_anchors=args.rr_typed_anchors,
        prose_chars=args.rr_prose_chars,
        prose_anchor=args.rr_prose_anchor,
    )
    block = repo_context_block(gate_profile)

    write_json(FULL_POOLS / f"{key}.json", {"key": key, "candidates": candidates})
    write_json(
        out,
        {
            "s1": "pool",
            "key": key,
            "case": rec["case"],
            "repo": rec["repo"],
            "cohort": rec["cohort"],
            "t0": t0,
            "t0_commit_date": t0_commit_date(path, t0),
            "t0_ids": t0_ids,
            "t0_ids_resolved": len(primary),
            "categories": categories,
            "category_counts": category_counts,
            "hypotheses": hypotheses,
            "n_candidates": len(candidates),
            "candidate_ids": sorted({dedup_id(str(p["arxiv_id"])) for p in candidates}),
            "top": [
                {
                    "rank": i + 1,
                    "arxiv_id": dedup_id(str(p["arxiv_id"])),
                    "score_total": round(float(s), 6),
                }
                for i, (p, s) in enumerate(ranked)
            ],
            "repo_block_sha256": hashlib.sha256(block.encode("utf-8")).hexdigest(),
            "measured_argv": list(MEASURED_ARGV),
            "code_commit": code_commit(),
            "started_at": started,
            "built_at": now(),
        },
    )
    return out


def run_pools(only: list[str] | None, limit: int | None) -> int:
    args = measured_args()
    keys = api_keys()
    if "ANTHROPIC_API_KEY" not in keys:
        raise SystemExit("pools needs ANTHROPIC_API_KEY for the HyDE hypotheses")
    if not Path(args.rr_hyde_index).is_dir():
        raise SystemExit(f"HyDE index missing at {args.rr_hyde_index}")
    share_hyde_encoder()
    recs = [r for r in repositories(load_cohort()) if not only or r["key"] in only]
    todo = [r for r in recs if not (POOLS / f"{r['key']}.json").is_file()]
    if limit is not None:
        todo = todo[:limit]
    print(f"S1 pools: {len(recs) - len(todo)} built, {len(todo)} to build")
    failed: list[tuple[str, str]] = []
    for i, rec in enumerate(todo, 1):
        t = time.monotonic()
        print(f"[{i}/{len(todo)}] {rec['key']} ({rec['cohort']})", flush=True)
        try:
            build_pool(rec, args, keys)
        except Exception as exc:  # noqa: BLE001 -- one repository must not stop the rest
            failed.append((rec["key"], str(exc)[:300]))
            print(f"    !! {rec['key']} FAILED: {str(exc)[:300]}", flush=True)
            continue
        print(f"    done in {time.monotonic() - t:.0f}s", flush=True)
    for key, why in failed:
        print(f"  FAILED {key}: {why}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------------------
# Step 4: score
# ---------------------------------------------------------------------------------------
def score_items(
    rec: dict[str, Any],
    adoptions: list[dict[str, Any]],
    pool: dict[str, Any],
    head: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Section 6: both arms fetched by one path and shaped by one function."""
    import judge_validity_pool as jvp

    from reporadar.collector import collect_by_ids

    excluded = set(pool["t0_ids"]) | head
    eligible = [p["arxiv_id"] for p in pool["top"] if p["arxiv_id"] not in excluded]
    adopted = [r["id"] for r in adoptions]
    wanted = sorted(set(adopted) | set(eligible))
    fetched = {dedup_id(str(p["arxiv_id"])): p for p in collect_by_ids(wanted)}
    items: list[dict[str, Any]] = []
    missing: list[str] = []
    for arm, ids in (("adopted", adopted), ("control", eligible)):
        for pid in ids:
            paper = fetched.get(pid)
            if paper is None:
                missing.append(pid)
                continue
            item = jvp.judgeable_item({**paper, "arxiv_id": pid}, rec["case"], arm)
            item["half_year"] = half_year(pid)
            items.append(item)
    for item in items:
        if dedup_id(item["arxiv_id"]) != item["arxiv_id"]:
            raise SystemExit(f"{rec['key']}: {item['arxiv_id']} is not canonical")
        for field in ("title", "abstract"):
            if item[field] != jvp.normalise_text(item[field]):
                raise SystemExit(f"{rec['key']}/{item['arxiv_id']}: {field} not normalised")
    return items, missing


def score_repo(
    rec: dict[str, Any],
    prepared: tuple[list[dict[str, Any]], list[str]],
    args: argparse.Namespace,
    keys: dict[str, str],
) -> dict[str, Any]:
    """The model calls for one repository, on items `score_items` already fetched and shaped.

    Fetching is kept out of here on purpose: `run_score` runs this in threads, and the arXiv
    client and its disk cache are shared, process-wide state.
    """
    import run_judge_eval as rje

    from reporadar import finescale, triage
    from reporadar.config import SuggestionsConfig
    from reporadar.llm_client import LLMError, LLMUnavailable
    from reporadar.triage import repo_context_block

    key = rec["key"]
    pool = read_json(POOLS / f"{key}.json")
    path = checkout_t0(rec["repo"], key, rec["t0"])
    profile = rje.case_profile(
        path,
        scan_source=args.rr_scan_source,
        typed_anchors=args.rr_typed_anchors,
        prose_chars=args.rr_prose_chars,
        prose_anchor=args.rr_prose_anchor,
    )
    block_sha = hashlib.sha256(repo_context_block(profile).encode("utf-8")).hexdigest()
    if block_sha != pool["repo_block_sha256"]:
        raise SystemExit(f"{key}: the repository block changed since the pool was built")
    gate_model = args.rr_gate_model or args.rr_triage_model
    gate_cfg = SuggestionsConfig(
        provider="claude", claude_api_key=keys.get("ANTHROPIC_API_KEY", ""), claude_model=gate_model
    )
    fs_cfg = SimpleNamespace(
        openai_api_key=keys.get("OPENAI_API_KEY", ""),
        openai_model=args.rr_finescale_model,
        timeout=60,
    )
    items, missing = prepared
    started = now()
    streak = 0

    def one(item: dict[str, Any]) -> None:
        nonlocal streak
        if not item["abstract"]:
            item["error"] = "no abstract"
            return
        try:
            if item.get("g") is None:
                item["g"], item["g_reason"] = triage.score_actionability(item, profile, gate_cfg)
            if item.get("e") is None:
                item["e"], item["p"] = finescale.score_paper(item, profile, fs_cfg)
            item.pop("error", None)
            streak = 0
        except LLMUnavailable:
            raise
        except (LLMError, ValueError, KeyError, TypeError) as exc:
            item["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            streak += 1
            if streak >= CONSECUTIVE_FAILURE_ABORT:
                raise SystemExit(
                    f"{key}: {streak} consecutive failures; last: {item['error']}"
                ) from exc

    for item in items:
        one(item)
    for item in items:  # section 6: one retry, after the whole pass
        if item.get("error") and item["abstract"]:
            one(item)
    for item in items:
        item["shown"] = shown(item.get("g"), item.get("p"), args.rr_finescale_threshold)
    sha = write_json(
        SCORES / f"{key}.json",
        {
            "s1": "scores",
            "key": key,
            "repo": rec["repo"],
            "cohort": rec["cohort"],
            "t0": rec["t0"],
            "gate_model": gate_model,
            "rescore_model": args.rr_finescale_model,
            "show_threshold": args.rr_finescale_threshold,
            "repo_block_sha256": block_sha,
            "items": items,
            "missing": missing,
            "code_commit": code_commit(),
            "started_at": started,
            "scored_at": now(),
        },
    )
    return {"key": key, "sha256": sha, "n_items": len(items), "missing": len(missing)}


def run_score(only: list[str] | None, workers: int) -> int:
    import judge_validity_pool as jvp

    if not registration_is_binding():
        raise SystemExit(
            "The registration still says DRAFT. Section 0: no gate or rescore call is made on a\n"
            "  cohort paper before it binds. Remove DRAFT in a commit on main first."
        )
    args = measured_args()
    keys = api_keys()
    for needed in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if needed not in keys:
            raise SystemExit(f"score needs {needed}")
    rows = load_cohort()
    recs = [r for r in repositories(rows) if not only or r["key"] in only]
    absent = [r["key"] for r in recs if not (POOLS / f"{r['key']}.json").is_file()]
    if absent:
        raise SystemExit(f"{len(absent)} pool(s) missing, e.g. {absent[:3]}; run `pools`")
    todo = [r for r in recs if not (SCORES / f"{r['key']}.json").is_file()]
    heads = jvp.head_ids_for([r["case"] for r in todo]) if todo else {}
    jvp.assert_positives_are_cited_at_head(
        [r for r in rows if r["key"] in {t["key"] for t in todo}], heads
    )
    print(f"S1 score: {len(recs) - len(todo)} done, {len(todo)} to score, {workers} workers")

    prepared: dict[str, tuple[list[dict[str, Any]], list[str]]] = {}
    for rec in todo:  # one thread: the arXiv client and its cache are shared state
        adoptions = [r for r in rows if r["key"] == rec["key"]]
        pool_file = read_json(POOLS / f"{rec['key']}.json")
        prepared[rec["key"]] = score_items(rec, adoptions, pool_file, heads[rec["case"]])

    def job(rec: dict[str, Any]) -> dict[str, Any]:
        got = score_repo(rec, prepared[rec["key"]], args, keys)
        print(f"  {rec['key']}: {got['n_items']} items, {got['missing']} missing", flush=True)
        return got

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(job, todo))
    manifest = {
        f.stem: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(SCORES.glob("*.json"))
    }
    write_json(MANIFEST, {"written_at": now(), "sha256": manifest})
    return 0


# ---------------------------------------------------------------------------------------
# Step 5: analyze
# ---------------------------------------------------------------------------------------
def _rescore(item: dict[str, Any]) -> Any:
    return float(item["e"])


def _composite(item: dict[str, Any]) -> Any:
    return (int(item["g"]), float(item["e"]))


def _scored(item: dict[str, Any]) -> bool:
    return item.get("g") is not None and item.get("e") is not None


def matched_units(
    rows: list[dict[str, Any]],
    scores: dict[str, dict[str, Any]],
    value: Callable[[dict[str, Any], list[dict[str, Any]]], float],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """One unit per adoption in *rows*, valued by *value(adoption_item, control_items)*."""
    units: list[dict[str, Any]] = []
    dropped: dict[str, list[str]] = {"unscored": [], "unmatched": []}
    for row in rows:
        items = scores[row["key"]]["items"]
        mine = [i for i in items if i["arm"] == "adopted" and i["arxiv_id"] == row["id"]]
        if not mine or not _scored(mine[0]):
            dropped["unscored"].append(f"{row['key']}/{row['id']}")
            continue
        controls = [i for i in items if i["arm"] == "control" and _scored(i)]
        chosen, radius = window_controls(
            row["half_year"], [(c["arxiv_id"], c["half_year"]) for c in controls]
        )
        if not chosen:
            dropped["unmatched"].append(f"{row['key']}/{row['id']}")
            continue
        picked = [c for c in controls if c["arxiv_id"] in set(chosen)]
        units.append(
            {
                "cluster": row["key"],
                "id": row["id"],
                "value": value(mine[0], picked),
                "n_controls": len(picked),
                "radius": radius,
            }
        )
    return units, dropped


def auc_value(score: Callable[[dict[str, Any]], Any]) -> Callable[..., float]:
    def value(adopted: dict[str, Any], controls: list[dict[str, Any]]) -> float:
        return beat_share(score(adopted), [score(c) for c in controls])

    return value


def shown_gap(adopted: dict[str, Any], controls: list[dict[str, Any]]) -> float:
    return float(bool(adopted["shown"])) - sum(bool(c["shown"]) for c in controls) / len(controls)


def unscored_fraction(scores: dict[str, dict[str, Any]], cohort: str) -> float:
    items = [i for s in scores.values() if s["cohort"] == cohort for i in s["items"]]
    missing = sum(len(s["missing"]) for s in scores.values() if s["cohort"] == cohort)
    total = len(items) + missing
    bad = missing + sum(1 for i in items if not _scored(i))
    return bad / total if total else 1.0


def endpoint(
    rows: list[dict[str, Any]],
    scores: dict[str, dict[str, Any]],
    value: Callable[..., float],
    null: float,
) -> dict[str, Any]:
    units, dropped = matched_units(rows, scores, value)
    out = bootstrap_units(units, null=null)
    out["dropped"] = dropped
    out["controls_per_adoption"] = (
        round(sum(u["n_controls"] for u in units) / len(units), 2) if units else None
    )
    out["radius_counts"] = dict(sorted(Counter(u["radius"] for u in units).items()))
    return out


def reach(rows: list[dict[str, Any]], pools: dict[str, dict[str, Any]]) -> dict[str, Any]:
    in_top = sum(1 for r in rows if r["id"] in {p["arxiv_id"] for p in pools[r["key"]]["top"]})
    in_pool = sum(1 for r in rows if r["id"] in set(pools[r["key"]]["candidate_ids"]))
    n = len(rows)
    return {
        "n": n,
        "in_top": in_top,
        "in_pool": in_pool,
        "share_in_top": round(in_top / n, 4) if n else None,
        "share_in_pool": round(in_pool / n, 4) if n else None,
    }


def analyze() -> dict[str, Any]:
    rows = load_cohort()
    keys = sorted({r["key"] for r in rows})
    missing = [k for k in keys if not (SCORES / f"{k}.json").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} repositories unscored, e.g. {missing[:3]}")
    scores = {k: read_json(SCORES / f"{k}.json") for k in keys}
    pools = {k: read_json(POOLS / f"{k}.json") for k in keys}
    for cohort in ("walked", "benchmark"):
        frac = unscored_fraction(scores, cohort)
        if frac > UNSCORED_STOP:
            raise SystemExit(f"{cohort}: {frac:.1%} of items unscored, above the 10% stop")

    walked = [r for r in rows if r["cohort"] == "walked"]
    primary = [r for r in walked if r["primary"]]
    rescore_auc = auc_value(_rescore)
    composite_auc = auc_value(_composite)
    result: dict[str, Any] = {
        "_comment": (
            "S1, evals/PREREG-s1-same-pool-adoption.md section 7. Written by "
            "evals/s1_adoption.py analyze."
        ),
        "primary": endpoint(primary, scores, rescore_auc, 0.5),
        "secondary": {
            "composite_auc_primary": endpoint(primary, scores, composite_auc, 0.5),
            "rescore_auc_all_walked": endpoint(walked, scores, rescore_auc, 0.5),
            "rescore_auc_paper_after_cutoff": endpoint(
                [r for r in primary if r["paper_after_rescorer_cutoff"]], scores, rescore_auc, 0.5
            ),
            "shown_rate_difference_primary": endpoint(primary, scores, shown_gap, 0.0),
        },
        "descriptive": {
            "benchmark_rescore_auc": endpoint(
                [r for r in rows if r["cohort"] == "benchmark"], scores, rescore_auc, 0.5
            ),
            "composite_auc_after_gate_cutoff": endpoint(
                [r for r in walked if r["after_gate_cutoff"]], scores, composite_auc, 0.5
            ),
            "reach_primary": reach(primary, pools),
            "reach_benchmark": reach([r for r in rows if r["cohort"] == "benchmark"], pools),
        },
        "unscored_fraction": {
            c: round(unscored_fraction(scores, c), 4) for c in ("walked", "benchmark")
        },
        "scores_sha256": {
            k: hashlib.sha256((SCORES / f"{k}.json").read_bytes()).hexdigest() for k in keys
        },
        "analyzed_at": now(),
    }
    p = result["primary"]
    result["verdict"] = "pass" if p.get("passes") else "below" if p.get("below") else "includes 0.5"
    return result


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def status() -> int:
    rows = load_cohort() if COHORT.is_file() else []
    keys = sorted({r["key"] for r in rows})
    have_pools = [k for k in keys if (POOLS / f"{k}.json").is_file()]
    have_scores = [k for k in keys if (SCORES / f"{k}.json").is_file()]
    print(f"cohort: {len(rows)} adoptions in {len(keys)} repositories")
    print(f"pools:  {len(have_pools)}/{len(keys)}")
    print(f"scores: {len(have_scores)}/{len(keys)}")
    print(f"registration binding: {registration_is_binding()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cohort")
    p_pools = sub.add_parser("pools")
    p_pools.add_argument("--only", nargs="*")
    p_pools.add_argument("--limit", type=int)
    p_score = sub.add_parser("score")
    p_score.add_argument("--only", nargs="*")
    p_score.add_argument("--workers", type=int, default=4)
    sub.add_parser("analyze")
    sub.add_parser("status")
    args = parser.parse_args(argv)

    if args.cmd == "cohort":
        cohort = build_cohort()
        write_json(COHORT, cohort)
        print(json.dumps(cohort["counts"], indent=2))
        return 0
    if args.cmd == "pools":
        return run_pools(args.only, args.limit)
    if args.cmd == "score":
        return run_score(args.only, args.workers)
    if args.cmd == "analyze":
        result = analyze()
        write_json(RESULT, result)
        print(json.dumps({"verdict": result["verdict"], "primary": result["primary"]}, indent=2))
        return 0
    return status()


if __name__ == "__main__":
    raise SystemExit(main())
