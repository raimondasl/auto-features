"""S1: does the published system score later adoptions above its own candidates?

The design is registered in `evals/PREREG-s1-same-pool-adoption.md`. This file implements it and
nothing else. One subcommand per runbook step:

    cohort    the adoptions, their exclusions and population flags     no network
    ownwork   the own-work evidence for every adoption                 arXiv metadata and git
    pools     T0 checkout, categories, hypotheses, ranked top 50       no scorer is called
    score     gate and rescore calls, resumable                        the paid step
    analyze   matched AUC, sign-flip test, repository bootstrap        no network
    status    what exists so far

The analysis half (`half_year`, `available_by_head`, `window_controls`, `beat_share`,
`bootstrap_units`, `signflip_test`, `matched_units`) is pure and is tested on fixtures in
`tests/test_s1_adoption.py`, before any score exists.

The measured configuration is not restated here. `measured_args` parses `MEASURED_ARGV` with
`run_judge_eval`'s own parser, so every default comes from the harness that produced the paper's
numbers, and every stage is called through the function that harness calls.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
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
OWN_WORK = S1_DIR / "own_work.json"
OWN_WORK_OVERRIDES = S1_DIR / "own_work_overrides.json"
EXCLUDED_REPOS = S1_DIR / "excluded_repositories.json"
POOLS = S1_DIR / "pools"
SCORES = S1_DIR / "scores"
MANIFEST = S1_DIR / "scores_manifest.json"
RESULT = S1_DIR / "result.json"
WORK = EVALS / ".work"
CLONES = WORK / "s1-clones"
FULL_POOLS = WORK / "s1-fullpools"
PARTIAL = WORK / "s1-partial"
ADOPTION_META = WORK / "s1-adoption-meta.json"

RESCORER_CUTOFF = "2023-10-01"  # gpt-4o-mini's published knowledge cutoff (section 2)
PAPER_CUTOFF_PREFIX = "2310"  # the same date, read from an arXiv identifier
GATE_CUTOFF_NEXT = "2025-08-01"  # first day after claude-haiku-4-5's training data
MIN_PAPER_AGE_DAYS = 182  # the label's availability rule; must equal mine_adoptions'
MIN_CONTROLS = 4  # section 5
MAX_CATEGORIES = 3  # section 3
MIN_COMMITS_FOR_OWN_WORK = 3  # section 2
BOOTSTRAP_ITERS = 10_000  # section 7
BOOTSTRAP_SEED = 20261210
SIGNFLIP_ITERS = 10_000
SIGNFLIP_SEED = 20261211
ALPHA_ONE_SIDED = 0.025
UNSCORED_STOP = 0.10  # section 6, over a cohort's items
ADOPTION_STOP = 0.10  # section 6, over the primary population's adoptions
CONSECUTIVE_FAILURE_ABORT = 12
MAX_MODEL_CALLS = 15_000  # section 6's per-run call cap
DEADLINE = datetime(2027, 1, 13, 23, 59, 59, tzinfo=UTC)
GATE_SHOW = 3
GATE_BAND = 2

# Section 1: pages that list papers USING the repository. The inherited reverse-citation filter
# (mine_adoptions.REVERSE_CITED_PATH) misses these three file names in this cohort.
REVERSE_PAGE = re.compile(r"papers?[_\- ]?using|(^|/)[^/]*papers\.md$", re.IGNORECASE)
# Section 5: a withdrawal notice where the abstract should be.
WITHDRAWN = re.compile(
    r"\b(this|the) (paper|article|manuscript|submission|work) (has been|is being|was) "
    r"withdrawn\b|\bwithdrawn by the authors?\b",
    re.IGNORECASE,
)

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
# Pure rules: population, dates, categories, eligibility, control windows, statistics
# ---------------------------------------------------------------------------------------
def adopted_on_or_after(row: dict[str, Any], date: str) -> bool:
    """Section 2: the adoption commit is dated on or after *date*.

    With no recovered adoption commit, the T0 commit's date stands in for it. That is a
    convention: an adoption commit on a side branch can predate T0. Unknown never counts as after.
    """
    adopted = row.get("adoption_date")
    if adopted:
        return str(adopted) >= date
    t0_date = row.get("t0_commit_date")
    return bool(t0_date) and str(t0_date) >= date


def adopted_after_rescorer_cutoff(row: dict[str, Any]) -> bool:
    return adopted_on_or_after(row, RESCORER_CUTOFF)


def id_year_month(pid: str) -> tuple[int, int]:
    """The year and month of first submission that an arXiv identifier encodes."""
    base = dedup_id(str(pid))
    match = _NEW_ID.match(base) or _OLD_ID.match(base)
    if not match:
        raise ValueError(f"cannot date arXiv identifier {pid!r}")
    yy, mm = int(match.group(1)), int(match.group(2))
    if not 1 <= mm <= 12:
        raise ValueError(f"arXiv identifier {pid!r} has month {mm}")
    return (1900 + yy if yy >= 91 else 2000 + yy), mm


def half_year(pid: str) -> int:
    """`2 * year + (0 for January to June, 1 for July to December)`, from the identifier.

    Both arms are dated by one rule that needs no metadata. Old-style identifiers
    (`hep-th/9901001`) carry the same YYMM.
    """
    year, month = id_year_month(pid)
    return 2 * year + (0 if month <= 6 else 1)


def paper_after_rescorer_cutoff(pid: str) -> bool:
    base = dedup_id(str(pid))
    return bool(_NEW_ID.match(base)) and base[:4] >= PAPER_CUTOFF_PREFIX


def available_by_head(pid: str, head_date: str) -> bool:
    """Section 5: the label's own availability rule, applied to a control.

    A positive must have been posted at least 182 days before its repository's HEAD
    (`mine_adoptions._too_new`, measured from the first of the identifier's month). A candidate
    that fails it could never have carried the label, so it cannot be a control either.
    """
    year, month = id_year_month(pid)
    posted = datetime(year, month, 1, tzinfo=UTC)
    head = datetime.fromisoformat(str(head_date)).replace(tzinfo=UTC)
    return (head - posted).days >= MIN_PAPER_AGE_DAYS


def reverse_page_only(paths: list[str] | None) -> bool:
    """Section 1: every HEAD occurrence is on a page that lists papers using the repository."""
    return bool(paths) and all(REVERSE_PAGE.search(p) for p in paths)


def is_withdrawn(abstract: str) -> bool:
    return bool(WITHDRAWN.search(abstract or ""))


def title_key(title: str) -> str:
    """A title folded for the near-duplicate rule: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(title or "").lower())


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


def _cluster_sums(units: list[dict[str, Any]]) -> tuple[list[str], list[float], list[int]]:
    by_cluster: dict[str, list[float]] = {}
    for unit in units:
        by_cluster.setdefault(str(unit["cluster"]), []).append(float(unit["value"]))
    clusters = sorted(by_cluster)
    return clusters, [sum(by_cluster[c]) for c in clusters], [len(by_cluster[c]) for c in clusters]


def signflip_test(
    units: list[dict[str, Any]],
    *,
    null: float = 0.5,
    iters: int = SIGNFLIP_ITERS,
    seed: int = SIGNFLIP_SEED,
) -> dict[str, Any]:
    """Section 7's test: a repository-level sign-flip test of the mean against *null*.

    Each repository contributes the sum over its adoptions of `value - null`. Under the null
    hypothesis those sums are symmetric about zero, so flipping each one's sign at random gives
    the reference distribution. Both one-sided p-values are returned.
    """
    _, sums, counts = _cluster_sums(units)
    centred = [s - null * n for s, n in zip(sums, counts, strict=True)]
    total = sum(counts)
    if total == 0 or len(centred) < 2:
        return {"_refused": "fewer than two repositories"}
    observed = sum(centred) / total
    rng = random.Random(seed)
    ge = le = 0
    for _ in range(iters):
        t = sum(c if rng.random() < 0.5 else -c for c in centred) / total
        ge += t >= observed - 1e-12
        le += t <= observed + 1e-12
    p_upper = (1 + ge) / (1 + iters)
    p_lower = (1 + le) / (1 + iters)
    return {
        "p_upper": round(p_upper, 5),
        "p_lower": round(p_lower, 5),
        "passes": p_upper <= ALPHA_ONE_SIDED,
        "below": p_lower <= ALPHA_ONE_SIDED,
        "iters": iters,
        "seed": seed,
    }


def bootstrap_units(
    units: list[dict[str, Any]],
    *,
    iters: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Section 7's interval: the mean over adoptions, with a repository percentile bootstrap.

    Each unit is one adoption, `{"cluster": repository, "value": float}`. A resampled
    repository brings all its adoptions, and the mean is a ratio of sums, so every adoption
    weighs the same. This interval is reported; the registered test is `signflip_test`.
    """
    if not units:
        return {"n_adoptions": 0, "_refused": "no adoptions"}
    clusters, sums, counts = _cluster_sums(units)
    point = sum(sums) / sum(counts)
    out: dict[str, Any] = {
        "estimate": round(point, 4),
        "n_adoptions": sum(counts),
        "n_clusters": len(clusters),
        "largest_cluster_share": round(max(counts) / sum(counts), 4),
        "effective_clusters": round(sum(counts) ** 2 / sum(n * n for n in counts), 1),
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
    mean = sum(draws) / len(draws)
    se = (sum((d - mean) ** 2 for d in draws) / (len(draws) - 1)) ** 0.5
    out.update(
        lo=round(_percentile(draws, 0.025), 4),
        hi=round(_percentile(draws, 0.975), 4),
        se=round(se, 4),
        iters=iters,
        seed=seed,
    )
    return out


def shown(g: int | None, p: float | None, threshold: float) -> bool | None:
    """Section 6's per-paper show rule: the gate gives 3, or 2 and the rescore clears 2/3."""
    if g is None or p is None:
        return None
    return g >= GATE_SHOW or (g == GATE_BAND and p >= threshold)


# ---------------------------------------------------------------------------------------
# Own work (section 2): authorship, matched mechanically
# ---------------------------------------------------------------------------------------
def name_tokens(name: str) -> tuple[str, ...]:
    """A person's name as a sorted tuple of lower-case ASCII tokens, initials dropped."""
    ascii_name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    tokens = re.findall(r"[a-z]+", ascii_name.lower())
    return tuple(sorted(t for t in tokens if len(t) > 1))


def _joined(tokens: tuple[str, ...]) -> set[str]:
    return {"".join(p) for p in itertools.permutations(tokens)} if 2 <= len(tokens) <= 3 else set()


def match_rule(arxiv_author: str, git_name: str, git_email: str) -> str | None:
    """Section 2: which rule, if any, makes an arXiv author this repository contributor.

    The display names have the same tokens in any order (`Ada Lovelace` and `Lovelace Ada`):
    "name". Or, for an author of two or three tokens, the contributor's git name or e-mail local
    part, letters only, is those tokens joined in some order (`adalovelace`): "handle" or
    "e-mail local part". An author left with fewer than two tokens never matches.
    """
    a = name_tokens(arxiv_author)
    if len(a) < 2:
        return None
    if name_tokens(git_name) == a:
        return "name"
    joined = _joined(a)
    if re.sub(r"[^a-z]", "", git_name.lower()) in joined:
        return "handle"
    if re.sub(r"[^a-z]", "", git_email.split("@")[0].lower()) in joined:
        return "e-mail local part"
    return None


def author_matches(arxiv_author: str, git_name: str, git_email: str) -> bool:
    return match_rule(arxiv_author, git_name, git_email) is not None


def own_work_evidence(
    paper: dict[str, Any], owner: str, people: list[dict[str, Any]]
) -> dict[str, Any]:
    """Section 2's own-work rules for one adopted paper, with the evidence each one used."""
    text = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
    link = f"github.com/{owner.lower()}/" in text
    matched = sorted(
        {
            f"{author} = {person['name']} ({person['commits']} commits; {rule})"
            for author in paper.get("authors") or []
            for person in people
            if (rule := match_rule(author, person["name"], person["email"]))
        }
    )
    return {"owner_link": link, "author_matches": matched, "own_work": link or bool(matched)}


# ---------------------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------------------
def write_json(path: Path, payload: Any) -> str:
    """Write deterministically and atomically, and return the file's SHA-256.

    Bytes, so the file holds LF on Windows and the hash is of the file. A temporary file and
    `os.replace`, so an interrupted write can never leave a truncated file that looks finished.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _root_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr.strip()[:200]}")
    return res


def code_commit() -> str:
    head = _root_git("rev-parse", "HEAD").stdout.strip()
    dirty = _root_git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    return head + ("+dirty" if dirty else "")


def registration_is_binding(text: str | None = None) -> bool:
    """True when the file has a status line and the word DRAFT appears nowhere in it."""
    body = text if text is not None else PREREG.read_text(encoding="utf-8")
    has_status = any(line.startswith("File: ") for line in body.splitlines())
    return has_status and "DRAFT" not in body


FROZEN_INPUTS = (COHORT, OWN_WORK, OWN_WORK_OVERRIDES, EXCLUDED_REPOS)


def binding_problems() -> list[str]:
    """The header's rule: everything that must hold before a single scoring call is made."""
    problems: list[str] = []
    if not registration_is_binding():
        problems.append("the registration still contains the word DRAFT")
    rel = PREREG.relative_to(ROOT).as_posix()
    on_main = _root_git("show", f"origin/main:{rel}", check=False)
    if on_main.returncode != 0:
        problems.append("the registration is not on origin/main")
    elif not registration_is_binding(on_main.stdout):
        problems.append("the registration on origin/main still contains the word DRAFT")
    elif on_main.stdout.encode() != PREREG.read_bytes():
        problems.append("the working copy of the registration differs from origin/main")
    if _root_git("merge-base", "--is-ancestor", "HEAD", "origin/main", check=False).returncode:
        problems.append("HEAD is not contained in origin/main")
    if _root_git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        problems.append("the working tree has uncommitted changes")
    frozen = [*FROZEN_INPUTS, *sorted(POOLS.glob("*.json"))]
    for path in frozen:
        r = path.relative_to(ROOT).as_posix()
        if _root_git("ls-files", "--error-unmatch", r, check=False).returncode:
            problems.append(f"{r} is not committed")
    return problems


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


def excluded_repositories() -> dict[str, str]:
    """Section 2: repositories excluded with all their adoptions, with the reason. Committed."""
    return dict(read_json(EXCLUDED_REPOS)) if EXCLUDED_REPOS.is_file() else {}


# ---------------------------------------------------------------------------------------
# Step 1: cohort
# ---------------------------------------------------------------------------------------
def own_work_flags() -> dict[str, bool]:
    """`{key/id: own_work}` from the committed evidence, with the committed overrides applied."""
    if not OWN_WORK.is_file():
        return {}
    flags = {f"{r['key']}/{r['id']}": bool(r["own_work"]) for r in read_json(OWN_WORK)["rows"]}
    if OWN_WORK_OVERRIDES.is_file():
        for item, decision in read_json(OWN_WORK_OVERRIDES).get("overrides", {}).items():
            if item not in flags:
                raise SystemExit(f"own-work override for unknown adoption {item}")
            flags[item] = bool(decision["own_work"])
    return flags


def population_flags(row: dict[str, Any]) -> dict[str, bool]:
    """Section 2's populations for one adoption row.

    The primary population is every usable walked adoption that is not the contributors' own
    work. An adoption whose own-work status is unknown is never counted as external.
    """
    walked = row["cohort"] == "walked" and not row["reverse_page"] and not row["excluded_repo"]
    return {
        "walked_usable": walked,
        "after_rescorer_cutoff": walked and adopted_after_rescorer_cutoff(row),
        "primary": walked and row["own_work"] is False,
    }


def build_cohort() -> dict[str, Any]:
    import judge_validity_pool as jvp
    from harness import load_benchmark

    seed = jvp.pool_seed(verify=False)
    selected = jvp.analysis_set(seed)
    live = {c["name"]: c.get("live_repo", "") for c in load_benchmark()["cases"]}
    own = own_work_flags()
    excluded = excluded_repositories()
    rows: list[dict[str, Any]] = []
    for stratum, cohort in (("pool", "walked"), ("legacy", "benchmark")):
        for r in selected["by_stratum"][stratum]:
            case = str(r["case"])
            pid = dedup_id(str(r["id"]))
            key = jvp.case_key(case)
            row: dict[str, Any] = {
                "cohort": cohort,
                "case": case,
                "key": key,
                "repo": case if cohort == "walked" else repo_from_live(live[case]),
                "id": pid,
                "half_year": half_year(pid),
                "t0": r["t0"],
                "t0_commit_date": r.get("t0_commit_date"),
                "head": r.get("head"),
                "head_date": r.get("head_date"),
                "adoption_date": r.get("adoption_date"),
                "paths": sorted(r.get("paths") or []),
                "reverse_page": reverse_page_only(r.get("paths")),
                "own_work": own.get(f"{key}/{pid}"),
                "excluded_repo": key in excluded,
                "paper_after_rescorer_cutoff": paper_after_rescorer_cutoff(pid),
            }
            row["after_gate_cutoff"] = adopted_on_or_after(row, GATE_CUTOFF_NEXT)
            row.update(population_flags(row))
            rows.append(row)
    rows.sort(key=lambda r: (r["cohort"], r["key"], r["id"]))

    def count(pred: Callable[[dict[str, Any]], bool]) -> dict[str, int]:
        sel = [r for r in rows if pred(r)]
        return {"adoptions": len(sel), "repositories": len({r["key"] for r in sel})}

    return {
        "_comment": (
            "S1 cohort (evals/PREREG-s1-same-pool-adoption.md section 2). Built by "
            "evals/s1_adoption.py cohort from judge_validity_pool.analysis_set, the committed "
            "own-work evidence and overrides, and the committed repository exclusions."
        ),
        "own_work_known": bool(own),
        "counts": {
            "walked": count(lambda r: r["cohort"] == "walked"),
            "benchmark": count(lambda r: r["cohort"] == "benchmark"),
            "reverse_page": count(lambda r: r["reverse_page"]),
            "walked_usable": count(lambda r: r["walked_usable"]),
            "walked_usable_own_work": count(lambda r: r["walked_usable"] and r["own_work"]),
            "primary": count(lambda r: r["primary"]),
            "primary_after_rescorer_cutoff": count(
                lambda r: r["primary"] and r["after_rescorer_cutoff"]
            ),
            "primary_paper_after_cutoff": count(
                lambda r: r["primary"] and r["paper_after_rescorer_cutoff"]
            ),
            "primary_after_gate_cutoff": count(lambda r: r["primary"] and r["after_gate_cutoff"]),
        },
        "rows": rows,
    }


def load_cohort() -> list[dict[str, Any]]:
    if not COHORT.is_file():
        raise SystemExit(f"{COHORT} is missing; run `cohort` first")
    rows: list[dict[str, Any]] = read_json(COHORT)["rows"]
    return rows


def repositories(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per repository, with the T0 and HEAD every one of its rows agrees on."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        rec = out.setdefault(
            r["key"],
            {"key": r["key"], "case": r["case"], "repo": r["repo"], "cohort": r["cohort"]},
        )
        for field in ("t0", "head", "head_date"):
            if rec.setdefault(field, r.get(field)) != r.get(field):
                raise SystemExit(f"{r['key']}: adoption rows disagree about {field}")
    return [out[k] for k in sorted(out)]


# ---------------------------------------------------------------------------------------
# Step 2: own work
# ---------------------------------------------------------------------------------------
def git_people(path: Path, head: str, minimum: int = MIN_COMMITS_FOR_OWN_WORK) -> list[dict]:
    """Every author with at least *minimum* commits in the history up to HEAD."""
    log = _git(path, "log", "--format=%an%x09%ae", head, timeout=900)
    counts = Counter(tuple(line.split("\t", 1)) for line in log.splitlines() if "\t" in line)
    by_name: Counter[str] = Counter()
    emails: dict[str, set[str]] = {}
    for (name, email), n in counts.items():
        by_name[name] += n
        emails.setdefault(name, set()).add(email)
    return [
        {"name": name, "email": email, "commits": by_name[name]}
        for name in sorted(by_name)
        if by_name[name] >= minimum
        for email in sorted(emails[name])
    ]


def run_ownwork() -> int:
    """Section 2: the own-work evidence for every adoption. No scorer is called.

    Writes `evals/s1/own_work.json` with, per adoption, the matched author names and commit
    counts (never an e-mail address) and whether the abstract links the owner's GitHub space.
    """
    from reporadar.collector import collect_by_ids

    rows = load_cohort()
    ids = sorted({r["id"] for r in rows})
    if ADOPTION_META.is_file():  # the metadata the committed decisions were made on
        meta = read_json(ADOPTION_META)
    else:
        meta = {dedup_id(str(p["arxiv_id"])): p for p in collect_by_ids(ids)}
        write_json(ADOPTION_META, meta)
    missing = [i for i in ids if i not in meta]
    if missing:
        raise SystemExit(f"{len(missing)} adoption(s) have no arXiv metadata: {missing[:5]}")
    out: list[dict[str, Any]] = []
    for rec in repositories(rows):
        path = CLONES / rec["key"]
        if not (path / ".git").exists():
            path = checkout_t0(rec["repo"], rec["key"], rec["t0"])
        people = git_people(path, rec["head"])
        owner = rec["repo"].split("/")[0]
        for r in (x for x in rows if x["key"] == rec["key"]):
            paper = meta[r["id"]]
            ev = own_work_evidence(paper, owner, people)
            out.append(
                {
                    "key": r["key"],
                    "id": r["id"],
                    "title": " ".join(str(paper.get("title", "")).split()),
                    "authors": list(paper.get("authors") or []),
                    **ev,
                }
            )
    write_json(
        OWN_WORK,
        {
            "_comment": (
                "S1 own-work evidence (PREREG section 2), written by evals/s1_adoption.py "
                "ownwork from arXiv author lists and each repository's git history up to HEAD. "
                f"A contributor is an author with at least {MIN_COMMITS_FOR_OWN_WORK} commits."
            ),
            "rows": out,
        },
    )
    flagged = sum(1 for r in out if r["own_work"])
    print(f"own work: {flagged} of {len(out)} adoptions flagged")
    return 0


# ---------------------------------------------------------------------------------------
# Step 3: pools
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
        raise RuntimeError("no arXiv identifier at T0")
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
    # Whatever the generator returns is searched, as `hyde.discover` does in the product.
    hypotheses = hyde.generate_hypotheses(
        retrieval_profile, llm_cfg, n=args.rr_hyde_hypotheses, goal=None
    )
    if not hypotheses:
        raise RuntimeError("the hypothesis generator returned nothing")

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
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 -- one repository must not stop the rest
            failed.append((rec["key"], f"{type(exc).__name__}: {str(exc)[:300]}"))
            print(f"    !! {rec['key']} FAILED: {str(exc)[:300]}", flush=True)
            continue
        print(f"    done in {time.monotonic() - t:.0f}s", flush=True)
    for key, why in failed:
        print(f"  FAILED {key}: {why}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------------------
# Step 5: score
# ---------------------------------------------------------------------------------------
def score_items(
    rec: dict[str, Any],
    adoptions: list[dict[str, Any]],
    pool: dict[str, Any],
    head: set[str],
    fetch: Callable[[list[str]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Section 5 and 6: the eligible controls and the adoptions, fetched by one path.

    Returns `{"items": [...], "missing": [...], "excluded": {reason: count}}`. Controls are
    filtered here, before any call, by every eligibility rule that needs no score. Both arms are
    shaped by `judge_validity_pool.judgeable_item` and checked for shape before return.
    """
    import judge_validity_pool as jvp

    if fetch is None:
        from reporadar.collector import collect_by_ids as fetch

    excluded: Counter[str] = Counter()
    cited = set(pool["t0_ids"]) | head
    seen: set[str] = set()
    candidates: list[str] = []
    for entry in pool["top"]:
        pid = entry["arxiv_id"]
        if pid in seen:
            excluded["duplicate id"] += 1
            continue
        seen.add(pid)
        if pid in cited:
            excluded["cited at T0 or HEAD"] += 1
        elif not available_by_head(pid, rec["head_date"]):
            excluded["not available by HEAD"] += 1
        else:
            candidates.append(pid)
    adopted = [r["id"] for r in adoptions]
    wanted = sorted(set(adopted) | set(candidates))
    fetched = {dedup_id(str(p["arxiv_id"])): p for p in fetch(wanted)}
    absent = [pid for pid in wanted if pid not in fetched]
    if absent:  # one more attempt for the ids the batch dropped, on their own
        fetched.update({dedup_id(str(p["arxiv_id"])): p for p in fetch(absent)})

    items: list[dict[str, Any]] = []
    missing: list[str] = []
    adopted_titles: set[str] = set()
    for pid in adopted:
        paper = fetched.get(pid)
        if paper is None:
            missing.append(pid)
            continue
        item = jvp.judgeable_item({**paper, "arxiv_id": pid}, rec["case"], "adopted")
        adopted_titles.add(title_key(item["title"]))
        if not item["abstract"]:
            item["error"] = "no abstract"
        elif is_withdrawn(item["abstract"]):
            item["error"] = "withdrawn"
        items.append(item)
    for pid in candidates:
        paper = fetched.get(pid)
        if paper is None:
            excluded["no metadata"] += 1
            continue
        item = jvp.judgeable_item({**paper, "arxiv_id": pid}, rec["case"], "control")
        if not item["abstract"]:
            excluded["no abstract"] += 1
        elif is_withdrawn(item["abstract"]):
            excluded["withdrawn"] += 1
        elif title_key(item["title"]) in adopted_titles:
            excluded["same title as an adoption"] += 1
        else:
            items.append(item)
    for item in items:
        item["half_year"] = half_year(item["arxiv_id"])
        if dedup_id(item["arxiv_id"]) != item["arxiv_id"]:
            raise SystemExit(f"{rec['key']}: {item['arxiv_id']} is not canonical")
        for field in ("title", "abstract"):
            if item[field] != jvp.normalise_text(item[field]):
                raise SystemExit(f"{rec['key']}/{item['arxiv_id']}: {field} not normalised")
    return {"items": items, "missing": missing, "excluded": dict(sorted(excluded.items()))}


class Budget:
    """Section 6's cap on model calls, shared by every worker, with a stop signal."""

    def __init__(self, limit: int = MAX_MODEL_CALLS) -> None:
        self.limit = limit
        self.calls = 0
        self.stop = threading.Event()
        self.reason = ""
        self._lock = threading.Lock()

    def take(self) -> None:
        with self._lock:
            if self.stop.is_set():
                raise SystemExit(f"stopped: {self.reason}")
            if datetime.now(UTC) > DEADLINE:
                self.halt("the registered deadline of 2027-01-13 23:59 UTC has passed")
                raise SystemExit(f"stopped: {self.reason}")
            if self.calls >= self.limit:
                self.halt(f"the cap of {self.limit} model calls is reached")
                raise SystemExit(f"stopped: {self.reason}")
            self.calls += 1

    def halt(self, reason: str) -> None:
        if not self.stop.is_set():
            self.reason = reason
            self.stop.set()


def score_pass(
    key: str,
    state: dict[str, Any],
    profile: Any,
    gate: Callable[[dict[str, Any]], tuple[int, str]],
    rescore: Callable[[dict[str, Any]], tuple[float, float]],
    budget: Budget,
    save: Callable[[], None],
    *,
    abort_on_streak: bool,
) -> None:
    """One pass over a repository's items: every missing score is asked for once.

    A score that came back parseable is never asked for again, so a later pass or a later run
    cannot choose between two answers. Failures are recorded on the item and saved after every
    call, so an interrupted run resumes without repeating a call that succeeded.
    """
    from reporadar.llm_client import LLMUnavailable

    streak = 0
    for item in state["items"]:
        if budget.stop.is_set():
            raise SystemExit(f"stopped: {budget.reason}")
        if item.get("error") in ("no abstract", "withdrawn"):
            continue
        for stage, call in (("g", gate), ("e", rescore)):
            if item.get(stage) is not None:
                continue
            budget.take()
            item[f"{stage}_attempts"] = int(item.get(f"{stage}_attempts", 0)) + 1
            try:
                got = call(item)
            except LLMUnavailable as exc:
                print(f"  {key}: provider unavailable: {exc}", flush=True)
                # The reason reaches the committed manifest, so it names the error's type only.
                budget.halt(f"{key}: provider unavailable, {type(exc).__name__}")
                raise
            except Exception as exc:  # noqa: BLE001 -- recorded on the item, never scored as 0
                item[f"{stage}_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                streak += 1
                save()
                if abort_on_streak and streak >= CONSECUTIVE_FAILURE_ABORT:
                    # The reason reaches the committed manifest, so it names the error's type only.
                    budget.halt(
                        f"{key}: {streak} consecutive failures, last {stage}: {type(exc).__name__}"
                    )
                    raise SystemExit(f"stopped: {budget.reason}") from exc
                continue
            if stage == "g":
                item["g"], item["g_reason"] = got
            else:
                item["e"], item["p"] = got
            item.pop(f"{stage}_error", None)
            streak = 0
            save()


def _scorers(
    args: argparse.Namespace, keys: dict[str, str], profile: Any
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    from reporadar import finescale, triage
    from reporadar.config import SuggestionsConfig

    gate_cfg = SuggestionsConfig(
        provider="claude",
        claude_api_key=keys.get("ANTHROPIC_API_KEY", ""),
        claude_model=args.rr_gate_model or args.rr_triage_model,
    )
    fs_cfg = SimpleNamespace(
        openai_api_key=keys.get("OPENAI_API_KEY", ""),
        openai_model=args.rr_finescale_model,
        timeout=60,
    )

    def gate(item: dict[str, Any]) -> tuple[int, str]:
        return triage.score_actionability(item, profile, gate_cfg)

    def rescore(item: dict[str, Any]) -> tuple[float, float]:
        return finescale.score_paper(item, profile, fs_cfg)

    return gate, rescore


def error_type(item: dict[str, Any]) -> str | None:
    """The committed form of an item's error: a fixed label, or an exception's class only.

    An exception's message can quote the model's reply, and with it an abstract's URL, so the
    message stays in the untracked partial file.
    """
    if item.get("error"):
        return str(item["error"])
    types = [
        f"{stage}: " + str(item[f"{stage}_error"]).split(":", 1)[0].strip()
        for stage in ("g", "e")
        if item.get(f"{stage}_error")
    ]
    return "; ".join(types) or None


def committed_record(state: dict[str, Any], threshold: float) -> dict[str, Any]:
    """The score file's content: ids, dates, hashes of the prompt text, scores. No text.

    The prompt text stays in the untracked partial file. Abstracts can carry repository URLs,
    which `evals/PREREG-judge-validity-pool.md` section 2.1 keeps out of this tree.
    """
    items = []
    for it in state["items"]:
        items.append(
            {
                "arm": it["arm"],
                "arxiv_id": it["arxiv_id"],
                "half_year": it["half_year"],
                "title_sha256": hashlib.sha256(it["title"].encode()).hexdigest(),
                "abstract_sha256": hashlib.sha256(it["abstract"].encode()).hexdigest(),
                "g": it.get("g"),
                "e": it.get("e"),
                "p": it.get("p"),
                "shown": shown(it.get("g"), it.get("p"), threshold),
                "error": error_type(it),
                "g_attempts": it.get("g_attempts", 0),
                "e_attempts": it.get("e_attempts", 0),
            }
        )
    return {
        "s1": "scores",
        "key": state["key"],
        "repo": state["repo"],
        "cohort": state["cohort"],
        "t0": state["t0"],
        "head_date": state["head_date"],
        "gate_model": state["gate_model"],
        "rescore_model": state["rescore_model"],
        "show_threshold": threshold,
        "pool_sha256": state["pool_sha256"],
        "repo_block_sha256": state["repo_block_sha256"],
        "excluded_candidates": state["excluded"],
        "missing": state["missing"],
        "items": items,
        "code_commit": state["code_commit"],
        "started_at": state["started_at"],
        "written_at": now(),
    }


def run_score(only: list[str] | None, workers: int) -> int:
    """Section 6: every call, resumable, in two passes, inside the cap and the deadline."""
    import judge_validity_pool as jvp
    import run_judge_eval as rje

    from reporadar.triage import repo_context_block

    if datetime.now(UTC) > DEADLINE:
        raise SystemExit("past the registered deadline of 2027-01-13 23:59 UTC")
    problems = binding_problems()
    if problems:
        raise SystemExit(
            "No gate or rescore call is made before the registration binds (its header).\n  "
            + "\n  ".join(problems)
        )
    args = measured_args()
    keys = api_keys()
    for needed in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if needed not in keys:
            raise SystemExit(f"score needs {needed}")
    rows = load_cohort()
    excluded = excluded_repositories()
    recs = [
        r for r in repositories(rows) if r["key"] not in excluded and (not only or r["key"] in only)
    ]
    absent = [r["key"] for r in recs if not (POOLS / f"{r['key']}.json").is_file()]
    if absent:
        raise SystemExit(f"{len(absent)} pool(s) missing, e.g. {absent[:3]}; see section 4")
    heads = jvp.head_ids_for([r["case"] for r in recs])
    jvp.assert_positives_are_cited_at_head(
        [r for r in rows if r["key"] in {x["key"] for x in recs}], heads
    )
    commit = code_commit()
    budget = Budget()
    states: dict[str, dict[str, Any]] = {}
    profiles: dict[str, Any] = {}
    locks = {r["key"]: threading.Lock() for r in recs}
    logged = logged_repositories()
    all_keys = {r["key"] for r in repositories(rows) if r["key"] not in excluded}

    PARTIAL.mkdir(parents=True, exist_ok=True)
    run_lock = PARTIAL / "score.lock"
    try:  # section 6: one live run at a time, or two would ask for the same scores
        os.close(os.open(run_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        raise SystemExit(
            f"{run_lock} exists: another score run may be live. Remove it only after checking "
            "that none is."
        ) from None
    try:
        for rec in recs:  # one thread: the arXiv client, its cache and git checkouts
            key = rec["key"]
            pool_path = POOLS / f"{key}.json"
            pool = read_json(pool_path)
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
            partial = PARTIAL / f"{key}.json"
            if partial.is_file():
                state = read_json(partial)
                if state["pool_sha256"] != file_sha256(pool_path):
                    raise SystemExit(f"{key}: the partial scores were made from a different pool")
            elif (SCORES / f"{key}.json").is_file() or key in logged:
                raise SystemExit(
                    f"{key}: an earlier run scored this repository but its partial file is gone. "
                    "Rebuilding it would repeat calls that already returned a score (section 6), "
                    "so this is refused. Leave it out with --only; its score file stands."
                )
            else:
                adoptions = [r for r in rows if r["key"] == key]
                prepared = score_items(rec, adoptions, pool, heads[rec["case"]])
                state = {
                    "key": key,
                    "repo": rec["repo"],
                    "cohort": rec["cohort"],
                    "t0": rec["t0"],
                    "head_date": rec["head_date"],
                    "gate_model": args.rr_gate_model or args.rr_triage_model,
                    "rescore_model": args.rr_finescale_model,
                    "pool_sha256": file_sha256(pool_path),
                    "repo_block_sha256": block_sha,
                    "code_commit": commit,
                    "started_at": now(),
                    **prepared,
                }
                write_json(partial, state)
            states[key] = state
            profiles[key] = profile

        def job(rec: dict[str, Any], abort_on_streak: bool) -> None:
            key = rec["key"]
            state = states[key]

            def save() -> None:
                with locks[key]:
                    write_json(PARTIAL / f"{key}.json", state)

            gate, rescore = _scorers(args, keys, profiles[key])
            score_pass(
                key,
                state,
                profiles[key],
                gate,
                rescore,
                budget,
                save,
                abort_on_streak=abort_on_streak,
            )
            n_bad = sum(1 for it in state["items"] if not _scored(it))
            print(f"  {key}: {len(state['items'])} items, {n_bad} without both scores", flush=True)

        started, stopped = now(), ""
        try:
            run_passes(recs, job, budget, workers)
        except BaseException as exc:
            # Section 6: a run that ends early, for any reason, records why.
            budget.halt(f"interrupted: {type(exc).__name__}")
            stopped = budget.reason
            raise
        finally:
            # Section 6: every call made reaches a score file, unless the process is killed or
            # interrupted again while it waits.
            write_scores(
                states,
                args.rr_finescale_threshold,
                started,
                budget.calls,
                stopped,
                covers_all=set(states) == all_keys,
                locks=locks,
            )
    finally:
        run_lock.unlink(missing_ok=True)
    print(f"S1 score: {budget.calls} model calls this run")
    return 0


def run_passes(
    recs: list[dict[str, Any]],
    job: Callable[[dict[str, Any], bool], None],
    budget: Budget,
    workers: int,
) -> None:
    """Section 6: the first pass over every repository, then the one retry pass.

    Raises if the run stops early.
    """
    for abort_on_streak in (True, False):
        label = "first" if abort_on_streak else "retry"
        print(f"S1 score: {label} pass over {len(recs)} repos")
        errors = one_pass(recs, job, budget, workers, abort_on_streak)
        if errors:
            budget.halt(type(errors[0]).__name__)
            raise SystemExit(f"score stopped after {budget.calls} calls: {errors[0]}")


def one_pass(
    recs: list[dict[str, Any]],
    job: Callable[[dict[str, Any], bool], None],
    budget: Budget,
    workers: int,
    abort_on_streak: bool,
) -> list[BaseException]:
    """One pass, with the exceptions its repositories raised.

    Each worker takes repositories until none is left or the budget is halted. An interrupt
    halts the budget, so a running repository stops at its next call and no other one starts.
    Every worker that has started is waited for before this returns or raises, so the score files
    are written from a state that no thread still changes. A second interrupt ends that wait early.
    """
    queue = list(reversed(recs))
    take = threading.Lock()
    errors: list[BaseException] = []

    def worker() -> None:
        while not budget.stop.is_set():
            with take:
                if not queue:
                    return
                rec = queue.pop()
            try:
                job(rec, abort_on_streak)
            except BaseException as exc:  # noqa: BLE001 -- reported after the pass
                errors.append(exc)

    threads: list[threading.Thread] = []
    try:
        for _ in range(max(1, workers)):
            t = threading.Thread(target=worker, daemon=True)
            threads.append(t)  # listed before it starts, so an interrupt in start() is seen
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.2)  # timed, because an untimed join does not see Ctrl-C
    except BaseException:
        budget.halt("interrupted")
        print(
            "S1 score: interrupted. Waiting for the running calls, then writing the score files.",
            flush=True,
        )
        raise
    finally:
        # A thread not yet alive finds the budget halted and runs nothing.
        for t in threads:
            if t.is_alive():
                t.join()
    return errors


def logged_repositories() -> set[str]:
    """Every repository that a logged `score` run prepared."""
    if not MANIFEST.is_file():
        return set()
    return {k for run in read_json(MANIFEST).get("runs", []) for k in run["repositories"]}


def write_scores(
    states: dict[str, dict[str, Any]],
    threshold: float,
    started: str,
    calls: int,
    stopped: str,
    *,
    covers_all: bool,
    locks: dict[str, threading.Lock] | None = None,
) -> None:
    """Write each repository's score file from its saved state, and append this run to the log.

    Only the files this run wrote are hashed into the manifest; the others keep their recorded
    hash, so a file that no run wrote can never be passed off as scored.
    """
    snaps: dict[str, dict[str, Any]] = {}
    for key, state in states.items():
        # Section 6: a partial file is never behind its score file, or the next run would ask
        # again for a score the score file holds. Both are written from one snapshot, taken
        # under the repository's lock; a worker still running after a second interrupt can then
        # only move its partial file ahead.
        with locks[key] if locks else contextlib.nullcontext():
            snaps[key] = json.loads(json.dumps(state))
            write_json(PARTIAL / f"{key}.json", snaps[key])
        write_json(SCORES / f"{key}.json", committed_record(snaps[key], threshold))
    states = snaps
    old = read_json(MANIFEST) if MANIFEST.is_file() else {}
    sha = dict(old.get("sha256", {}))
    sha.update({key: file_sha256(SCORES / f"{key}.json") for key in states})
    items = [it for st in states.values() for it in st["items"]]
    runs = list(old.get("runs", []))
    runs.append(
        {
            "started_at": started,
            "ended_at": now(),
            "repositories": sorted(states),
            "covers_all": covers_all,
            "model_calls": calls,
            "items_without_both_scores": sum(1 for it in items if not _scored(it)),
            "retriable": sum(1 for it in items if not it.get("error") and not _scored(it)),
            "missing_adoptions": sum(len(st["missing"]) for st in states.values()),
            "stopped": stopped,
            "code_commit": code_commit(),
        }
    )
    write_json(MANIFEST, {"written_at": now(), "runs": runs, "sha256": sha})


# ---------------------------------------------------------------------------------------
# Step 6: analyze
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
    *,
    adoption_ok: Callable[[dict[str, Any]], bool] | None = None,
    control_ok: Callable[[dict[str, Any]], bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """One unit per adoption in *rows*, valued by *value(adoption_item, control_items)*.

    *adoption_ok* and *control_ok* restrict which scored items may serve, before the window is
    formed; the band-only description and secondary endpoint 3 use them.
    """
    units: list[dict[str, Any]] = []
    dropped: dict[str, list[str]] = {"unscored": [], "unmatched": [], "filtered": []}
    for row in rows:
        label = f"{row['key']}/{row['id']}"
        if row["key"] not in scores:
            dropped["unscored"].append(label)
            continue
        items = scores[row["key"]]["items"]
        mine = [i for i in items if i["arm"] == "adopted" and i["arxiv_id"] == row["id"]]
        if not mine or not _scored(mine[0]):
            dropped["unscored"].append(label)
            continue
        if adoption_ok is not None and not adoption_ok(mine[0]):
            dropped["filtered"].append(label)
            continue
        controls = [
            i
            for i in items
            if i["arm"] == "control" and _scored(i) and (control_ok is None or control_ok(i))
        ]
        chosen, radius = window_controls(
            row["half_year"], [(c["arxiv_id"], c["half_year"]) for c in controls]
        )
        if not chosen:
            dropped["unmatched"].append(label)
            continue
        keep = set(chosen)
        picked = [c for c in controls if c["arxiv_id"] in keep]
        units.append(
            {
                "cluster": row["key"],
                "id": row["id"],
                "value": value(mine[0], picked),
                "n_controls": len(picked),
                "radius": radius,
                "offset_years": round(
                    sum(c["half_year"] - row["half_year"] for c in picked) / len(picked) / 2, 3
                ),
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
    """Section 6: the share of a cohort's items, adoptions and eligible controls, unscored."""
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
    *,
    test: bool = True,
    **filters: Any,
) -> dict[str, Any]:
    """An estimate with its interval. Only the primary and the secondaries carry the test."""
    units, dropped = matched_units(rows, scores, value, **filters)
    out = bootstrap_units(units)
    if test:
        out["test"] = signflip_test(units, null=null) if units else {"_refused": "no adoptions"}
    out["null"] = null
    out["dropped"] = dropped
    out["controls_per_adoption"] = (
        round(sum(u["n_controls"] for u in units) / len(units), 2) if units else None
    )
    out["radius_counts"] = {
        str(k): v for k, v in sorted(Counter(u["radius"] for u in units).items())
    }
    out["offset_years"] = sorted(u["offset_years"] for u in units)
    return out


def reach(rows: list[dict[str, Any]], pools: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in rows if r["key"] in pools]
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


def verify_score_files(keys: list[str]) -> dict[str, dict[str, Any]]:
    """Every score file matches the manifest, and was made from the pool now on disk."""
    if not MANIFEST.is_file():
        raise SystemExit("no scores manifest; run `score`")
    manifest = read_json(MANIFEST)["sha256"]
    scores: dict[str, dict[str, Any]] = {}
    for key in keys:
        path = SCORES / f"{key}.json"
        if not path.is_file():
            continue
        if manifest.get(key) != file_sha256(path):
            raise SystemExit(f"{key}: score file does not match the manifest")
        data = read_json(path)
        if data["pool_sha256"] != file_sha256(POOLS / f"{key}.json"):
            raise SystemExit(f"{key}: score file was made from a different pool")
        scores[key] = data
    return scores


def adoption_loss(rows: list[dict[str, Any]], units_dropped: dict[str, list[str]]) -> float:
    lost = len(units_dropped["unscored"]) + len(units_dropped["unmatched"])
    return lost / len(rows) if rows else 1.0


def analyze() -> dict[str, Any]:
    rows = load_cohort()
    excluded = excluded_repositories()
    logged = logged_repositories()
    scored_but_excluded = [k for k in excluded if (SCORES / f"{k}.json").is_file() or k in logged]
    if scored_but_excluded:
        raise SystemExit(
            f"section 2: a repository with a score file is never excluded, e.g. "
            f"{scored_but_excluded[:3]}"
        )
    keys = sorted({r["key"] for r in rows if r["key"] not in excluded})
    absent = [k for k in keys if not (SCORES / f"{k}.json").is_file()]
    if absent:
        raise SystemExit(f"{len(absent)} repositories unscored, e.g. {absent[:3]}")
    if SCORES.is_relative_to(ROOT):  # section 6: the analysis runs on committed scores only
        rels = [SCORES.relative_to(ROOT).as_posix(), MANIFEST.relative_to(ROOT).as_posix()]
        if _root_git(
            "status", "--porcelain", "--untracked-files=all", "--ignored", "--", *rels
        ).stdout.strip():
            raise SystemExit("section 6: commit the score files and the manifest before analyze")
    unlogged = sorted(f.stem for f in SCORES.glob("*.json") if f.stem not in logged)
    if unlogged:
        raise SystemExit(f"score files that no logged run wrote, e.g. {unlogged[:3]}")
    scores = verify_score_files(keys)
    pools = {k: read_json(POOLS / f"{k}.json") for k in keys}
    walked_ok = unscored_fraction(scores, "walked") <= UNSCORED_STOP
    bench_ok = unscored_fraction(scores, "benchmark") <= UNSCORED_STOP

    primary = [r for r in rows if r["primary"]]
    rescore_auc = auc_value(_rescore)
    composite_auc = auc_value(_composite)

    def guarded(ok: bool, why: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        return fn() if ok else {"_refused": why}

    walked_why = "more than 10 percent of the walked cohort's items are unscored"
    result: dict[str, Any] = {
        "_comment": (
            "S1, evals/PREREG-s1-same-pool-adoption.md section 7. Written by "
            "evals/s1_adoption.py analyze."
        ),
        "primary": guarded(
            walked_ok, walked_why, lambda: endpoint(primary, scores, rescore_auc, 0.5)
        ),
    }
    p = result["primary"]
    if "dropped" in p and adoption_loss(primary, p["dropped"]) > ADOPTION_STOP:
        # Section 6: the primary-adoption stop keeps its reason and the adoptions lost, no numbers.
        p = result["primary"] = {
            "_refused": "more than 10 percent of the primary population is unscored or unmatched",
            "dropped": p["dropped"],
        }
    # Section 10: with the primary refused, no secondary is reported as a finding.
    primary_ok = "_refused" not in p
    secondary_ok = walked_ok and primary_ok
    secondary_why = walked_why if not walked_ok else "the primary endpoint is refused"
    adopted_after = [r for r in primary if r["after_rescorer_cutoff"]]
    after_gate = [r for r in primary if r["after_gate_cutoff"]]
    post_cutoff = [r for r in primary if r["paper_after_rescorer_cutoff"]]
    result["secondary"] = {
        "rescore_auc_adopted_after_rescorer_cutoff": guarded(
            secondary_ok, secondary_why, lambda: endpoint(adopted_after, scores, rescore_auc, 0.5)
        ),
        "composite_auc_after_gate_cutoff": guarded(
            secondary_ok, secondary_why, lambda: endpoint(after_gate, scores, composite_auc, 0.5)
        ),
        "rescore_auc_paper_after_cutoff": guarded(
            secondary_ok,
            secondary_why,
            lambda: endpoint(
                post_cutoff,
                scores,
                rescore_auc,
                0.5,
                control_ok=lambda c: paper_after_rescorer_cutoff(c["arxiv_id"]),
            ),
        ),
        "shown_rate_difference_after_gate_cutoff": guarded(
            secondary_ok, secondary_why, lambda: endpoint(after_gate, scores, shown_gap, 0.0)
        ),
    }
    band = lambda i: i.get("g") == GATE_BAND  # noqa: E731
    result["descriptive"] = {
        "rescore_auc_band_only": guarded(
            secondary_ok,
            secondary_why,
            lambda: endpoint(
                primary, scores, rescore_auc, 0.5, test=False, adoption_ok=band, control_ok=band
            ),
        ),
        "rescore_auc_including_own_work": guarded(
            secondary_ok,
            secondary_why,
            lambda: endpoint(
                [r for r in rows if r["walked_usable"]], scores, rescore_auc, 0.5, test=False
            ),
        ),
        "benchmark_rescore_auc": guarded(
            bench_ok,
            "more than 10 percent of the benchmark cohort's items are unscored",
            lambda: endpoint(
                [r for r in rows if r["cohort"] == "benchmark" and not r["reverse_page"]],
                scores,
                rescore_auc,
                0.5,
                test=False,
            ),
        ),
        "reach_primary": reach(primary, pools),
    }

    def near() -> dict[str, Any]:
        units, _ = matched_units(primary, scores, rescore_auc)
        return bootstrap_units([u for u in units if u["radius"] <= 1])

    result["descriptive"]["rescore_auc_radius_at_most_1"] = guarded(
        secondary_ok, secondary_why, near
    )
    result["unscored_fraction"] = {
        c: round(unscored_fraction(scores, c), 4) for c in ("walked", "benchmark")
    }
    result["excluded_repositories"] = excluded
    result["scores_sha256"] = {k: file_sha256(SCORES / f"{k}.json") for k in keys}
    result["code_commit"] = code_commit()  # section 13: the deviations this analysis ran under
    result["analyzed_at"] = now()
    test = p.get("test", {})
    result["verdict"] = (
        "refused"
        if "_refused" in p or "_refused" in test
        else "pass"
        if test.get("passes")
        else "below"
        if test.get("below")
        else "not demonstrated"
    )
    return result


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def stop_shares() -> dict[str, float]:
    """Section 6's two stops, from which scores exist in the score files. No value is read."""
    rows = load_cohort()
    excluded = excluded_repositories()
    keys = sorted({r["key"] for r in rows if r["key"] not in excluded})
    scores = {k: read_json(SCORES / f"{k}.json") for k in keys if (SCORES / f"{k}.json").is_file()}
    primary = [r for r in rows if r["primary"]]
    _, dropped = matched_units(primary, scores, lambda adopted, controls: 0.0)
    return {
        "walked items unscored": unscored_fraction(scores, "walked"),
        "primary adoptions lost": adoption_loss(primary, dropped),
    }


def status() -> int:
    rows = load_cohort() if COHORT.is_file() else []
    keys = sorted({r["key"] for r in rows})
    have_pools = [k for k in keys if (POOLS / f"{k}.json").is_file()]
    print(f"cohort: {len(rows)} adoptions in {len(keys)} repositories")
    print(f"pools:  {len(have_pools)}/{len(keys)}; excluded: {len(excluded_repositories())}")
    for k in keys:
        partial = PARTIAL / f"{k}.json"
        if partial.is_file():
            items = read_json(partial)["items"]
            bad = sum(1 for i in items if i.get("g") is None or i.get("e") is None)
            print(f"  {k}: {len(items)} items, {bad} without both scores")
    if rows and SCORES.is_dir():
        limits = {"walked items unscored": UNSCORED_STOP, "primary adoptions lost": ADOPTION_STOP}
        for name, share in stop_shares().items():
            fires = "fires" if share > limits[name] else "does not fire"
            print(f"{name}: {share:.4f}, so its stop {fires} (above {limits[name]:.2f})")
    print(f"registration binding: {registration_is_binding()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cohort")
    sub.add_parser("ownwork")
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
    if args.cmd == "ownwork":
        return run_ownwork()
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
