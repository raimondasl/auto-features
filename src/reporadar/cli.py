"""Click CLI entry points for RepoRadar."""

from __future__ import annotations

import contextlib
import getpass
import io
import json
import os
import sys
import webbrowser
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import click

from reporadar import credentials
from reporadar.collector import (
    CollectionError,
    build_queries,
    collect_papers,
)
from reporadar.config import (
    DEFAULT_CONFIG_NAME,
    LLM_PROVIDERS,
    OPENAI_GATE_EFFORT,
    OPENAI_GATE_MODEL,
    ArxivConfig,
    HydeConfig,
    RankingConfig,
    RepoRadarConfig,
    default_config_yaml,
    load_config,
    measured_config_yaml,
    openai_model_is_gone,
    validate_config,
)
from reporadar.digest import gate_options, write_digest
from reporadar.output import error, info, muted, setup_verbose_logging, success, warn
from reporadar.paper_id import dedup_id
from reporadar.pipeline import run_pipeline
from reporadar.profiler import RepoProfile, cited_arxiv_ids_of, profile_repo
from reporadar.ranker import format_score_explanation, score_distribution
from reporadar.store import PaperStore, StoreError

# Foundational/seed discovery: reach back over all of arXiv, relevance-first, with
# recency weight dropped — surfaces seminal work instead of only the recent fetch
# window (the baseline's edge on the Tier B benchmark). ~100 years ≈ no cutoff.
_FOUNDATIONAL_LOOKBACK = 36500

# The only ranking weights feedback.compute_adjusted_weights learns; every other
# RankingConfig field is passed through untouched (see stage 7 in `update`).
_LEARNED_WEIGHTS = ("w_keyword", "w_category", "w_recency", "w_embedding", "w_citations")

# How many baselines `rr eval --history` lists before it says there are more.
_HISTORY_LIMIT = 10


# Re-exported under its old private name so the many call sites below read unchanged.
# The definition moved to `collector` after the eval harness was found merging on raw ids
# while this module version-stripped — see `collector.dedup_id`.
_dedup_id = dedup_id


def _apply_foundational(
    arxiv_cfg: ArxivConfig, ranking_cfg: RankingConfig
) -> tuple[ArxivConfig, RankingConfig]:
    """Return (arxiv, ranking) configs adjusted for foundational discovery."""
    return (
        replace(arxiv_cfg, sort_by="relevance", lookback_days=_FOUNDATIONAL_LOOKBACK),
        replace(ranking_cfg, w_recency=0.0),
    )


def _say_no_top_picks(cfg: RepoRadarConfig, scores: list[dict[str, Any]], so: str) -> None:
    """Explain a run without Top Picks. *so* is what follows from it, such as "nothing to open"."""
    if cfg.triage.enabled and all(s["llm_score"] is None for s in scores):
        # Not a verdict on the papers: a broken key must not read as "nothing good".
        warn("The actionability gate scored no papers in this run, so it has no Top Picks.")
    else:
        info(f"No Top Picks in this run, so there is {so}.")


def _profile_for_digest(cfg: RepoRadarConfig, repo_path: Path) -> RepoProfile:
    """What rendering a stored run needs to know about the repository.

    The papers it already cites are muted whatever the provider, and a file scan finds them.
    Only an LLM provider's prompts need the rest, so only then is the full profile built. It
    takes about four times as long as the scan (8 s against 2 s on 8 MB of docs), and a
    malformed manifest stops it.
    """
    if cfg.suggestions.provider in LLM_PROVIDERS:
        return profile_repo(repo_path, profiler_cfg=cfg.profiler)
    cited = cited_arxiv_ids_of(repo_path)
    return RepoProfile(keywords=[], anchors=[], domains=[], cited_arxiv_ids=cited)


class ClickReporter:
    """The pipeline's progress, rendered for a terminal.

    `rr update`'s output is unchanged by the extraction because this forwards to the same
    `output` helpers the inline orchestrator called directly.
    """

    def info(self, message: str) -> None:
        info(message)

    def warn(self, message: str) -> None:
        warn(message)


@dataclass
class JsonReporter:
    """The same progress, additionally as JSON Lines on stderr, for a parent process.

    RepoRadar's MCP server delegates collection to a `uvx` environment when the repository
    asks for dense discovery and the server's own environment cannot provide it (see
    `reporadar.delegate`). A tool call that goes silent for the minutes that takes is a tool
    call some clients cancel, so the child's progress has to reach the parent as it happens
    rather than as a transcript at the end.

    Wraps rather than replaces: stdout keeps rendering exactly as it always did, so
    `rr update --progress-json` in a terminal is `rr update` plus a machine-readable copy.
    stderr is the channel because stdout already carries the table and the counts, and
    because a stream nobody parses is free to stay human.

    `warn` stays a distinct event for the same reason `McpReporter` keeps it apart: a stage
    that was configured and could not run changes what a thin digest MEANS, and that
    distinction cannot survive being flattened into a list of status lines.
    """

    inner: Any

    def info(self, message: str) -> None:
        self.inner.info(message)
        self.emit("info", message=message.strip())

    def warn(self, message: str) -> None:
        self.inner.warn(message)
        self.emit("warn", message=message.strip())

    def emit(self, event: str, **fields: Any) -> None:
        # click.echo flushes, which is what makes this a live stream rather than a dump at
        # exit. Never raises into the pipeline: losing a progress line costs a progress
        # line, and the run it is narrating has real work behind it.
        with contextlib.suppress(Exception):
            click.echo(json.dumps({"event": event, **fields}), err=True)


@contextlib.contextmanager
def _open_store(db_path: Path) -> Iterator[PaperStore]:
    """Open a PaperStore, catching StoreError with a user-friendly message."""
    try:
        store = PaperStore(db_path)
    except StoreError as exc:
        error(str(exc))
        raise SystemExit(1) from exc
    try:
        yield store
    finally:
        store.close()


def _load_and_validate(
    config_path: str | Path | None, warnings_to_stderr: bool = False
) -> RepoRadarConfig:
    """Load config and print any validation warnings.

    *warnings_to_stderr* is for commands whose stdout is machine-readable: a validation
    warning printed above a JSON document makes that document unparseable, so callers
    emitting JSON route the prose to stderr where it is still seen but not swallowed.
    """
    try:
        cfg = load_config(config_path)
    except FileNotFoundError as exc:
        # A traceback here is not a stack trace anybody needs; it is the first thing a new
        # user sees, and under the Copilot plugin it is what an MCP server prints while
        # failing to start — where the client reports "server exited" and the actual cause
        # never reaches the person who could fix it in one command.
        error(f"{exc}")
        error("Run `rr init` here first (or `rr init --measured`), then `rr doctor`.")
        raise SystemExit(1) from None
    for warning in validate_config(cfg):
        if warnings_to_stderr:
            click.echo(click.style(warning, fg="yellow"), err=True)
        else:
            warn(warning)
    return cfg


@click.group()
# The DISTRIBUTION name, which is not the import name -- keep it in step with
# `name` in pyproject.toml. Click >=8.4.2 happens to recover from a wrong value here by
# falling back to the import package, but our floor is click>=8.0, where it raises.
@click.version_option(package_name="reporadar-papers")
def cli() -> None:
    """RepoRadar: research papers your repo should act on, not just ones about its topic."""
    # Windows gives redirected output the legacy code page. A title with a Greek letter, or the
    # minus sign in a help text, then ended the command with a traceback.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")


@cli.command()
@click.option(
    "--path",
    default=".",
    type=click.Path(exists=True, file_okay=False),
    help="Repo directory to initialize in.",
)
@click.option(
    "--measured",
    is_flag=True,
    help=(
        "Write the configuration the published numbers were measured under, with its "
        "rescore stage off because that stage's model is retired (mean net@2 +4.20 on the "
        "25-repository benchmark, +5.72 with it). Needs an Anthropic or an OpenAI key and "
        "`rr sync-index` (~1.1 GB); ~$0.05 per repo per run, measured."
    ),
)
def init(path: str, measured: bool) -> None:
    """Initialize RepoRadar in a repository.

    Creates .reporadar.yml and the .reporadar/ storage directory.

    The default config runs no LLM stage and is measurably weak — the benchmark scores it
    at mean net@2 −8.12, worse than showing nothing, because the metric charges 2 for each
    unactionable paper shown. `--measured` writes a configuration that scores +4.20 instead.
    It is not the default only because each of its stages needs a credential or a download
    that a first run cannot assume.
    """
    repo = Path(path).resolve()
    config_file = repo / DEFAULT_CONFIG_NAME
    storage_dir = repo / ".reporadar"

    already_there = config_file.exists()
    if already_there:
        warn(f"Config already exists: {config_file}")
    else:
        body = measured_config_yaml() if measured else default_config_yaml()
        config_file.write_text(body, encoding="utf-8")
        success(f"Created {config_file}")

    if storage_dir.exists():
        warn(f"Storage directory already exists: {storage_dir}")
    else:
        storage_dir.mkdir(parents=True)
        success(f"Created {storage_dir}/")

    success("RepoRadar initialized. Edit .reporadar.yml to customize.")

    if already_there:
        # What follows describes the file this command writes, and it did not write one.
        info("It was left as it is. `rr doctor` checks it.")
        if measured:
            info("To switch to the measured configuration, move it aside and run this again.")
    elif measured:
        info("")
        info("This is the measured configuration with its rescore stage off, because OpenAI")
        info("shuts that stage's model down on 2027-01-14. Before the first run:")
        info("  1. set ANTHROPIC_API_KEY. The gate runs on claude-haiku-4-5, as it did for")
        info("     every published number. With only an OpenAI key, set")
        info("     `suggestions.provider: openai`: the gate then runs on gpt-5.6-luna. It")
        info("     lets more papers through than Haiku does (NR-63).")
        info('  2. uv pip install "reporadar-papers[hyde]" && rr sync-index   # one time, ~1.1 GB')
        info("     This also supplies `embeddings`, which `ranking.w_embedding: 1.5`")
        info("     needs. Without it that weight is inert and you get the configuration")
        info("     measured ~1 net@2 per repository lower - a quiet loss, not an error.")
        info("  3. set `arxiv.categories` to YOUR fields - the cs.LG/cs.CL default is a")
        info("     guess that fits an ML repository and no other.")
        info("")
        info("  Then `rr doctor` — it checks all three and names what each one costs.")
        info("  Every gap above fails silently at run time; that is what doctor is for.")
        info("Cost: roughly $0.05 per repository per run, measured.")
    else:
        # Said here rather than only in the file, because the number is large enough that
        # a user who never opens the config should still hear it once.
        info("")
        warn("This default configuration ranks by keyword overlap and runs no LLM stage.")
        warn("On this project's own benchmark it scores mean net@2 -8.12 against +4.20 for")
        warn("`rr init --measured`, and is net-negative on 19 of 25 repositories. It finds")
        warn("papers; what it lacks is the stage that declines to show them. The difference")
        warn("is a credential and a ~1.1 GB index, not an opinion:")
        info("    see README, 'The measured configuration'. To switch, move .reporadar.yml")
        info("    aside and run `rr init --measured`.")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def profile(config_path: str | None, verbose: bool) -> None:
    """Print the inferred topic profile for this repository."""
    if verbose:
        setup_verbose_logging()

    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()

    info(f"Profiling repo: {repo_path}\n")

    result = profile_repo(repo_path, profiler_cfg=cfg.profiler)

    # Keywords
    info("Keywords (TF-IDF):")
    if result.keywords:
        for term, weight in result.keywords:
            bar = "#" * int(weight * 40)
            info(f"  {weight:.4f}  {bar:20s}  {term}")
    else:
        muted("  (none found)")

    # Anchors
    info(f"\nAnchors (packages): {', '.join(result.anchors) if result.anchors else '(none)'}")

    # Domains
    info(f"Inferred domains:   {', '.join(result.domains) if result.domains else '(none)'}")

    # Source signals (only shown when source scanning is active)
    if result.source_signals:
        info(f"Source signals:     {', '.join(result.source_signals)}")

    # Paper sources this repo's literature suggests but the config doesn't enable.
    # Advisory only — enabling a source has real costs, so it stays the user's call.
    from reporadar.sources.suggest import format_suggestion, suggest_sources

    suggestions = suggest_sources(result, cfg.sources)
    if suggestions:
        info("")
        for suggestion in suggestions:
            warn(format_suggestion(suggestion))


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option("--explain", is_flag=True, help="Show detailed score breakdown for top papers.")
@click.option(
    "--foundational",
    is_flag=True,
    help="Force all-time, relevance-first discovery with the recency weight dropped. This is "
    "now the DEFAULT; the flag remains so a config that narrows the window can be overridden "
    "for one run without editing it.",
)
@click.option(
    "--rebuild-embeddings",
    is_flag=True,
    help="Clear and recompute the cached paper embeddings for this run's model.",
)
@click.option(
    "--progress-json",
    is_flag=True,
    help="Also stream progress, warnings and the closing counts to stderr as JSON Lines. "
    "For a parent process driving this run — RepoRadar's MCP server uses it to forward a "
    "delegated collection's progress to its client. stdout is unchanged.",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def update(
    config_path: str | None,
    explain: bool,
    foundational: bool,
    rebuild_embeddings: bool,
    progress_json: bool,
    verbose: bool,
) -> None:
    """Fetch new papers from arXiv and store them.

    Profiles the repo, builds queries, fetches papers, and stores
    them in the local SQLite database.

    The pipeline itself lives in `pipeline.run_pipeline`, shared with `rr watch`. What
    stays here is presentation: the flags, the top-5 table, `--explain`, and the closing
    counts. Before 2026-08-16 the orchestration was inline and `rr watch` had its own,
    shorter copy -- which is how the unattended path came to run an ungated digest while
    the config said the gate was on.
    """
    if verbose:
        setup_verbose_logging()

    cfg = _load_and_validate(config_path)
    if foundational:
        cfg.arxiv, cfg.ranking = _apply_foundational(cfg.arxiv, cfg.ranking)
        info("Foundational mode: all-time relevance discovery (recency weight dropped).")
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    # Ensure storage dir exists
    db_path.parent.mkdir(parents=True, exist_ok=True)

    reporter: Any = JsonReporter(inner=ClickReporter()) if progress_json else ClickReporter()

    try:
        result = run_pipeline(
            cfg,
            repo_path=repo_path,
            db_path=db_path,
            report=reporter,
            verbose=verbose,
            rebuild_embeddings=rebuild_embeddings,
        )
    except CollectionError as exc:
        error(f"Failed to fetch papers: {exc}")
        error("Check your network connection and try again.")
        raise SystemExit(1) from exc
    except StoreError as exc:
        raise SystemExit(1) from exc

    if progress_json:
        # Before the early return below, so a run that stopped reports the same record a
        # run that finished does. A parent that got progress and then nothing cannot tell a
        # deliberate stop ("no new papers") from a crash, and those need opposite responses.
        reporter.emit(
            "result",
            run_id=result.run_id,
            stopped=result.stopped,
            queries=len(result.queries),
            papers=len(result.papers),
            scored=len(result.scores),
        )

    if result.stopped is not None:
        # The pipeline has already said why -- "no queries" and "no papers" get different
        # messages, and it is the side that knows which applies.
        return

    scores, papers = result.scores, result.papers

    # Distribution stats
    dist = score_distribution(scores)
    info(
        f"  Score stats: mean={dist['mean']:.2f}, median={dist['median']:.2f}, "
        f"min={dist['min']:.2f}, max={dist['max']:.2f}, count={dist['count']}"
    )

    top = scores[:5]
    if top:
        # This list is the ranking, which the gate does not change: it can name a paper the
        # gate has just rejected.
        info("\nHighest-ranked, before the gate:" if cfg.triage.enabled else "\nTop papers:")
        for i, s in enumerate(top, 1):
            # Find paper title from the collected papers
            title = next(
                (p["title"] for p in papers if p["arxiv_id"] == s["arxiv_id"]),
                s["arxiv_id"],
            )
            info(f"  {i}. [{s['score_total']:.2f}] {title}")

    if explain and top:
        info("\nScore explanations:")
        for s in top:
            # result.ranking_cfg, not cfg.ranking: with feedback tuning on, the weights
            # that produced these scores are the adjusted ones, so explaining
            # them with the file's weights printed contributions that didn't
            # sum to the printed total.
            info(format_score_explanation(s, result.ranking_cfg))

    success(
        f"\nDone! Run #{result.run_id}: {result.new_count} new, {result.seen_count} already seen."
    )


def _parse_since(since: str) -> int:
    """Parse a human-friendly duration like '7d' or '14d' into days."""
    since = since.strip().lower()
    if since.endswith("d"):
        try:
            return int(since[:-1])
        except ValueError:
            pass
    raise click.BadParameter(f"Invalid duration: {since!r}. Use format like '7d' or '14d'.")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option(
    "--since",
    default=None,
    help="Only include papers published in the last N days (e.g. 7d, 14d). "
    "Default: include all scored papers in the run.",
)
@click.option(
    "--run-id",
    default=None,
    type=int,
    help="Use scores from a specific run ID (default: latest run).",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    default=None,
    help="Output file path (default: from config digest_path).",
)
@click.option(
    "--format",
    "fmt",
    default="md",
    type=click.Choice(["md", "html", "json", "csv", "rss"], case_sensitive=False),
    help="Output format: md (default), html, json, csv, or rss.",
)
@click.option("--diff", is_flag=True, help="Mark papers as [NEW] vs. carried over.")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def digest(
    config_path: str | None,
    since: str | None,
    run_id: int | None,
    output_path: str | None,
    fmt: str,
    diff: bool,
    verbose: bool,
) -> None:
    """Generate a Markdown digest of scored papers.

    By default uses the latest run's scores and writes to the
    path configured in .reporadar.yml.
    """
    if verbose:
        setup_verbose_logging()

    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    with _open_store(db_path) as store:
        if run_id is None:
            last_run = store.get_last_run()
            if last_run is None:
                error("No runs found. Run `rr update` first.")
                raise SystemExit(1)
            run_id = last_run["run_id"]

        dest = output_path or cfg.output.digest_path

        if cfg.suggestions.provider in LLM_PROVIDERS:
            info(f"Using LLM suggestions provider: {cfg.suggestions.provider}")

        since_days = _parse_since(since) if since else None
        out, summary = write_digest(
            store,
            run_id,
            dest,
            top_n=cfg.output.top_n,
            fmt=fmt,
            diff=diff,
            since_days=since_days,
            suggestions_config=cfg.suggestions,
            profile=_profile_for_digest(cfg, repo_path),
            **gate_options(cfg, store.get_scores_for_run(run_id)),
        )

    success(f"Digest written to {out}")

    # Fire on_digest hook if configured
    if summary and cfg.hooks.on_digest:
        from reporadar.notify import run_shell_hook

        info("Running on_digest hook...")
        if run_shell_hook(cfg.hooks.on_digest, summary):
            success("Hook completed.")
        else:
            warn("Hook failed.")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option(
    "--archive-dir",
    "archive_dir",
    default="digests",
    help="Directory for the published digest archive (default: digests).",
)
@click.option(
    "--run-id",
    default=None,
    type=int,
    help="Archive a specific run ID (default: latest run).",
)
@click.option(
    "--date",
    "date_str",
    default=None,
    help="Date label for this edition, YYYY-MM-DD (default: today, UTC).",
)
@click.option(
    "--since",
    default=None,
    help="Only include papers published in the last N days (e.g. 7d).",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def archive(
    config_path: str | None,
    archive_dir: str,
    run_id: int | None,
    date_str: str | None,
    since: str | None,
    verbose: bool,
) -> None:
    """Publish the latest digest into a dated HTML archive (for GitHub Pages).

    Writes ``<archive-dir>/<date>.html`` and regenerates ``index.html`` listing
    every archived edition. Re-running on the same date replaces that edition.
    """
    if verbose:
        setup_verbose_logging()

    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    from reporadar.archive import archive_digest

    with _open_store(db_path) as store:
        if run_id is None:
            last_run = store.get_last_run()
            if last_run is None:
                error("No runs found. Run `rr update` first.")
                raise SystemExit(1)
            run_id = last_run["run_id"]

        since_days = _parse_since(since) if since else None
        entry_path, index_path = archive_digest(
            store,
            run_id,
            archive_dir,
            date_str=date_str,
            top_n=cfg.output.top_n,
            suggestions_config=cfg.suggestions,
            profile=_profile_for_digest(cfg, repo_path),
            since_days=since_days,
            **gate_options(cfg, store.get_scores_for_run(run_id)),
        )

    success(f"Archived digest -> {entry_path}")
    info(f"Index: {index_path}")


@cli.command()
@click.argument("query")
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option(
    "-n",
    "--limit",
    default=20,
    type=click.IntRange(min=1),
    help="Max results to show (default: 20).",
)
@click.option(
    "--since",
    default=None,
    help="Only search papers published in the last N days (e.g. 7d).",
)
@click.option(
    "--semantic",
    is_flag=True,
    help="Rank by embedding similarity instead of BM25 (needs the 'embeddings' extra).",
)
@click.option(
    "--hybrid",
    is_flag=True,
    help="Fuse semantic + BM25 rankings via RRF (implies --semantic).",
)
@click.option(
    "--format",
    "fmt",
    default="text",
    type=click.Choice(["text", "json"], case_sensitive=False),
    help="Output format: text (default) or json.",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def search(
    query: str,
    config_path: str | None,
    limit: int,
    since: str | None,
    semantic: bool,
    hybrid: bool,
    fmt: str,
    verbose: bool,
) -> None:
    """Search every stored paper by free-text QUERY (over the whole local corpus).

    The store accumulates every paper `rr update` has ever fetched. Default search
    is offline BM25; `--semantic` ranks by embedding similarity and `--hybrid`
    fuses both (both need the `embeddings` extra and encode uncached papers once).
    """
    if verbose:
        setup_verbose_logging()

    cfg = _load_and_validate(config_path, warnings_to_stderr=fmt == "json")
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    use_semantic = semantic or hybrid
    if use_semantic:
        from reporadar.embeddings import EMBEDDINGS_AVAILABLE

        if not EMBEDDINGS_AVAILABLE:
            error(
                "Semantic search needs the embeddings extra: "
                "pip install 'reporadar-papers[embeddings]'"
            )
            raise SystemExit(1)

    from reporadar.digest import filter_since

    since_days = _parse_since(since) if since else None

    with _open_store(db_path) as store:
        papers = filter_since(store.get_all_papers(), since_days)
        if use_semantic:
            from reporadar.embedding_cache import default_model
            from reporadar.semantic import semantic_search

            if store.embedding_count(default_model()) < len(papers):
                info("Encoding uncached papers (first run may be slow)...")
            results = semantic_search(store, query, limit=limit, hybrid=hybrid, papers=papers)
        else:
            from reporadar.search import search_corpus

            results = search_corpus(papers, query, limit=limit)

    if fmt == "json":
        import json

        payload = [
            {
                "arxiv_id": p["arxiv_id"],
                "title": p["title"],
                "search_score": p["search_score"],
                "url": p.get("url"),
                "published": (p.get("published") or "")[:10],
                "authors": p.get("authors", []),
                "categories": p.get("categories", []),
            }
            for p in results
        ]
        click.echo(json.dumps(payload, indent=2, default=str))
        return

    if not results:
        warn(f"No matches for {query!r} across {len(papers)} stored papers.")
        return

    info(f"{len(results)} result(s) for {query!r} (of {len(papers)} stored papers):\n")
    for i, p in enumerate(results, 1):
        published = (p.get("published") or "")[:10]
        click.echo(f"{i:>2}. [{p['search_score']:.3f}] {p['title']}")
        click.echo(f"    {p['arxiv_id']}  {published}  {p.get('url', '')}")
        abstract = (p.get("abstract") or "").strip().replace("\n", " ")
        if abstract:
            snippet = abstract[:160] + ("..." if len(abstract) > 160 else "")
            click.echo(f"    {snippet}")
        click.echo("")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option(
    "--channel",
    required=True,
    type=click.Choice(["shell", "slack", "discord", "email"], case_sensitive=False),
    help="Notification channel to use.",
)
@click.option(
    "--run-id",
    default=None,
    type=int,
    help="Which run to report on (default: latest).",
)
def notify(config_path: str | None, channel: str, run_id: int | None) -> None:
    """Send a notification about a digest run."""
    from reporadar.digest import categorize_papers, find_extends_starred
    from reporadar.notify import DigestSummary, dispatch_notification

    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    with _open_store(db_path) as store:
        if run_id is None:
            last_run = store.get_last_run()
            if last_run is None:
                error("No runs found. Run `rr update` first.")
                raise SystemExit(1)
            run_id = last_run["run_id"]
            run: dict[str, Any] | None = last_run
        else:
            run = store.get_last_run()

        scored = store.get_scores_for_run(run_id)
        top_picks, _, _ = categorize_papers(
            scored,
            top_n=cfg.output.top_n,
            # Same exclusion the digest applies, from a file scan rather than a full
            # profile: a notification that counted one more Top Pick than the digest shows
            # is the two-implementations-of-one-rule shape this project keeps paying for.
            cited_ids=cited_arxiv_ids_of(repo_path),
            **gate_options(cfg, scored),
        )

        summary = DigestSummary(
            digest_path=cfg.output.digest_path,
            run_id=run_id,
            papers_new=run["papers_new"] if run else 0,
            papers_seen=run["papers_seen"] if run else 0,
            top_picks_count=len(top_picks),
            total_scored=len(scored),
            fmt="md",
            extends_starred_count=len(find_extends_starred(store, scored)),
        )

    if dispatch_notification(channel, cfg.hooks, summary):
        success(f"Notification sent via {channel}.")
    else:
        error(f"Notification via {channel} failed.")
        raise SystemExit(1)


@cli.command(name="open")
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option(
    "-n",
    "--top",
    "top_n",
    default=5,
    type=click.IntRange(min=1),
    help="Open at most this many papers (default: 5).",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def open_top(config_path: str | None, top_n: int, verbose: bool) -> None:
    """Open the latest digest's best papers in the default browser, and star them.

    With the actionability gate on, only Top Picks are opened.
    """
    if verbose:
        setup_verbose_logging()

    from reporadar.digest import endorsed_papers

    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    with _open_store(db_path) as store:
        last_run = store.get_last_run()
        if last_run is None:
            error("No runs found. Run `rr update` first.")
            raise SystemExit(1)

        scores = store.get_scores_for_run(last_run["run_id"])

        if not scores:
            warn("No scored papers found.")
            return

        # Not the run's raw order. Opening a paper stars it, and a star steers later runs, so
        # this must not reach a paper the digest declined to recommend.
        papers = endorsed_papers(
            scores,
            cfg.output.top_n,
            cited_ids=cited_arxiv_ids_of(repo_path),
            **gate_options(cfg, scores),
        )[:top_n]
        if not papers:
            _say_no_top_picks(cfg, scores, "nothing to open")
            return

        for s in papers:
            url = s["url"]
            info(f"Opening: {s['title']}")
            webbrowser.open(url)
            store.star_paper(s["arxiv_id"])

    success(f"\nOpened {len(papers)} papers in browser.")


def _format_size(size_bytes: int) -> str:
    """Format a byte count as a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}" if unit != "B" else f"{size_bytes} {unit}"
        size_bytes /= 1024  # type: ignore[assignment]
    return f"{size_bytes:.1f} TB"


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
def status(config_path: str | None) -> None:
    """Show the current RepoRadar status."""
    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    info(f"Repo path:    {repo_path}")
    info(f"Categories:   {', '.join(cfg.arxiv.categories)}")
    info(f"DB path:      {db_path}")

    if not db_path.exists():
        warn("No database found. Run `rr update` first.")
        return

    db_size = db_path.stat().st_size
    info(f"DB size:      {_format_size(db_size)}")

    with _open_store(db_path) as store:
        count = store.paper_count()
        info(f"Papers:       {count}")

        last_run = store.get_last_run()
        if last_run is None:
            warn("No runs yet.")
        else:
            info(f"Last run:     #{last_run['run_id']} at {last_run['run_time']}")
            info(f"  New/seen:   {last_run['papers_new']}/{last_run['papers_seen']}")
            info(f"  Queries:    {len(last_run['queries_used'])}")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def queries(config_path: str | None, verbose: bool) -> None:
    """Show the auto-generated queries that would be used by `update`."""
    if verbose:
        setup_verbose_logging()

    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()

    # Same reason as `rr audit`: this command claims to show the queries `update` would
    # run, and omitting profiler_cfg silently makes that untrue whenever scan_source is on.
    repo_profile = profile_repo(repo_path, profiler_cfg=cfg.profiler)
    query_list = build_queries(repo_profile, cfg.queries, cfg.arxiv)

    if not query_list:
        warn("No queries generated. Add seed queries or ensure the repo has a README.")
        return

    # Categorize queries for display
    seed_queries: list[str] = []
    bigram_queries: list[str] = []
    keyword_queries: list[str] = []

    seed_set = set()
    for seed in cfg.queries.seed:
        seed_set.add(f'"{seed}"')

    for q in query_list:
        if any(s in q for s in seed_set):
            seed_queries.append(q)
        elif '" ' in q and 'all:"' in q:
            bigram_queries.append(q)
        else:
            keyword_queries.append(q)

    idx = 1
    if seed_queries:
        info("Seed queries:")
        for q in seed_queries:
            info(f"  {idx}. {q}")
            idx += 1

    if bigram_queries:
        info("Bigram queries:")
        for q in bigram_queries:
            info(f"  {idx}. {q}")
            idx += 1

    if keyword_queries:
        info("Keyword queries:")
        for q in keyword_queries:
            info(f"  {idx}. {q}")
            idx += 1

    info(f"\nTotal: {len(query_list)} queries")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml (default: .reporadar.yml in current dir).",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the audit as JSON.")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def audit(config_path: str | None, as_json: bool, verbose: bool) -> None:
    """Show every network destination and query string this profile would send.

    Nothing here contacts the network: the report is derived from your config and a
    local repo profile, and the query strings come from the same `build_queries` call
    `update` uses, so they are the strings that would genuinely be transmitted.
    """
    if verbose:
        setup_verbose_logging()

    import json

    from reporadar.privacy import REPO_AND_CONTENT, audit_plan

    cfg = _load_and_validate(config_path, warnings_to_stderr=as_json)
    repo_path = Path(cfg.repo_path).resolve()
    # `profiler_cfg` is not optional here. Without it `scan_source` is off regardless of
    # config, so with `profiler.scan_source: true` the audit would report a docs-only
    # query set while `update` transmitted a different one built from source identifiers
    # — the report would omit the very strings a proprietary codebase cares about, while
    # printing "scan_source is on" underneath. Under-reporting is the one failure this
    # command must never have.
    repo_profile = profile_repo(repo_path, profiler_cfg=cfg.profiler)

    query_list = build_queries(repo_profile, cfg.queries, cfg.arxiv)
    # The same build, with redaction switched off — the only honest way to show what
    # the filter removed now that redaction happens inside build_queries itself.
    unredacted = build_queries(repo_profile, replace(cfg.queries, redact=[]), cfg.arxiv)
    plan = audit_plan(cfg, repo_profile, query_list, queries_unredacted=unredacted)

    if as_json:

        def _dest(d: Any) -> dict[str, Any]:
            # `active` is a predicate lambda, not data — drop it rather than let
            # json fall back to str() and emit "<function <lambda> at 0x...>".
            return {
                "module": d.module,
                "service": d.service,
                "endpoint": d.endpoint,
                "sends": d.sends,
                "sensitivity": d.sensitivity,
                "enabled_by": d.enabled_by,
            }

        payload = {
            **{k: v for k, v in plan.items() if k not in ("destinations", "on_demand")},
            "destinations": [_dest(d) for d in plan["destinations"]],
            "on_demand": [_dest(d) for d in plan["on_demand"]],
        }
        click.echo(json.dumps(payload, indent=2))
        return

    info(f"Repo: {repo_path}\n")

    dests = plan["destinations"]
    if dests:
        info(f"Reached by every `rr update` ({len(dests)}):")
        for d in dests:
            info(f"  [{d.sensitivity}] {d.service} - {d.endpoint}")
            muted(f"      sends: {d.sends}")
            muted(f"      enabled by: {d.enabled_by}")
    else:
        info("Reached by every `rr update`: nothing — no network source is enabled.")

    on_demand = plan["on_demand"]
    if on_demand:
        info(f"\nReached only by an explicit command ({len(on_demand)}):")
        for d in on_demand:
            info(f"  [{d.sensitivity}] {d.service} - {d.endpoint}")
            muted(f"      sends: {d.sends}")
            muted(f"      enabled by: {d.enabled_by}")

    info(f"\nQuery strings that would be transmitted ({len(plan['queries'])}):")
    for i, q in enumerate(plan["queries"], 1):
        info(f"  {i}. {q}")

    n_patterns = plan["n_patterns"]
    if not n_patterns:
        info("\nRedaction: not configured (`privacy.redact` is empty).")
    elif plan["redaction_changed_anything"]:
        before, after = len(plan["queries_before_redaction"]), len(plan["queries"])
        success(f"\nRedaction: {n_patterns} pattern(s) active - queries above are filtered.")
        if before != after:
            muted(f"      {before - after} quer(y/ies) dropped entirely by redaction.")
    else:
        warn(
            f"\nRedaction: {n_patterns} pattern(s) configured but nothing matched. "
            "Check the terms: literal unless prefixed with `re:`."
        )

    # The honest part. A redaction list is a filter on literal strings; it does not
    # make the rest of the payload anonymous, and saying so is the point of `audit`.
    info("\nWhat leaves regardless of redaction:")
    kw = plan["keywords"][:8]
    if kw:
        muted(f"  Profile keywords, which encode your domain: {', '.join(kw)}")
    if plan["anchors"]:
        muted(f"  Anchor terms: {', '.join(plan['anchors'][:8])}")
    if plan["scans_source"]:
        muted("  profiler.scan_source is on - keywords are drawn from source, not just docs.")
    # Name the destinations rather than inferring "LLM" from the sensitivity tier: the
    # shell hook is rated at that tier too, and calling it an LLM would be a plain lie
    # in the one section of this report whose whole job is not to overstate.
    worst = [d.service for d in dests + on_demand if d.sensitivity == REPO_AND_CONTENT]
    if worst:
        muted(f"  Full paper abstracts and your profile, to: {', '.join(worst)}")
    muted("  Paper IDs you rate, star or open, wherever a destination takes them.")


@cli.command(name="gh-issues")
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option(
    "--top",
    "top_n",
    default=5,
    type=click.IntRange(min=1),
    help="Open issues for at most this many Top Picks (default: 5).",
)
@click.option(
    "--run-id",
    default=None,
    type=int,
    help="Which run's scores to use (default: latest).",
)
@click.option("--dry-run", is_flag=True, help="Preview issues without creating them.")
@click.option(
    "--labels",
    default="reporadar",
    help="Comma-separated labels to add, created if missing (default: reporadar).",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def gh_issues(
    config_path: str | None,
    top_n: int,
    run_id: int | None,
    dry_run: bool,
    labels: str,
    verbose: bool,
) -> None:
    """Open GitHub issues for new Top Picks, one each, best first.

    Papers that already have an issue are skipped. A run with no new Top Picks opens none.

    Requires the `gh` CLI to be installed and authenticated. Exits non-zero when an issue could
    not be created.
    """
    if verbose:
        setup_verbose_logging()

    from reporadar.digest import categorize_papers
    from reporadar.gh_issues import check_gh_available, create_issues
    from reporadar.suggestions import enrich_papers_with_suggestions

    if not dry_run and not check_gh_available():
        error("GitHub CLI (gh) not found or not authenticated.")
        error("Install it from https://cli.github.com/ and run `gh auth login`.")
        raise SystemExit(1)

    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    label_list = [lbl.strip() for lbl in labels.split(",") if lbl.strip()]

    with _open_store(db_path) as store:
        if run_id is None:
            last_run = store.get_last_run()
            if last_run is None:
                error("No runs found. Run `rr update` first.")
                raise SystemExit(1)
            run_id = last_run["run_id"]

        scores = store.get_scores_for_run(run_id)
        if not scores:
            warn("No scored papers found.")
            return

        # The Top Picks `rr notify` counts. The run's raw order would also bring in papers the
        # gate rejected, withdrawn ones and those the repository already cites.
        top_picks, _, _ = categorize_papers(
            scores,
            top_n=cfg.output.top_n,
            cited_ids=cited_arxiv_ids_of(repo_path),
            **gate_options(cfg, scores),
        )
        if not top_picks:
            _say_no_top_picks(cfg, scores, "no issue to open")
            return

        # Compared without versions: v2 of a paper that has an issue is the same paper.
        exported = {dedup_id(arxiv_id) for arxiv_id in store.get_exported_ids("github_issue")}
        candidates = [p for p in top_picks if dedup_id(p["arxiv_id"]) not in exported][:top_n]

        if not candidates:
            info("All Top Picks have already been exported as issues.")
            return

        # Enrich with suggestions
        enrich_papers_with_suggestions(candidates, config=cfg.suggestions)

        # Get enrichments
        arxiv_ids = [p["arxiv_id"] for p in candidates]
        enrichments = store.get_enrichments(arxiv_ids)

        info(f"{'[DRY RUN] ' if dry_run else ''}Creating issues for {len(candidates)} papers...")

        def record(arxiv_id: str, issue_url: str) -> None:
            store.record_export(arxiv_id, "github_issue", issue_url)
            success(f"  Created: {issue_url}")

        results = create_issues(
            candidates,
            enrichments=enrichments,
            labels=label_list,
            dry_run=dry_run,
            on_created=record,
        )

        for r in results:
            if r["status"] == "dry_run":
                info(f"  [DRY RUN] {r.get('title', r['arxiv_id'])}")
            elif r["status"] == "failed":
                warn(f"  Not created: {r['arxiv_id']}")

    created = sum(1 for r in results if r["status"] == "created")
    if dry_run:
        info(f"\nDry run complete. {len(results)} issues would be created.")
        return
    if created:
        success(f"\nCreated {created} GitHub issues.")
    if created < len(results):
        error(f"{len(results) - created} of {len(results)} issues could not be created.")
        raise SystemExit(1)


@cli.command(name="eval")
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option("-k", "top_k", default=10, type=click.IntRange(min=1), help="Cut-off for @k metrics.")
@click.option(
    "--compare",
    nargs=2,
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Two config files to A/B on identical data, with a bootstrap interval.",
)
@click.option(
    "--baseline",
    is_flag=True,
    help="Record this measurement so a later run (or CI) can detect a regression.",
)
@click.option("--label", default=None, help="Name for the recorded baseline.")
@click.option(
    "--against",
    default=None,
    help="Compare this run to a recorded baseline ('latest' or a snapshot id); "
    "exits 1 on a regression, so CI can gate on it.",
)
@click.option("--history", is_flag=True, help="Show previously recorded baselines and exit.")
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def eval_cmd(
    config_path: str | None,
    top_k: int,
    compare: tuple[str, str] | None,
    baseline: bool,
    label: str | None,
    against: str | None,
    history: bool,
    fmt: str,
) -> None:
    """Score the ranker against the ratings you have already given.

    Treats your 4-5 star ratings (and stars) as relevant and 1-2 as not, then measures
    how well the current ranking config orders them. Use `--compare a.yml b.yml` to
    A/B two configs on identical data before trusting a ranking change.

    These metrics answer "does it order what I judged well", not "does it find
    everything good": your ratings only cover papers an earlier ranking surfaced.
    """
    import json as json_mod

    from reporadar.evaluation import (
        compare_configs,
        compare_to_baseline,
        evaluate,
        format_baseline_check,
        format_comparison,
        format_report,
        load_judgments,
    )

    cfg = _load_and_validate(config_path, warnings_to_stderr=fmt == "json")
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"
    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    with _open_store(db_path) as store:
        if history:
            snapshots = store.get_metric_snapshots(limit=_HISTORY_LIMIT)
            if not snapshots:
                info("No baselines recorded yet. Run `rr eval --baseline` to record one.")
                return
            if fmt == "json":
                click.echo(json_mod.dumps(snapshots, indent=2, default=str))
                return
            # `k` is shown because snapshots taken at different cut-offs are not
            # comparable, and a column of bare nDCG values hides that.
            info(f"{'id':>4}  {'when':<20} {'label':<18} {'k':>3} {'nDCG':>7} {'judged':>7}")
            for snap in snapshots:
                nd = snap["metrics"].get("ndcg@k", 0.0)
                info(
                    f"{snap['snapshot_id']:>4}  {snap['taken_at'][:19]:<20} "
                    f"{(snap['label'] or '-'):<18} {snap['k']:>3} {nd:>7.3f} "
                    f"{snap['n_judged']:>7}"
                )
            if len(snapshots) == _HISTORY_LIMIT:
                info(f"  (showing the most recent {_HISTORY_LIMIT}; older baselines exist)")
            return

        judgments = load_judgments(store)
        if not judgments.labels:
            error("No ratings or stars yet - nothing to evaluate.")
            info("Rate papers with `rr rate <arxiv_id> <1-5>`, then run this again.")
            raise SystemExit(1)

        profile = profile_repo(repo_path, profiler_cfg=cfg.profiler)

        if compare:
            cfg_a, cfg_b = (
                _load_and_validate(path, warnings_to_stderr=fmt == "json") for path in compare
            )
            # Only the `ranking:` block is applied. A user who also changed
            # `queries.exclude` or `arxiv.categories` between the two files would
            # otherwise believe those were compared too, and read the verdict as
            # covering a change that was never made.
            ignored = [
                name
                for name, a, b in (
                    ("queries", cfg_a.queries, cfg_b.queries),
                    ("arxiv.categories", cfg_a.arxiv.categories, cfg_b.arxiv.categories),
                    ("arxiv.lookback_days", cfg_a.arxiv.lookback_days, cfg_b.arxiv.lookback_days),
                )
                if a != b
            ]
            if ignored:
                warn(
                    "  Only the `ranking:` block is compared; these also differ and are "
                    f"NOT reflected below: {', '.join(ignored)}"
                )
            comparison = compare_configs(
                store, judgments, profile, cfg, cfg_a.ranking, cfg_b.ranking, k=top_k
            )
            if fmt == "json":
                click.echo(json_mod.dumps(comparison, indent=2, default=str))
            else:
                info(f"A = {compare[0]}")
                info(f"B = {compare[1]}\n")
                info(format_comparison(comparison, judgments))
            if baseline or against:
                # Say so rather than returning past them: a CI job that passed
                # --against and got exit 0 would read that as "no regression".
                warn("  --baseline/--against do nothing with --compare; nothing recorded.")
            return

        result = evaluate(store, judgments, profile, cfg, k=top_k)
        public = {m: v for m, v in result.items() if not m.startswith("_")}
        if fmt == "json":
            click.echo(json_mod.dumps(public, indent=2, default=str))
        else:
            info(format_report(result, judgments))

        if against:
            snapshots = store.get_metric_snapshots(limit=100)
            if against == "latest":
                snapshot = snapshots[0] if snapshots else None
            else:
                snapshot = next((s for s in snapshots if str(s["snapshot_id"]) == against), None)
            if snapshot is None:
                error(f"No recorded baseline matching {against!r}. Run `rr eval --baseline` first.")
                raise SystemExit(1)
            check = compare_to_baseline(public, snapshot)
            info("")
            info(format_baseline_check(check))
            if check.get("regressed"):
                # Non-zero exit is the whole point: this is what a CI job gates on.
                raise SystemExit(1)

        if baseline:
            snapshot_id = store.save_metric_snapshot(
                public,
                k=top_k,
                n_judged=judgments.n_judged,
                n_relevant=judgments.n_relevant,
                label=label,
                config=asdict(cfg.ranking),
            )
            info("")
            success(f"Recorded baseline #{snapshot_id}" + (f" ({label})" if label else ""))


@cli.command()
@click.argument("arxiv_id")
@click.argument("rating", type=click.IntRange(1, 5))
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
def rate(arxiv_id: str, rating: int, config_path: str | None) -> None:
    """Rate a paper from 1 (not useful) to 5 (very useful).

    These ratings are used to learn your preferences and improve
    future paper recommendations when feedback.enabled is true.
    """
    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    with _open_store(db_path) as store:
        paper = store.find_paper(arxiv_id)
        if paper is None:
            error(f"Paper {arxiv_id!r} not found in database.")
            raise SystemExit(1)

        arxiv_id = paper["arxiv_id"]
        store.save_rating(arxiv_id, rating)
        all_ratings = store.get_all_ratings()

    success(f"Rated {arxiv_id} = {rating}/5")
    info(f"  Paper: {paper['title']}")
    info(f"  Total ratings: {len(all_ratings)}")

    if cfg.feedback.enabled:
        needed = cfg.feedback.min_ratings - len(all_ratings)
        if needed > 0:
            info(f"  {needed} more ratings needed to enable weight adjustment.")
        else:
            info("  Weight adjustment active.")
    else:
        info("  Tip: set feedback.enabled: true in config to use ratings for ranking.")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option(
    "--db",
    "db_override",
    default=None,
    type=click.Path(dir_okay=False),
    help="Serve this store instead of <repo>/.reporadar/papers.db.",
)
def mcp(config_path: str | None, db_override: str | None) -> None:
    """Run RepoRadar as an MCP server (stdio) for coding agents.

    Exposes repo-aware tools — get_repo_profile, get_ranked_papers,
    explain_relevance, rate_paper, search_papers — to Claude Code / Cursor / VS Code
    / Windsurf.
    Requires the optional MCP extra:  uv pip install "reporadar-papers[mcp]"

    ``--db`` points the server at a different store while keeping the profile, the
    ranking config and the already-cited exclusion tied to ``repo_path`` — which is what
    lets one repository be served under two different corpora without either of them
    being destroyed to make room for the other. The eval that needed it is P27's
    narrow-vs-wide pair; the general case is an agent pointed at a snapshot.
    """
    # Deliberately NOT `_load_and_validate`. An unconfigured repository must still get a
    # running server: exiting here wrote the fix to stderr, which no MCP client shows
    # anyone, so the user saw "server failed to start" and never learned the cause.
    # `setup_repo` is a tool now, so the server can initialise the repository it is
    # pointed at, and every other tool reports `not_configured` until it does.
    try:
        cfg = load_config(config_path)
    except FileNotFoundError:
        cfg = None

    # Only a FALLBACK now. The server asks the client for its roots and uses those; this
    # is what it drops back to when a client sends none, which is the case for `rr mcp`
    # driven from a terminal.
    repo_path = Path(cfg.repo_path).resolve() if cfg else Path.cwd()
    # Passed only when the user named one. Otherwise the store is derived per call from the
    # repository the client points at -- deriving it here would pin it to this process's
    # working directory, which is the bug the roots lookup exists to fix.
    db_path = Path(db_override).resolve() if db_override else None

    from reporadar.mcp_server import require_sdk, run_stdio

    # Probe the optional SDK before serving. It is imported lazily inside build_server, so
    # without this an incompatible version -- not merely a missing one -- surfaced here as
    # a bare ImportError and was reported as "MCP support not installed", which was false
    # and hid the SDK's own message naming the fix.
    try:
        require_sdk()
    except ImportError as exc:
        error(f"Cannot start the MCP server: {exc}")
        error('The optional extra is:  uv pip install "reporadar-papers[mcp]"')
        raise SystemExit(1) from None

    try:
        # The config sections are no longer passed in. The server re-reads the file per
        # call, so it answers with the digest's window and gate as they are ON DISK -- and
        # picks up a config `setup_repo` writes mid-session, which a startup snapshot could
        # not. An agent and a human reading the same repository still get the same
        # recommendations from one run, which is what passing them was for.
        run_stdio(repo_path, db_path, config_path=config_path)
    except ImportError as exc:  # pragma: no cover - a lazy import failing mid-serve
        error(f"MCP server stopped on a missing import: {exc}")
        raise SystemExit(1) from None


@cli.command()
@click.argument("arxiv_id")
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option("--run", "run_id", type=int, default=None, help="Explain against this run.")
@click.option("--json", "as_json", is_flag=True, help="Emit the explanation as JSON.")
def why(arxiv_id: str, config_path: str | None, run_id: int | None, as_json: bool) -> None:
    """Explain where one paper stopped in the pipeline, and why.

    Answers "why is my paper not there?" and "why is THIS here?" by walking the seven places
    a paper can be dropped — collection, ranking, the gate's window, the gate's verdict, the
    fine-scale rescore, the digest window, muting — and reporting the first one that claimed
    it, with what would change the outcome.

    Read-only and offline: no API calls, no cost. It re-uses the digest's own
    `digest_window` and `categorize_papers`, so it cannot describe a decision the digest did
    not make.
    """
    import json as json_mod

    from reporadar.digest import cited_ids_from
    from reporadar.explain import explain_paper

    cfg = _load_and_validate(config_path, warnings_to_stderr=as_json)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    with _open_store(db_path) as store:
        run = store.get_run(run_id) if run_id is not None else store.get_last_run()
        if run is None:
            error(f"Run {run_id} not found." if run_id else "No runs found. Run `rr update`.")
            raise SystemExit(1)
        scored = store.get_scores_for_run(run["run_id"])
        known = store.find_paper(arxiv_id) is not None

    # The repository's own citations mute a paper before tiering, so the explanation needs
    # them or it would report a Top Pick the digest actually muted.
    profile = None
    with contextlib.suppress(Exception):
        profile = profile_repo(repo_path, profiler_cfg=cfg.profiler)

    ex = explain_paper(
        arxiv_id,
        scored,
        cfg,
        cited_ids=cited_ids_from(profile),
        run_id=int(run["run_id"]),
        known_to_store=known,
    )

    if as_json:
        click.echo(
            json_mod.dumps(
                {
                    "arxiv_id": ex.arxiv_id,
                    "found": ex.found,
                    "title": ex.title,
                    "run_id": ex.run_id,
                    "stopped_at": ex.stopped_at,
                    "verdict": ex.verdict,
                    "remedy": ex.remedy,
                    "steps": [
                        {"stage": s.name, "outcome": s.outcome, "detail": s.detail}
                        for s in ex.steps
                    ],
                },
                indent=2,
            )
        )
        return

    marks = {"pass": "OK  ", "stop": "STOP", "skip": "--  ", "info": "    "}
    if ex.title:
        info(f"\n  {ex.title}")
        paper = ex.paper or {}
        meta = ", ".join(paper.get("categories") or []) or "no categories"
        published = str(paper.get("published"))[:10]
        muted(f"  {ex.arxiv_id} · {meta} · published {published}")
    else:
        info(f"\n  {ex.arxiv_id}")
    muted(f"  run #{run['run_id']} · {str(run['run_time'])[:19]} · {len(scored)} papers ranked")
    info("")
    for step in ex.steps:
        info(f"  {marks.get(step.outcome, '    ')}  {step.name.upper():10s} {step.detail}")
    info("")
    (success if not ex.stopped_at else warn)(f"  {ex.verdict}")
    if ex.remedy:
        muted(f"  {ex.remedy}")
    muted(
        "\n  Computed with the configuration in force now; the store records scores, "
        "not the settings a past run used."
    )


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option(
    "--limit",
    default=10,
    help="Maximum number of runs to show (default: 10).",
)
def history(config_path: str | None, limit: int) -> None:
    """Show past collection runs."""
    cfg = _load_and_validate(config_path)
    repo_path = Path(cfg.repo_path).resolve()
    db_path = repo_path / ".reporadar" / "papers.db"

    if not db_path.exists():
        error("No database found. Run `rr update` first.")
        raise SystemExit(1)

    with _open_store(db_path) as store:
        runs = store.get_runs(limit=limit)

    if not runs:
        warn("No runs found.")
        return

    info(f"{'Run':>5}  {'Time':25s}  {'New':>4}  {'Seen':>4}  {'Queries':>7}")
    info(f"{'---':>5}  {'----':25s}  {'---':>4}  {'----':>4}  {'-------':>7}")
    for run in runs:
        info(
            f"#{run['run_id']:>4}  {run['run_time'][:25]:25s}"
            f"  {run['papers_new']:>4}  {run['papers_seen']:>4}"
            f"  {len(run['queries_used']):>7}"
        )


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option("--cron", default=None, help='Cron expression to register (e.g. "0 9 * * 1").')
@click.option("--list", "list_flag", is_flag=True, help="Show registered schedules.")
@click.option("--remove", is_flag=True, help="Remove the registered schedule.")
def schedule(config_path: str | None, cron: str | None, list_flag: bool, remove: bool) -> None:
    """Manage scheduled runs of `rr update` and `rr digest` (via crontab or schtasks).

    The runs start in the directory you call this from, so call it in the repository.
    """
    from reporadar.scheduler import add_schedule, list_schedules, remove_schedule

    if not cron and not list_flag and not remove:
        error("Specify --cron EXPR, --list, or --remove.")
        raise SystemExit(1)

    if list_flag:
        tasks = list_schedules()
        if not tasks:
            info("No schedules registered.")
        else:
            for t in tasks:
                info(f"  [{t.platform}] {t.cron_expr}  {t.command}")
        return

    if remove:
        if remove_schedule():
            success("Schedule removed.")
        else:
            warn("No schedule found to remove.")
        return

    # --cron: register schedule
    assert cron is not None
    fields = cron.strip().split()
    if len(fields) != 5:
        error(f"Invalid cron expression: expected 5 fields, got {len(fields)}.")
        raise SystemExit(1)

    _load_and_validate(config_path)
    config_file = str(Path(config_path or DEFAULT_CONFIG_NAME).resolve())
    workdir = str(Path.cwd())

    if add_schedule(cron, config_file, workdir):
        success(f"Schedule registered: {cron}, in {workdir}")
    else:
        error("Failed to register schedule.")
        raise SystemExit(1)


@cli.group()
def workspace() -> None:
    """Manage multi-repo workspaces."""


@workspace.command(name="init")
def workspace_init() -> None:
    """Initialize the workspace directory and database."""
    from reporadar.workspace import ensure_workspace_dir, open_workspace_store

    ws_dir = ensure_workspace_dir()
    store = open_workspace_store()
    store.close()
    success(f"Workspace initialized at {ws_dir}")


@workspace.command(name="add")
@click.argument("name")
@click.option(
    "--path",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Path to the repository.",
)
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml for this repo.",
)
def workspace_add(name: str, path: str, config_path: str | None) -> None:
    """Register a repository in the workspace."""
    from reporadar.workspace import open_workspace_store

    resolved = str(Path(path).resolve())
    store = open_workspace_store()
    try:
        store.add_workspace_repo(name, resolved, config_path)
    finally:
        store.close()
    success(f"Added repo '{name}' at {resolved}")


@workspace.command(name="list")
def workspace_list() -> None:
    """List registered repos in the workspace."""
    from reporadar.workspace import open_workspace_store

    store = open_workspace_store()
    try:
        repos = store.get_workspace_repos()
    finally:
        store.close()

    if not repos:
        info("No repos registered. Use `rr workspace add` to add one.")
        return

    for r in repos:
        cfg_note = f" (config: {r['config_path']})" if r.get("config_path") else ""
        info(f"  {r['repo_id']}: {r['repo_path']}{cfg_note}")


@workspace.command(name="remove")
@click.argument("name")
def workspace_remove(name: str) -> None:
    """Unregister a repository from the workspace."""
    from reporadar.workspace import open_workspace_store

    store = open_workspace_store()
    try:
        if store.remove_workspace_repo(name):
            success(f"Removed repo '{name}'.")
        else:
            warn(f"Repo '{name}' not found.")
    finally:
        store.close()


@workspace.command(name="update")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def workspace_update(verbose: bool) -> None:
    """Collect and score papers across all workspace repos."""
    if verbose:
        setup_verbose_logging()

    from reporadar.workspace import open_workspace_store, score_papers_for_repo

    store = open_workspace_store()
    try:
        repos = store.get_workspace_repos()
        if not repos:
            warn("No repos registered.")
            return

        # Gather all papers from each repo's config
        all_papers: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for repo in repos:
            cfg_path = repo.get("config_path")
            if not cfg_path:
                info(f"  Skipping {repo['repo_id']} (no config)")
                continue

            cfg = _load_and_validate(cfg_path)
            repo_path = Path(repo["repo_path"]).resolve()

            # Same reduced pipeline as `rr watch`, same disclosure. Per member, because
            # workspace members carry their own configs and one may enable stages another
            # does not -- a single warning for the workspace would be right for whichever
            # member happened to be first.
            from reporadar.stages import WORKSPACE, drift_warning

            for line in drift_warning(cfg, WORKSPACE):
                warn(f"[{repo['repo_id']}] {line}")

            info(f"Profiling {repo['repo_id']}...")
            # Each member is profiled under its own `profiler:` block. Dropping it here
            # made `scan_source: true` a no-op, so a workspace run collected against a
            # different query set than `rr update` would for the same repo.
            repo_profile = profile_repo(repo_path, profiler_cfg=cfg.profiler)
            queries = build_queries(repo_profile, cfg.queries, cfg.arxiv)

            if queries:
                try:
                    papers = collect_papers(queries, cfg.arxiv)
                    for p in papers:
                        # Version-insensitive, like every other merge: two workspace
                        # members can be handed the same paper at different versions.
                        if _dedup_id(p["arxiv_id"]) not in seen_ids:
                            all_papers.append(p)
                            seen_ids.add(_dedup_id(p["arxiv_id"]))
                except CollectionError as exc:
                    warn(f"  Collection failed for {repo['repo_id']}: {exc}")

        if not all_papers:
            warn("No papers collected.")
            return

        # Store papers and record run
        new_count, seen_count = store.upsert_papers(all_papers)
        run_id = store.record_run(
            queries_used=[],
            papers_new=new_count,
            papers_seen=seen_count,
        )

        # Score per repo
        for repo in repos:
            cfg_path = repo.get("config_path")
            if not cfg_path:
                continue
            cfg = _load_and_validate(cfg_path)
            info(f"Scoring for {repo['repo_id']}...")
            scores = score_papers_for_repo(repo["repo_id"], repo["repo_path"], all_papers, cfg)
            store.save_repo_scores(repo["repo_id"], run_id, scores)

        success(f"Run #{run_id}: {new_count} new, {seen_count} seen across {len(repos)} repos.")
    finally:
        store.close()


@workspace.command(name="digest")
@click.option("--run-id", default=None, type=int, help="Run ID (default: latest).")
@click.option("-o", "--output", "output_path", default=None, help="Output file path.")
@click.option(
    "--format",
    "fmt",
    default="md",
    type=click.Choice(["md"], case_sensitive=False),
    help="Output format (md).",
)
def workspace_digest(run_id: int | None, output_path: str | None, fmt: str) -> None:
    """Generate a combined workspace digest."""
    from datetime import UTC, datetime

    from jinja2 import Environment, PackageLoader

    from reporadar.workspace import combined_digest_data, open_workspace_store

    store = open_workspace_store()
    try:
        if run_id is None:
            last_run = store.get_last_run()
            if last_run is None:
                error("No runs found. Run `rr workspace update` first.")
                raise SystemExit(1)
            run_id = last_run["run_id"]

        repos = store.get_workspace_repos()
        papers = combined_digest_data(store, run_id)

        env = Environment(
            loader=PackageLoader("reporadar", "templates"),
            keep_trailing_newline=True,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        template = env.get_template("workspace_digest.md.j2")
        content = template.render(
            generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            run_id=run_id,
            total_papers=len(papers),
            total_repos=len(repos),
            papers=papers,
        )

        dest = Path(output_path or "workspace_digest.md")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        success(f"Workspace digest written to {dest}")
    finally:
        store.close()


@cli.command()
@click.option(
    "--provider",
    type=click.Choice(sorted(credentials.PROVIDERS)),
    default="openai",
    show_default=True,
    help="Which vendor's key to store.",
)
@click.option(
    "--status", "show_status", is_flag=True, help="Say what is stored, without printing it."
)
@click.option("--remove", "do_remove", is_flag=True, help="Forget the stored key.")
def auth(provider: str, show_status: bool, do_remove: bool) -> None:
    """Store an API key where an editor-launched MCP server can read it.

    Needed because the plugin's server is spawned by VS Code or Copilot rather than by your
    shell, and does not reliably inherit your environment. The three other places a key
    could go are all closed: `.reporadar.yml` gets committed, the plugin's `.mcp.json` is in
    a public repository, and a value passed through an MCP tool call would land in the
    model's context. So it goes in a file, once, the way `gh auth login` does it.

    An exported OPENAI_API_KEY still works and still wins over the file. This is the
    fallback for the case an environment variable cannot reach.
    """
    if show_status and do_remove:
        error("--status and --remove do different things; pick one.")
        raise SystemExit(2)

    if show_status:
        info(f"Credentials file: {credentials.auth_path()}")
        for name in sorted(credentials.PROVIDERS):
            key = credentials.resolve_api_key(name)
            source = credentials.source_of(name)
            if source == "none":
                warn(f"  {name}: no key found")
            else:
                # The fingerprint, never the key. A status command that echoes the secret
                # undoes the reason for storing it out of sight.
                info(f"  {name}: {credentials.fingerprint(key)} (from {source})")
        return

    if do_remove:
        if credentials.remove(provider):
            success(f"Removed the stored {provider} key.")
        else:
            warn(f"No stored {provider} key to remove.")
        return

    env_var = credentials.PROVIDERS[provider][1]
    info(f"Paste your {provider} API key. It is not echoed, and not stored in shell history.")
    # getpass, never an argument: a key on the command line goes into shell history and is
    # visible in process listings to every other user on the machine.
    key = getpass.getpass(f"{provider} API key: ").strip()
    if not key:
        error("No key entered; nothing was written.")
        raise SystemExit(1)

    path = credentials.store(provider, key)
    success(f"Stored {provider} key {credentials.fingerprint(key)} in {path}")
    info("  Readable only by you. That protects it from other users on this machine —")
    info("  not from anything running as you, which is the honest limit of any such file.")
    if os.environ.get(env_var, "").strip():
        warn(f"  {env_var} is also set, and takes precedence over this file.")


def _doctor_azure(
    cfg: RepoRadarConfig,
    stage: str,
    deployment: str,
    section: str,
    ok: Any,
    gap: Any,
    cost: str,
) -> bool:
    """Keyless Azure OpenAI, checked as far as it can be without calling a model.

    Endpoint, deployment and a token are all checkable here; the data-plane role is not -- only a
    real request reveals a 403 -- so the caller states that prerequisite once rather than claim
    it. Returns whether this stage passed everything checkable.
    """
    from reporadar import azure_auth

    try:
        url = azure_auth.chat_completions_url(cfg.azure_openai.endpoint)
    except azure_auth.AzureAuthError as exc:
        gap(f"{stage}: azure_openai — {exc}", cost)
        return False
    if not deployment.strip():
        gap(
            f"{stage}: azure_openai — {section}.azure_deployment is empty",
            f"{cost} Set it to the deployment name you chose in Azure, not the model name.",
        )
        return False
    try:
        azure_auth.get_token(cfg.azure_openai.tenant)
    except azure_auth.AzureAuthError as exc:
        gap(f"{stage}: azure_openai — no Entra token: {exc}", cost)
        return False
    ok(
        f"{stage}: azure_openai — deployment {deployment!r} at {url.split('/openai/')[0]}, "
        f"token obtained from `az` (no key)"
    )
    return True


@cli.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
def doctor(config_path: str | None) -> None:
    """Check that the configuration you have is the configuration you can actually run.

    Every gap this reports fails SILENTLY today. `hyde.enabled: true` without the index
    produces a run with no dense discovery and no error; `ranking.w_embedding: 1.5` without
    sentence-transformers is an inert weight, measured about 1 net@2 per repository below the
    configuration it is meant to be — `rr init --measured` says so in prose that scrolls past
    once and is never seen again. A configuration that quietly degrades is this project's
    documented recurring failure (void, not null), and it applies to the product as readily as
    to the benchmark.

    Exits non-zero when something is configured but unusable, so a plugin or CI step can gate
    on it rather than reading the output.
    """
    cfg = _load_and_validate(config_path)
    problems: list[str] = []

    def ok(msg: str) -> None:
        success(f"  {msg}")

    def gap(msg: str, cost: str) -> None:
        problems.append(msg)
        warn(f"  {msg}")
        info(f"      {cost}")

    info("Keys")
    azure_ok = False
    gate = cfg.suggestions.provider
    without_gate = (
        "the gate is skipped, and without its verdict no paper is a Top Pick."
        if cfg.triage.enabled
        else "no gate can run; an ungated digest measured mean net@2 -8.12."
    )
    # Resolved through `credentials`, exactly as `llm_client` resolves it. These used to be
    # two spellings of one rule, which is how this command could report a key present while
    # the pipeline found none -- and the report is the half a user believes.
    if gate in credentials.PROVIDERS:
        key = credentials.resolve_api_key(gate, cfg.suggestions)
        source = credentials.source_of(gate, cfg.suggestions)
        if gate == "openai" and openai_model_is_gone(cfg.suggestions.openai_model):
            gap(
                f"gate: {cfg.suggestions.openai_model} — OpenAI has shut this model down",
                f"{without_gate} Set suggestions.openai_model: {OPENAI_GATE_MODEL} and "
                f'suggestions.openai_reasoning_effort: "{OPENAI_GATE_EFFORT}".',
            )
        elif key:
            # Naming the SOURCE, not just presence. "A key is present" is not the useful
            # fact when something misbehaves; "it is coming from the file, not the variable
            # you just exported" is.
            ok(f"gate: {gate} — key present (from {source})")
        else:
            gap(
                f"gate: {gate} — no key",
                # Naming all three sources, concretely. "Export the variable" is not
                # actionable without the variable, and this line is read by someone who has
                # just been told something is wrong and wants to be told what to type.
                f"{without_gate} Set "
                f"suggestions.{credentials.PROVIDERS[gate][0]} in .reporadar.yml, export "
                f"{credentials.PROVIDERS[gate][1]}, or run `rr auth --provider {gate}`.",
            )
    elif gate == "ollama":
        ok("gate: ollama — no key needed (local model)")
    elif gate == "azure_openai":
        azure_ok = _doctor_azure(
            cfg,
            "gate",
            cfg.suggestions.azure_deployment,
            "suggestions",
            ok,
            gap,
            without_gate,
        )
    else:
        gap(
            f"gate: provider is {gate!r}, which runs no LLM",
            f"triage needs 'claude', 'openai', 'azure_openai' or 'ollama'; {without_gate}",
        )
    if gate in LLM_PROVIDERS and not cfg.triage.enabled:
        gap(
            "gate: triage.enabled is false, so the model above judges no paper",
            "an ungated digest measured mean net@2 -8.12. Set triage.enabled: true.",
        )
    finescale = cfg.triage.finescale
    if finescale.enabled and finescale.provider == "azure_openai":
        finescale_ok = _doctor_azure(
            cfg,
            "fine-scale rescore",
            finescale.azure_deployment,
            "triage.finescale",
            ok,
            gap,
            "the rescore is skipped; it reads logprobs, so it needs a deployment returning them.",
        )
        azure_ok = azure_ok or finescale_ok
        # Stated whenever it applies, not only when something is broken: a working stage whose
        # numbers no measurement describes is exactly the kind of quiet difference this command
        # exists to surface.
        info(
            "      note: the rescore's probability map was fitted to gpt-4o-mini on OpenAI, so on "
            "an Azure deployment it runs uncalibrated until re-measured."
        )
    elif finescale.enabled and openai_model_is_gone(finescale.openai_model):
        gap(
            f"fine-scale rescore: {finescale.openai_model} — OpenAI has shut this model down",
            "the stage is skipped on every run. Set triage.finescale.enabled: false.",
        )
    elif finescale.enabled:
        key = credentials.resolve_api_key("openai", finescale)
        finescale_source = credentials.source_of("openai", finescale)
        (
            ok(f"fine-scale rescore: key present (from {finescale_source})")
            if key
            else gap(
                "fine-scale rescore enabled but no OpenAI key",
                "the stage is skipped. It reads logprobs, so no other vendor can substitute. "
                "Export OPENAI_API_KEY or run `rr auth`, or set triage.finescale.enabled: false.",
            )
        )
    if azure_ok:
        info(
            "      Azure: your account also needs 'Cognitive Services OpenAI User' on that "
            "resource. Owner or Contributor alone are refused, and only a real call confirms it."
        )

    info("Dense discovery")
    if cfg.hyde.enabled:
        from reporadar import delegate, hyde

        shards = len(hyde.index_shards(Path(cfg.hyde.index_dir).expanduser()))
        if shards and not delegate.hyde_importable():
            gap(
                'hyde.enabled but the extra is missing — uv pip install "reporadar-papers[hyde]"',
                "worth +1.36 net@2 with the rescore on, and the ONLY channel for 15 of 48 "
                "benchmark targets, including every repository with no arXiv bibliography.",
            )
        elif shards == 0:
            gap(
                "hyde.enabled but no index synced — run `rr sync-index` (~1.1 GB, one time)",
                "worth +1.36 net@2 with the rescore on, and the ONLY channel for 15 of 48 "
                "benchmark targets, including every repository with no arXiv bibliography.",
            )
        else:
            ok(f"HyDE index: {shards} shards")
    else:
        info("  hyde.enabled: false — dense discovery off (worth +1.36 net@2 with the rescore on)")

    info("Embeddings")
    if cfg.ranking.w_embedding > 0:
        from reporadar.embeddings import EMBEDDINGS_AVAILABLE

        (
            ok(f"w_embedding={cfg.ranking.w_embedding} — sentence-transformers present")
            if EMBEDDINGS_AVAILABLE
            else gap(
                f"w_embedding={cfg.ranking.w_embedding} but sentence-transformers is missing",
                "the weight is INERT, not reduced: about 1 net@2 below measured. "
                'uv pip install "reporadar-papers[embeddings]" (or [hyde], which includes it).',
            )
        )
    else:
        info(f"  w_embedding={cfg.ranking.w_embedding} — semantic ranking off")

    info("Fields")
    if list(cfg.arxiv.categories) == ["cs.LG", "cs.CL"]:
        gap(
            "arxiv.categories is still the cs.LG/cs.CL default",
            "that default is a guess that fits an ML repository and no other; on the wrong "
            "field it is the difference between a digest and noise.",
        )
    else:
        ok(f"arxiv.categories: {', '.join(cfg.arxiv.categories)}")

    if problems:
        error(f"\n{len(problems)} gap(s) — this configuration will run, and quietly underperform.")
        raise SystemExit(1)
    success("\nNothing configured that cannot run.")


@cli.command(name="sync-index")
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option("--refresh", is_flag=True, help="Re-fetch shards already on disk.")
@click.option("--verify", is_flag=True, help="Only check the encoder reproduces the index.")
def sync_index(config_path: str | None, refresh: bool, verify: bool) -> None:
    """Download the dense arXiv index that HyDE discovery searches.

    ~432 MB of column-pruned range reads, one time, resumable — an interrupted sync
    re-fetches only the shards it had not finished. `--verify` skips the download and
    checks the thing that actually matters: that vectors computed here reproduce the
    published ones bit-for-bit. If they do not, searching would return confident nonsense
    and nothing downstream could tell.
    """
    from reporadar import hyde

    # No configuration required. The index is USER-GLOBAL -- one sync serves every
    # repository on the machine -- so making it wait for a repo to be initialised put the
    # 1.1 GB download behind an unrelated step and forced people to set up a project they
    # might not have wanted yet, purely to fetch a shared asset.
    try:
        hyde_cfg = load_config(config_path).hyde
    except FileNotFoundError:
        hyde_cfg = HydeConfig()
        info("No .reporadar.yml here — syncing to the default location.")
    index_dir = Path(hyde_cfg.index_dir).expanduser()

    if verify:
        info(f"Loading {hyde_cfg.model} (~670 MB on first use)...")
        try:
            ok, dists = hyde.verify_encoder(hyde.load_encoder(hyde_cfg.model))
        except hyde.HydeError as exc:
            error(str(exc))
            raise SystemExit(1) from exc
        if ok:
            success(f"Encoder reproduces the index exactly (Hamming {dists}).")
            return
        error(f"Encoder does NOT reproduce the index: Hamming {dists}, expected all 0.")
        error(f"HyDE search would return noise. The index model is {hyde.MODEL_NAME}.")
        raise SystemExit(1)

    existing = len(hyde.index_shards(index_dir))
    info(f"Syncing the HyDE index into {index_dir}")
    if existing and not refresh:
        info(f"  {existing} shards already present — fetching only what is missing.")
    try:
        stats = hyde.sync_index(
            index_dir,
            refresh=refresh,
            on_shard=lambda year, rows, nbytes: info(
                f"  {year}: {rows:>7,} vectors  {nbytes / 1e6:6.1f} MB"
            ),
        )
    except hyde.HydeError as exc:
        error(str(exc))
        raise SystemExit(1) from exc

    total = len(hyde.index_shards(index_dir))
    if stats["shards"]:
        success(
            f"Synced {stats['shards']} shards, {stats['rows']:,} vectors, "
            f"{stats['bytes'] / 1e6:.0f} MB. Index now holds {total} shards."
        )
    else:
        success(f"Index already complete: {total} shards.")
    if not hyde_cfg.enabled:
        info("Enable it with `hyde.enabled: true` in your config.")


@cli.command()
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to .reporadar.yml.",
)
@click.option(
    "--interval",
    default="6h",
    help="Update interval (e.g. 6h, 30m, 1d).",
)
@click.option(
    "--no-notify",
    is_flag=True,
    help="Disable desktop notifications.",
)
def watch(config_path: str | None, interval: str, no_notify: bool) -> None:
    """Continuously monitor for new papers.

    Runs update+digest cycles at the specified interval.
    Press Ctrl+C to stop.
    """
    from reporadar.watcher import parse_interval as _parse_interval
    from reporadar.watcher import watch_loop

    try:
        seconds = _parse_interval(interval)
    except ValueError:
        error(f"Invalid interval: {interval!r}. Use format like '6h', '30m', or '1d'.")
        raise SystemExit(1) from None

    cfg = _load_and_validate(config_path)
    cfg_path = config_path or str(Path(cfg.repo_path).resolve() / DEFAULT_CONFIG_NAME)

    # Said before the first cycle, in full. The loop repeats a one-line version every
    # cycle; this is the one a user actually reads, so it is the one that spells out that
    # the numbers in the README do not describe what is about to run.
    from reporadar.stages import WATCH, drift_warning

    for line in drift_warning(cfg, WATCH):
        warn(line)

    info(f"Watching every {interval} (Ctrl+C to stop)...")
    try:
        watch_loop(cfg_path, seconds, notify=not no_notify)
    except KeyboardInterrupt:
        info("\nWatch stopped.")
