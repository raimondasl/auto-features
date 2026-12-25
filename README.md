# RepoRadar

Monitor arXiv for papers relevant to your software repo and produce a ranked Markdown digest with actionable suggestions.

RepoRadar automatically profiles your repository (README, dependencies, docs), queries arXiv for matching papers, scores them by relevance, and generates a digest you can actually use.

## Features

- **Repo profiling** — extracts keywords via TF-IDF from README, docs, and dependency manifests (`requirements.txt`, `pyproject.toml`, `package.json`)
- **arXiv collection** — queries the arXiv API with auto-generated and user-defined seed queries
- **Multi-source** — opt into **Europe PMC** (bioRxiv/medRxiv), **OpenAlex** (journals), Semantic Scholar, **DBLP** (systems/PL/DB) and **IACR ePrint** (cryptography) alongside arXiv via `sources:` — for repos whose literature isn't on arXiv. All are opt-in and off by default. **Two are now measured end to end against a judge.** On six biology repositories Europe PMC supplied **4.8 of the ~9.7 papers shown per case**, at a precision at or above the arXiv papers beside it under two independent judges. On six materials-science repositories OpenAlex supplied **1.83 per case** — real journal literature, *Nature Machine Intelligence*, *Computer Physics Communications*, *npj Computational Materials* — at a precision statistically indistinguishable from them. Two caveats that are measured rather than hedged: a new source **displaces** incumbents rather than adding to them (24–44% of the previous Top Picks), so the net effect on digest quality is unresolved at six cases; and OpenAlex can show you a paper's journal version beside its own arXiv preprint — the two carry different ids, and OpenAlex only sometimes records the link between them, so this is partly fixed and partly not. Semantic Scholar, DBLP and IACR ePrint remain unvalidated, and until 2026-08-12 every one of them was sent malformed queries (`evals/RESULTS.md`, C-9)
- **SQLite storage** — deduplicates papers across runs, tracks collection history
- **Heuristic ranking** — scores papers by keyword overlap, category match, and recency with configurable weights
- **Markdown digest** — three-tier output (Top Picks / Maybe Relevant / Muted) with score breakdowns and arXiv links
- **HTML output** — optional `--format html` renders a real digest page (paper cards, score breakdowns, badges), not raw Markdown
- **GitHub Action + Pages** — a first-party action publishes a dated, ranked digest to GitHub Pages on a schedule; `rr archive` builds the browsable site
- **Local corpus search** — `rr search "<query>"` over every paper ever fetched: offline BM25, or `--semantic`/`--hybrid` embedding search backed by a cached, optionally sqlite-vec-accelerated index (also an MCP tool)
- **Action suggestions** — template-based ideas grounded in paper abstracts (benchmarks, baselines, datasets, modules)
- **Extends work you starred** — flags and boosts new papers that cite a paper you starred or rated highly (`ranking.w_citation_proximity`)
- **Learned recommendations** — your stars/ratings seed the free Semantic Scholar recommender; results are re-ranked locally before they reach the digest (`recommendations.enabled`)
- **SPECTER2 similarity** — citation-trained scientific embeddings (served free by Semantic Scholar, no local model) score how close each paper is to the work you starred/rated (`ranking.w_specter`)
- **Community attention** — optionally rank on Hugging Face Papers upvotes, log-scaled against the run's own maximum (`ranking.w_community`)
- **HyDE dense discovery** — queries built from a repository describe what it *has*; the paper that would improve it describes what it should *adopt*. Across nine benchmark repos, keyword search fetched 2,030 papers and reached **0** of 24 known-good ones. HyDE sidesteps that: an LLM writes the *abstract of the paper it wishes existed*, which is in the literature's register by construction, and that is matched against a local 3.1M-vector index of all arXiv. Measured end to end on the 22-repo benchmark it is worth **+1.36 mean net@2**, and it takes the system to **+4.55 vs the Opus 4.8 baseline's +1.82** — 15 wins to 3, p = 0.0075, the first result here that clears p < 0.05 against the baseline. Once synced, matching is fully offline (`hyde.enabled` + `rr sync-index`, opt-in, ~1.1 GB local)
- **Fine-scale rescore** — the 0-3 actionability gate is near-binary, and its score-2 band ran anywhere from 0% to 100% useful depending on the repo. A second pass rescores that band on a 0-9 scale, reads the *distribution* over the answer token rather than the sampled digit, and admits a paper only above a calibrated P ≥ 2/3. Worth **+1.86 → +3.18 mean net@2** on a live 22-repo development testbed, with every net-negative repo eliminated. Over all 37 benchmark repositories the gain depends on the judge. Under GPT-5.5 the stage does no better than showing the whole band. Under Claude Sonnet 5 it beats showing the band, but withholding the band scores higher still [NR-66]. A registered test on held-out repositories, with no LLM judge in the label, was a null: the stage did not demonstrably score the papers a repository adopted, other than its contributors' own, above their matched controls [NR-72]. The stage runs on gpt-4o-mini, which OpenAI shuts down on 2027-01-14, so `rr init --measured` writes it off. After that date a config that still enables it skips the stage with a warning (`triage.finescale`, opt-in, needs `OPENAI_API_KEY`)
- **Withdrawal detection** — flags papers their own authors withdrew and demotes them out of Top Picks, so you never act on retracted work (on by default)
- **Hacker News attention** — badges papers that were discussed, with points and a link to the thread (`signals.hackernews`)
- **Ranking eval** — `rr eval` scores the ranker against your own ratings, and `--compare a.yml b.yml` A/Bs two configs with a bootstrap interval, so "did that change help?" has an answer
- **Privacy audit** — `rr audit` prints every network destination and the exact query strings your profile would transmit, without sending any of them; `privacy.redact` strips internal codenames from queries and LLM prompts
- **Polite by design** — every arXiv request in the process passes one shared gate at arXiv's stated ceiling of 1 request / 3 s, identifies itself with a RepoRadar User-Agent, and backs off for 30 s (not 2 s) on a 429. One clock, not one per module
- **No API keys required** for the default arXiv pipeline — every core source is free and keyless. That default is also the configuration this project's own benchmark scores at mean net@2 **−8.12**, against **+4.20** for `rr init --measured` and **+5.72** with the retired rescore stage as well, so "keyless" and "good" are not the same setting and we do not present them as one: see [The measured configuration](#the-measured-configuration). Three opt-in features need a key: OpenAlex (`openalex.api_key`, since 2026-02-13 it throttles keyless callers), LLM triage (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or a local Ollama), and the fine-scale rescore (`OPENAI_API_KEY`, because it reads token logprobs and Anthropic does not expose them)

## Installation

Requires Python 3.11+. Dependencies: `click`, `pyyaml`, `scikit-learn`, `jinja2`, `arxiv`.

```bash
uv pip install reporadar-papers
```

The distribution is `reporadar-papers`, the command is `rr`, and the import package is
`reporadar` — PyPI refuses the name `reporadar` itself, and the comment above `name` in
`pyproject.toml` says why. Extras attach to the distribution, so they are
`"reporadar-papers[hyde]"`, `[embeddings]`, `[mcp]` and `[vectors]`.

To work on RepoRadar rather than run it:

```bash
git clone https://github.com/raimondasl/auto-features
cd auto-features
uv pip install -e ".[dev]"
```

## The measured configuration

**Read this before the quick start.** RepoRadar ships two configurations, and the default is
the weak one.

The middle column is what `rr init --measured` writes. The last column is the same configuration
with the fine-scale rescore on. That is how the published numbers were measured, and it stops
working on 2027-01-14.

| | `rr init` (default) | `rr init --measured` | the same, with the rescore |
|---|---|---|---|
| how papers are ordered | keyword overlap | keyword + BM25 fusion, LLM actionability gate | the same, plus the fine-scale rescore |
| where papers come from | arXiv keyword queries | the same, plus HyDE dense discovery over 3.1M arXiv abstracts | as `--measured` |
| **mean net@2 on the 25-repo benchmark** | **−8.12** | **+4.20** | **+5.72** |
| papers shown / of those actionable | 235 / 89 | 264 / 211 | 212 / 189 |
| precision | 0.379 | 0.799 | 0.892 |
| repositories where it scores negative | 19 of 25 | 9 of 25 | 0 of 25 *(this draw; see below)* |
| against Claude Opus 5 with web search, all 37 repositories | — | **+0.30** [−2.03, +2.59] under GPT-5.5, **−7.24** [−11.24, −2.70] under Claude Sonnet 5; not measured under Gemini 3.8 Flash | depends on the judge: **+0.32** [−1.78, +2.51] under GPT-5.5, **−3.41** [−7.00, +0.54] under Claude Sonnet 5, **−2.27** [−6.59, +2.35] under Gemini 3.8 Flash |
| against the superseded Opus 4.8 baseline, 25 repositories | — | — | +1.84; paired +3.88, 95% CI [+2.24, +5.60] (restated, C-25) |
| API keys | none | one: Anthropic (or OpenAI, see below) | Anthropic and OpenAI |
| disk | none | ~1.1 GB (one time) | ~1.1 GB (one time) |
| cost per repo per run | $0 | ~$0.05, measured | ~$0.05, measured |

> **The rescore is off because its model is being retired.** OpenAI shuts down `gpt-4o-mini` on 2027-01-14, together with `gpt-4o`, `gpt-4.1` and `gpt-4.1-mini`. The rescore's probability map and threshold were fitted to `gpt-4o-mini`, so no other model is a drop-in. Without the stage, every paper in the 15-paper digest that the gate scores 2 or 3 is a Top Pick, two to three more per repository. What that costs depends on the judge and on the run. Under GPT-5.5 it is 1.52 net@2 per repository [+0.56, +2.60] in the run above. Four other runs from 15 to 17 August put it between 0.96 and 1.44 on the same 25 repositories. Six later runs put it between 0.04 and 0.68 there, and none of those six shows a measurable cost. Claude Sonnet 5 and Gemini 3.8 Flash score the digest about 3 lower per repository without it. Under Claude Sonnet 5 that leaves this setup clearly behind Claude Opus 5 [NR-66, NR-69, NR-73].
>
> If your config was written by an earlier version, set `triage.finescale.enabled: false`. Otherwise the stage fails and is skipped on every run from that date, with a warning.

> **Restated 2026-08-25 [C-25].** The baseline's +1.56 is understated by **0.28/case**: three cases (`compiler`, `graph`, `storage`) whose cached transcripts were replaced by a restoration note in 2026-08-09 replayed as abstentions, forfeiting seven of the baseline's own picks — all judged actionable. Corrected, the comparator is **+1.84** (58 shown / 54 actionable, precision 0.931) and the paired margin **+3.88**, 95% CI [+2.24, +5.60], 17 w / 2 l / 6 t, sign *p* = 0.0007. RepoRadar's own +5.72 does not move: net@2 reads a system's own returned papers. The figures below are the run files as measured; `uv run python evals/restate_c25.py` prints both columns. See evals/RESULTS.md → **[P13, C-25]**.

> **The current comparison [NR-52, NR-68, NR-69].** Measured with the rescore on. Against Claude Opus 5 with web search over all 37 repositories, the margin depends on the judge, and no interval excludes zero. Under GPT-5.5 it is +0.32 (17 w / 17 l / 3 t), and +11 of its +12 comes from the three negative controls, where RepoRadar shows nothing. Without them it is +0.03 under GPT-5.5 and negative under Claude Sonnet 5 and Gemini 3.8 Flash. The cost difference does not depend on the judge: about $0.05 per repository against about $9.50 for Opus 5 at list prices. The history below is kept as measured.

> **The margin depends on which model you compare against [P26].** Every RepoRadar figure in this block was measured with the rescore on. The Opus 4.8 row above names Claude Opus 4.8 at the v1 prompt and a 12-turn cap. Against two stronger comparators on the same 25 repositories:
>
> | comparator | its net@2 | papers/case | RepoRadar's margin |
> |---|---|---|---|
> | Opus 4.8, v1 prompt, 12 turns — the row above | +1.84 | 2.2 | **+3.88**, CI [+2.24, +5.60], *p* = 0.0007 |
> | Opus 4.8, v2 prompt, 30 turns | +2.16 | 4.2 | +3.56, CI [+1.64, +5.52], *p* = 0.019 |
> | **Claude Opus 5**, v2 prompt, 30 turns | **+4.20** | 9.1 | **+1.52**, CI [−1.04, +4.16], 12 w / **13 l**, *p* = 1.00 |
>
> **The margin survives a harness upgrade and does not survive a model upgrade.** Giving the *same* model the better prompt and the longer budget is worth +0.32 to it; swapping Opus 4.8 for Opus 5 is worth +2.04 — so the published comparator was a fair instantiation of the model it names, not an under-resourced one. Against Opus 5 the mean is still ahead but the case count is not, and over all 37 repositories, in an earlier run than the one above, the case count is even under GPT-5.5: **18 w / 18 l / 1 t**, margin +0.54 [−1.54, +2.70]. All of that +0.54 comes from the five repositories where Opus 5 over-answers. On the other 32 the margin is −0.84 [−2.84, +1.03], 13 w / 18 l / 1 t. Run `uv run python evals/restate_comparator.py` for the full table; see evals/RESULTS.md → **[P26]**.

**"0 of 25" is this draw's value, not a property of the method.** The same configuration has
produced 1 and 2 net-negative repositories on other draws; a run that happens to have none
is a favourable draw, and reporting it as "never scores negative" is a mistake this project
has already made once and corrected (C-7 in [evals/RESULTS.md](https://github.com/raimondasl/auto-features/blob/main/evals/RESULTS.md)). What
replicates is the mean and the paired delta.

**One line in that configuration depends on your install.** `ranking.w_embedding: 1.5` is
worth about +1 net@2 per repository over the 0.0 it carried until 2026-08-16 — but only
with the `embeddings` extra present. Without it the weight is silently inert and you get
the lower-scoring configuration. `uv pip install "reporadar-papers[hyde]"` already supplies
it, so following the setup below is enough; setting the weight without the extra is not.

**The default is not a recommendation; it is what works without credentials.** A digest
ranked by keyword overlap alone scores *worse than emitting nothing*, because `net@2`
charges 2 for every unactionable paper shown and keyword rank does not predict
actionability (§"How this was measured" below, and [evals/RESULTS.md](https://github.com/raimondasl/auto-features/blob/main/evals/RESULTS.md)).
The measured configuration is not the default only because a tool that fails on first run
without an API key is worse than one that under-delivers — not because the difference is
small or a matter of taste.

```bash
rr init --measured
```

That writes a fully commented `.reporadar.yml` in which every value carries the measurement
that justifies it. Then, before the first run:

```bash
export ANTHROPIC_API_KEY=...     # actionability gate + HyDE hypotheses (Claude Haiku)
uv pip install "reporadar-papers[hyde]"   # sentence-transformers + pyarrow
rr sync-index                    # one time: 432 MB index + ~670 MB model weights
```

and **set `arxiv.categories` to your own fields** — the `cs.LG, cs.CL` default is a guess
that fits an ML repository and nothing else, and a wrong category list starves every stage
downstream.

**What each stage costs and buys**

| stage | needs | cost per repo per run | measured worth |
|---|---|---|---|
| actionability gate (`triage`) | `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or local Ollama | ~$0.05 (Haiku over 50 papers, measured $0.050) | most of the gap from −8.12; it is what declines to show a paper |
| fine-scale rescore (`triage.finescale`), off | `OPENAI_API_KEY` | <$0.01 (one call per band paper) | depends on the judge; its model stops on 2027-01-14 (above) |
| HyDE discovery (`hyde`) | `.[hyde]` + `rr sync-index`, ~1.1 GB | <$0.01 (4 Haiku hypotheses/run) | +1.36 mean net@2, measured with the rescore on; keyword search alone reached **0 of 24** targets |
| hybrid fusion (`ranking.hybrid`) | nothing — plain Python | $0 | better nDCG; no measured gain in net@2 [NR-11, NR-35] |
| | | **~$0.05 total**, measured | vs **~$9.50/repo** at list prices for the current agentic baseline, Opus 5; the quality comparison depends on the judge (above) |

The HyDE figure, and the `w_embedding` one above, were measured with the rescore on.

**With an OpenAI key instead.** Set `suggestions.provider: openai` and the gate runs on
gpt-5.6-luna. Every published number used the Haiku gate. In a paired test over 37 repositories
with the rescore on, there was no measurable difference between the two: +0.08 [−0.86, +1.02] under
GPT-5.5. The rescore removed the extra papers the OpenAI gate lets through [NR-63]. With the rescore
off, that gate shows more papers than Haiku does. Under GPT-5.5 the score is 0.78 lower per repository, and the interval
includes zero [−2.09, +0.52]. Under Claude Sonnet 5 the rescore was worth more behind the OpenAI
gate than behind Haiku, 5.97 against 3.22 per repository [NR-66], so its absence costs more there.
If you have both keys, use Anthropic's.

**Degrading honestly.** Each stage can be dropped independently and the ones below it still
work. What you cannot do is enable the gate halfway: `triage.enabled: true` with
`suggestions.provider` left at `template` gates *nothing*. Both fields are required, `rr
update` says so loudly if only one is set, and the measured config sets both.

**How this was measured.** 25 repositories, papers pooled across systems and judged blind
to source by GPT-5.5 under a fixed rubric, `net@2 = #actionable − 2·#non-actionable`. The first
and last columns are runs of the actual configurations, at the same digest width, on the same 25
repositories. For those 25, the middle column is read from the last column's run: the rescore only
holds back papers that were already in the digest and already judged, so leaving it out needs no new
run (`evals/rescore_off.py`) [NR-73]. The Opus 5 row mixes two runs. Its middle cell comes from a
later one, where the margin with the rescore on was +0.19 [−1.89, +2.32] under GPT-5.5 and −3.86
[−7.46, +0.14] under Claude Sonnet 5. The default arm was run on 2026-08-16 specifically to replace an
earlier figure
(−11) that had been measured on *four* repositories in July, one of them a negative
control, and had no business being quoted against a 25-repository number. That row was
wrong when first published here and is corrected now.

Why the gate is worth most of the 12 points: the ungated arm is not bad at *finding* papers — it
surfaces 89 actionable ones — but `net@2` pays `3p − 2` per paper shown, so at precision
0.379 **every paper displayed costs 0.86 on average**, and the keyword tiering has no way
to decline: it filled all 15 slots in 17 of the 25 repositories. With the gate the digest
holds more than twice as many actionable papers (211 against 89) for a similar number shown
(264 against 235). The expensive stage is the one that says no.

Caveats: a single draw of this benchmark carries a ±0.6 spread (measured with the rescore on), so
the 12-point gap is far outside the noise but the individual levels are not precise to the decimal; the two arms
come from different sessions and pool provenances, so this compares levels rather than a
paired delta; with the rescore on, the system shows more papers than the superseded Opus 4.8
baseline at slightly lower precision (0.892 vs 0.931), and without it precision is 0.799; and the default arm was measured without the `embeddings`
extra, which the harness cannot reproduce. All of this is in
[evals/RESULTS.md](https://github.com/raimondasl/auto-features/blob/main/evals/RESULTS.md) and `paper/DRAFT.md` §8.7. The configuration written
by `rr init --measured` is asserted field-by-field against the benchmark's own
configuration by `evals/audit_product_divergence.py`, apart from the rescore switch, so this
recommendation cannot silently drift from the run it cites.

## Quick Start

```bash
# 1. Initialize RepoRadar in your repo
cd /path/to/your/repo
rr init                  # keyword-only; see "The measured configuration" above
# rr init --measured     # +4.20 net@2 against -8.12 (needs an API key + ~1.1 GB)

# 2. (Optional) Edit .reporadar.yml to add seed queries and categories

# 3. See what RepoRadar infers about your repo
rr profile

# 4. Fetch and score papers from arXiv
rr update

# 5. Generate a digest
rr digest

# 6. Open the best papers in your browser
rr open --top 5
```

## CLI Commands

### `rr init [--path DIR] [--measured]`

Creates `.reporadar.yml` config and `.reporadar/` storage directory. Safe to run multiple times — skips files that already exist.

`--measured` writes the configuration the published numbers were measured under, with the fine-scale rescore off because its model is being retired. It scores mean net@2 **+4.20** on the 25-repository benchmark (**+5.72** with the rescore), against **−8.12** for the keyword-only default. It needs an Anthropic or an OpenAI key and `rr sync-index`, and costs about $0.05 per repository per run, measured — see [The measured configuration](#the-measured-configuration). Without the flag, `rr init` prints what the default gives up.

### `rr profile [--config PATH]`

Prints the inferred topic profile: TF-IDF keywords with weights, detected packages (anchors), and inferred domains.

It also flags paper sources that match the repo but aren't in `sources:` — a repo built on `scanpy`/`anndata` gets pointed at bioRxiv, one built on `duckdb`/`rocksdb` at DBLP (`rr update` prints the same hint). Suggestions only: nothing is auto-enabled, since each source has costs worth opting into knowingly, and the hint says what they are.

### `rr update [--config PATH] [--explain] [--foundational] [--rebuild-embeddings] [--progress-json] [-v]`

Runs the full pipeline: profile repo, build queries, fetch papers from arXiv, store in SQLite, score, and display top 5 results. Use `-v` for verbose logging.

`--explain` prints a per-component score breakdown for the top papers, which is the only way to see why a paper ranked where it did.

`--foundational` forces **all-time, relevance-first** discovery with the recency weight dropped. **This is now the default** (`lookback_days: 36500`, `sort_by: relevance`, `w_recency: 0.0`); the flag remains so a config that narrows the window can be overridden for a single run.

`--progress-json` additionally streams progress, warnings and the closing counts to **stderr** as JSON Lines, for a parent process driving the run; stdout is unchanged, so in a terminal it is the ordinary output plus a machine-readable copy. The MCP server uses it to forward a delegated collection's progress to its client.

The default changed because the old one — a 14-day submitted-first window — was never the configuration the benchmark measured. Every headline Tier B number since 2026-07-06 was produced under all-time/relevance, and all 48 benchmark targets are ≥11 months old, so a fortnight's window cannot reach any of them. The cost is that repeat runs mostly show the same papers, because the best matches of all years change little. `rr digest --diff` marks the ones that were not in the previous run. For a strict recency digest, set `lookback_days: 14` and `sort_by: submitted` — that path is supported but has never been benchmarked.

### `rr digest [--config PATH] [--since 7d] [--run-id N] [-o PATH] [--format md|html|json|csv|rss] [--diff]`

Generates a digest from the latest (or specified) run. Options:

- `--since 7d` — time window (e.g. `7d`, `14d`)
- `--run-id N` — use scores from a specific run instead of the latest
- `-o PATH` — custom output file path
- `--format html` — a fully rendered HTML page (paper cards, score breakdowns, badges — not raw Markdown; auto-converts the `.md` extension to `.html`)
- `--format json|csv|rss` — machine-readable output for downstream tooling; the extension is rewritten to `.json` / `.csv` / `.xml` automatically. In the feed, the title of a paper that is not a Top Pick says so: `[Maybe]`, `[Muted]` or `[WITHDRAWN]`
- `--diff` — mark papers `[NEW]` versus carried over from the previous run

### `rr open [--config PATH] [-n N | --top N]`

Opens up to N papers from the latest run's digest in your default browser, best first. Defaults to 5. With the actionability gate on it opens Top Picks only. Opening a paper also stars it, which counts as a weak positive signal.

### `rr rate ARXIV_ID RATING [--config PATH]`

Rates a paper from 1 (not useful) to 5 (very useful). This is the input everything
adaptive is built on: 4–5 seeds the [learned recommender](#configuration) and the
SPECTER2 query, 1–2 suppresses similar results, and both become the labels
[`rr eval`](#rr-eval---config-path--k-10---compare-ayml-byml---baseline---against-latest---history---format-textjson)
scores the ranker against. An explicit rating always outranks the implicit star from
`rr open`.

```bash
rr rate 2501.12948 5
```

### `rr archive [--config PATH] [--archive-dir DIR] [--date YYYY-MM-DD] [--since 7d]`

Publishes the latest run's digest as a rendered HTML page into a dated archive
(`<archive-dir>/<date>.html`, default dir `digests/`) and regenerates `index.html`
listing every edition newest-first. Re-running on the same date replaces that
edition. This is the content GitHub Pages serves for the [GitHub Action](#github-action-scheduled-digests--github-pages).

### `rr search QUERY [--config PATH] [-n LIMIT] [--since 7d] [--semantic] [--hybrid] [--format text|json]`

Free-text search across **every paper RepoRadar has ever fetched** — the store
accumulates into a personal corpus, and this queries all of it offline. The
default is Okapi BM25 (no network, no embeddings). `--semantic` ranks by embedding
similarity and `--hybrid` fuses both via Reciprocal Rank Fusion; both need the
`embeddings` extra and encode + **cache** each paper's vector once (reused across
runs and by `rr update`). Install the optional `vectors` extra to back semantic
KNN with a sqlite-vec index on large corpora — it works without it (numpy fallback).

```bash
rr search "low-rank adaptation quantization"
rr search "efficient attention" --semantic
rr search "retrieval augmented generation" --hybrid -n 5 --format json
```

### `rr notify --channel shell|slack|discord|email [--config PATH] [--run-id N]`

Pushes a one-line summary of a run to a configured channel (`hooks:` in
`.reporadar.yml`: `on_digest` for a shell command, `slack_webhook_url`,
`discord_webhook_url`, `email`):

```
RepoRadar digest #12: 24 new papers, 5 top picks (40 scored) — 2 papers extend work you starred
```

The trailing clause appears only when papers in the run cite something you starred
or rated 4–5, so a citation alert reaches you instead of waiting to be noticed in
the digest. Shell hooks additionally get the whole summary as environment
variables: `RR_DIGEST_PATH`, `RR_RUN_ID`, `RR_PAPERS_NEW`, `RR_PAPERS_SEEN`,
`RR_TOP_PICKS_COUNT`, `RR_TOTAL_SCORED`, `RR_EXTENDS_STARRED_COUNT`, `RR_FORMAT`.

### `rr eval [--config PATH] [-k 10] [--compare A.yml B.yml] [--baseline] [--against latest] [--history] [--format text|json]`

Scores the ranker against the ratings you have already given, so a ranking change is
falsifiable instead of taken on faith:

```
Judged papers: 34 (30 rated, 4 starred-only, 2 neutral 3-star ignored)
Relevant:      18

  precision@10: 1.000
  recall@10:    0.556
  nDCG@10:      1.000
  MRR:          1.000
```

4–5 stars (and stars) count as relevant, 1–2 as not, and 3 is ignored — the same
convention the feedback loop uses to tune weights, so the thing measured and the thing
tuned agree. An explicit rating always beats an implicit star, since `rr open` stars
papers as a side effect.

`--compare` re-scores the identical papers under two configs and bounds the difference,
because with a few dozen labels a small gap is noise:

```bash
rr eval --compare .reporadar.yml experiment.yml
```

```
metric                 A         B     delta
--------------------------------------------
nDCG@10            1.000     0.555    -0.445

ndcg@k difference (B - A): -0.445  90% interval [-0.729, -0.199]
  -> A is better on this data (interval excludes zero).
```

When the interval contains zero it says **NOT SHOWN** rather than inviting a decision
the data cannot support. If the two configs differ only in something the harness cannot
reproduce (`w_embedding` needs the optional embeddings extra; `w_citations` needs counts
fetched at digest time), it says that too — otherwise "cannot tell them apart" would be indistinguishable from a
genuine null result.

**As a CI gate.** `--baseline [--label NAME]` records a measurement together with the
weights that produced it; `--against latest` (or a snapshot id) compares a fresh run to
it and **exits 1 on a regression**:

```bash
rr eval --baseline --label before-change   # once, on a good config
rr eval --against latest                   # in CI, after any ranking change
```

Movement smaller than 0.02 is tolerated, since metrics shift whenever a new rating
lands — an exact-equality gate would fail constantly and get switched off. A baseline
taken at a different `-k` is refused rather than differenced, and a changed judged-set
size is flagged, because part of that movement is new ratings rather than a ranking
change. `--history` lists recorded baselines with the `k` each used.

**What it does and does not measure.** It measures whether the ranker *orders the
papers you judged* well. It cannot measure papers it never showed you, and your
ratings only exist for papers an earlier ranking surfaced — real selection bias that
no offline metric can correct. Treat it as a regression check on changes, not an
absolute quality score. Below ~20 judgments the output says so.

Papers unrated by you are **removed** from the ranking rather than counted as
irrelevant: with tens of labels against thousands of stored papers, counting the
unjudged as bad would drown every metric in papers you never looked at.

The optional components are measurable too. Citation proximity, SPECTER2, HF upvotes,
Hacker News points, withdrawal flags and hybrid RRF are rebuilt from what your own runs
already stored — **entirely offline, no network calls** — so `--compare` can tell you
whether `w_specter` or `w_attention` earns its weight on your corpus. A signal your runs
never fetched stays absent rather than becoming a zero, so the eval measures only the
components you actually populated. `w_embedding` and `w_citations` cannot be reproduced
offline; a comparison that turns on one of those says so rather than reporting a null.

SPECTER2 gets special handling: its query is the centroid of the papers you starred or
rated highly, which are *exactly* the relevant labels — so it is scored leave-one-out,
with each paper excluded from its own query. Without that, every relevant paper's score
is inflated by construction and the harness confidently recommends turning the weight
up even when the vectors are pure noise.

### `rr audit [--config PATH] [--json]`

Prints exactly what would leave this machine, and sends nothing to find out.

```
Reached by every `rr update` (3):
  [repo-derived] arXiv - export.arxiv.org/api/query
      sends: the search queries built from your repo profile (keywords, library names)
      enabled by: always (the core source)
  [repo-derived] DBLP - dblp.org/search/publ/api
      ...

Reached only by an explicit command (1):
  [interests] GitHub - the `gh` CLI, against your configured remote
      sends: paper titles, abstracts and suggestions, as issue bodies in your repo

Query strings that would be transmitted (10):
  1. (all:"learning to rank") AND (cat:cs.LG OR cat:cs.CL)
  ...

Redaction: 2 pattern(s) active - queries above are filtered.

What leaves regardless of redaction:
  Profile keywords, which encode your domain: arxiv, mcp, pytest, sqlite-vec, ...
```

Destinations are grouped by what they receive — `repo+paper text` (LLM prompts, the
most sensitive), `repo-derived` (search terms inferred from your code), `interests`
(arXiv ids of papers you track), `none` — and sorted worst-first. Anything reached only
by an explicit command (`rr gh-issues`, `rr notify`) gets its own section rather than
being omitted for not being part of `rr update`.

If LLM triage is on, the prompt also carries the first `profiler.prose_chars` characters
of your README (300 by default) so the model knows what the project is *for* — the
keyword profile only says what it *contains*. On a proprietary codebase that is a larger
disclosure than a term list, so the audit names it explicitly and
**`profiler.prose_chars: 0` withholds it**. 300 is the measured optimum rather than a
safe-looking number: 2,000 and 6,000 characters both score *worse* on the benchmark, so
the privacy-preserving setting is also the best-performing one.

Two things make the report trustworthy rather than decorative. The query strings come
from the same `build_queries` call `update` uses — profiled the same way, including
`profiler.scan_source` — so there is no second implementation to drift from the first.
And the destination list is **enforced**: a test walks the package for modules that make
outbound calls and fails CI if any is missing from the registry, so adding a source
without documenting it is a build error rather than a quietly stale privacy page. That
detector is static, and the test says so: it knows a list of request shapes and follows
private helpers imported from an already-outbound module (`specter` makes no request of
its own — it borrows one from `citations`). A module reaching the network some third way
would still slip past. It raises the cost of an undeclared destination; it does not make
one impossible.

`--json` emits the same data for scripting (e.g. failing a CI job if an unexpected
destination becomes active).

#### `privacy.redact` — stripping internal codenames

```yaml
privacy:
  redact:
    - projectatlas          # literal, case-insensitive
    - "re:acme-[0-9]{4}"    # regex, only with the `re:` prefix
```

Entries are **literal by default**; a `re:` prefix opts into a regex. This matters more
than it looks: `C++` is a *valid* Python regex — `++` parses as a possessive quantifier
— so treating entries as regexes by default would compile it happily and redact only
the letter `C`, leaving `++` in the query and the user believing otherwise.

Terms are removed at two choke points, both by construction rather than per-call-site:
`build_queries`, which every text-search source draws from, and `llm_client.complete`,
the last step before any prompt leaves the process. Redaction runs on the query *terms*
before they're assembled into arXiv syntax — filtering the finished string would leave
`(all: ) AND (cat:cs.IR)` behind, which is not a redacted search but a broken one. A
term that redacts to nothing is dropped rather than sent empty.

**What it does not do.** Removing a codename stops it reaching a search log. It does
not hide that you work on, say, distributed consensus: TF-IDF keywords still encode
the domain, and no denylist changes that. `rr audit` says so explicitly in its "what
leaves regardless of redaction" section, and warns when your patterns matched nothing
— a user who configures redaction and gets silence would otherwise assume it worked.
The audit view is the honest layer; the filter is a convenience on top of it.

### `rr mcp [--config PATH]`

Runs RepoRadar as an **MCP server** (stdio) so coding agents — Claude Code, Cursor, VS Code, Windsurf — can query your repo-aware paper store conversationally. Unlike generic arXiv MCP servers, its tools are grounded in *this repository's* profile and ranking. Tools exposed:

- `get_repo_profile` — the repo's keywords / libraries / domains
- `get_ranked_papers()` — **what `rr digest` recommends** from the latest `rr update`, best-first: the same window, actionability gate, rerank and (for a run that was rescored) fine-scale bar the digest applies, with the second tier under `maybe_relevant` and withdrawn or already-cited papers under `muted`, each carrying the reason it was set aside. Every paper also carries `found_by` — the retrieval channel that contributed it (`dense_discovery` means keyword search never had it)
- `explain_relevance(arxiv_id)` — score-component breakdown + LLM actionability reason + `found_by`
- `rate_paper(arxiv_id, rating)` — record a 1–5 rating (feeds the feedback loop)
- `search_papers(query, limit)` — free-text BM25 search over the whole stored corpus
- `setup_repo(categories, measured)` — write `.reporadar.yml` for this repository. Called with no arguments it returns the repo's inferred profile and asks which arXiv categories to use, rather than guessing: the `cs.LG, cs.CL` default fits an ML repository and no other. With `provider="azure_openai"`, `azure_endpoint` and `azure_deployment` it writes a **keyless Azure OpenAI** configuration: tokens come from `az login`, and the account needs the Cognitive Services OpenAI User role on the resource (Owner alone is refused)
- `update_corpus()` — run the same pipeline `rr update` runs, reporting progress as it goes. Minutes rather than seconds, and the only tool that fetches anything. With `hyde.enabled` set and this environment lacking the encoder — the plugin's server installs only `[mcp]`, deliberately — it runs the pipeline in a `uvx` environment pinned to its own version instead, and forwards that run's progress as its own; `collected_in` in the result says which happened

The last two are why an agent needs no terminal: an unconfigured repository is a tool *result*, not a failed server, and the agent can set it up and collect without you leaving the chat.

**The easiest way to get all of this is the [Copilot plugin](https://github.com/raimondasl/auto-features/tree/main/plugins/reporadar)** — two commands, no MCP configuration, and it works in Copilot CLI, the Copilot app, VS Code and Claude Code.

Requires the optional extra: `uv pip install "reporadar-papers[mcp]"`. Register it with your agent, e.g. Claude Code:

```bash
claude mcp add reporadar -- rr mcp --config /abs/path/.reporadar.yml
```

Set `RR_MCP_CALL_LOG=/path/to/calls.jsonl` to append one JSON line per tool call — off unless the variable is set, and the only way to answer whether an agent actually reaches for these tools rather than around them.

### Other commands

| Command | What it does |
|---|---|
| `rr status` | Corpus size, last run and how many of its papers were new |
| `rr history` | Past collection runs with counts |
| `rr queries` | The auto-generated queries `rr update` would run, without running them |
| `rr why ARXIV_ID` | Where one paper stopped in the pipeline and why — collection, ranking, the gate, the fine-scale rescore, the digest window, muting. Read-only, offline, free |
| `rr watch --interval 6h` | Continuous update+digest cycles with a desktop notification |
| `rr schedule` | Install/remove an OS-level scheduled run (crontab or schtasks) |
| `rr gh-issues` | Open GitHub issues for new Top Picks, up to `--top` at a time (needs the `gh` CLI). Creates its label if the repository lacks it |
| `rr workspace` | Multi-repo workspaces: `init`, `add`, `list`, `remove`, `update`, `digest` — **reduced pipeline, see below** |

Run any of them with `--help` for the full flag list.

### `rr workspace update` does not run the measured pipeline

It collects across member repos and ranks, but stops before the rest: **no actionability gate,
no fine-scale rescore, no HyDE, no fusion, no embeddings, and no source beyond arXiv** —
whatever your config says. The gate is the stage that *declines to show* a paper, so a config
reading `triage.enabled: true` still produces an ungated digest there: closer to the **−8.12**
configuration than the **+4.20** one. It lists the stages it is skipping, per member, before
it starts.

**`rr watch` used to have the same gap and no longer does** — it runs the identical
`pipeline.run_pipeline` that `rr update` runs, so a watch cycle produces the configuration your
config file describes. (Up to release 1.0.8 the digest it wrote was still not filtered by the
gate.) The action ideas in a watch digest are always the template ones, so that an unattended
loop does not pay for a model call per Top Pick. It still reports `skipped_stages` every cycle,
which is now empty and stays checked: `tests/test_stages.py` walks the real import graph and
fails if any entry point and the registry disagree in either direction.

Workspace is not unified because it is a different shape rather than duplicated code: one
shared candidate pool across many member repos under a single run id. For the measured
pipeline on a schedule, use `rr update`:

```bash
rr schedule --cron "0 9 * * 1"   # registers `rr update && rr digest` -- the full pipeline
```

Run it in the repository: the scheduled commands start in the directory you call it from. They do
not see a key you exported in your shell, so store one with `rr auth`.

## GitHub Action (scheduled digests + GitHub Pages)

Run RepoRadar as scheduled team infrastructure with zero hosting: the
[`reporadar` action](https://github.com/raimondasl/auto-features/blob/main/action.yml) profiles the repo, fetches + ranks papers, and
publishes a dated, browsable **research radar** to GitHub Pages — the repo that
*is* the profile target runs its own radar.

**Setup**

1. Copy [`examples/reporadar.yml`](https://github.com/raimondasl/auto-features/blob/main/examples/reporadar.yml) to `.github/workflows/reporadar.yml`.
2. Enable Pages: **Settings → Pages → Source: GitHub Actions**.
3. (Optional) commit a `.reporadar.yml` to tune categories/queries; if it's absent the action creates a default with `rr init`. That default searches papers of all years, so later editions mostly repeat the first. For a weekly digest of new papers, commit one with `lookback_days: 14` and `sort_by: submitted` under `arxiv`.

Minimal workflow:

```yaml
permissions:
  contents: read
  pages: write
  id-token: write
jobs:
  radar:
    runs-on: ubuntu-latest
    environment: github-pages
    steps:
      - uses: actions/checkout@v7
      - uses: raimondasl/auto-features@v1   # moving major tag (or pin @v1.0.10 / a SHA)
        id: radar
        with:
          archive-dir: digests
      - uses: actions/upload-pages-artifact@v5
        with: { path: '${{ steps.radar.outputs.archive-dir }}' }
      - uses: actions/deploy-pages@v5
```

**Inputs** (all optional): `config` (default `.reporadar.yml`), `archive-dir`
(`digests`), `formats` (extra loose digest files — `md,json,…`; default none, HTML
archive only), `notify` (`slack,discord,email`), `github-issues` (`true` opens an
Issue per top pick — also needs `issues: write` + `GH_TOKEN`), `cache-db` (`true`),
`python-version` (`3.12`). See [`action.yml`](https://github.com/raimondasl/auto-features/blob/main/action.yml) for the full list and outputs.

**Secrets** never live in the committed config. Reference them by name —
`slack_webhook_url: ${SLACK_WEBHOOK}` in `.reporadar.yml` — and inject the value
in the workflow (`env: { SLACK_WEBHOOK: ${{ secrets.SLACK_WEBHOOK }} }`). Any
`${VAR}` in `.reporadar.yml` is expanded from the environment at load time (unset → empty).

**With the measured configuration**, the relevance gate needs its key in the same `env`:
`ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}`. The action installs RepoRadar without its
optional extras, so dense discovery and embedding similarity do not run there, and the log says so.

**Run history** (the paper DB and ratings) and the published archive are cached between runs via
`actions/cache`. The action saves both itself, so a later step that fails, such as the Pages
deployment, does not lose the run. It saves before your own later steps run, so what they write to
the database is not kept. A later step that calls `rr gh-issues` would open the same issues in every
run, so use the `github-issues` input for that. Caches unused for 7 days are evicted, and a weekly
run comes back right at that limit. A late one can start with no history, publish a site of one
edition and open the same issues again. For durable history, run more often or commit the
`.reporadar/` and archive directories to a branch. With `.reporadar/` committed, also set
`cache-db: 'false'`, because the cached copy overwrites the committed one. A committed archive is
left alone. If you set a non-default `repo_path` in `.reporadar.yml`, point the action's `cache-path`
input at `<repo_path>/.reporadar` so the cache tracks where the DB actually lives.

## Configuration

`.reporadar.yml` in your repo root:

```yaml
repo_path: .                          # Path to the repo to profile (default: current dir)

arxiv:
  categories: [cs.LG, cs.CL]        # arXiv categories to search
  max_results_per_query: 50          # Max papers per query
  lookback_days: 36500               # All-time. For a strict recency digest: 14, and the next line
  sort_by: relevance                 # "submitted" for newest-first

queries:
  seed:                               # Your own search terms (exact-match quoted)
    - "retrieval augmented generation"
    - "long context transformers"
  exclude:                            # Terms to penalize in ranking (0.5x per match)
    - "survey"
    - "benchmark"
  bigrams: verified                   # phrase queries: verified | adjacent | none
                                      #   verified — only phrases your repo actually contains
                                      #   adjacent — pair keywords by TF-IDF rank (pre-2026-08-12)
                                      #   none     — no phrase queries (measured worse)

sources: [arxiv]                      # add: semantic_scholar, openalex, europepmc, dblp, iacr
                                      #   europepmc — keyword search over bioRxiv/medRxiv.
                                      #               Measured on 6 bio repos: 4.8 papers/case
                                      #               shown, precision >= the arXiv papers beside
                                      #               them under two judges
                                      #   openalex  — journals. Measured on 6 materials repos:
                                      #               1.83 papers/case shown (1.0 of them not
                                      #               already in the digest), precision level with
                                      #               arXiv. 76% of what it RETURNS is off-domain
                                      #               and the ranker filters essentially all of it
                                      #   biorxiv   — a DATE LISTING, not a search; prefer europepmc
                                      # A source DISPLACES rather than adds: 24-44% of the
                                      # previous Top Picks leave the window. Net effect on
                                      # digest quality is unresolved at 6 cases.

ranking:
  w_keyword: 1.0                      # Weight for keyword overlap score
  w_category: 0.5                     # Weight for category match score
  w_recency: 0.0                      # Weight for recency score
  w_embedding: 0.0                    # `rr init` writes 1.5; needs the `embeddings` extra or it does nothing
  w_citations: 0.0                    # >0: rank on citation counts (fetched at digest time)
  w_citation_proximity: 0.0           # >0: fetch references + boost papers that cite work you starred/rated
  w_specter: 0.0                      # >0: SPECTER2 similarity to the papers you starred/rated highly
  w_community: 0.0                    # >0: rank on Hugging Face Papers upvotes (from cached enrichments)
  w_attention: 0.0                    # >0: rank on Hacker News points (needs signals.hackernews)
  withdrawn_penalty: 0.1              # multiplier for a withdrawn paper's score (1.0 disables)
  hybrid: false                       # true: fuse the heuristic order with BM25 via RRF
  category_weights: {}                # per-category multipliers, e.g. {cs.CL: 2.0}

hyde:                                 # dense discovery (see "HyDE discovery" below)
  enabled: false                      # true: needs `rr sync-index` first (~432 MB, one time)
  index_dir: ~/.cache/reporadar/hyde-index
  n_hypotheses: 4                     # 4 diverse guesses measured far better than 1
  top_k: 100                          # candidates per hypothesis; the union feeds the ranker

triage:
  enabled: false                      # true: LLM-score each top paper 0-3 for actionability
  min_actionable: 2                   # llm_score >= this qualifies as a Top Pick
  rerank: true                        # reorder by llm_score before the top-N cut
  finescale:                          # second-stage rescore of the score-2 band (see below)
    enabled: false                    # true: needs logprobs — OpenAI, or Azure OpenAI
    provider: ""                      # openai | azure_openai; empty follows the gate
    openai_model: gpt-4o-mini         # the model it was fitted to; OpenAI stops it on 2027-01-14
    azure_deployment: ""              # provider azure_openai: a deployment returning logprobs
    reasoning_effort: ""              # "none" for a reasoning deployment such as gpt-5.6-luna
    threshold: 0.667                  # P(actionable) a band paper must clear

suggestions:
  provider: template                  # template | ollama | claude | openai | azure_openai
  openai_model: gpt-5.6-luna          # provider openai, the gate; run at reasoning effort `none`
  azure_deployment: ""                # provider azure_openai: the DEPLOYMENT name, not the model

azure_openai:                         # keyless: tokens from `az login`, no API key anywhere
  endpoint: ""                        # the portal's Endpoint, e.g. https://<resource>.openai.azure.com
  tenant: ""                          # only if the resource is outside az's active tenant

feedback:
  enabled: false                      # true: learn ranking weights from your ratings
  min_ratings: 10                     # don't tune until this many ratings exist

profiler:
  scan_source: false                  # true: also scan source files for imports/ML patterns
  typed_anchors: false                # true: LLM-extract named entities from the README into
                                      #   anchors. Measured at -0.32 net@2/case (P11); the
                                      #   channel discriminates but does not reach the digest
  prose_chars: 300                    # README chars sent to LLM triage; 0 sends none

openalex:
  api_key: ""                         # required for real use since 2026-02-13; ${ENV} refs work

enrichment:
  provider: huggingface               # or `off` to skip the HF Papers lookup entirely

signals:
  integrity: true                     # check whether a paper was withdrawn by its authors
  hackernews: false                   # look up Hacker News discussion (badge; see below)

recommendations:
  enabled: false                      # true: seed the free S2 recommender with your stars/ratings
  limit: 20                           # how many recommendations to request per run
  max_seeds: 50                       # cap on example papers sent

privacy:
  redact: []                          # terms stripped from outbound queries and LLM prompts.
                                      # Literal and case-insensitive; prefix with `re:`
                                      # for a regex. See `rr audit`.

output:
  digest_path: ./reporadar_digest.md  # Default output path
  top_n: 15                           # Max papers in digest
```

`w_specter` also needs at least one **starred or 4–5-star** paper (it scores how close
each candidate is to that work, in citation-trained space). Vectors are fetched once
from Semantic Scholar and cached (~3 KB per paper); `rr update --rebuild-embeddings`
clears every cached vector. The component is skipped when a run's papers are too few
or too similar to rank meaningfully.

`w_community` scores each paper on its Hugging Face Papers upvote count, log-scaled
against the highest count in the same run (upvotes are heavy-tailed, so a linear
scale would flatten everything below the leader). It reuses the upvotes that
enrichment already stores — and because enrichment runs *after* ranking (it only
fetches for the papers that made the digest), the signal comes from **previous**
runs. A paper seen for the first time therefore has no community score yet and is
scored on the other components alone rather than penalized for it. Papers with zero
upvotes are likewise treated as "no signal", since a zero usually just means HF has
no page for that paper. Setting `enrichment.provider: off` therefore also stops the
community signal from ever refreshing (quoting it is not required — a bare `off` is
handled, even though YAML would otherwise read it as the boolean `false`).

### Withdrawal detection and Hacker News attention

`signals.integrity` (**on by default**) asks arXiv whether any of the run's papers
have been withdrawn by their authors. It is the one signal that defaults on, because
a withdrawn paper is the case where ranking can actively waste your time: it reads as
fresh and on-topic, and you can spend an hour on a result its own authors retracted.

A flagged paper's score is multiplied by `withdrawn_penalty` (0.1). That is a
multiplier, not another weighted component, so a withdrawn paper **cannot** reach Top
Picks by scoring well everywhere else — 1.0 × 0.1 = 0.1, below the Maybe Relevant
threshold. It is not dropped to zero, because a paper you may have seen elsewhere is
better shown flagged than silently missing; the digest gets a "Withdrawn by their
authors" section listing the retractions that were **competing for a slot** — the ones it
would otherwise have shown you. It used to list every retraction in the run at any rank,
which is a different thing: on a repository whose thin profile produced generic queries
(`all:model`, `all:use`) it put three off-topic retractions — hydraulic fracturing, opioid
use disorders, music sight reading — at the head of a digest whose Top Picks were sound.

arXiv has no withdrawal *field* — the notice is hand-written free text in the paper's
comment, so the matcher is the whole feature. It reads the comment liberally (the most
common real comment is the single word "Withdrawn") and prose conservatively, since an
abstract may legitimately discuss a drug withdrawn from the market, and it covers
"retracted" and "the authors withdrew this" as well as "withdrawn". Measured at
100% recall on notices phrased "withdrawn" and 83–85% on the other two verbs, with
no confirmed false positive over 600 ordinary papers. Papers are
re-checked at most weekly, capped per run, oldest first — withdrawal can happen days
after a paper is ingested, but chasing it every run would cost minutes of throttled
requests for a signal that fires for well under 1% of papers.

`signals.hackernews` (off by default) badges papers that were discussed on HN, with
points and a link. Be aware of what it is: across **340 random papers from the last
two weeks, zero had any HN story** — including 0/40 in cs.LG. HN surfaces a handful of
papers a week across all of science, so treat `w_attention` as a bonus that
occasionally fires, not a component you can rank on. Points are scaled against a fixed
reference rather than the run's maximum (the usual RepoRadar pattern), because with 0–1
discussed papers per run a relative scale would award 1.0 to a 12-point story.

Recommendations need at least one **starred or 4–5-star** paper (low-rated papers
become negative examples that suppress similar results; an explicit low rating
beats an implicit star from `rr open`). They're merged into the normal candidate
pool and **re-scored by RepoRadar**, and only those clearing the relevance bar are
shown — the API is repo-agnostic, so off-topic suggestions are dropped rather than
displayed, falling back to the local keyword recommender.

## How It Works

### Profiling

The profiler scans your repo for text to build a topic profile:

1. **README** (supports `.md`, `.rst`, `.txt` variants) and files in `docs/`
2. **Dependency manifests** — `requirements.txt`, `pyproject.toml`, `package.json`
3. **TF-IDF** — extracts up to 20 keywords (unigrams + bigrams) from the collected text
4. **Anchors** — package names from manifests, mapped to domain labels (e.g., `torch` → "deep learning")
5. **Citations** — arXiv ids the repo's own text points at (README, `CITATION*`, `docs/`
   including `.bib`), read raw because cleaning strips the URLs most citations arrive in.
   The digest sets those papers aside rather than recommending them back (see [Digest
   Tiers](#digest-tiers)). The id pattern validates the month, which is the whole
   difference between a citation and a DOI: `2019.10694` in a README is
   `10.1016/j.cpc.2019.106949`, not a paper.

### Query Building

Queries are built from three sources:

1. **Seed queries** from config — wrapped in exact-match quotes (e.g., `all:"retrieval augmented generation"`)
2. **Phrase queries** — pairs of adjacent profile keywords, quoted (e.g., `all:"speech recognition"`)
3. **Auto-generated** — top 5 profile keywords as individual queries (e.g., `all:transformers`)

All queries are scoped to your configured arXiv categories (e.g., `cat:cs.LG OR cat:cs.CL`).

`queries.bigrams` controls step 2, and defaults to **`verified`**: a pair is only asked for if
it occurs, literally, in your repo's own text. The original behaviour (`adjacent`) paired
keywords by TF-IDF rank alone, which produced phrases no repository contains — `"use page"` for
duckdb, `"data cd"` for redis. On arXiv this barely matters, because the category clause keeps
results in the right field regardless; on `sources:` like DBLP or bioRxiv, which have no
category to fall back on, it is the whole query. `none` disables phrase queries and measured
*worse* than either. Full three-arm measurement in `evals/RESULTS.md`.

### Scoring

Each paper gets a **weighted average** of whichever components have data:

```
score = (Σ wᵢ · componentᵢ / Σ wᵢ) · exclude_penalty · withdrawn_penalty
```

Always present:

- **Keyword score** (0–1) — fraction of profile keywords found in paper title + abstract, weighted by TF-IDF weight
- **Recency score** (0–1) — linear decay from 1.0 (today) to 0.0 at the lookback boundary
- **Category score** (0–1) — fraction of target categories that appear in the paper's categories

Optional, each contributing only when its weight is above zero *and* the signal exists:
`w_embedding`, `w_citations`, `w_citation_proximity`, `w_specter`, `w_community`, `w_attention`.

Two properties follow from that formula and are easy to get wrong:

- **A missing signal is not a zero.** A component with no data is left out of *both* the numerator and the
  denominator, so a paper SPECTER2 has never seen is not handicapped against one it has. The same rule drops
  the category term for non-arXiv sources (Semantic Scholar, DBLP, bioRxiv) that carry no categories at all.
- **The score is normalized, so scaling every weight changes nothing.** Only the *ratios* matter. This also
  means the digest tier thresholds (0.5 / 0.2) live on the normalized 0–1 scale, not on the raw weighted sum.

Multipliers apply after normalization: **exclude penalty** (each matched exclude term halves the score) and
**withdrawn penalty** (`ranking.withdrawn_penalty`, default 0.1 — see withdrawal detection above).

### Digest Tiers

Papers are categorized into three tiers based on their combined score:

- **Top Picks** (score >= 0.5) — full details with score breakdown, abstract snippet, and action suggestions
- **Maybe Relevant** (score >= 0.2) — condensed details
- **Muted** (score < 0.2) — title and link only

With `triage.enabled`, the LLM actionability score replaces the heuristic score for
tiering: `llm_score >= min_actionable` is a Top Pick, `>= 1` is Maybe, `0` is Muted.

Two kinds of paper leave the tiers before any of that. One its authors **withdrew** is
muted whatever it scores (above). One **this repository already cites** — in its README,
its `CITATION*` file or its `docs/` bibliography — is muted into an "Already cited by this
repository" section instead of being recommended back: the project has already found it.
That rule earns its place on the case it was built for. Across six scientific repositories
the paper the gate ranked first was, five times, the repository's *own* publication, and a
neutral judge scored every one of them 1 — "the method this repository already
implements". It is not free: on `dscribe` it also sets aside one paper the same judge
called actionable, whose method that repository's own tutorial teaches. Both kinds are set
aside *inside* the `top_n` window rather than before it, so excluding one can never promote
a paper the gate did not score.

### HyDE discovery (`hyde`)

The measurement that motivates this is the bluntest in the project: across nine benchmark
repositories RepoRadar's own queries fetched **2,030 papers and reached 0** of the 24 that
an independent agentic baseline recommended and a judge confirmed useful. Not a ranking
miss — a disjoint set, with 23 of the 24 inside the categories being searched, and arXiv
returning them at rank 1 given the right phrase.

The cause is a **register mismatch**: a codebase's vocabulary, and anything derived from
reading it, describes what the project *has*. The useful paper describes what it should
*adopt*. Asking an LLM to name what the repo lacks does not help either — it names a
plausible *different* research agenda, and ranks the true targets worse than random even
after the phrasing gap is closed entirely.

HyDE routes around the mismatch rather than trying to close it. The LLM writes the
**abstract of a paper that does not exist** but which, if it did, would most improve this
codebase. That text is in the literature's register by construction, so it can be matched
against real abstracts in a dense space — where "experience replay prioritization methods"
and "prioritized experience replay" are neighbours instead of disjoint strings.

```bash
rr sync-index          # one time: ~432 MB of column-pruned range reads, resumable
rr sync-index --verify # check our vectors reproduce the index bit-for-bit
```

Then set `hyde.enabled: true`.

**Retrieval reach** (blind — the generator never saw the targets): **27 of 48** known-good
papers in the top 1,000, median rank 837, against 10/48 for embedding the README and 3/48
for keyword queries *in the same index*. **15 of those targets are unreachable by the
citation hop**, including every repository with no arXiv bibliography.

**End to end**, with HyDE the only variable in a paired 22-repo run: mean net@2
**+3.18 → +4.55**, which takes the system past the Opus 4.8 baseline at **p = 0.0075**
(15 wins / 3 losses). It roughly doubles every candidate pool, and precision *rises*
(0.91 → 0.94) rather than falling — because the fine-scale rescore orders the extra
admits. Three of the six repos that had been losing to the baseline on pure recall are
fixed outright, including one that had been returning nothing at all.

Three things worth knowing:

- **Discovery becomes offline, which is a privacy improvement.** Once synced, matching
  sends nothing — versus the keyword path, which transmits repo-derived queries to arXiv on
  every run. `rr audit` reports it as such.
- **A wrong encoder is undetectable downstream**, so it is checked rather than assumed:
  before searching, RepoRadar reproduces published vectors bit-for-bit and **refuses to
  run** if it cannot. Leave `verify_encoder` on.
- **The index is a third-party mirror**, republished periodically. RepoRadar warns when the
  local copy passes `stale_after_days` (default 60), because a stale index silently stops
  seeing recent work.

Costs ~1.1 GB local (432 MB index + ~670 MB model weights), one LLM call per run for the
hypotheses, and a few seconds of CPU. Install with `uv pip install "reporadar-papers[hyde]"`.

### Fine-scale rescore (`triage.finescale`)

This stage is off in what `rr init --measured` writes. Its model, gpt-4o-mini, stops on 2027-01-14.
What follows describes how it works and what it was measured to do.

The 0-3 triage gate turns out to be near-binary: almost everything it admits scores 2,
score 3 is rare, and **within that score-2 band** the share of genuinely useful papers
ranged from 0% to 100% across a 22-repo benchmark. Two repos could each admit ten papers
with indistinguishable gate scores while one band was entirely useful and the other half
noise — so on band-heavy repos, Top Picks was a coin flip.

The fix is to ask the same question at a finer resolution and read the answer's
*distribution* instead of its sample: the model emits one digit 0-9, and the score is the
expectation over that digit's token probabilities, so "mostly 7, maybe 8" scores 7.3
instead of collapsing to a rung. That expectation goes through a frozen two-parameter
logistic to a probability, and a band paper is a Top Pick only if it clears `threshold`.

The default threshold of **2/3 is derived, not tuned**: the benchmark metric values a
shown paper at `3p - 2`, so showing pays exactly above p = 2/3.

Measured on a live end-to-end run of the 22-repo benchmark: it orders the band at
ROC-AUC 0.84 and lifts mean net@2 from **+1.86 to +3.18**, rescuing every net-negative
repo (six of them on that draw). Papers shown drop 131 → 97 while genuinely useful ones
only drop 101 → 88 — precision 0.77 → **0.91**. Against the Opus 4.8 baseline on the same
22 repos that is **+3.18 vs +1.82** (paired +1.36; 10 better, 6 worse, 6 tied — a sign
test at p = 0.45, so ahead on the mean but not established per repo). Details, plus the
four approaches that lost to it, are in [evals/RESULTS.md](https://github.com/raimondasl/auto-features/blob/main/evals/RESULTS.md) under
"Ranking the score-2 band".

Those figures rest on an LLM judge. A later test did not (S1, [NR-72]). It was registered before
scoring and used repositories that had played no part in building the system. Its label was which
papers a repository went on to cite. On held-out repositories, the measured system's rescore stage
did not demonstrably score the papers a repository adopted, other than its contributors' own,
above their matched controls: AUC 0.467, 95% CI [0.371, 0.559], 95 adoptions in 33 repositories.
This has three possible causes. The stage may not tell adopted papers from controls. The controls
may be good papers the repository never got to. There may be too few repositories. The
registration is
[evals/PREREG-s1-same-pool-adoption.md](https://github.com/raimondasl/auto-features/blob/main/evals/PREREG-s1-same-pool-adoption.md).

Two things to know before enabling it:

- **It needs OpenAI's API — on OpenAI, or on Azure OpenAI.** Reading a token distribution
  requires logprobs, which the Anthropic API does not expose. Approximating them by sampling
  Haiku ten times was measured and is *much* worse (AUC 0.59 vs 0.84) — the model is nearly
  deterministic at default temperature, so the samples re-read the mode rather than
  revealing the distribution. On Azure (`provider: azure_openai`) it authenticates with
  `az login` instead of a key.
- **The probability map is calibrated to a specific prompt — and model.** Editing the rubric
  or the repo-context block without refitting silently decalibrates the threshold; both are
  pinned by tests for that reason. It was fitted on gpt-4o-mini, which Azure no longer lets
  anyone deploy, so on an Azure deployment the stage runs **uncalibrated** until re-measured.
  Verified live on 2026-09-13 that gpt-4.1-mini returns the logprobs this stage reads, and
  that gpt-5.6-luna does too at `reasoning_effort: none` — contrary to Azure's documentation,
  so treat that as behaviour that could change.

Cost is one gpt-4o-mini call per band paper (about 9 per run, well under a cent). If
the stage fails for more than half the band — a bad key, an outage — the rescore is not
applied to that run, with a warning, rather than demoting everything and looking like a
deliberate abstention.

### Action Suggestions

Top-scoring papers get up to 3 template-based suggestions, derived from pattern matching against the abstract:

| Pattern detected | Example suggestion |
|---|---|
| Benchmark/evaluation mentioned | "Add evaluation on {benchmark}" |
| Outperforms a baseline | "Compare your approach against {baseline}" |
| Proposes a new method | "Explore integrating the proposed {method}" |
| Dataset/corpus referenced | "Consider using the {dataset} dataset" |
| SOTA claim | "Claims SOTA on {task} — worth checking" |
| Open-source code available | "Code/data may be publicly available" |
| Modular/plug-in component | "Consider adding as a feature flag" |
| New loss/optimizer | "Try swapping your optimizer/loss for {name}" |

Suggestions are clearly labeled as auto-generated starting points. With an LLM as
`suggestions.provider`, the model writes them instead: one call per Top Pick for each Markdown,
HTML or JSON digest and each archive page.

## Development

```bash
# Install with dev dependencies
uv pip install -e ".[dev]"

# Run tests
uv run pytest tests/ -v

# Run with coverage
uv run pytest tests/ --cov=reporadar --cov-report=term-missing
```

## Project Structure

```
src/reporadar/
  cli.py              # Click CLI entry points (every `rr` command)
  config.py           # YAML config loading/validation
  store.py            # SQLite storage, dedup, and the versioned migration chain

  profiler.py         # Repo topic profiling (TF-IDF)
  source_analysis.py  # Optional import/ML-pattern scan of the repo's source
  collector.py        # arXiv API querying + query building
  sources/            # Adapters that FIND papers, opt-in via `sources:`
    semantic_scholar.py  openalex.py  biorxiv.py  dblp.py
    europepmc.py         # keyword search over bioRxiv/medRxiv preprints
    hf_papers.py         # HF Papers enrichment (code/model/dataset links, upvotes)
    s2_recommendations.py# learned recommendations seeded by your stars/ratings
    suggest.py           # suggests a domain source from the repo profile
  signals/            # Adapters that say something ABOUT a paper you already have
    integrity.py         # withdrawal detection (on by default, hard penalty)
    hn.py                # Hacker News attention (opt-in badge + w_attention)

  ranker.py           # Weighted-average scoring across all components
  retrieval.py        # BM25 + RRF hybrid fusion
  embeddings.py       # Sentence-transformer encoding (optional extra)
  embedding_cache.py  # Compute-once vector cache
  vec_index.py        # sqlite-vec KNN with a numpy fallback
  semantic.py         # Semantic/hybrid search over the stored corpus
  search.py           # Offline BM25 corpus search (`rr search`)
  specter.py          # SPECTER2 vectors + centroid query (served by S2)
  citations.py        # Citation counts and reference fetching
  citation_graph.py   # "extends work you starred" link finding
  triage.py           # LLM actionability scoring + listwise rerank
  llm_client.py       # Shared LLM transport (Ollama / Claude)
  llm_suggestions.py  # LLM-generated action ideas
  suggestions.py      # Template-based action suggestions
  feedback.py         # Learns ranking weights from your ratings
  trends.py           # Keyword-frequency trend detection

  evaluation.py       # `rr eval` — scores the ranker against your own ratings
  metrics.py          # Shared IR metrics (also re-exported by evals/)

  digest.py           # Digest generation: md / html / json / csv / rss
  archive.py          # Dated GitHub Pages archive + index
  notify.py           # Shell / Slack / Discord / email notifications
  gh_issues.py        # Opens GitHub issues for Top Picks
  watcher.py          # `rr watch` polling loop
  scheduler.py        # OS-level scheduling helpers
  workspace.py        # Multi-repo workspaces
  mcp_server.py       # MCP server (`rr mcp`) for coding agents
  output.py           # Console output helpers
  templates/          # Jinja2: digest.md, digest_page.html (the rendered page),
                      # digest.html (legacy wrapper), digest.rss.xml,
                      # archive_index.html, workspace_digest.md
tests/                # 46 test modules; fixtures/ holds sample repos + frozen arXiv data
evals/                # Standalone benchmark (Tier A/B/S) — see evals/README.md
```

## License

MIT
