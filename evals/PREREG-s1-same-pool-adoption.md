<!--
DRAFT, 2026-12-10. Not binding until the word DRAFT is removed in a commit on main.

Binding means: the population, the control rule, the scores, the endpoints, the analysis code and
the consequences below are fixed from that commit. No gate or rescore call is made on any cohort
paper before it. `evals/s1_adoption.py score` refuses to run until the file on main has no DRAFT,
the working copy matches it, and every frozen input is committed.

Building the candidate pools makes no gate or rescore call. It calls the hypothesis generator,
which reads only the repository. The pools were built before registration and are committed with
it (section 4).
-->

# Pre-registration: S1, same-pool adoption test of the measured system

File: `evals/PREREG-s1-same-pool-adoption.md`. Status: DRAFT, 2026-12-10.

## 0. Why this exists

Every quality figure in the paper so far is agreement with an LLM judge. The reviews of the first
submission objected to that. They also objected to the lack of held-out repositories. Human labels
are not available.

S1 needs neither a judge nor a human. The label is adoption: a paper that a repository newly cited
in its documentation within about two years (section 1 gives the filters). That label comes from
git history. The scorers are the measured system's own two scoring stages. So S1 asks one question
with no LLM in the label:

> Given a repository as it stood at T0, does the measured system's rescore stage score the papers
> the repository went on to adopt above the other candidates that the measured retrieval returns
> today for that repository?

S1 answers part of each objection. It does not validate the judges behind the paper's net@2
comparison. It cannot include repositories without a bibliography.

The repositories are held out. The 52 walked repositories come from a pool registered on
2026-09-02. They were walked on 2026-09-05, in the order set by the beacon pulse of
2026-09-04T00:00Z. That came after the system's configuration was fixed. None of them was used to
develop, tune or select any part of the system.

S1 has a deadline. OpenAI shuts down gpt-4o-mini, the rescorer, on 2027-01-14. Every rescore call
must be made by 2027-01-13 23:59 UTC. After that this test cannot be run on the measured system.

## 1. The label

Adoption is `ids_v2(HEAD) - ids_v2(T0)`, as defined and mined under
`evals/PREREG-judge-validity-pool.md` (sections 1 to 3). That registration's filters apply. They
remove self-citation files, papers too new to adopt by HEAD, reverse-citation paths and genesis
commits.

T0 is the last commit on or before the pinned HEAD's date minus 720 days, as the adoption rows
record it. In the walked cohort the realised windows run from 719 to 916 days.

S1 re-mines nothing. It takes the positives exactly as `judge_validity_pool.analysis_set` selects
them: usable, not genesis, inside the per-repository cap of 8, and counted once. The walked rows
are the ones that study committed. The benchmark rows are re-derived from the untracked
`evals/.work/adoptions-v2.json`. Both are frozen in `evals/s1/cohort.json`.

S1 adds one filter. Some repositories keep a page that lists papers using the repository. Those
papers cite the repository, so they are not adoptions. The inherited reverse-citation filter
misses three such file names in this cohort. An adoption is dropped if every HEAD occurrence of its
identifier is in a path that contains `papers using` (with or without a separator) or a file name
that ends in `papers.md`. This drops 9 walked adoptions in 3 repositories.

The adoption commit is the earliest commit in `t0..head` whose documentation diff changes how often
the identifier appears (`git log --reverse -S`). Its date is the committer date in UTC. Because the
range includes side branches, an adoption commit can predate T0.

## 2. Population

Two cohorts. They are never pooled.

| cohort | repositories | adoptions | role |
|---|---|---|---|
| walked | 52 | 157 | held out; carries the primary endpoint |
| benchmark | 8 | 31 | development repositories; descriptive only |

Own work. An adoption is own work if a contributor to the repository wrote it. Two rules decide it.

- An arXiv author matches a git contributor with at least three commits up to HEAD. The names
  match if they have the same tokens in any order, after accents are stripped and initials are
  dropped. A contributor's handle or e-mail local part also matches if, letters only, it equals the
  author's tokens joined in some order.
- Or the title or abstract links to the repository owner's GitHub account.

The rules' output, with the evidence for each decision and no e-mail address, is
`evals/s1/own_work.json`. Before registration every walked adoption was checked by hand. The check
corrected 6 decisions, all from external to own work. In each, a contributor's git name was a
handle the rules could not read. The corrections are in `evals/s1/own_work_overrides.json`, each
with its reason. No automatic match was overturned. An adoption whose status is unknown is never
counted as external.

Own work is left out of the primary population. A maintainer adopts their own paper for reasons
the scorers cannot see. Such a paper often describes the repository itself, so a scorer could match
it on identity rather than fit.

The primary population is every walked adoption that is not on a reverse-citation page, not in an
excluded repository, and not own work.

The rescorer's published knowledge cutoff is 2023-10-01. Of the 95 primary adoptions, 34 (in 10
repositories) were committed before it. For those, the rescorer may have seen the repository cite
the paper. Secondary endpoint 1 leaves them out.

An adoption counts as committed on or after a date if its adoption commit is. If no adoption commit
was recovered, it counts only if its T0 commit is on or after that date, since then the whole
window follows it. Unknown never counts as after.

Counted on 2026-12-10, before any score existed:

| population | adoptions | repositories | effective repositories | largest repository |
|---|---|---|---|---|
| walked, usable | 148 | 50 | 29.8 | 8 |
| of which own work | 53 | 28 | | |
| primary | 95 | 33 | 20.4 | 8 |
| secondary 1: adopted on or after 2023-10-01 | 61 | 24 | 14.4 | 8 |
| secondaries 2 and 4: adopted on or after 2025-08-01 | 26 | 12 | 8.2 | 6 |
| secondary 3: paper first submitted on or after 2023-10-01 | 33 | 12 | 8.1 | 7 |
| benchmark | 31 | 8 | 5.0 | 8 |

Effective repositories is the square of the adoption count divided by the sum of each repository's
count squared. It says how many equal-sized repositories would carry the same information. In the
primary population, the six largest repositories hold 44 percent of the adoptions. In 17 walked
repositories every usable adoption is own work, so they leave the primary population.

Excluded repositories. A repository whose T0 checkout or pool could not be built before
registration is excluded with all its adoptions. It is listed with its reason in
`evals/s1/excluded_repositories.json`, and the counts above are restated. All 60 pools were built,
so the list is empty. A repository that cannot be scored after registration is listed there too,
as a deviation (section 13). The cohort file is not rebuilt then, so its primary adoptions count as
lost under section 6's stop.

## 3. The system under test

The measured system is the configuration of the measured runs, run by this repository's own code at
the registration commit. The product means the deployed decision behaviour, which section 6
compares with what S1 does.

The modules on the measured path are `triage`, `finescale`, `profiler`, `hyde`, `collector`,
`ranker`, `retrieval`, `llm_client` and `config`, with `evals/run_judge_eval.py` and
`evals/harness.py`. No commit after the measured runs changes a prompt, a flag default or a score
on that path. Later commits add provider options (`config`, `llm_client`). One changes error and
rate-limit handling (78a3e53). One adds `primary_category` to the collector, which section 3's
category rule reads (6a1646d). One changes message text in `hyde`. On 2026-12-10, the change that
added S1 moved `run_judge_eval`'s argument parser into `build_parser` and `finalize_args` without
changing a default.

The flags are those of the measured runs. `run_judge_eval`'s own parser reads them, so no default
is restated:

```
--sources arxiv --rr-all-time --rr-bigrams verified
--rr-hyde --rr-hyde-index evals/.work/hyde_index --rr-hyde-hypotheses 4 --rr-hyde-top-k 100
--rr-triage --rr-rerank --rr-hybrid --rr-finescale
--rr-pool 50 --rr-window 15 --rr-w-embedding 1.5 --rr-prose-chars 300
--rr-triage-model claude-haiku-4-5
```

- The gate is `claude-haiku-4-5` at temperature 0, scoring 0 to 3.
- The rescore is `gpt-4o-mini`, read as the expected digit over its 0 to 9 token distribution. A
  frozen logistic in `reporadar.finescale` maps it to a probability.
- `--rr-rerank` and `--rr-window` only shape the product's display window. S1 applies neither
  (section 6).

The benchmark fixed two inputs per repository. Repositories it never saw need a rule for each.

- arXiv categories. The benchmark's `expected_categories` were written per repository. Here they
  are the primary categories of the arXiv papers the repository cited at T0 (extractor v2). There
  are at most three, most frequent first, with ties broken alphabetically. The rule reads only T0
  information. Every walked repository cites at least three papers at T0, which is how it
  qualified. Every benchmark repository cites at least one.
- HyDE hypotheses. The benchmark generated them once and pinned them per repository. Of the 37
  pinned sets, 20 came from the replication script's prompt over a 6,000-character repository
  context. The other 17 came from the product's generator. All were written at the API's default
  temperature, before 2026-09-01. Here each repository's four hypotheses are written once by the
  product's generator (`hyde.generate_hypotheses`, `claude-haiku-4-5`, temperature 0), from the T0
  checkout. They are stored in the pool file and searched as pinned hypotheses.

Both rules are applied to both cohorts.

## 4. Repository state and candidate pool

For each cohort repository:

1. Clone it and check out the T0 commit recorded in the adoption rows. The working tree at T0 is
   the only view of the repository that any stage gets.
2. Build the candidate pool with the measured retrieval. That is arXiv keyword search over all
   years, plus HyDE against the frozen dense index (3,106,925 papers, snapshot of July 2026). If
   HyDE fails, the build fails. The measured system would carry on with keywords alone, which is a
   pool the measured runs never had.
3. Rank the pool with the measured ranker and keep the top 50. These 50 are the candidates the
   measured system reads with its gate.

The pools were built on 2026-12-10, between 21:39 and 23:18 UTC, by one process. All 60 builds
succeeded. The full pools held 339 to 769 candidates, with a median of 550. Each pool file records
the T0 bibliography, the categories, the hypotheses, the candidate identifiers, the ranked top 50,
and a hash of the repository description the gate will read. The pool files are committed with
this registration and are final. `analyze` checks every score file against the pool it was made
from.

The pool is built now, from today's arXiv search and the July 2026 index, for the repository as it
stood at T0. That is intended. The adoptions were published up to 2026, so a pool restricted to
papers before T0 could not contain a matched control for most of them.

## 5. Controls

A candidate is an eligible control for repository r if it is in r's top 50 and:

- r does not cite it at T0 or at HEAD, under extractor v2. The HEAD sets are the committed ones.
  The T0 set is read from the T0 checkout and stored in the pool file.
- It was posted at least 182 days before r's HEAD, counted from the first day of the month its
  identifier encodes. This is the label's own rule for papers too new to adopt. A paper that fails
  it could never have been an adoption.
- Its metadata and abstract were fetched, within two attempts.
- Its abstract is not a withdrawal notice.
- Its normalised title differs from every adoption's title in r. A second arXiv record of an
  adopted paper is not a control.
- It received both a gate score and a rescore.

A candidate listed twice counts once.

Each adoption a is matched by half-year. A paper's half-year is read from its arXiv identifier,
which encodes the month of first submission, the same way for both arms. The window starts at a's
own half-year. If it holds fewer than four eligible candidates, it widens by one half-year on each
side. It keeps widening until it holds at least four, or holds every eligible candidate. Every
eligible candidate in the final window is a control for a. There is no sampling and no seed.

The window has no cap. Each adoption's record carries its final radius and its controls' mean
offset in years, and both are reported.

An adoption with no eligible control is unmatched. It is listed and counts as lost under section
6's stop.

An adoption that is itself in r's top 50 is scored once, as an adoption. The same paper can be an
adoption in one repository and a control in another. Each repository is matched on its own.

## 6. Scoring

Every adoption and every eligible candidate is scored the same way.

- Both arms are fetched by one path, `reporadar.collector.collect_by_ids`. HyDE candidates take
  the same path into the pool. Both arms get the latest arXiv version.
- Both arms are shaped by one function, `judge_validity_pool.judgeable_item`. It strips version
  suffixes and normalises whitespace the same way for both. The product scores the collector's text
  without that normalisation, so S1's prompts differ from the product's in whitespace only. The run
  checks every item before any call. Neither prompt prints the identifier.
- The repository is described by the profile of the T0 checkout, built as the measured gate builds
  it (`--rr-prose-chars 300`, prose taken from the start of the README). Its hash must equal the one
  in the pool file.
- One gate call, `triage.score_actionability`, gives g in {0, 1, 2, 3}.
- One rescore call, `finescale.score_paper`, gives e in [0, 9] and p = P(actionable).
- An adoption that cannot be fetched, has no abstract or has a withdrawal notice is not scored. It
  is listed and counts as lost.

The product rescored only the gate's score-2 band, inside its 15-paper window. S1 rescores every
item. The primary endpoint asks how the rescore orders papers, and that needs a score for every
paper. Section 7 also describes the band alone.

The decision d is the product's per-paper admission rule: shown if g = 3, or if g = 2 and p >= 2/3.
The product also limits what it shows to the 15 highest after reranking. S1 applies neither the
rerank nor the window, because the window cannot be applied to adoptions outside the top 50.

Retries, stops and the deadline:

- A call that returned a parseable score is never repeated.
- Each run of `score` asks once for every missing score, then once more in a retry pass. A call
  that failed in transport, hit a rate limit, timed out or returned no parseable score may be
  asked again by a later run.
- Progress is saved after every call, so an interrupted run resumes without repeating a call that
  succeeded.
- A run stops after 12 consecutive failures in its first pass. It also stops when a provider
  reports it is unavailable. The stop is logged, and the run is restarted once the cause is fixed.
- A run stops at 15,000 model calls. About 6,000 are expected.
- No call is made after 2027-01-13 23:59 UTC.

Two stops guard the analysis. If more than 10 percent of the walked cohort's items remain
unscored, every walked endpoint is refused. Items are adoptions and eligible controls. If more than
10 percent of the primary adoptions are unscored or unmatched, the primary endpoint is refused. The
benchmark has its own 10 percent stop, which touches only its description.

What is committed. Each score file holds identifiers, half-years, SHA-256 hashes of the title and
abstract text, g, e, p, d, errors and attempt counts. It holds no paper text. The prompt text stays
in untracked partial files under `evals/.work`. A manifest records each score file's SHA-256.

## 7. Endpoints

Matched AUC. For a score s, each adoption a contributes the share of its controls it beats, a tie
counting one half. The matched AUC is the mean of that share over adoptions, so every adoption
weighs the same. It compares each adoption only with candidates from its own repository and its own
half-year window.

The registered test is a repository-level sign-flip test. Each repository contributes the sum over
its adoptions of the value minus the null. Under the null those sums are symmetric about zero. So
10,000 random flips of their signs, seed 20261211, give the reference distribution. The test is
one-sided at 0.025 in each direction. The draft used a percentile bootstrap instead. The review of
the draft measured its false-pass rate at about 3 percent with this few repositories. The
sign-flip test is exact when the sums are symmetric.

The reported interval is a 95 percent percentile interval from 10,000 bootstrap resamples of
repositories, seed 20261210. A resampled repository brings all its adoptions and their controls.
The interval describes the estimate. It does not decide.

Primary: the matched AUC of the rescore e, on the primary population, against 0.5.
- Pass: the one-sided p-value above 0.5 is at most 0.025.
- Below: the one-sided p-value below 0.5 is at most 0.025.
- Otherwise the result is not demonstrated.

Secondary, reported whatever the primary shows. Each gets the same test and interval, with no
adjustment for multiplicity. None can rescue a failed primary.

1. The primary statistic on primary adoptions committed on or after 2023-10-01. This removes
   adoptions the rescorer may have seen.
2. The matched AUC of the composite score, g first and e breaking ties, on primary adoptions
   committed on or after 2025-08-01. That date follows the gate model's training data. The
   product's admission decision is a threshold on this order. Within a gate level the product
   orders by the ranker's score, and it computes e only for g = 2.
3. The primary statistic on primary adoptions of papers first submitted on or after 2023-10-01,
   against controls also first submitted on or after that date. This removes papers the rescorer
   could have known at all.
4. The shown-rate difference on the population of secondary 2, against 0. It is the share of
   adoptions with d = shown, minus the mean over adoptions of the share of their controls with
   d = shown.

Descriptive, with no test:

- the primary statistic with both arms restricted to g = 2, the only papers the product rescored.
  It conditions on the gate's output, so the gate's recognition can reach it;
- the primary statistic on all usable walked adoptions, own work included;
- the benchmark cohort's primary statistic;
- reach: the share of primary adoptions that are in their repository's top 50, and in its full
  pool;
- the primary statistic on adoptions whose window radius is at most one half-year;
- the distributions of window radius and control offset.

The paper reports the primary result, secondaries 1 and 3, and reach. Everything else is recorded
in `evals/RESULTS.md` and `evals/s1/result.json`.

## 8. Power

Computed before any data, with a normal approximation. With about four or more controls per
adoption, the Hanley-McNeil standard error is inflated by the design effect of 1.555 measured on the
adoption pool (NR-61). That design effect belongs to a different estimator, so the figures are
approximate. With about 20 effective repositories, the sign-flip test is a little less powerful
than this approximation says.

| true matched AUC | primary (95 in 33) | secondary 1 (61 in 24) | secondary 3 (33 in 12) |
|---|---|---|---|
| 0.58 | 0.48 | 0.33 | 0.20 |
| 0.60 | 0.66 | 0.48 | 0.29 |
| 0.62 | 0.82 | 0.63 | 0.39 |
| 0.65 | 0.95 | 0.82 | 0.56 |

The standard error of the primary statistic is about 0.042. Its smallest value detected with 80
percent power is about 0.62. For secondary 1 it is about 0.65, and for secondary 3 about 0.70.
Secondaries 2 to 4 are small, so a result there that is not demonstrated is weak evidence of no
effect.

## 9. Prediction

Recorded before any data. The primary statistic falls in [0.52, 0.66], with a point prediction of
0.58. At 0.58 the primary passes about half the time.

The basis is NR-57. On same-pool controls in 9 benchmark repositories, the primary judge accepted
0.657 of adoptions and 0.514 of controls. As a binary score that is a matched AUC of about 0.57,
with an interval of [0.48, 0.66]. NR-57 has two known defects. Its control prompts printed
versioned identifiers, which marked the arm. Its controls were published before T0, unlike S1's.
The rescore is a weaker model than that judge. Its score is continuous, though, which breaks ties.
The prediction plays no part in the test.

## 10. Consequences, fixed in advance

- The analysis is refused, or not complete by 2027-01-13 23:59 UTC. S1 supports no claim. Any
  paper that mentions S1 says it was registered and not completed, and why.
- The primary passes. The paper may say this. On held-out repositories, the measured system's
  rescore stage, applied to every candidate the measured retrieval returns today for the
  repository as it stood at T0, ranks the papers the repository later adopted above the others.
  No LLM judge is in the label. The paper must also say four things. The result concerns
  ordering, not the level of usefulness. It says nothing about the comparison with an agent. The
  product applies the rescore only to the gate's score-2 band in its 15-paper window. If secondary
  1 or secondary 3 does not pass, the pass cannot be separated from what the rescorer could have
  learned before its cutoff. The Opus 5.5 arm is then put to the author.
- The primary is not demonstrated. The paper says the system shows no demonstrated discrimination
  against adoption on held-out repositories. It must add that this cannot separate a scorer that
  does not discriminate from two other causes. The controls may be good papers the repository never
  got to. There may be too few repositories.
- The primary is below. The rescore prefers candidates the repository did not adopt. That is
  reported as found.

Any paper that reports S1 reports its primary result in these words. The result is recorded in
`evals/RESULTS.md` whatever is submitted.

## 11. What S1 cannot establish

1. That the adopted paper was the best one. A control may be a better paper that the maintainers
   never saw or had no time for. Such controls pull the AUC toward 0.5. Other forces push it up.
   A scorer may recognise well-known papers, which repositories adopt. A paper may name the
   repository, so a scorer could match it on identity. Only 2 of the 95 primary adoptions name
   their repository in the title or abstract, and one of those is a coincidence. The two arms
   were also found differently, which can move the AUC either way.
2. That the ordering is specific to the repository. A scorer that preferred well-known or
   well-written papers would also pass.
3. Anything about the level of usefulness, or about the comparison with an agent.
4. Freedom from recognition by the gate. Haiku 4.5's training data runs to July 2025, after most
   adoptions. The primary endpoint uses only the rescore for this reason. The gate enters only
   through secondaries 2 and 4, after the gate model's cutoff.
5. Freedom from fame. A model may recognise a famous paper from before its cutoff. Secondary 3
   removes papers the rescorer could have known at all.
6. Freedom from the rescorer's view of the repository. For the 34 primary adoptions committed
   before 2023-10-01, it may have seen the repository cite the paper. Secondary 1 removes them. For
   8 more, in 6 repositories, T0 precedes the cutoff, so the rescorer may have seen some of the
   repository's development after T0.
7. Freedom from the hypothesis writer's knowledge. Haiku 4.5 writes the HyDE hypotheses and may
   know what the repository became after T0. That can change which candidates enter the pool. It
   cannot change any score.
8. Transfer to repositories without a literature. The walked cohort qualified on citing at least
   three arXiv papers at T0. The label reads arXiv and Hugging Face links only.
9. Retrieval quality. The adoptions are scored whether or not retrieval found them. Reach is
   reported only as a description.
10. That the categories rule matches what a user would set. It is a mechanical stand-in for the
    benchmark's hand-written lists.

## 12. Disclosures

- The walked adoptions were judged by LLM judges in NR-61, NR-62 and NR-69. S1 uses none of those
  verdicts. No S1 rule was chosen by looking at them.
- One pool (`aangelopoulos/ppi_py`) was built as a smoke test on 2026-12-10, under code not yet
  committed. It was deleted and built again in the full run. Nothing was scored.
- Each pool file's `code_commit` is the repository's HEAD when the file was written. The process
  that built all 60 started at commit d823178, and the branch moved on while it ran. The pool code
  at the registration commit differs from d823178's in two error messages. It also differs in one
  refusal, of fewer than four hypotheses, that never fired: every pool has four.
- Both arms are scored on the latest arXiv version. A paper revised after its adoption is scored
  as revised.
- T0 is the last commit before a date in HEAD's history. That commit can sit on a side branch.
  The working tree at that commit is what S1 reads.
- Two primary adoptions have no recovered adoption commit. Section 2 dates them by their T0
  commit. That puts one in secondary 1 and leaves the other out.

## 13. Deviations

This section is append-only. Each entry gives the date, what changed, and why. It also lists which
pool and score files existed at the time. A bug fixed after any score exists is reported with the
result both before and after the fix. Every entry is committed before `analyze` runs, and
`analyze` records the commit it ran at.

No deviations yet.

## 14. Runbook

All commands run from the repository root with the project's own virtual environment.

1. `python evals/s1_adoption.py cohort`: write `evals/s1/cohort.json`, the cohort with its
   population flags. No network.
2. `python evals/s1_adoption.py ownwork`: fetch the adoptions' metadata, read each clone's
   contributors, and write `evals/s1/own_work.json`. No scorer is called. After the hand check,
   `cohort` runs again to apply it and the overrides.
3. `python evals/s1_adoption.py pools`: clone, check out T0, apply the category rule, write the
   hypotheses, and build and rank each pool. Writes `evals/s1/pools/<repo>.json`. No gate or
   rescore call is made.
4. Registration: this file with DRAFT removed, merged to main together with the code and the
   committed inputs of steps 1 to 3. From here on, sections 1 to 12 change only through section 13.
5. `python evals/s1_adoption.py score`: the gate and rescore calls, rerun until nothing that can be
   retried is missing or the deadline passes. Writes `evals/s1/scores/<repo>.json` and the manifest.
6. `python evals/s1_adoption.py analyze`: section 7, written to `evals/s1/result.json` and recorded
   in `evals/RESULTS.md`.

Expected cost: about $4 for the gate and under $1 for the rescore, about 3,000 items each. The
hypotheses cost a few cents.
