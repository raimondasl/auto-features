<!--
REGISTERED 2026-12-11. Binding from the commit on main that removed the draft markers here and in
the status line.

Binding means: the population, the control rule, the scorers, the endpoints, the analysis code and
the consequences below are fixed from that commit. S1 makes no gate or rescore call before it.
`evals/s1_adoption.py score` refuses to run until four things hold. The file on main has no draft
marker. The working copy matches it. The working tree is clean and contained in main. Every frozen
input is committed.

Building the candidate pools makes no gate or rescore call. It calls the hypothesis generator,
which reads only the repository. The pools were built before registration and are committed with
it (section 4).
-->

# Pre-registration: S1, same-pool adoption test of the measured system

File: `evals/PREREG-s1-same-pool-adoption.md`. Status: REGISTERED 2026-12-11.

## 0. Why this exists

Every quality figure in the paper so far is agreement with an LLM judge. The reviews of the first
submission objected to that. They also objected to the lack of held-out repositories. Human labels
are not available.

S1 needs neither a judge nor a human in the label. The label is adoption: a paper that a
repository newly cited in its documentation within about two years (section 1 gives the filters).
That label comes from git history. The scorers are the measured system's own two scoring stages.
So S1 asks one question with no LLM in the label:

> Given a repository as it stood at T0, does the measured system's rescore stage score the papers
> the repository went on to adopt, other than its contributors' own, above the candidates nearest
> them in date among the top 50 that the measured retrieval and ranker return for it?

S1 answers part of each objection. It does not validate the judges behind the paper's net@2
comparison. It cannot include repositories without a bibliography.

Terms. NR-xx names an entry in `evals/RESULTS.md`. The measured runs are its `pool-cut100` arms made
before commit 5cb1ffc. They ran the configuration behind the paper's numbers. net@2 is the paper's
judge-based quality metric. Same-pool means the controls come from the candidate list that the
measured system built for the same repository. An agent means the agent baseline that the paper
compares against.

The walked repositories are held out. The 52 walked repositories come from a pool registered on
2026-09-02. They were walked on 2026-09-05, in the order set by the NIST randomness beacon pulse of
2026-09-04T00:00Z. The walk came after the system's configuration was fixed. None of them was used
to develop, tune or select any part of the system.

S1 has a deadline. OpenAI shuts down gpt-4o-mini, the rescorer, on 2027-01-14. Every rescore call
must be made by 2027-01-13 23:59 UTC. After that this test cannot be run on the measured system.

## 1. The label

Adoption is `ids_v2(HEAD) - ids_v2(T0)`, as defined and mined under
`evals/PREREG-judge-validity-pool.md` (sections 1 to 3). That registration's filters apply. They
remove self-citation files, papers too new to adopt by HEAD, reverse-citation paths and
repositories with no bibliography at T0.

T0 is the last commit on or before the pinned HEAD's date minus 720 days, as the adoption rows
record it. In the walked cohort the realised adoption windows run from 720 to 917 days, counted
between the dates the cohort records.

S1 re-mines nothing. It takes the positives exactly as `judge_validity_pool.analysis_set` selects
them. They are flagged usable by that study, come from a repository with a bibliography at T0, fall
inside the per-repository cap of 8, and are counted once. The walked rows are the ones that study
committed. The benchmark rows are re-derived from the untracked `evals/.work/adoptions-v2.json`.
Both are frozen in `evals/s1/cohort.json`.

S1 adds one filter. Some repositories keep a page that lists papers using the repository. Those
papers cite the repository, so they are not adoptions. The inherited reverse-citation filter
misses three such file names in this cohort. An adoption is dropped if every HEAD occurrence of its
identifier is in a path that matches one of two patterns, in any case. One is `paper` or `papers`
followed by `using`, joined by a space, a hyphen, an underscore or nothing. The other is a file name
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

Own work. An adoption is own work if a contributor to the repository wrote it. It counts as own work
if either of two things holds.

- One of its arXiv authors matches a contributor.
- Its title or abstract links to the repository owner's GitHub account.

A contributor is a git name with at least three commits up to HEAD. Commits are counted per git
name, so a person who used two names is counted under each. An author matches a contributor in one
of three ways.

- The names have the same tokens in any order, after accents are stripped and initials dropped.
- The git name, letters only, is the author's tokens joined in some order.
- The contributor's e-mail local part, letters only, is the author's tokens joined in some order.

An author left with fewer than two tokens never matches. The last two ways apply only to authors
with two or three tokens.

The rules' output is `evals/s1/own_work.json`. For each decision it lists the matches and the way
each one matched. It holds no e-mail address.

Before registration, Claude Opus 5.5 agents checked the 148 usable walked adoptions. They compared
each paper's arXiv authors with the repository's contributors. A second, independent agent
verified each correction. No person took part. The check corrected 6 decisions, all from external
to own work. In five, the contributor's git name was a handle or a surname alone. In the sixth, the
arXiv name had a middle name that the git name lacks. The corrections are in
`evals/s1/own_work_overrides.json`, each with its reason. No automatic match was overturned. An
adoption whose status is unknown is never counted as external.

Own work is left out of the primary population. A maintainer adopts their own paper for reasons
the scorers cannot see. Such a paper often describes the repository itself. A scorer could then
match it on identity rather than fit.

Usable walked adoptions are those that are not on a reverse-citation page and not in an excluded
repository. The primary population is every usable walked adoption that is not own work.

The rescorer's published knowledge cutoff is 2023-10-01. Of the 95 primary adoptions, 34 (in 10
repositories) do not count as committed on or after it. Of those, 33 were committed before it. One
has no recovered adoption commit. Its T0 precedes the cutoff. For all 34, the rescorer may have
seen the repository cite the paper. Secondary endpoint 1 leaves them out.

An adoption counts as committed on or after a date if its adoption commit is. If no adoption commit
was recovered, it counts only if its T0 commit is on or after that date. This is a convention,
because an adoption commit can predate T0 (section 1). Unknown never counts as after.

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
`evals/s1/excluded_repositories.json`. The counts above are then restated. All 60 pools were built,
so the list is empty.

After registration, a repository may be excluded only if it cannot be scored. That means its T0
checkout cannot be made again, or its repository description no longer matches the pool's hash. A
repository with a score file is never excluded. Such an exclusion is a deviation (section 13). The
cohort file is not rebuilt then. So the repository's primary adoptions count as lost under the
primary-adoption stop (section 6).

## 3. The system under test

The measured system is the configuration of the measured runs, run by this repository's own code at
the registration commit. The product means the deployed decision behaviour. Section 6 compares it
with what S1 does.

The modules on the measured path are `triage`, `finescale`, `profiler`, `hyde`, `collector`,
`ranker`, `retrieval`, `llm_client` and `config`, with `evals/run_judge_eval.py` and
`evals/harness.py`.

The measured runs predate commit 5cb1ffc. Until then the Claude path sent no temperature. So the
gate and the hypothesis writer sampled at the API default of 1.0. On 2026-09-01, commit 5cb1ffc made
that path send temperature 0. S1 runs the gate at temperature 0. NR-55 re-ran the measured
configuration twice at temperature 0. The runs gave mean net@2 values of +5.49 and +5.51. The
measured run of 2026-08-30 gave +5.51. The rescorer was called at temperature 0 throughout, so the
primary endpoint is not affected.

Apart from 5cb1ffc, no commit after the measured runs changes a prompt, a flag default or a score
on the measured path. Later commits add provider options to `config` and `llm_client`. One adds the
`--rr-gate-*` flags to `run_judge_eval` (be986c7). Their empty defaults change nothing. Two make
a Claude call retry without temperature when the model rejects it (e6e6167, fb46d64). Haiku 4.5
accepts it. One changes error and rate-limit handling (78a3e53). One adds `primary_category` to the
collector, which the category rule below reads (6a1646d). One changes message text in `hyde`. On
2026-12-10, the change that added S1 moved `run_judge_eval`'s argument parser into `build_parser`
and `finalize_args` without changing a default.

The flags are those of the measured runs. `run_judge_eval`'s own parser reads them, so no default
is restated:

```
--sources arxiv --rr-all-time --rr-bigrams verified
--rr-hyde --rr-hyde-index evals/.work/hyde_index --rr-hyde-hypotheses 4 --rr-hyde-top-k 100
--rr-triage --rr-rerank --rr-hybrid --rr-finescale
--rr-pool 50 --rr-window 15 --rr-w-embedding 1.5 --rr-prose-chars 300
--rr-triage-model claude-haiku-4-5
```

- The gate is `claude-haiku-4-5` at temperature 0, scoring 0 to 3. The measured runs sampled it at
  1.0.
- The rescorer is `gpt-4o-mini`. Its score is the expected digit over its 0 to 9 token
  distribution. A frozen logistic in `reporadar.finescale` maps that to a probability.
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
  context. The other 17 came from the product's hypothesis generator. All were written at the API's
  default temperature, before 2026-09-01. Here each repository's four hypotheses are written once by
  the product's hypothesis generator (`hyde.generate_hypotheses`, `claude-haiku-4-5`, temperature
  0), from the T0 checkout. They are stored in the pool file and searched as pinned hypotheses.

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

The pool was built on 2026-12-10, from that day's arXiv search and the July 2026 index, for the
repository as it stood at T0. That is intended. Of the 95 primary adoptions, 29 were first submitted
in a later month than their T0. A pool restricted to papers before T0 would match those only to
older papers.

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

A candidate listed twice counts once. Only an eligible control with both a gate score and a
rescore enters a control window.

Each adoption a is matched by half-year. A paper's half-year is read from its arXiv identifier,
which encodes the month of first submission. Both arms are dated this way. The control window
starts at a's own half-year. If it holds fewer than four eligible controls, it widens by one
half-year on each side. It keeps widening until it holds at least four, or holds every eligible
control. Every eligible control in the final window is a control for a. There is no sampling and no
seed.

The control window has no cap. For each endpoint, the result records how many adoptions ended at
each radius. It also records the sorted list of their controls' mean offsets in years.

An adoption with no eligible control is unmatched. It is listed and counts as lost under the
primary-adoption stop (section 6).

An adoption that is itself in r's top 50 is scored once, as an adoption. The same paper can be an
adoption in one repository and a control in another. Each repository is matched on its own.

## 6. Scoring

Every adoption and every eligible candidate is scored the same way.

- Both arms are fetched by one path, `reporadar.collector.collect_by_ids`. HyDE candidates take
  the same path into the pool. Both arms get the latest arXiv version.
- Both arms are shaped by one function, `judge_validity_pool.judgeable_item`. It strips version
  suffixes and normalises whitespace the same way for both. The product scores the collector's text
  without that normalisation. So S1's prompts differ from the product's in whitespace. Both prompts
  cut the abstract at 1,500 characters. For a few long abstracts, S1's cut therefore falls a few
  characters later. Before any call, the run checks that every identifier has no version suffix and
  that every title and abstract is normalised. Neither prompt prints the identifier.
- The repository is described by the profile of the T0 checkout, built as the measured gate builds
  it (`--rr-prose-chars 300`, prose taken from the start of the README). Its hash must equal the one
  in the pool file.
- One gate call, `triage.score_actionability`, gives g in {0, 1, 2, 3}.
- One rescore call, `finescale.score_paper`, gives e in [0, 9] and p, the probability that the
  paper is actionable.
- An adoption that cannot be fetched, has no abstract or has a withdrawal notice is not scored. It
  is listed and counts as lost.

The product rescores only the gate's score-2 band, inside its 15-paper display window. S1 rescores
every item. The primary endpoint asks how the rescore orders papers. That needs a score for every
paper. Section 7 also describes the band alone.

The decision d is the product's per-paper admission rule: shown if g = 3, or if g = 2 and p >= 2/3.
The product also limits what it shows to the 15 highest after reranking. S1 applies neither the
rerank nor the display window. The display window cannot be applied to adoptions outside the top
50.

Retries, stops and the deadline:

- A call that returned a parseable score is never repeated.
- Only one run of `score` is live at a time. A lock file enforces it.
- Each run of `score` asks once for every missing score, then once more in a retry pass.
- A call that failed in transport, hit a rate limit, timed out or returned no parseable score may
  be asked again by a later run.
- Progress is saved after every call. An interrupted run resumes without repeating a call that
  succeeded.
- A run stops when 12 calls in a row fail for one repository during its first pass. Gate and
  rescore calls count together, so a success on either resets the count.
- A run also stops when a provider reports that it is unavailable.
- A run stops at 15,000 model calls. The cap is per run. At most about 4,900 calls are expected in
  all.
- No call is made after 2027-01-13 23:59 UTC.
- An interrupt stops a run too. A repository that is being scored stops at its next call. No other
  one starts. The run waits for the running repositories before it writes anything.
- However a run ends, it writes the score files from every call it made. The exceptions are a killed
  process and a second interrupt while the run waits. Such a run can leave calls only in the partial
  files. A call still running when it ends can be lost. A later run may then ask it again. A later
  run that covers a repository writes its calls to its score file, if that run starts before the
  deadline. A killed run also leaves its lock file. That file is removed by hand once no run is
  live.
- Each run appends an entry to the manifest's run log. The entry gives the run's start and end, the
  repositories it covered, its call count, its unscored and retriable items, its missing adoptions,
  and its stop reason. A stop reason names an error by its type only. A run finishes when it
  records no stop reason.
- If a repository that a run has scored can no longer be prepared, `score` refuses. Its partial
  file may be lost, its T0 checkout may fail, or its description may no longer match the pool's
  hash. Later runs leave it out with `--only`, naming every other repository that is not excluded.
  Each such run is a deviation (section 13). The repository's score file stands as last written.
  After registration, `--only` is used for nothing else.
- Scoring ends after the first run that finishes with no retriable item left, or after the second
  run that finishes, whichever comes first. A run counts only if it finishes and covers every
  repository that is not excluded, apart from those left out under the rule above. If a stop below
  would still fire then, runs continue until it would not, or until the deadline.
- `status` shows whether each stop below would fire. It reads which scores exist, never their
  values.
- `analyze` runs once, after scoring ends. It makes no call, so it may run after the deadline. Any
  other run of `analyze` on real scores is a deviation (section 13).

Two stops guard the analysis.

- The walked-items stop. Items are counted in every walked repository that has a score file. They
  are its adoption rows, reverse-citation rows included, and the candidates that pass every rule
  of section 5. An adoption that could not be fetched counts as unscored. If more than 10 percent
  of these items lack a gate score or a rescore, every walked endpoint is refused.
- The primary-adoption stop. If more than 10 percent of the primary adoptions are unscored or
  unmatched, the primary endpoint is refused. Such adoptions are called lost.

The benchmark has its own 10 percent items stop, which touches only its description. A refused
endpoint records its reason. A primary refused by the primary-adoption stop also lists the
adoptions it lost. A refused endpoint records no estimate, interval or test. When the primary is
refused, so are the secondaries and the descriptions of walked adoptions. Reach and the benchmark
description are still recorded.

Apart from uncommitted files (below), `analyze` refuses to run at all, and writes no result, in four
cases. A repository that is not excluded has no score file. A score file does not match the
manifest, or was made from another pool. A score file was written by no logged run. An excluded
repository was scored. Each case is a fault in the files, not a result. Its repair is a deviation
(section 13). A repository that has no score file and cannot be scored is excluded under section 2.
Its primary adoptions then count as lost.

What is committed. Each score file holds identifiers, half-years, SHA-256 hashes of the title and
abstract text, g, e, p, d, the types of any errors, and attempt counts. It holds no paper text and
no model reply. The prompt text stays in untracked partial files under `evals/.work`. The manifest
records the SHA-256 of each score file and the log of runs. Each run hashes only the score files it
wrote. The manifest holds no paper text and no model reply. The score files and the manifest are
committed after scoring ends and before `analyze` runs. `analyze` refuses to run on uncommitted
ones. Committing them is not a deviation.

## 7. Endpoints

Matched AUC. For a score s, each adoption a contributes the share of its controls it beats, a tie
counting one half. The matched AUC is the mean of that share over adoptions, so every adoption
weighs the same. It compares each adoption only with controls from its own repository and its own
control window.

The registered test is a repository-level sign-flip test. Each repository contributes the sum, over
its adoptions, of each adoption's value minus the null value. The null value is 0.5 for a matched
AUC and 0 for secondary 4. The null hypothesis is that, within each repository, the scores of the
adoptions and of their controls are exchangeable. Under it, a matched AUC's repository sums are
symmetric about zero. So 10,000 random flips of their signs, seed 20261211, give the reference
distribution. The test is one-sided at 0.025 in each direction. It is exact for the matched AUC if
the repositories are independent. A few papers are controls in more than one repository. So the
repositories are not quite independent. For secondary 4 the sums are skewed when few items are
shown, so its test is approximate. An earlier draft of this registration used a percentile bootstrap
as the test. Its review measured that bootstrap's false-pass rate at about 3 percent with so few
repositories.

The reported interval is a 95 percent percentile interval from 10,000 bootstrap resamples of
repositories, seed 20261210. A resampled repository brings all its adoptions and their controls.
The interval describes the estimate. It does not decide.

Primary: the matched AUC of the rescore e, on the primary population.

- Pass: the one-sided p-value for an AUC above 0.5 is at most 0.025.
- Below: the one-sided p-value for an AUC below 0.5 is at most 0.025.
- Otherwise the primary is not demonstrated.

Secondary, reported whatever the primary shows, unless the primary is refused. Each gets the same
test and interval, with no adjustment for multiplicity. None can rescue a failed primary. Each is
named by its key in `evals/s1/result.json`.

1. `rescore_auc_adopted_after_rescorer_cutoff`: the primary statistic on primary adoptions
   committed on or after 2023-10-01. This removes adoptions the rescorer may have seen.
2. `composite_auc_after_gate_cutoff`: the matched AUC of the composite score, g first and e
   breaking ties, on primary adoptions committed on or after 2025-08-01. That date follows the gate
   model's training data. The product's admission decision is a threshold on this order. Within a
   gate level the product orders by the ranker's score. It computes e only for g = 2.
3. `rescore_auc_paper_after_cutoff`: the primary statistic on primary adoptions of papers first
   submitted on or after 2023-10-01, against controls also first submitted on or after that date.
   This removes papers the rescorer could have known at all.
4. `shown_rate_difference_after_gate_cutoff`: the shown-rate difference on the population of
   secondary 2, against 0. It is the share of adoptions with d = shown, minus the mean over
   adoptions of the share of their controls with d = shown.

Descriptive, with no test:

- The primary statistic with both arms restricted to g = 2, the only papers the product rescores.
  It conditions on the gate's output, so the gate's recognition can reach it (section 11).
- The primary statistic on all usable walked adoptions, own work included.
- The primary statistic on all 31 benchmark adoptions. The rules mark 7 of them as own work. The
  check of section 2 did not cover those flags.
- Reach: the share of primary adoptions that are in their repository's top 50, and in its full
  pool.
- The primary statistic on adoptions whose control window radius is at most one half-year.
- For each endpoint, the counts of adoptions by window radius and the controls' mean offsets.

The paper reports the primary result, secondaries 1 and 3, and reach. Secondary 3 is reported with
its power at the predicted 0.58, which is 0.20. Everything else is recorded in `evals/RESULTS.md`
and `evals/s1/result.json`.

## 8. Power

Computed before any data, with a normal approximation. The standard error is taken under the null.
It is 0.042 for the primary and scales with one over the square root of the adoption count. That is
the Hanley-McNeil standard error at an AUC of 0.5 with four controls per adoption, with its variance
multiplied by the design effect of 1.555, rounded up. That design effect is GPT-5.5's on the
adoption pool (NR-61). It belongs to a different estimator, so the figures are approximate. With
about 20 effective repositories, the sign-flip test is a little less powerful than this
approximation says.

| true matched AUC | primary (95 in 33) | secondary 1 (61 in 24) | secondary 3 (33 in 12) |
|---|---|---|---|
| 0.58 | 0.48 | 0.33 | 0.20 |
| 0.60 | 0.66 | 0.48 | 0.29 |
| 0.62 | 0.82 | 0.63 | 0.39 |
| 0.65 | 0.95 | 0.82 | 0.56 |

The smallest primary value detected with 80 percent power is about 0.62. For secondary 1 it is
about 0.65, and for secondary 3 about 0.70. Secondaries 2 to 4 are small. A result there that is
not demonstrated is weak evidence of no effect.

## 9. Prediction

Recorded before any data. The primary statistic falls in [0.52, 0.66], with a point prediction of
0.58. At 0.58 the primary passes about half the time.

The basis is NR-57. On same-pool controls in 9 benchmark repositories, NR-57's GPT-5.5 judge
accepted 0.657 of adoptions and 0.514 of controls. As a binary score that is a matched AUC of about
0.57, with an interval of [0.48, 0.66]. NR-57's Sonnet 5 judge gives about 0.62. NR-57 has two known
defects. Its control prompts printed versioned identifiers, which marked the arm. Its controls were
published before T0, unlike S1's. The rescorer is a weaker model than either judge. Its score is
continuous, though, which breaks ties. The prediction plays no part in the test.

## 10. Consequences, fixed in advance

- The analysis refuses the primary through either stop in section 6. S1 then supports no claim. No
  secondary or descriptive is reported as a finding. Any paper that mentions S1 says it was
  registered and not completed, and why.
- The primary passes. The paper may say this. On held-out repositories, the measured system's
  rescore stage scored the papers a repository later adopted, other than its contributors' own,
  above their matched controls more often than chance. The controls were the eligible papers among
  the top 50 that the measured retrieval and ranker returned on 2026-12-10, for the repository as it
  stood at T0. Each adoption was compared only with the controls nearest it in date. No LLM judge is
  in the label. The paper must also say five things.
  - Own work was left out by a rule and an LLM check. That is 53 of the 148 usable adoptions.
  - The result concerns ordering, not the level of usefulness.
  - A scorer that preferred well-known or well-written papers would also pass.
  - The product applies the rescore only to the gate's score-2 band, in its 15-paper display
    window.
  - S1 says nothing about the comparison with an agent.

  If secondary 1 or secondary 3 does not pass, the paper must say one more thing. The pass cannot
  then be separated from what the rescorer could have learned before its cutoff.
- The primary is not demonstrated. The paper says this. On held-out repositories, the measured
  system's rescore stage did not demonstrably score the papers a repository adopted, other than its
  contributors' own, above their matched controls. The paper must add that this has three possible
  causes. The rescore stage may not tell adopted papers from controls. The controls may be good
  papers the repository never got to. There may be too few repositories.
- The primary is below. The paper says this. On held-out repositories, the measured system's
  rescore stage scored the papers a repository adopted, other than its contributors' own, below
  their matched controls more often than chance. That is reported as found.

Any paper that reports S1 reports its primary result in these words. The result is recorded in
`evals/RESULTS.md` whatever is submitted. Any further analysis that S1's result suggests needs its
own registration, bound before any of its calls. It cannot change how S1 is reported.

## 11. What S1 cannot establish

1. That the adopted paper was the best one. A control may be a better paper that the maintainers
   never saw or had no time for. Such controls pull the AUC toward 0.5. Other forces push it up. A
   scorer may recognise well-known papers, which repositories adopt. A paper may name the
   repository, so a scorer could match it on identity. Only 2 of the 95 primary adoptions name
   their repository in the title or abstract. One of those is a coincidence. The two arms were also
   found differently, which can move the AUC either way.
2. That the ordering is specific to the repository. A scorer that preferred well-known or
   well-written papers would also pass.
3. Anything about the level of usefulness, or about the comparison with an agent.
4. Freedom from recognition by the gate. Haiku 4.5's training data runs to July 2025, after most
   adoptions. The primary endpoint uses only the rescore for this reason. The gate still reaches it
   in one way: an item counts only if both scores came back. The gate's scores enter secondaries 2
   and 4 and the band-only description. Secondaries 2 and 4 keep only adoptions committed after the
   gate model's cutoff. The gate may still know the papers themselves.
5. Freedom from fame. A model may recognise a famous paper from before its cutoff. Secondary 3
   removes papers the rescorer could have known at all.
6. Freedom from the rescorer's view of the repository. For the 34 primary adoptions that do not
   count as committed on or after 2023-10-01, it may have seen the repository cite the paper.
   Secondary 1 removes them. For 8 more, in 6 repositories, T0 precedes the cutoff. So the rescorer
   may have seen some of the repository's development after T0.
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

- The walked adoptions were judged by LLM judges in NR-61, NR-62 and NR-69. S1's label, rules and
  test use none of those verdicts. Section 8's design effect was computed from NR-61's. No S1 rule
  was chosen by looking at them.
- The own-work check of section 2 was made by LLM agents, not by a person. Each of its 6
  corrections moves one adoption out of the primary population.
- One pool (`aangelopoulos/ppi_py`) was built as a smoke test on 2026-12-10, under code not yet
  committed. It was deleted and built again in the full run. Nothing was scored.
- Each pool file's `code_commit` is this project's git HEAD when the file was written. A `+dirty`
  suffix, on 7 files, means tracked files had uncommitted changes at that moment. The process that
  built all 60 started at commit d823178. The branch moved on while it ran. Only S1's own files
  changed in that time. The process had read them at its start, or never reads them.
- The pool code at the registration commit differs from d823178's in its error messages and in five
  other ways. None of them fired. None changes a byte of a pool. The hypothesis check now refuses
  only an empty list, where d823178 refused fewer than four. Every pool has four. The cohort reader
  also refuses rows that disagree about HEAD. A failed build is recorded for any exception. Files
  are written through a temporary file. `code_commit` now decodes git's output as UTF-8 and stops if
  git fails.
- Both arms are scored on the latest arXiv version. A paper revised after its adoption is scored
  as revised.
- T0 is the last commit on or before a date in HEAD's history. That commit can sit on a side
  branch. The working tree at that commit is what S1 reads.
- Two primary adoptions have no recovered adoption commit. Section 2 dates them by their T0 commit.
  That puts one in secondary 1 and leaves the other out. An adoption commit can predate T0 (section
  1). So the one in secondary 1 may have been committed before the cutoff.

## 13. Deviations

This section is append-only. Each entry gives the date, what changed, and why. It also lists which
pool and score files existed at the time. A bug fixed after any score exists is reported with the
result both before and after the fix. Every entry is committed before `analyze` runs. `analyze`
records the commit it ran at.

No deviations yet.

## 14. Runbook

All commands run from the repository root with the project's own virtual environment.

1. `python evals/s1_adoption.py cohort`: write `evals/s1/cohort.json`, the cohort with its
   population flags. No network.
2. `python evals/s1_adoption.py ownwork`: fetch the adoptions' metadata, read each clone's
   contributors, and write `evals/s1/own_work.json`. No scorer is called. After the check of
   section 2, `cohort` runs again to apply it and the corrections.
3. `python evals/s1_adoption.py pools`: clone, check out T0, apply the category rule, write the
   hypotheses, and build and rank each pool. Writes `evals/s1/pools/<repo>.json`. No gate or
   rescore call is made.
4. Registration: this file with its draft markers removed, merged to main together with the code
   and the committed inputs of steps 1 to 3. From here on, the header and sections 0 to 12 change
   only through section 13.
5. `python evals/s1_adoption.py score`: the gate and rescore calls, run as section 6 says until
   scoring ends. Writes `evals/s1/scores/<repo>.json` and the manifest.
6. Commit the score files and the manifest. Then `python evals/s1_adoption.py analyze`: section 7,
   written to `evals/s1/result.json` and recorded in `evals/RESULTS.md`.

Expected cost: about $3 for the gate and under $1 for the rescore, for at most about 2,450 items.
Those are the 188 adoption rows and the 2,263 top-50 candidates that pass the citation and age
rules. The hypotheses cost a few cents.
