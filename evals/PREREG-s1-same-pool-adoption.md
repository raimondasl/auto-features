<!--
DRAFT, 2026-12-10. Not binding until the word DRAFT is removed in a commit on main.

Binding means: the population, the control rule, the scores, the endpoints, the analysis code and
the consequences below are fixed from that commit. No gate or rescore call is made on any cohort
paper before it. Building the candidate pools calls neither scorer, so it may start earlier; its
log records when it ran.
-->

# Pre-registration: S1, same-pool adoption test of the published system

File: `evals/PREREG-s1-same-pool-adoption.md`. Status: DRAFT, 2026-12-10.

## 0. Why this exists

Every quality figure in the paper so far is agreement with an LLM judge. The reviews of the first
submission objected to that, and to the lack of held-out repositories. Human labels are not
available.

S1 needs neither a judge nor a human. The label is adoption: a paper a repository newly cited in its
documentation within 24 months. That label comes from git history. The scorers are the published
system's own two scoring stages. So S1 asks one question with no LLM in the label:

> Given a repository as it stood at T0, does the published system score the papers it went on to
> adopt above the other candidates the system itself would have put in front of its gate?

The repositories are held out. The 52 walked repositories were enumerated on 2026-09-02 and walked
from 2026-09-04, after the system's configuration was fixed. None of them was used to develop,
tune or select any part of the system.

S1 has a deadline. OpenAI shuts down gpt-4o-mini, the rescorer, on 2027-01-14. Every rescore call
must be made by 2027-01-13. After that this test cannot be run on the published system.

## 1. The label

Adoption is `ids_v2(HEAD) - ids_v2(T0)` as defined and mined under
`evals/PREREG-judge-validity-pool.md` (sections 1 to 3). T0 is the pinned HEAD commit's date minus
24 months. S1 re-mines nothing. It uses the adoption rows exactly as that study committed them, and
the positives exactly as `judge_validity_pool.analysis_set` selects them: usable, not genesis,
inside the per-repository cap of 8, and counted once.

## 2. Population

Two cohorts. They are never pooled.

| cohort | repositories | adoptions | role |
|---|---|---|---|
| walked | 52 | 157 | held out; carries the primary endpoint |
| benchmark | 8 | 31 | development repositories; descriptive only |

The primary population is the walked adoptions that the rescorer cannot have seen in training.
gpt-4o-mini's published knowledge cutoff is 2023-10-01. An adoption is in the primary population if
its adoption commit (the first commit in the T0 to HEAD window that adds the identifier) is dated on
or after 2023-10-01. If no adoption commit was recovered, it is in the primary population only if
its T0 commit is itself dated on or after 2023-10-01, since then the whole window follows the
cutoff.

Counted on 2026-12-10, before any S1 data existed: 110 adoptions in 41 repositories. The largest
repository holds 8 (7.3 percent).

Two subsets are named in advance for the secondary endpoints:
- papers first submitted to arXiv on or after 2023-10-01 (identifier prefix `2310` or later):
  75 adoptions in 30 repositories, all inside the primary population;
- adoptions whose commit is dated on or after 2025-08-01, after the gate model's training cutoff of
  July 2025: 39 in 19 repositories.

## 3. The system under test

The system is the measured configuration, run by the repository's own code at the registration
commit. The modules on the measured path (`triage`, `finescale`, `profiler`, `hyde`, `collector`,
`ranker`, `retrieval`, `llm_client`, `evals/run_judge_eval.py`) last changed on 2026-09-13, and
those changes added provider options that the measured path does not use.

The flags are those of the measured runs, parsed by `run_judge_eval`'s own argument parser so that
no default is restated:

```
--sources arxiv --rr-all-time --rr-bigrams verified
--rr-hyde --rr-hyde-index evals/.work/hyde_index --rr-hyde-hypotheses 4 --rr-hyde-top-k 100
--rr-triage --rr-rerank --rr-hybrid --rr-finescale
--rr-pool 50 --rr-window 15 --rr-w-embedding 1.5 --rr-prose-chars 300
--rr-triage-model claude-haiku-4-5
```

- The gate is `claude-haiku-4-5` at temperature 0, scoring 0 to 3.
- The rescore is `gpt-4o-mini`, read as the expected digit over its 0 to 9 token distribution, and
  mapped to a probability by the frozen logistic in `reporadar.finescale`.

Two inputs that the benchmark set by hand need a rule for repositories it never saw:

- arXiv categories. The benchmark's `expected_categories` were written per repository. Here they
  are the primary categories of the arXiv papers the repository cited at T0 (extractor v2), at
  most three, most frequent first, ties broken alphabetically. Every cohort repository cites at
  least three papers at T0, which is how it qualified. The rule reads only T0 information.
- HyDE hypotheses. The benchmark pinned them per repository. Here each repository's four
  hypotheses are written once by the shipped generator, stored with the pool, and searched as
  pinned hypotheses.

Both rules are applied to both cohorts.

## 4. Repository state and candidate pool

For each cohort repository:

1. Clone it and check out the T0 commit recorded in the adoption rows. The working tree at T0 is
   the only view of the repository any stage gets.
2. Build the candidate pool with the measured retrieval: arXiv keyword search over all years, plus
   HyDE against the frozen dense index (3,106,925 papers, snapshot of July 2026).
3. Rank it with the measured ranker and keep the top 50. These 50 are the candidates the published
   system reads with its gate.

The pool is built now, from today's arXiv search and the July 2026 index, for the repository as it
stood at T0. That is intended. The adoptions themselves were published up to 2026, so a pool restricted to papers
before T0 could not contain a matched control for most of them.

## 5. Controls

A candidate is eligible as a control for repository r if it is in r's top 50 and:
- is not cited by r at T0 or at HEAD, under extractor v2 (the HEAD sets are the committed
  `evals/frame/pool/head_ids` files; the T0 sets are re-read from the T0 checkout);
- has an abstract (the shipped gate refuses to score a paper without one);
- received both a gate score and a rescore.

Each adoption a is matched by half-year. A paper's half-year is read from its arXiv identifier,
which encodes the month of first submission, the same way for both arms. The window starts at a's
own half-year. If fewer than four eligible candidates fall in it, it widens by one half-year on each
side, and again, until it holds at least four or holds every eligible candidate. Every eligible
candidate in the final window is a control for a. There is no sampling and no seed.

An adoption with no eligible control is unmatched. It is excluded and listed.

An adoption that is itself in r's top 50 is scored once, as an adoption.

## 6. Scoring

Every adoption and every eligible candidate is scored the same way:

- Both arms are fetched by one path (`reporadar.collector.collect_by_ids`, the path HyDE
  candidates take into the pool). Both are shaped by one function
  (`judge_validity_pool.judgeable_item`), which strips version suffixes and normalises whitespace
  the same way. The run checks every item for both before any call. Neither prompt prints the
  identifier.
- The repository is described by the profile of the T0 checkout, built as the measured gate builds
  it (`--rr-prose-chars 300`, prose taken from the start of the README).
- One gate call, `triage.score_actionability`, gives g in {0, 1, 2, 3}.
- One rescore call, `finescale.score_paper`, gives e in [0, 9] and p = P(actionable).
- The product rescored only the gate's score-2 band. S1 rescores every item, because the primary
  endpoint asks how the rescore orders papers, and that needs a score for every paper.
- A failed call is retried once, after the whole pass. A paper still unscored is dropped and
  listed. If more than 10 percent of a cohort's items remain unscored, the analysis stops and the
  failure is reported instead.

The decision d is the product's own rule: shown if g = 3, or if g = 2 and p >= 2/3.

## 7. Endpoints

Matched AUC. For a score s, each adoption a contributes the share of its controls it beats, a tie
counting one half. The matched AUC is the mean of that share over adoptions, so every adoption
weighs the same. It compares each adoption only with candidates from its own repository and its
own half-year window.

Uncertainty: a percentile interval from 10,000 bootstrap resamples of repositories, seed 20261210.
A resampled repository brings all its adoptions and their controls.

Primary: the matched AUC of the rescore e, on the primary population. It passes if the lower end of
its 95 percent interval is above 0.5.

Secondary, reported whatever the primary shows. None can rescue a failed primary.
1. The matched AUC of the composite score, g first and e breaking ties, on the primary population.
   This is the order in which the product decides.
2. The primary statistic on all 157 walked adoptions.
3. The primary statistic on adoptions of papers first submitted on or after 2023-10-01.
4. The shown-rate difference: the share of adoptions with d = shown, minus the mean over adoptions
   of the share of their controls with d = shown, on the primary population, with the same
   bootstrap.

Descriptive, with no interval read as a test:
- the benchmark cohort's primary statistic;
- the composite AUC on adoptions after the gate model's cutoff (section 2);
- reach: the share of adoptions that are in their repository's top 50, and in its full pool.

## 8. Power

Computed before any data. With 110 adoptions, about four or more controls each, and the design
effect of 1.555 measured on the adoption pool (NR-61), the standard error of the primary statistic
is about 0.039.

| true matched AUC | chance the interval excludes 0.5 |
|---|---|
| 0.58 | about 0.53 |
| 0.60 | about 0.73 |
| 0.62 | about 0.87 |
| 0.65 | about 0.97 |

The minimum detectable value at 80 percent power is about 0.61. More controls per adoption narrow
the interval only a little, because the adoptions dominate the variance.

## 9. Prediction

Recorded before any data. The primary statistic falls in [0.56, 0.70], with a point prediction of
0.62. The basis is NR-57: on same-pool controls in 9 benchmark repositories, the primary judge
accepted 0.657 of adoptions and 0.514 of controls. The rescore is a weaker model than that judge,
but it gives a continuous score.

## 10. Consequences, fixed in advance

- The interval excludes 0.5 from above. The paper may say that the published system's rescore
  ranks papers that held-out repositories later adopted above the other candidates the system
  retrieved for them, with no LLM judge in the label. It must also say that this is a lower bound
  (section 11, item 1), that it concerns ordering, not the level of usefulness, and that it says
  nothing about the comparison with an agent. The Opus 5.5 arm is then put to the author.
- The interval includes 0.5. The paper says the system shows no demonstrated discrimination against
  adoption on held-out repositories. It must add that this cannot separate a scorer that does not
  discriminate from controls that were good papers the repository never got to, or from too few
  repositories. The author decides whether the submission goes ahead without it.
- The interval excludes 0.5 from below. The rescore prefers candidates the repository did not
  adopt. That is reported as found.

## 11. What S1 cannot establish

1. That the adopted paper was the best one. A control may be a better paper the maintainers never
   saw or had no time for. Such controls pull the two arms together, so the AUC is a lower bound on
   discrimination.
2. Anything about the level of usefulness, or about the comparison with an agent.
3. Freedom from recognition by the gate. Haiku 4.5's training data runs to July 2025, after most
   adoptions. The primary endpoint uses only the rescore for this reason, and the composite is
   reported on the post-cutoff subset as a description.
4. Fame. A model may recognise a famous paper from before its cutoff, and repositories adopt famous
   papers. Secondary endpoint 3 removes papers the rescorer could have known at all.
5. Transfer to repositories without a literature. The cohort qualified on citing at least three
   arXiv papers at T0, and the label reads arXiv and Hugging Face links only.
6. Retrieval quality. The adoptions are scored whether or not retrieval found them. Reach is
   reported only as a description.
7. That the categories rule matches what a user would set. It is a mechanical stand-in for the
   benchmark's hand-written lists.

## 12. Runbook

All commands run from the repository root with the project's own virtual environment.

1. `python evals/s1_adoption.py cohort`: write `evals/s1/cohort.json`, the cohort with its
   population flags. No network.
2. `python evals/s1_adoption.py pools`: clone, check out T0, apply the category rule, write the
   hypotheses, build and rank each pool. Writes `evals/s1/pools/<repo>.json`. No scorer is called.
3. Registration: this file with DRAFT removed, merged to main together with the code that
   implements every step. From here on nothing in sections 1 to 10 changes.
4. `python evals/s1_adoption.py score`: the gate and rescore calls. Writes
   `evals/s1/scores/<repo>.json` and a manifest of their SHA-256 digests. Every call is made by
   2027-01-13.
5. `python evals/s1_adoption.py analyze`: section 7, written to `evals/s1/result.json`, recorded in
   `evals/RESULTS.md`.

Expected cost: about $3 for the gate and under $1 for the rescore, about 3,000 items each.
