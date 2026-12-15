# RepoRadar evaluation benchmark

## Which script re-derives which section of the paper

`paper/DRAFT.md` claims every quantitative result maps to a script here. This is that
mapping — written 2026-08-16, because the claim had been made for weeks against an index
that did not exist, which is the same unverifiable-assertion shape the paper spends §10
cataloguing. Each row is the script whose output the section's numbers come from; the
numbers themselves, with dates and costs, are in [RESULTS.md](RESULTS.md).

| paper section | scripts |
|---|---|
| §4.1 metric | `metrics.py` |
| §4.2 headline provenance | `run_judge_eval.py`, `noise_floor.py` |
| §4.3 benchmark, judge, baseline | `harness.py`, `judge.py`, `baseline.py`, `verify.py`, `build_fixtures.py` |
| §4.4 judge validity | `second_judge.py` (κ), `mine_adoptions.py` (adoption ground truth) |
| is the fine-scale stage right to withhold? (RESEARCH-scientific-software.md §19) | `second_judge_band.py` (~$3; Sonnet over all 324 score-2 band papers — the run that reversed §18.2's sign) |
| is a newly added source any good? (RESEARCH-scientific-software.md §21.2) | `second_judge_arm.py` (Sonnet over the papers an arm SHOWED, split by origin — within-arm, so no cross-session pairing) |
| why does a new source take half the digest? (RESEARCH-scientific-software.md §22.2) | `displacement_probe.py` ($0, judge-free; re-ranks a frozen pool under each absent-category mode) |
| is the 15-paper window too small? (RESEARCH-scientific-software.md §24) | `window_arm.py` (~$5-11; ranks 16-30 under both judges, kill check first) |
| why does gate-score 3 mean something different on scientific software? (RESEARCH-scientific-software.md §26) | `score3_mechanism.py` ($0 primary; refuted the tool-name mechanism §0 had asserted since §5) |
| does adding a source reorder the papers already there? (RESEARCH-scientific-software.md §27) | `rank_stability.py` ($0, judge-free; Kendall tau over the shared papers, with the cause isolated) |
| does the repo already citing a paper make it a dud? (RESEARCH-scientific-software.md §29) | `already_have.py` ($0; found the shipped already-cited rule is net-negative on the score-3 band) |
| do score-3 misfires propose no method? (RESEARCH-scientific-software.md §30) | `proposes_method.py` (~$0.40; NULL -- only 4 of 85 propose nothing, and my examples were mis-categorised) |
| does the benchmark measure the product? (RESEARCH-scientific-software.md §32) | `cited_rule_audit.py` ($0; the headline stands, but the rule's sign flips with the judge) |
| can the profiler describe the repos cohort 3 excluded? (RESEARCH-scientific-software.md §33) | `blindspot_profiles.py` ($0, judge-free; 8 of 9 have zero anchors and the cause is exact) |
| does the second judge price "the repo already has this"? (RESEARCH-scientific-software.md §36-37) | `cited_holdout.py` ($1.04; UNRESOLVED at the bar, but §32.4's mechanism is refuted and the ordinal sign reverses) |
| what is the OpenAlex channel made of, on materials science? (RESEARCH-scientific-software.md §38) | `openalex_venue_mix.py` ($0, judge-free; 90.8% journal literature, ONE ChemRxiv paper in 1747, and 76% off-domain) |
| where does a new source's contribution die, and is it shown twice? (RESEARCH-scientific-software.md §39) | `source_funnel.py` ($0, judge-free; the funnel, displacement, and the cross-scheme duplicate check) |
| which repos would a profiler fix change, and how? (RESEARCH-scientific-software.md §41) | `prose_window_probe.py` ($0, judge-free; §15.3's defective stratum is TWO defects, and no single fix reaches both) |
| does re-anchoring the prose window help? (RESEARCH-scientific-software.md §42-44) | `prose_anchor_arm.py` (~$3; LOSS — +6.0 on the case the rule was fitted to, -4.0 on the two held out) |
| how much does the gate depend on what it is told the repo IS? (RESEARCH-scientific-software.md §45-46) | `gate_prose_sensitivity.py` ($0; two axes that push OPPOSITE ways — less amount admits more, less fidelity admits less) |
| §4.5 debugging the benchmark | `run_eval.py`, `harness.py` |
| §5.1–5.2 retrieval failure, register mismatch | `diagnose_pool.py`, `diagnose_query_generation.py`, `gap_match.py`, `extend_vs_improve.py` |
| §5.3 citation hop | `diagnose_citation_hop.py`, `build_hop_pool.py`, `hop_reach.py`, `sweep_hop_filter.py`, `synth_seeds.py`, `fill_pool_metadata.py` |
| §5.4 HyDE | `verify_hyde_deps.py` (stage 1), `hyde_replication.py` (stage 2) |
| §5.5 pool density | `diagnose_pool.py`, `label_pool.py` |
| §6.1–6.2 the gate | `compare_triage.py`, `diagnose_triage.py` |
| §6.3 gate context | `compare_triage.py`, `fetch_wants.py` |
| §6.4 gate depth | `gate_full_pool.py`, `run_judge_eval.py --rr-pool` |
| §6.5 near-binary distribution | `diagnose_triage.py`, `diagnose_ranker.py` |
| §7 E1–E5 band ranking | `band_testbeds.py` (shared), `exp_select.py`, `exp_finescale.py`, `exp_ensemble.py`, `exp_pairwise.py`, `exp_features.py` |
| §8.1–8.3 calibration | `exp_finescale.py`, `compare_finescale_baseline.py` |
| §8.1–8.3 calibration, current-gate replication [NR-64] | `finescale_current_gate.py` (writes `finescale_current_gate.json`) |
| cost per repository, measured [C-37 sibling] | `measure_cost.py` (writes `cost_measured.json`) |
| §8.4 live run | `run_judge_eval.py --rr-finescale` |
| §8.5 dense channel end to end | `run_judge_eval.py --rr-hyde` |
| §8.6 calibration audit | `calibrate_finescale.py` |
| §8.7 headline and its weather | `run_judge_eval.py`, `noise_floor.py` |
| §8.8 frozen pool | `noise_floor.py`, `run_judge_eval.py --rr-frozen-pool` |
| §8.9 two unmeasured defaults | `run_judge_eval.py` (`--rr-pool`/`--rr-window`), `audit_product_divergence.py` |
| §8.10 the third default, `w_embedding` | `run_judge_eval.py --rr-w-embedding`, `join_wemb_headline.py` ($0 prediction + the check that scored it) |
| roadmap 16 relation grounding (NR-39) | `relation_probe.py` ($0; reads cached pools, profiles and verdicts) |
| scientific software: the score-3 band (RESEARCH-scientific-software.md §9) | `probe_score3_band.py` (~$0.03; scores cached judge verdicts, no re-judging) |
| why a benchmark case returned nothing (RESEARCH-scientific-software.md §16.4, §17) | `why_case.py` ($0; reads a results artifact, the eval-side counterpart to `rr why`) |
| is the fine-scale map calibrated on scientific software? (RESEARCH-scientific-software.md §18.2) | `finescale_domains.py` ($0; reads `finescale_p` straight from a results artifact — `calibrate_finescale.py --analyse` cannot, its cache holds only the 22 legacy cases) |
| what shape are the gate's scores? (RESEARCH-scientific-software.md §18.4–§18.5) | `gate_shape.py` ($0, judge-free; the 37-case control that retracted §17.4) |
| gold-set freeze + provenance (guards every recall denominator) | `freeze_gold_targets.py` ($0; writes evals/gold_targets.json, pinned by tests/test_gold_targets.py) |
| bio comparison at a matched configuration; the w_embedding negative result (P21, NR-40) | `freeze_bio_arm.py` ($0; derives evals/bio_matched_arm.json from run files under evals/results/, which are gitignored, pinned by tests/test_bio_matched_arm.py) |
| does multi-source retrieval pay, against a MATCHED control? (P24, NR-41) | `freeze_multisource_arm.py` ($0; derives evals/multisource_arm.json from the paired arxiv / arxiv+europepmc run files under evals/results/, which are gitignored, pinned by tests/test_multisource_arm.py) |
| does an AGENT with RepoRadar attached beat either alone? (P27) | `mcp_arm_report.py` ($0; derives evals/mcp_arm.json from the frozen arXiv+EPMC run, gold_spread_v2_opus5.json, and -- once run -- gold_spread_v2_opus5_web_rr.json. Pinned by tests/test_mcp_arm_report.py; pre-registered in evals/PREREG-mcp-arm.md. Four columns: A RepoRadar published, A' RepoRadar as the product DISPLAYS it (minus 11 of 325 picks the repository already cites, worth +0.05/case CI [-0.14,+0.24] -- estimated at +0.22 first by counting only the actionable side, and wrong by a factor of four), B Opus 5 alone, C Opus 5 with the MCP server. Reproduces P26's A-B as +1.08 CI [-0.97,+3.22] from an independent code path. **C is recorded `not_run`, never 0** -- an unrun arm scored as zero reads as 'the agent recommended nothing') |
| does the judge track ADOPTION on a population enumerated for the purpose? the pre-registered validity pool (PREREG-judge-validity-pool.md §5) | `judge_validity_pool.py` ($0 for the boundary; the endpoints cost verdicts once the walk has run. **The §5 analysis wrapper, named at registration as the one honest gap: it must exist BEFORE any verdict is bought.** What is committed so far is the artefact boundary — `FROZEN_RECORDS`, `artifact_path(source, scheme)` and `write_artifact`, which refuse to overwrite the published NR-56/57 record, refuse an unmarked file, refuse a non-finite number, and hash the published records on both sides of every write. `report()` in `judge_validity_adoption.py` now writes through it, so the NR-57 reproduction lands in .work/repro/ instead of replacing what it reproduces. Pinned by tests/test_judge_validity_pool_artefact.py. The primary endpoint (repository-clustered AUC), the secondary gap, transportability and the contamination split are NOT yet written) |
| is the judge VALID, not just reliable? adoption ground truth (NR-56, NR-57) | `judge_validity_adoption.py` (~$5, 310 verdicts; --plan, --judge, then bare. Scores the 31 git-mined adoptions AND 124 matched controls (same repo, published before the same T0, never adopted) against the T0 context with both judges; the statistic is the GAP, because recall alone rewards a lenient judge. Wrote evals/judge_validity_adoption.json, pinned by tests/test_judge_validity_adoption.py -- that file is now a FROZEN published record and this script no longer writes it: the re-run lands in .work/repro/ via judge_validity_pool.artifact_path, so a reproduction can disagree with what it reproduces. gpt-5.5 gap 0.153 CI [-0.040,+0.339] SPANS ZERO and calls 49.2% of controls actionable; claude-sonnet-5 gap 0.282 excludes zero; the difference 0.129 misses the registered 0.15 bar so no better instrument is named. NR-57 re-ran it on 35 adoptions / 140 controls after mining all 37 cases, with controls re-seeded PER CASE so the sample is stable under growth: gaps 0.143 and 0.243, same three conclusions, so NR-56 was not an artifact of one control draw. 55 adoptions would settle it and the channel tops out at 35) |
| did temperature=0 make the gate deterministic? (NR-55) | `temperature_zero_check.py` ($0 to re-derive; needs two post-fix runs against the same frozen pool. Writes evals/temperature_zero_check.json, pinned by tests/test_temperature_zero_check.py. 31/37 byte-identical against 10/37 pre-fix, per-case sd 0.37 against 1.44 -- 3.9x tighter; 33/37 deterministic in everything net@2 reads. The 37/37 prediction was WRONG and is recorded as such. Half-width 0.78 -> 0.64 against NR-54's projected ideal of 0.63) |
| how much run-to-run variation is the GATE, not the pool? (NR-54) | `gate_draw_variance.py` ($0 to re-derive; needs one replicate run against the SAME frozen pool. Writes evals/gate_draw_variance.json, pinned by tests/test_gate_draw_variance.py. Corrects the 2.23 sd quoted after NR-52 -- that was measured across DIFFERENT pools (median Jaccard 0.365). With the pool held byte-identical the gate/downstream sd is 1.44 against an implied pool component of 1.71: GREY on the pre-registered reading. The gate is 35% of paired variance, so temperature 0 would tighten +-0.78 to +-0.63, a fifth, not enough to make ladder rungs individually resolvable) |
| how much of the cross-judge gap is Sonnet's own sampling noise? (NR-53) | `sonnet_self_agreement.py` (~$3; `--plan`, `--judge`, then bare. Re-draws 200 random NR-52 papers from the SAME judge at the same settings, cached separately via second_verdict(cache_as=...). Writes evals/sonnet_self_agreement.json, pinned by tests/test_sonnet_self_agreement.py. MUST run before the temperature is fixed -- at temperature 0 self-agreement is trivially ~1.0. Result: self-kappa 0.798 against a cross-judge 0.199, label flips 8.4% -- PASS, so NR-52's judge-dependence is real and not a sampling artifact) |
| did the identifier line move NR-52's Sonnet verdicts on the baseline's arXiv picks? (PREREG-sonnet-id-probe.md, NR-67: Immaterial) | `sonnet_id_probe.py` (~$8 of Sonnet, 474 verdicts, capped at 600 calls; `--plan` (no judge call, free arXiv resolution) then `--judge` then `--report`. Pre-registered in evals/PREREG-sonnet-id-probe.md before any verdict existed. Re-judges Opus 5's 237 arXiv picks twice with claude-sonnet-5: arm V shows the versioned id GPT-5.5 saw, arm U the unversioned pick id NR-52 sent. Title, abstract and context are shared byte for byte, and `--plan` checks that the identifier line is the only prompt difference. Verdicts cache under .work/second_judge/claude-sonnet-5#id-versioned and #id-unversioned; resolved texts and the call ledger under .work/sonnet_id_probe/. Writes evals/sonnet_id_probe.json (E1 V-minus-U actionable rate, E2 and E4 margin shifts with a case bootstrap, E3 replicate flip rate against NR-52, voids by arm, the registered reading), pinned by tests/test_sonnet_id_probe.py, whose artifact tests skip until that file exists) |
| where does a third vendor's judge fall between GPT-5.5 and Sonnet? (PREREG-third-judge.md, NR-69: below both on level, orders the band) | `third_judge.py` ($6.45 of gemini-3.8-flash, 1,536 calls, where ~$11-28 was estimated over 1,534 distinct prompts, capped at $40 and 3,000 calls; `--plan` (no paid call: free DOI resolution and free countTokens) then `--judge` then `--report`. Pre-registered in evals/PREREG-third-judge.md before any verdict existed. Sends judge.RUBRIC plus judge._build_user_prompt as one user message through `gemini_client.py`, a standard-library REST client inside evals/ used by nothing else, at thinkingLevel MEDIUM, maxOutputTokens 16384 and the four adjustable safety categories at BLOCK_NONE; the prompt is built by the same two functions the Sonnet path calls, and `--plan` rebuilds the Sonnet side per sampled paper and diffs it. That diff shows the two constructions agree: outside the baseline both sides start from the same context and paper object, so it is not evidence that the stored Sonnet verdict saw those bytes, and for the baseline's 120 DOI picks no Sonnet-side text was ever stored to compare. `--plan` prints that count per population and, per population, how many prompts carry a paper id that the second judge's cache has a verdict filed under. Four populations, an identical prompt asked once: the 324-paper 2026-08-20 score-2 band, NR-52's two arms (ours 306 and the baseline's 357, its arXiv picks under the versioned ids of NR-67 and its DOI picks resolved once through verify.resolve_references), NR-61's 188 adoptions and NR-62's 502 distinct cross-repository pairs at their T0 contexts. Verdicts cache under .work/third_judge/gemini-3.8-flash/&lt;prompt sha256&gt;.json with the call ledger beside them. The registration, third_judge.py and gemini_client.py are frozen together: `--judge` and `--report` both refuse unless all three are committed and identical to HEAD, and the artifact records the HEAD sha and each file's blob sha. `--report` refuses on everything else `--judge` does too (drifted contexts, a population off its registered count, a paper with no prompt, a case list that moved since `--judge`), skipping only the key check. A 429 is not charged against the 3,000-call cap and twenty in a row stop the run as a tier or quota problem. `--report` first reproduces NR-66's 0.873/0.494 and AUC 0.729/0.702, NR-52's +0.32/-3.41 and NR-61/NR-62's 0.819/0.644 and 0.255/0.068 from the existing labels and refuses if any of them moved, then writes evals/third_judge.json: E1 band level, E2 band ordering, E3 adoption, E4 NR-52's margin under a Gemini-at-2 label, each with a 10,000-draw repository bootstrap, the registered first-match readings, voids by population and cause, and the prediction check, which scores no endpoint whose population is Unreadable. The Unreadable rule is 5% void per population, and on the comparison it is per arm: either arm over 5%, or the two arms more than 3 points apart. Pinned by tests/test_third_judge.py, whose artifact tests skip until that file exists) |
| what do the third judge's verdicts show beyond its registered endpoints? (NR-69, descriptive and post hoc) | `third_judge_followups.py` ($0, offline, tracked inputs only. Joins evals/third_judge.json's Gemini verdicts to NR-66's aug20 band rows in evals/judge_dependence.json. Recomputes the rescore stage's value under all three judges on NR-66's own draws and refuses to write unless the GPT-5.5 and Sonnet figures come back exactly; cross-tabulates the three judges' acceptances with kappa and its ceiling per pair, reproducing NR-68's 0.199 and 0.248; and cuts the comparison under Gemini as NR-68 cut it, with and without the controls and by development and later cases, and each pair of judges' margins against each other on the same runs, on NR-52's paired_bootstrap after reproducing E4 and the published margins. Writes evals/third_judge_followups.json, pinned by tests/test_third_judge_followups.py) |
| does the gate's description hold on all 37 repositories, not just the development testbed? (NR-70, descriptive and post hoc) | `gate_on_37.py` ($0, offline. Reads band H's run file, 20260908T063132Z, whose 15-paper digests GPT-5.5 judged in full, and refuses unless it holds 37 cases, 404 admitted papers and 76 scored 3. Computes the share-of-3s correlation with precision, showing only the 3s against showing every admitted paper, and the heuristic ranker's within-band order as a within-repository pairwise AUC, with repository-bootstrap intervals. "Admitted" means admitted within the 15-paper digest. Writes evals/gate_on_37.json, pinned by tests/test_gate_on_37.py. Rerunning needs the run file under evals/results/, which is gitignored; the tracked artifact and its tests do not) |
| what does the measured configuration score with its rescore stage off? (NR-73, descriptive and post hoc) | `rescore_off.py` ($0, offline. Reads the 25-repository run behind +5.72 and band H's 37-repository run, and refuses unless each reproduces its published score with the stage on. The stage only holds back papers already in the 15-paper digest, so the score without it needs no new verdict. The 25-repository run is read under GPT-5.5, and the 37-repository one under GPT-5.5 and Claude Sonnet 5, each set against Opus 5's NR-52 scores. Also reads the same 25 repositories out of nine more stored runs. Writes evals/rescore_off.json, pinned by tests/test_rescore_off.py. Rerunning needs the run files under evals/results/ and the Sonnet verdicts under evals/.work/, which are gitignored; the tracked artifact and its tests do not) |
| does Table 3's coverage depend on its one searcher? (NR-71, descriptive and post hoc) | `searcher_reach.py` ($0, offline, about 5 min of CPU with `--ranks`. Ranks other searchers' arXiv picks on Table 3's 20 repositories, judged >= 2 in witness_set.json, with Table 3's cached hypotheses, encoder, index and hop pools, and compares their reach with the 56 by a paired repository bootstrap. Refuses unless Table 3's stored ranks still give 34, 21 and 43 and every fresh rank equals NR-46's. Writes evals/searcher_reach.json, pinned by tests/test_searcher_reach.py. Rerunning needs evals/.work, which is gitignored; the tracked artifact and its tests do not) |
| does the published system's own scoring rank papers that held-out repositories later adopted above the candidates it retrieved for them? S1, pre-registered (PREREG-s1-same-pool-adoption.md), with no LLM judge in the label | `s1_adoption.py` (`cohort` and `analyze` are offline and free. `pools` checks out each repository at T0 and builds the measured candidate pool; it calls Haiku only for the HyDE hypotheses, a few cents, plus arXiv. `score` is the paid step, about $4, and refuses to run while the registration says DRAFT. Writes evals/s1/cohort.json, evals/s1/pools/, evals/s1/scores/ and evals/s1/result.json, pinned by tests/test_s1_adoption.py. Every rescore call must be made before gpt-4o-mini shuts down on 2027-01-14) |
| is the Opus 5 margin a property of RepoRadar or of GPT-5.5? rung 1 (NR-52) | `rung1_second_judge.py` (~$8 of Sonnet, 460 verdicts; `--plan` then `--judge` then bare for the margins. Pre-registered in evals/PREREG-rung1.md and committed BEFORE any margin was computed. Writes evals/rung1_second_judge.json, pinned by tests/test_rung1_second_judge.py. Three labels: gpt +0.32, consensus +0.57, sonnet-only -3.41. The bar PASSES and is near-unfalsifiable -- consensus demotes 0.7%/1.7% of GPT-actionable papers. Under Sonnet our digest runs 0.585 precision, BELOW the 2/3 break-even, while Opus 5 runs 0.714, above it) |
| how far does the Opus 5 comparison (NR-52) depend on the penalty, the controls and the cases? (descriptive and post hoc) | `comparison_sensitivity.py` ($0, offline, tracked inputs only. Recovers each arm's actionable and unactionable counts per case from evals/rung1_second_judge.json, then sweeps net@lambda over lambda 1, 1.5, 2, 3 and 4 with paired_bootstrap intervals and the exact lambda at which the margin changes sign. Also the margin with and without the three negative controls, on the 22 development cases against the 15 later ones, and the ceiling on the aug20 band's GPT-Sonnet kappa from evals/judge_dependence.json. Writes evals/comparison_sensitivity.json, pinned by tests/test_comparison_sensitivity.py. Under GPT-5.5 the margin changes sign at lambda 10/7, and the controls, where RepoRadar shows nothing, carry +11 of its +12. Without them it is +0.03 [-2.15, +2.29] under GPT-5.5 and -5.35 [-8.41, -2.32] under Sonnet. Under Sonnet the margin is negative at every lambda. Kappa 0.199 sits under a ceiling of 0.248 set by the two judges' marginals) |
| does the Haiku->Luna gate swap survive the second judge? (NR-63) | `gate_swap_second_judge.py` (~$1.30 of Sonnet, 86 fresh verdicts of 401; `--plan` then `--judge` then bare. Writes evals/.work/gate_swap_second_judge.json. Same three labels as rung1_second_judge, imported not reimplemented. All three show no gate difference in the SHIPPED digest -- gpt +0.08, consensus +0.08, sonnet-only +0.16, every CI covering zero. The gate itself differs: Luna admits 12.6/case against 10.9 and the fine-scale rescore removes exactly those, which is why the sweep and the digest disagree in sign) |
| does PRF-HyDE move net@2? item 12's paid arm (NR-51) | `freeze_prf_arm.py` ($0 to re-derive; the arm cost ~$15 — one 37-case run whose only change is a pinned hypothesis file carrying round 1 UNION round 2, 8 abstracts/case through the shipped hyde.discover at top_k 100, against the shipped arm as control. Writes evals/prf_arm.json, pinned by tests/test_prf_arm.py. The pre-registered kill fires at -0.19 against a |0.78| bar, so item 12 CLOSES. The digest churn inverts NR-50's free prior: 85 added at 0.882 displacing 77 at 0.935, dp = -0.053 against a predicted +0.054) |
| do round 2's papers reach the gate? item 12 follow-up (NR-50) | `prf_rank_probe.py` ($0 + ~35 min CPU; `--search` then `--collect` are one-time. Merges round-2 candidates at top_k 100 into the WHOLE shipped pool and re-ranks through the shipped `rank_candidates`, asking what share of the top-50 gate window they take — the constraint NR-47/NR-48 identified. Writes evals/prf_rank_probe.json, pinned by tests/test_prf_rank_probe.py. Pre-registered WITH an effect size: kill <5%, licence >=16%; measured 20.61%, so the paid arm is LICENSED. The share is a magnitude, not a direction — the free quality prior puts dp at +0.054, implying +0.28 net@2/case, inside the noise. Also fills the depth grid `gate_depth` 25/50/100/150/300 from one pass — a cell NR-48 never ran at the shipped top_k — and the share RISES with depth (17.6% -> 26.6%), so round 2 is MARGINAL: 15.2% of ranks 1-10 against 20.6% of ranks 1-50) |
| does a feedback-seeded 2nd HyDE round aim better? item 12 stage 1 (NR-49) | `prf_hyde_reach.py` (~$0.05 one-time via `--hypotheses`, then $0 + ~12 min CPU. Seeds round-2 hypotheses from what the shipped arm SHOWED, then simulates reach BUDGET-MATCHED: round 1 @ 100 against round 1 @ 50 union round 2 @ 50, because NR-47/NR-48 already closed the volume lever. Writes evals/prf_hyde_reach.json, pinned by tests/test_prf_hyde_reach.py. Clears the pre-registered bar by 3 witnesses of 520 at McNemar p = 0.68 — one tenth of NR-46's measured redraw noise — so the pass is REFUSED and no paid arm is licensed. The gains are real but post hoc: 5 sit past rank 1000, beyond any cut NR-47 measured) |
| does a wider HyDE cut move net@2? item 10 stage 2, the paid arm (NR-47) | `freeze_hyde_cut_arm.py` ($0 to re-derive; the arms themselves cost ~$25 — two same-day 37-case runs at hyde.top_k 100 vs 1000 sharing one pinned hypothesis set. Writes evals/hyde_cut_arm.json, pinned by tests/test_hyde_cut_arm.py. The kill condition fires at −0.78, and the diagnostic says the added papers are fine while the digest shrank — so the follow-up is gate_depth, not retrieval) |
| would a wider HyDE union reach more witnesses? item 10 stage 1 (NR-46) | `hyde_cut_reach.py` ($0 + ~$0.20 one-time; `--hypotheses` generates the 17 missing sets, then simulates reach at wider cuts with NO pool re-collection — a witness counts as reached at cut K if already pooled or its HyDE rank is below K. Writes evals/hyde_cut_reach.json, pinned by tests/test_hyde_cut_reach.py. Pre-registered bar ≥ 0.25 at K=1000, measured 0.4481. Reach is a lower bound and says nothing about net@2 — see NR-11) |
| which stage of our pipeline loses the papers Opus 5 finds? (NR-45, opens item 10) | `opus5_funnel.py` ($0, no LLM/judge; walks Opus 5's 302 actionable picks through index → pool → shown and ranks the stage-2 losses under our own HyDE hypotheses, writes evals/opus5_funnel.json, pinned by tests/test_opus5_funnel.py. `--ranks` recomputes the rank half, ~6 min of CPU. 54.3% die in the index-to-pool step at median rank 1,087 against a cut of 100 — but reach is not net@2, see NR-11) |
| do OpenAlex Topics order the gate-admitted band? (item 6, NR-44) | `topic_community_probe.py` ($0, no LLM/judge; two label-free community arms over testbed B's score-2 band, writes evals/topic_community_probe.json, pinned by tests/test_topic_community_probe.py — pre-registered bar AUC ≥ 0.65, measured 0.453 and 0.409 with both intervals excluding it) |
| is the freshest slice of the digest actually bad? (item 9, C-35 — retracts NR-43's retrieval claim) | `fresh_slice_probe.py` ($0, no LLM/judge; joins the frozen pools, 117 run files and the judge cache to ask what was POOLED vs what was SHOWN by age, writes evals/fresh_slice_probe.json, pinned by tests/test_fresh_slice_probe.py — the answer is no: 11 of 159 newest-month papers were ever shown and all 11 are actionable, and `w_recency` is 0.0 so the proposed mechanism never existed) |
| is the judge biased by a paper's date relative to its training cutoff? (NR-43) | `judge_date_stratify.py` ($0, no LLM/judge; re-reads 4,019 cached GPT-5.5 verdicts and P7's 837 Sonnet ones, writes evals/judge_date_stratify.json, pinned by tests/test_judge_date_stratify.py — the answer is no, and the second judge is what settles it; what it finds instead is a retrieval collapse in the newest month) |
| is the dense index still retrieving what it retrieved before? the recall-fidelity gauge (PLANS item 4) | `litsearch_recall.py` ($0, no LLM/judge; `--build` fetches LitSearch's 597 queries (50 KB) and resolves their gold papers to arXiv ids via S2, then embeds and searches the shipped index, writes evals/litsearch_recall.json, pinned by tests/test_litsearch_recall.py. `--check` is a post-`rr sync-index` gate, ~40 min of CPU — deliberately NOT one of the six per-commit gates. Never a net@2 claim: researcher questions are a different register from repo→paper) |
| how much of the digest is a property of the LABELLING judge? (NR-59) | `judge_refit.py` ($0, no LLM/judge; refits the fine-scale map on Sonnet labels instead of GPT, leave-one-repo-out, at the fixed 2/3 threshold. Reads evals/.work/second_judge_band.json, writes evals/judge_refit.json, pinned by tests/test_judge_refit.py. **The registered test did not run** -- its blocking reproduction check failed 0.799 vs 0.90, because the shipped map was fitted on a wider population than the band it is applied to, so the 92.9% flip rate is recorded and NOT read. What IS established needs no fitting: the judges' AUCs against the fine-scale score differ by 0.027 while their base rates differ by 0.380 -- they order alike and level differently, so every threshold is a bet on a base rate and combining judges picks one rather than measuring it) |
| does the ranker's dense EMBEDDING discriminate actionability, where NR-42's two LLM instruments could not? (NR-58) | `embedding_discriminator.py` ($0, no LLM/judge; reads the judge verdict cache and every frozen pool that carries paper text, writes evals/embedding_discriminator.json, pinned by tests/test_embedding_discriminator.py. **No, and the item stays closed on a second instrument**: AUC 0.578, CI [0.415, 0.673], against a registered bar of 0.65 excluding 0.5. The arXiv control is 0.586, so the embedding is a weak actionability signal everywhere rather than one that fails off arXiv. The finding is the diagnostic: the same signal reads **0.096** on NR-42's shown-only panel and **0.612** on papers the pipeline passed over, intervals disjoint -- an instrument evaluated on the set it helped select looks worse than it is) |
| would a relevance filter on non-arXiv material pay, and does any instrument support one? (NR-42) | `probe_nonarxiv_evidence.py` ($0, no LLM/judge; reads the three source arms and the frozen pools they ranked, writes evals/nonarxiv_evidence.json, pinned by tests/test_nonarxiv_evidence.py — the answer is no, four ways, and the defect it finds instead is abstract coverage) |
| how much of the headline is the comparator's weakness? the ladder across all three comparators and both source arms (P26) | `restate_comparator.py` ($0; derives evals/comparator_ladder.json from the published run, the two same-day source arms and the gold_spread sweeps, pinned by tests/test_comparator_ladder.py — it reproduces the published +3.88 cell as its own self-check) |
| how does the Opus 5 comparator do over the COMPLETE 37 cases, and where does the margin come from? (P26, C-34) | `freeze_opus5_arm.py` ($0; derives evals/opus5_arm.json from evals/gold_spread_v2_opus5.json plus the three same-day source-arm run files under evals/results/, which are gitignored, pinned by tests/test_opus5_arm.py) |
| does a keyword source collide with software queries? (P22 Europe PMC, P23 OpenAlex) | `epmc_collision.py` ($0, no LLM/judge; `--source`, sends the core-25's own queries and classifies by each index's own cataloguing, writes evals/{europepmc,openalex}_collision.json, pinned by tests/test_epmc_collision.py) |
| pooled witness set v2: per-source reach probabilities, digest regret, capture curve (P16) | `witness_set.py` ($0; pools cli/api/reporadar/adoption witnesses already judged, writes evals/witness_set.json, pinned by tests/test_witness_set.py) |
| how much of the gold set is a property of the draw? k=3 redraws (P17) | `gold_spread.py` (~75 agentic runs + judging; `use_cache=False` so stored baselines are untouched, incremental + resumable, writes evals/gold_spread.json) |
| give a case the `cli` comparator the other 25 were measured against (P13) | `fill_cli_baseline.py` (~$1.3/case; baseline + judge only, and it refuses any case that already has a `cli` cache — re-running one moves the gold set) |
| does the baseline's 12-turn cap bind on cases that already succeed? (P15) | `turn_budget_probe.py` (12 agentic runs; paired 12- vs 30-turn arms per case with `use_cache=False`, so the shared caches are never read or written) |
| §8.7, §8.10 every paired run restated with the comparator's forfeited picks (C-25) | `restate_c25.py` ($0; finds the four runs that read the damaged caches, re-derives both columns for each, writes evals/restated_runs.json, pinned by tests/test_restate_c25.py) |
| off-arXiv corpus yield, peS2o/OpenScholar (P12) | `openscholar_yield.py` ($0; S2 batch over the judged-actionable non-arXiv papers) |
| typed README spans as an anchor channel (P9) | `nerdme_probe.py` (~$0.02 once to extract, then `--report` is $0; reuses `relation_probe.py`'s matching) |
| is P9's signal judge circularity? (P10) | `redacted_judge.py` (~$4; two Sonnet arms over the same papers, spans masked in one) |
| §9.1–9.3 the query bridge | `audit_query_transform.py`, `bigram_report.py` |
| §9.4 IACR ePrint | `verify_iacr_deps.py`, `source_ab_report.py` |
| §9.5 Semantic Scholar | `s2_yield.py` (stage 1), `source_ab_report.py` (A/B) |
| §9.6 absent-category bias | `run_judge_eval.py --rr-absent-category`, `ablation_report.py` |
| §9 OpenAlex | `openalex_yield.py` |
| §10 corrections, blast radius | `audit_product_divergence.py` |
| §12.1–12.2 thin documentation | `run_judge_eval.py --rr-ablate-docs`, `ablation_report.py` |
| source scanning (`profiler.scan_source`) | `scan_source_probe.py` (stage 1, $0), `run_judge_eval.py --rr-scan-source` |
| thin-docs detection (NR-37) | `thin_docs_detector.py` ($0; also carries the ablation-arm → budget mapping) |
| stated-intent experiment (NR-26) | `make_goals.py`, `run_judge_eval.py --rr-goals` |
| personalization (Tier S) | `seeded.py`, `run_seeded_eval.py` |
| does the fine-scale rescore behave the same on Azure's gpt-4.1-mini? (PREREG-finescale-model-transfer.md) | `finescale_model_transfer.py` (~$2 of Sonnet for 124 missing second-judge verdicts, plus under $1 of Azure credit; scores bands L and H on the Azure deployment through the shipped transport, retests band L, and reads the registered outcome. The Azure resource is named by environment variables only. Writes evals/finescale_model_transfer.json, pinned by tests/test_finescale_model_transfer.py) |
| which band claims depend on the judge, the scorer or the band? (descriptive and post hoc) | `judge_dependence.py` ($0, offline. Joins the three dual-judged score-2 bands, aug20, H and L, with gpt-4o-mini and gpt-4.1-mini scores and both judges' labels. Writes AUC, legacy-minus-scientific gap, judge ordering and level gaps, and stage value per repository, each with a case-bootstrap interval, to evals/judge_dependence.json, pinned by tests/test_judge_dependence.py. Rerunning needs untracked inputs: evals/.work/second_judge_band.json, the Sonnet verdict cache under evals/.work/second_judge/, and four run files under evals/results/, which is gitignored (the two 2026-08-20 aug20 runs, band H's 20260908T063132Z run and band L's 20260908T163150Z run). The tracked artifact and its tests do not) |
| what does one repository actually cost to run? the published "~$0.01-0.02 per repository" figure | `measure_cost.py` (needs ANTHROPIC_API_KEY and OPENAI_API_KEY; prices the gate and the fine-scale rescore from the usage the APIs report, using the shipped prompt builders, and writes `cost_measured.json`. HyDE's one call per repository is excluded and named as excluded) |

Scripts prefixed `verify_*` are the **$0 stage-1 dependency probes** that precede a paid
experiment; `diagnose_*` answer a question without changing anything; `exp_*` are the
pre-registered band-ranking experiments; `audit_*` are the free static checks that look for
a known defect shape on purpose.

---

A **manually-run** benchmark (deliberately **not** in CI) that measures how well
RepoRadar surfaces papers for a repository. It profiles real repos with the
shipping profiler and ranks with the shipping ranker, so it measures the actual
code paths. There are **two tiers** that answer very different questions:

| Tier | Question | Judge | Keys | Cost |
|------|----------|-------|------|------|
| **A — domain sanity** (`run_eval.py`) | Does ranking separate on-topic from off-topic papers? | keyword/category labels | none | free |
| **B — actionable improvement** (`run_judge_eval.py`) | Would the returned papers *genuinely improve this code*, and does it correctly return **nothing** when there's nothing good? | a neutral LLM (GPT-5.5) | OpenAI + Claude Code | ~$1–2 per case; ~$15–30 for a full 12-case run (baselines + judge verdicts cache, so re-runs are far cheaper). Use `--case <name>` to run one. |
| **S — seeded preference** (`run_seeded_eval.py`) | Do the components that key off *your own* starred/rated papers actually improve ranking? | Tier A labels, train/test split | none (S2 is keyless) | free |

**Tier A is a weak bar and we don't overstate it.** Topic-match ("is this a RAG
paper for a RAG repo?") is easy and doesn't mean a paper is *useful*. Tier A is a
fast, free, deterministic regression gate — nothing more. **Tier B is the real
quality measure** (see [its section](#tier-b--actionable-improvement-llm-judged)).

## Tier A — domain sanity

Two modes:

| Mode | What it does | Network | API keys |
|------|--------------|---------|----------|
| **offline** (default) | Profiles each case's mini-repo (`repos/<case>/`) and ranks a **frozen pool of real arXiv papers** (`fixtures/<case>.json`) with known gold/distractor labels. Deterministic. | none | **none** |
| **live** | Clones each case's real GitHub repo and runs the full pipeline against **real sources** (arXiv, optionally OpenAlex / Semantic Scholar). | yes | optional (see below) |

Offline is the regression gate: same inputs → same numbers. Live is the "does it
run in the wild" check. Both only measure *topic separation*, not usefulness.

## Quick start (no keys, no setup)

```bash
# from the repo root
uv run python evals/run_eval.py
```

Example output:

```
=== RepoRadar offline benchmark ===
(k=10, embeddings=off, recency weight=0 for determinism)

  [rag] P@10=1.000  R@10=0.500  nDCG@10=1.000  MRR=1.000  MAP=0.882  sep=+0.148  (20 gold / 50)
  [cv]  P@10=0.900  R@10=0.450  nDCG@10=0.922  MRR=1.000  MAP=0.928  sep=+0.347  (20 gold / 50)
  [rl]  P@10=0.700  R@10=0.368  nDCG@10=0.801  MRR=1.000  MAP=0.759  sep=+0.141  (19 gold / 49)
  [webdev] negative control: PASS
        max_score=0.030 (threshold 0.5), top-tier papers=0, mean_top10=0.009

  --- mean over labeled cases ---
  P@10=0.867  R@10=0.439  nDCG@10=0.907  MRR=1.000  MAP=0.856  sep=+0.212
```

More commands:

```bash
uv run python evals/run_eval.py --case rag        # one case
uv run python evals/run_eval.py --k 5             # different cutoff
uv run python evals/run_eval.py --embeddings      # add the embedding signal (needs the extra, below)
uv run python evals/run_eval.py --live            # live mode, arXiv only (no keys)
uv run python evals/run_eval.py --live --sources arxiv,openalex
```

For the `--embeddings` flag, install the optional model once:
`uv pip install -e ".[embeddings]"` (downloads `all-MiniLM-L6-v2` on first use).

## The cases

| Case | Domain | Bucket | Live repo |
|------|--------|--------|-----------|
| `rag` | Retrieval-augmented generation / neural IR | ML | `stanford-futuredata/ColBERT` |
| `cv` | Computer vision / object detection | ML | `facebookresearch/detectron2` |
| `rl` | Deep reinforcement learning | ML | `DLR-RM/stable-baselines3` |
| `peft` | Parameter-efficient fine-tuning (LoRA) | ML | `huggingface/peft` |
| `diffusion` | Diffusion / generative models | ML | `huggingface/diffusers` |
| `graph` | Graph neural networks | ML | `pyg-team/pytorch_geometric` |
| `speech` | Automatic speech recognition | ML | `openai/whisper` |
| `crypto` | Cryptography — research on **IACR, not arXiv** | Research-adjacent | `pyca/cryptography` |
| `systems` | In-memory store — research at **VLDB/OSDI** | Research-adjacent | `redis/redis` |
| `webdev` | Web framework — **negative control** | Control | `pallets/flask` |
| `cli` | CLI framework — **negative control** | Control | `pallets/click` |
| `http` | HTTP client — **negative control** | Control | `psf/requests` |

Three buckets probe different behaviors:
- **ML** — arXiv-rich; RepoRadar should surface genuinely-actionable work here.
- **Research-adjacent** — real fields whose literature is *not* on arXiv (IACR /
  VLDB / OSDI). A healthy RepoRadar should mostly abstain, like a control.
- **Negative controls** — pure-engineering repos with no research to apply. If any
  starts scoring ML papers above 0.5 / passing the triage gate, the tool is
  over-firing.

The original 4 (`rag`/`cv`/`rl`/`webdev`) have offline Tier A fixtures in
`fixtures/`; the 8 added 2026-07-12 are **Tier B (live) only** until their
fixtures are built (`build_fixtures.py`).

### Cohort 2 (2026-08-05) — added because 12 was measurably too few

Jackknifing P1's headline exposed the problem: recomputing its leave-one-out result
with one repo removed moved a 70% pool cut to **11%** when that repo was `rag` (5 of
18 targets, smallest pool). Effective repo count over target share was **5.4 of 7**.
A result one repo can move 59 points describes the case set, not the mechanism.

Ten cases were added against four **measured** criteria — chosen to close named
blind spots, not to add more of the same:

| criterion | meaning | why |
|---|---|---|
| **T** | README < 3,000 chars **and** real applicable research | RepoRadar's actual target user. A thin *control* does not count — it cannot test the shipped `profiler.prose_chars: 300`, which may be an artifact of 12 well-documented repos. |
| **B** | zero arXiv ids in docs | structural zero for the citation hop; only 2 non-control cases had this, too few to measure P3's synthetic seeding |
| **N** | non-ML domain | 7 of the original 12 are ML |
| **C** | cites papers **and** is cited by them | P6's adoption ground truth needs citation-rich history |

| case | live repo | README | arXiv ids | T | B | N | C | targets |
|---|---|---|---|---|---|---|---|---|
| `db` | `duckdb/duckdb` | 3,480 | 1 | | | ✓ | ✓ | 3 |
| `storage` | `facebook/rocksdb` | **1,689** | 0 | ✓ | ✓ | ✓ | ✓ | 2 |
| `numerics` | `scipy/scipy` | 3,798 | 1 | | | ✓ | ✓ | 2 |
| `compiler` | `numba/numba` | **1,686** | 0 | ✓ | ✓ | ✓ | | 2 |
| `llminfer` | `ggml-org/llama.cpp` | 7,103 | 2 | | | | ✓ | 4 |
| `vectordb` | `qdrant/qdrant` | 11,530 | 0 | | ✓ | ✓ | | 4 |
| `linter` | `astral-sh/ruff` | 25,182 | 0 | | ✓ | ✓ | | 0 |
| `encryption` | `FiloSottile/age` | 11,618 | 0 | | ✓ | ✓ | | 0 |
| `ann` | `facebookresearch/faiss` | 6,364 | 3 | | | | ✓ | 3 |
| `columnar` | `apache/arrow` | 5,837 | 0 | | ✓ | ✓ | ✓ | 4 |

Coverage after: **T 4, B 11, N 13, C 11** across 22 cases (cohort 1 contributed
T 2, B 5, N 5, C 5).

**Effect on the concentration problem** — targets **24 → 48**, `rag`'s share
**21% → 10%**, effective repo count **5.4 → 15.2** of 17 contributing cases.

**Two predictions of mine that the measurement refuted**, kept here because the
labels were nearly shipped as asserted:

1. I expected `llminfer`, `vectordb`, `linter` and `encryption` to be thin-docs
   cases. **All four have substantial READMEs** — ruff's is 25,182 characters, four
   times peft's. "Rust CLI tool ⇒ sparse docs" was wrong. The only genuine T
   additions are `storage` and `compiler`, and the `criteria:` field in
   `benchmark.yaml` now carries the measured numbers inline so labels cannot drift
   from evidence.
2. I expected the six **B** cases to yield ~0 targets, reasoning that a repo citing
   no arXiv work has no arXiv work to recommend. **12 of the 22 new targets come
   from B cases.** ANN indexing, columnar compression and LSM compaction all have
   arXiv literature that those repos simply do not cite — which makes them the most
   interesting cases in the set: the hop is structurally blind there and the
   research exists anyway.

Two cases contribute **0 targets** and are kept: `encryption` (Opus abstained
entirely — correct for a repo whose literature is on IACR) and `linter` (Opus made 3
picks, the judge rejected all 3 — an over-firing case worth having).

`numerics` needed a second, longer run: the headless baseline takes >10 minutes and
$3.25 on a repo scipy's size and was cut short by the batch loop, not by any harness
limit. It contributes 2 targets. Budget wall-clock, not just dollars, when adding
large repos.

## Interpreting the metrics

- **P@k** (precision@k) — fraction of the top-k that are genuinely relevant. Higher is better.
- **R@k** (recall@k) — fraction of all gold papers that made the top-k. (Capped by k/total, so ~0.5 when there are 20 gold and k=10.)
- **nDCG@k** — rank-aware quality; rewards putting gold papers *higher*, not just in the top-k.
- **MRR** — 1 / rank of the first gold paper. 1.0 means the #1 result is always relevant.
- **MAP** — mean average precision over the whole ranking.
- **sep** (separation) — mean gold score minus mean distractor score. The most interpretable single number: positive = it tells signal from noise.

**Reading live output:** live mode has no gold labels, so it reports
`domain_purity@k` (fraction of the top-k whose arXiv categories match the repo's
expected domain), the top score, and how many papers clear the 0.5 "Top Pick"
tier. Absolute scores run lower than offline because fresh papers only partially
match a repo's keyword profile and recency is off — judge live runs by
*purity* and by whether the top-3 titles are obviously on-topic, not by the raw
score. For the `webdev` negative control, expect `top-tier=0`.

## Tier S — seeded preference (personalization)

Three shipped ranking signals key off the user's **own** starred / highly-rated
papers — SPECTER2 similarity (Feature 7), citation proximity (Feature 8) and
learned recommendations (Feature 5). Neither Tier A nor Tier B can measure them:
both rank a candidate pool directly and **never build a store**, so there are no
stars or ratings and those components never fire. They shipped *tested but not
benchmarked*.

Tier S supplies the missing ingredient with a **train/test split** over the Tier A
labeled fixtures:

1. `--seeds` gold papers become "papers the user starred" (training). They are taken
   **round-robin across the fixture's `source_query` strata**, not as a file-order
   prefix — fixture order *is* query order, so a prefix draws every seed from one
   query, and if that query is a keyword homonym the whole "liked" signal is
   off-domain. (This is not hypothetical: it is what made Feature 8 look
   unmeasurable until the policy was fixed.)
2. Those seeds are **removed from the candidate pool**, so a component can't win
   by matching the very papers it was handed.
3. The remaining gold papers are **held out**, and each component is scored on how
   well it ranks *those* — at `k` and at the honest depth `k = n_heldout`.

```bash
uv run python evals/run_seeded_eval.py                       # all labeled cases
uv run python evals/run_seeded_eval.py --case rl --seeds 5
uv run python evals/run_seeded_eval.py --component specter --weight 0.5 -o out.json
uv run python evals/run_seeded_eval.py --fresh               # discard cached stores
```

**Deterministic** — no LLM judge, so unlike Tier B there is no noise floor to
fight. Vectors and reference lists come from Semantic Scholar (free, keyless) and
are cached in `evals/.work/seeded/<case>.db`, so re-runs are offline and identical.

Every run also prints **reference rankings** (id-order ≈ random, category-only,
keyword-only) and the **seed titles + categories**. Both exist so a reader can see
how hard the task really is and what "liked" actually meant, rather than taking a
delta on faith.

**What it does and does not prove.** Tier S inherits Tier A's bar: fixture
distractors come from *clearly different fields*, so this measures **topical
discrimination**, not actionability — and a coarse version of it (`category-only`
reaches nDCG@10 = 0.826 on `cv`, so a good share of the task is "does the arXiv
category match"). A component scoring well here has shown it generalizes from a few
liked papers to same-domain papers: necessary, not sufficient. Tier B remains the
quality measure.

Caveats worth knowing before reading results:

- **Report the weight sweep, not a point.** Component response is step-shaped
  (~0 below w≈0.25, saturated by w≈0.5), so a single weight is an arbitrary pick on
  a plateau. Note `w_specter == w_keyword` is *not* equal influence: `keyword_score`
  spans ~0.10–0.17 over a pool while a min-max-normalized component spans all of
  [0, 1].
- **Ceiling effects and concentration.** `rag` sits at nDCG@10 = 1.000 with no
  headroom, and one case can supply most of the mean — read per-case deltas.
- **nDCG@10 = 1.000 ≠ perfect ranking.** With 14–15 held-out gold, recall@10 is
  capped at ~0.7 by construction, so gold papers sit below the cut in every
  configuration. The runner reports `k = n_heldout` alongside for that reason.
- **The gold labels are noisy.** Fixtures come from keyword `gold_queries`, so some
  "gold" papers are homonyms (an RL case labels *"Explainable ML for Public
  Policy"* and *"Proximal Point Methods"* as gold). Deltas remain meaningful —
  both arms are scored against identical labels — but a component can be *more
  right than the labels*.
- **Learned recommendations (F5) are out of scope here.** That feature *adds*
  papers to the pool rather than re-ranking a fixed one, so a labeled pool can't
  score it — it needs the Tier B judge.

## Tier B — actionable improvement (LLM-judged)

This is the real quality measure: does a returned paper propose a method that
would **genuinely improve this specific code**, and is the tool willing to
**return nothing** rather than return noise? Run it with `run_judge_eval.py`.

**How it works (per repo):**

1. **RepoRadar** produces two views from its real ranking: its **Top Picks** tier
   (score >= 0.5 — the abstention-respecting output, often empty) and its **Top-10**
   (diagnostic — tells a too-conservative threshold apart from shallow ranking).
2. **Baseline** = **Opus 4.8**, prompted with *"fetch and summarize research papers
   that relate to the code and propose methods to improve it."* Two modes:
   - `--baseline api` (recommended) — the Anthropic Messages API with the server-side
     `web_search` tool. Needs `ANTHROPIC_API_KEY`; **no Claude Code CLI required**.
   - `--baseline cli` — Claude Code headless (`claude -p`) with web tools, run in the
     repo dir. Needs `claude` on PATH (set `RR_EVAL_CLAUDE_BIN` if it's elsewhere).
     Transient `claude` failures are retried; if `ANTHROPIC_API_KEY` is set it can
     shadow the CLI's claude.ai login and disable connectors — on that specific error
     the retry drops the key from the subprocess so the CLI uses its own login. **If
     `ANTHROPIC_API_KEY` is set, prefer `--baseline api`** (it's deterministic and
     avoids the CLI auth conflict entirely). Only successful baselines are cached, so a
     re-run reuses the ones that worked and retries the failures.
3. **Hallucination guard** — every proposed paper is resolved against the real arXiv;
   unresolvable references count as hallucinations and score 0. (Opus tends to invent
   plausible arXiv IDs; this keeps the comparison honest.)
4. **Neutral judge** — a pooled, blind LLM judge (**GPT-5.5**, so an Anthropic model
   isn't grading Anthropic output) scores the *union* of both lists 0-3 for whether
   each paper could improve **this** repo. 2+ = "genuinely actionable".

**Metrics (precision- and abstention-first):**

- **net@lambda** — `(# actionable) - lambda*(# non-actionable)` over what a system
  returned. With lambda > 1 a junk paper costs more than a good one earns, so
  **returning nothing beats returning noise**. Headline metric; reported at 1, 2, 3.
- **precision** — fraction of returned papers that are actionable (`n/a` when a system
  abstains — an empty result is not a precision-0 failure).
- **abstention_correct** — on repos whose pool has *no* actionable papers, returning
  nothing scores 1.0; any returned paper scores 0.0.
- **ndcg** (graded 0-3), **hallucination count**, and for the baseline a **recent-only**
  net value (it may cite older seminal papers; RepoRadar only fetches recent ones).

**Run it:**

```bash
# 1. Dry-run the whole pipeline with NO keys and NO spend (mock judge + baseline).
#    Still clones repos + hits arXiv (free); validates wiring end-to-end.
uv run python evals/run_judge_eval.py --mock --case rag

# 2. Install the clients + set your keys (see Keys below), then run for real:
uv pip install -e ".[evals]"
uv run python evals/run_judge_eval.py --case rag --baseline api   # one repo, API baseline
uv run python evals/run_judge_eval.py --baseline api              # all repos
uv run python evals/run_judge_eval.py --case rag --baseline cli   # Claude Code CLI baseline
uv run python evals/run_judge_eval.py --model o3 --baseline api   # cheaper judge

# Measure Feature 6: gate RepoRadar's Top Picks on LLM actionability triage
# (needs ANTHROPIC_API_KEY) instead of the heuristic 0.5 threshold. Compare the
# RepoRadar[TopPicks] net@2 against evals/RESULTS.md.
uv run python evals/run_judge_eval.py --case rag --baseline api --rr-triage

# Test the "paper-age artifact" hypothesis: let RepoRadar discover from ALL of
# arXiv (relevance-sorted, no 90-day window, recency weight dropped) so seminal
# older papers can surface and compete. NOTE: this surfaces papers not in the
# judge cache, so it incurs fresh OpenAI judge (+ triage) spend.
uv run python evals/run_judge_eval.py --baseline api --rr-triage --rr-all-time

# Listwise rerank: triage a deeper candidate pool (20) and reorder Top Picks by
# llm_score before the Top-10 cut, so a buried-but-actionable paper can surface.
# Implies --rr-triage. Combine with --rr-all-time for the full "closed both gaps"
# run. Incurs more triage (and, if new papers surface, judge) spend.
uv run python evals/run_judge_eval.py --baseline api --rr-rerank --rr-all-time

# Gate-precision sweep: report Top Picks metrics at every min_actionable threshold
# (1/2/3) in one run. FREE — triage scores are computed once, so re-gating is
# post-processing. Prints a cross-case rollup showing which threshold maximizes
# net@2 and eliminates false positives (e.g. the webdev negative-control leak).
uv run python evals/run_judge_eval.py --baseline cli --rr-rerank --rr-all-time --rr-sweep
# Then lock in the winner for a normal run, e.g. the stricter gate:
uv run python evals/run_judge_eval.py --baseline cli --rr-rerank --rr-all-time --rr-min-actionable 3

# The configuration behind the published numbers, end to end, with the rescore
# (--rr-finescale). New setups leave the rescore off, and from 2027-01-14 this command cannot
# run it: OpenAI shuts gpt-4o-mini down that day. After the 0-3 gate, papers
# sitting exactly at --rr-min-actionable are rescored 0-9 and kept only above the
# calibrated P >= 2/3 — the second stage that fixes the near-binary gate. Runs through
# reporadar.finescale itself, never a local copy, because the probability map is
# calibrated to that exact prompt. Needs OPENAI_API_KEY (logprobs); ~$0.01/case on top.
# This is the command that produced the current headline (+3.18 vs the baseline's +1.82).
uv run python evals/run_judge_eval.py --baseline cli --rr-pool 50 --rr-rerank \
    --rr-all-time --rr-hybrid --rr-sweep --rr-finescale

# Hybrid retrieval (roadmap #4): fuse the heuristic ranking with a BM25 lexical
# ranking via RRF before the Top-N cut, so a paper buried on vocabulary mismatch
# can surface. Measure-first — compare the RepoRadar columns with/without it.
uv run python evals/run_judge_eval.py --baseline cli --rr-rerank --rr-all-time --rr-hybrid

# Triage-window depth: score N candidates instead of the default 20, then still cut the
# digest at 10 — so this measures SELECTION quality at a fixed digest size, not "return
# more papers". Cost scales linearly with N.
# MEASURED NEGATIVE at N=50: +0.67 net@2, 95% CI [-0.50, +2.00]. 4x the candidates bought
# 2 more actionable papers across 12 cases. See RESULTS.md -> "Negative result 5".
uv run python evals/run_judge_eval.py --baseline cli --rr-rerank --rr-all-time --rr-pool 50

# How much README the gate sees (profiler.prose_chars on the profile it is given).
# 0 is the pre-2026-08-02 behaviour and the CONTROL ARM for any prose measurement; the
# shipped default is 2000. The prompt is the shipped one either way — this used to build
# its own "README context" variant, which is how a result got published under the wrong
# name. See RESULTS.md -> "what the README variant actually sent".
uv run python evals/run_judge_eval.py --baseline cli --rr-triage --rr-prose-chars 0
```

**Decomposing a prompt change cheaply.** A 12-case Tier B run costs ~$11 and its paired CI
over cases is about ±2 net@2 — too wide to resolve a prompt tweak. `diagnose_triage.py`
scores every cached judge label (600+ papers) for ~$0.10 per arm, and `compare_triage.py`
pairs two arms per paper. Decide there first; spend the $11 confirming a winner.

```bash
uv run python evals/diagnose_triage.py --repo-context keywords   # control: no prose
uv run python evals/diagnose_triage.py --repo-context prose      # shipped: + real README
uv run python evals/diagnose_triage.py --repo-context tagline    # the historical variant
uv run python evals/compare_triage.py \
    evals/.work/diag_triage_keywords.json evals/.work/diag_triage_prose.json
```

Requires **`OPENAI_API_KEY`** (the judge) and, for the baseline, either
**`ANTHROPIC_API_KEY`** (`--baseline api`) or **Claude Code** on PATH (`--baseline cli`).
For the CLI baseline, if your Claude Code version needs different headless flags, edit
`CLAUDE_FLAGS` in `evals/baseline.py` or set `RR_EVAL_CLAUDE_FLAGS`.

**Debugging a baseline that "recommended 0 papers":** the runner distinguishes a real
abstention from a failure. A failed baseline prints `!! BASELINE DID NOT RUN [status]`
(status is `missing_cli` / `no_key` / `error` / `timeout`) and its metrics row is marked
`** FAILED — did not run **`. The raw output of every run is cached at
`evals/cache/baseline/<mode>/<repo>.json` — inspect `raw` and `status` there. Caches are
**per-mode** (`api` / `cli` / `mock`), so a `--mock` run can never be served to a real
one, and **failures are never cached** (they retry next run).

**Honesty guarantees** (so infra hiccups can't silently favor a system): an arXiv
outage marks the baseline `arxiv_unverified` rather than counting real papers as
hallucinated; a judge error (empty/malformed/out-of-range score) **drops that paper
from the pool** instead of scoring it 0; a failed baseline emits **no metric numbers**
(so no aggregate can read a crash as a legitimate 0.0 net-value / 1.0 abstention); and
caches are invalidated when the model, prompt, rubric, or repo context changes.

**Reproducibility & cost:** successful judge verdicts and baseline outputs are cached
under `evals/cache/` keyed by (rubric version, model, repo, paper) / (mode, repo), so
re-runs are near-free and stable. A full uncached run is roughly **$10-30** (pool of
~30-60 papers x 4 repos judged on GPT-5.5, plus 4 Opus baseline runs). `evals/cache/`
and `evals/results/` are gitignored. Bump `RUBRIC_VERSION` in `judge.py` to invalidate
the judge cache; delete `evals/cache/baseline/<mode>/` to force baseline re-runs.

**Expected finding:** RepoRadar's Top Picks tier abstains often on live data (its
keyword scores rarely reach 0.5), and the Opus baseline will likely win on actionable
papers. That's the point — it's the evidence base for the roadmap's LLM-triage
(Feature 6) and retrieval upgrades, and gives us a number to move.

## Keys — what you need, how to get them, where to set them

**Tier A needs nothing** (offline, or live with arXiv only). **Tier B needs
`OPENAI_API_KEY`** (the judge) plus a baseline credential: `ANTHROPIC_API_KEY` for
`--baseline api` (recommended) **or** Claude Code on PATH for `--baseline cli`. Other
keys only unlock extra live sources.

| Env var | For | Cost | Get it from |
|---------|-----|------|-------------|
| `OPENAI_API_KEY` | **Tier B judge (GPT-5.5)**, and the fine-scale rescore (`exp_finescale.py`, gpt-4o-mini, which OpenAI shuts down on 2027-01-14) | **paid** (~$10–30/full run; the rescore is ~$1) | https://platform.openai.com/api-keys . Required for a real Tier B run; use `--mock` to dry-run without it. The rescore needs it for a different reason than the judge — token logprobs, which Anthropic does not expose. |
| `ANTHROPIC_API_KEY` | **Tier B `--baseline api`** (Opus 4.8 + web_search) | **paid** | https://console.anthropic.com/ . The no-CLI baseline path. |
| `OPENALEX_API_KEY` | live `openalex` source | **free** | https://openalex.org/ → sign in → **API key**. Recommended: since 2026-02-13 keyless callers are throttled to a tiny daily allowance. |
| `SEMANTIC_SCHOLAR_API_KEY` | live `semantic_scholar` source | free | https://www.semanticscholar.org/product/api . Works **without** a key on a shared pool (best-effort); keys aren't granted to free-domain emails since 2024, so most people run keyless. |
| `HF_TOKEN` | higher Hugging Face rate limits | free | https://huggingface.co/settings/tokens (a **read** token). Not used by the ranking eval — only enrichment — so usually unnecessary here. |
| Claude Code | **Tier B `--baseline cli`** (Opus 4.8) | **paid** (subscription or API key) | Only for the CLI baseline. Install from https://claude.com/claude-code ; `claude` must be on PATH (or set `RR_EVAL_CLAUDE_BIN`). Prefer `--baseline api` if you don't have it. |
| `GITHUB_TOKEN` | avoid clone rate limits | free | Only if `git clone` starts failing. Public repos clone with no token. |

### Where/how to set them

**Recommended — a `.env` file** (cross-platform, gitignored, nothing to remember):

```bash
cp evals/.env.example evals/.env
# then edit evals/.env and paste in the keys you have
```

`evals/.env` is already in `.gitignore` — it will never be committed. The runner
loads it automatically. Real environment variables always win over the file.

**Alternative — shell environment variables:**

PowerShell (Windows), current session:
```powershell
$env:OPENALEX_API_KEY = "your-key-here"
uv run python evals/run_eval.py --live --sources arxiv,openalex
```

PowerShell, persist for your user (new terminals):
```powershell
[Environment]::SetEnvironmentVariable("OPENALEX_API_KEY", "your-key-here", "User")
```

bash / zsh:
```bash
export OPENALEX_API_KEY="your-key-here"
```

The runner prints which keys it detected at the top of a live run, e.g.
`keys present: OPENALEX_API_KEY`.

## Regenerating the fixtures

The offline fixtures are frozen real arXiv papers committed under `fixtures/`.
Regenerate them (e.g. to refresh with newer papers) with:

```bash
uv run python evals/build_fixtures.py            # all cases (hits arXiv, ~2 min)
uv run python evals/build_fixtures.py --case rag # one case
```

This needs network but **no keys** (arXiv is open). Gold papers come from each
case's `gold_queries`; distractors from `distractor_queries` in `benchmark.yaml`.

## Adding a case

1. Add an entry to `benchmark.yaml` (name, `repo_dir`, `live_repo`,
   `expected_categories`, `gold_queries`, `distractor_queries`).
2. Create `repos/<name>/` with a realistic `README.md` and `requirements.txt`.
3. Run `uv run python evals/build_fixtures.py --case <name>`.
4. Run `uv run python evals/run_eval.py --case <name>`.

## Files

```
evals/
  README.md          this file
  benchmark.yaml     case definitions (repos, queries, categories)
  harness.py         profile a repo + rank a pool + shared live helpers
  metrics.py         Tier B only (net@lambda, abstention, graded nDCG). The shared IR
                     metrics (P@k, R@k, nDCG, MRR, MAP, separation) moved to
                     src/reporadar/metrics.py and are re-exported here, so this
                     benchmark and the in-CLI `rr eval` cannot drift apart
  seeded.py          Tier S: stratified seed/hold-out split + component builders
  run_seeded_eval.py Tier S runner
  build_fixtures.py  fetch real arXiv papers -> fixtures/ (run manually)
  run_eval.py        Tier A runner (--offline / --live)
  run_judge_eval.py  Tier B runner (LLM judge vs Opus baseline; --mock to dry-run)
  judge.py           neutral GPT-5.5 judge (rubric, caching, --mock scoring)
  baseline.py        Opus 4.8 baseline — --baseline api (Anthropic + web_search) or cli (Claude Code)
  diagnose_pool.py   free/keyless: is a miss a POOL or a SELECTION failure? Established that
                     RepoRadar fetched 2030 papers and reached 0 of 24 known-good ones
  diagnose_query_generation.py
                     ~$0.01: can an LLM emit phrases that reach what TF-IDF misses?
                     `--prompt uses` 2/24, `--prompt lacks` 0/24. Both negative; see
                     RESULTS.md "Candidate-pool diagnosis" for why, before retrying
  diagnose_triage.py ~$0.10: scores all 428 cached judge labels with the shipping triage
                     gate. precision 0.81 / recall 0.78 vs a 32% base rate — NOT at chance,
                     correcting an n=10 reading. --repo-context {keywords,readme,both}
  diagnose_ranker.py ~$5: judges a RANK-STRATIFIED sample of the candidate pool, the only
                     way to score the ranker. Ranks 1-10 and 11-50 are indistinguishable
                     (31% vs 33% actionable) — the top-10 cut is arbitrary
  compare_triage.py  paired per-paper comparison of two --repo-context runs, with an exact
                     binomial on the discordant pairs so a noisy tie is not read as a win
  diagnose_citation_hop.py
                     free/keyless: one citation hop from the repo's own bibliography.
                     18/24 — the only approach measured that reaches the papers at all,
                     at 1 good paper per 5111 candidates (recall solved, precision not)
  verify_hyde_deps.py
                     free/keyless, P4 stage 1: the four load-bearing dependencies of
                     archive/RETRIEVAL_DESIGN.md Design 2 — does the 3.1M-vector arXiv index exist
                     under a usable licence, is columnar range-fetch real, is the query
                     latency reproducible, are the targets in it. Gates stage 2 at 4/4
  hyde_replication.py
                     ~$0.20 + 432 MB, P4 stage 2: blind HyDE against that index. Refuses
                     to run until it reproduces the publisher's own vectors bit-for-bit.
                     `--build` fetches the id+vector columns; the run compares hypothesis
                     abstracts against README and keyword queries on the same index
  fetch_wants.py     free, P8: the top 15 open issues by reactions per repo, titles kept
                     VERBATIM (the failed improvement_areas arm was paraphrased, and
                     paraphrase-vocabulary loss was the diagnosis). Feeds the
                     `--repo-context wants` arm of diagnose_triage.py, which measured
                     +57 net@2 against prose-300's +95 — the worst arm in the study
  second_judge.py    ~$2, P7: the label-noise floor. Re-judges 200 of the 602 with Sonnet,
                     byte-identical rubric, after checking every case still reproduces its
                     stored _prompt_hash. kappa 0.51 on the shipped >=2 cut but 0.71 with
                     the second judge's cut moved one notch — the judges RANK the same and
                     differ in strictness, so paired arm-vs-arm differences largely cancel
                     the offset while absolute levels do not. Writes to .work/, never to
                     evals/cache/judge/

  blindspot_profiles.py
                     $0, judge-free: profiles the five repos §14.2 excluded from cohort 3 plus
                     one representative each of R, Julia, Rust and Nextflow -- the ecosystems
                     §14.11 says have never been profiled. §4's recorded claims are the prior,
                     so each row is falsifiable. RESULT (§33): §10's D3 FIXED the "doc/ unread"
                     blind spot -- LAMMPS, tblite and kim-api all draw real domain vocabulary
                     now -- but htslib still draws `giab007` and kallisto still loses its own
                     name. The structural finding is that 8 of 9 have ZERO anchors because the
                     profiler reads only pyproject/requirements/setup.cfg/package.json, while
                     these ship DESCRIPTION, Project.toml, Cargo.toml and nextflow.config.

  cited_holdout.py
                     ~$1, §36: §32.4 observed post-hoc that Sonnet scores a repository's OWN
                     paper 0 or 1 while GPT-5.5 scores it 3 -- the best available explanation
                     for why four score-3 arms failed (the outcome variable may not contain the
                     effect). Retests it on 24 repo-cited papers that carry a GPT gold label and
                     NO Sonnet label, so §32.4's ten are excluded by construction, against 71
                     controls matched on case, GPT score and vintage. Membership is the
                     PRODUCT's rule (`dedup_id in cited_arxiv_ids_of`), never a title match.
                     Rebuilds §32.3's 10/7/3 before any of its own output is readable, and freezes
                     its population to .work/ on first build -- membership is "carries no Sonnet
                     verdict" and the arm CREATES Sonnet verdicts, so a resumed run would
                     reclassify its own output. RESULT (§37): UNRESOLVED at the bar -- cited 11/13
                     vs controls 39/39, ratio 0.846, p=0.0588 -- but §32.4's MECHANISM is refuted:
                     the one held-out self-paper GPT scored 3 (ColBERTv2) got Sonnet 3 too, GPT-2
                     runs backwards, and on the ordinal scale the cited arm scores HIGHER
                     (mean 2.54 vs 2.21, Mann-Whitney z=+2.32). The redundancy line closes.

  cited_rule_audit.py
                     $0, §31's validity audit: the eval harness never applies the already-cited
                     rule the PRODUCT applies, so every published figure describes a pipeline
                     that shows papers a user never sees. RESULT (§32): it touches 10 of 310
                     Top Picks and moves the headline -0.027 net@2/case under GPT, +0.297 under
                     Sonnet -- both far under the 1.04 floor, so §16.6's +5.70/0.894 STANDS and
                     the divergence is a footnote. But the two judges disagree about the rule's
                     SIGN (-1 vs +11), and the disagreement is entirely about self-papers:
                     Sonnet scores all five 0 or 1, GPT scores three of them 3. Prints the
                     published figure beside the rebuilt one, which caught a 33-vs-37
                     denominator bug in this script before it reached the writeup.

  prose_anchor_arm.py
                     $0 to report, ~$3 to run: §42's stage 2. Two arms over the SAME frozen
                     cohort-3 candidates, differing only in profiler.prose_anchor. The
                     population is SPLIT and that is the point -- bio-align was chosen because
                     it scores +0.0, so the rule was fitted to its README and it cannot also
                     be evidence the rule generalises; bio-kmer and systems fell out
                     mechanically and carry the held-out claim. RESULT (§44): pooled it is
                     +2.0 and would have read "positive, unresolved"; SPLIT it is +6.0 on the
                     training case and -4.0 on the held-out pair, which is the pre-registered
                     LOSS. bio-align's +6.0 comes from the gate dropping minimap2's OWN paper
                     once its prose stops being a phishing warning. systems loses because
                     marketing copy makes the gate stop discriminating (predicted in §43.3
                     before any label was bought). Prints every paper that moved, because n is
                     papers and at this size the whole list is the evidence.

  prose_window_probe.py
                     $0, judge-free, offline: §15.3's defective stratum -- bio-align and
                     mat-featurize, both EXACTLY +0.0 net@2, together 8 of the 16 misses -- is
                     the largest unrepaired effect measured here. This asks which candidate
                     repair reaches it. RESULT (§41): NEITHER reaches both. bio-align ships no
                     docs and its 300-char prose window lands on a phishing warning and a shell
                     block while "Minimap2 is a versatile sequence alignment program" sits at
                     line 59; mat-featurize's prose is FINE and 20 of its 30 doc files are
                     auto-generated Sphinx API pages. Reports Fix A (re-anchor the window on the
                     repo's self-description) and Fix B (drop auto-generated API pages)
                     separately. The distinction that matters: re-anchoring unconditionally
                     changes 22 of 37 cases, most by nine characters for nothing; re-anchoring
                     only when the sentence falls OUTSIDE the window changes 4. Also builds the
                     collector's queries under both prose values and diffs them -- unchanged 4/4,
                     so the pool cannot move and the cohort-3 frozen pool is reusable.

  proposes_method.py
                     ~$0.40, §28's primary (H-B): are the score-3 misfires papers that
                     propose no method -- surveys, benchmarks, position papers? The prompt is
                     fixed in the file and deliberately never mentions the repository, so it
                     asks about the PAPER and not about relevance. RESULT (§30): NULL by
                     power. Only 4 of 85 score-3 papers propose nothing, and 2 of those 4 are
                     judged actionable. The classifier read the abstracts of the three papers
                     I had called surveys and correctly reclassified two -- Automatminer IS
                     an algorithm. KILL check passes at kappa 0.176 (raw agreement of 85% is
                     what chance gives at these marginals, and the first version printed it).

  already_have.py
                     $0: §28's tertiary and secondary. The eval harness never applies the
                     already-cited rule that the PRODUCT does, so the benchmark's score-3
                     problem is larger than a user's -- by 3 of 13 (23%). Uses the product's
                     own membership rule (digest.py:244) rather than a second copy.
                     RESULT (§29): being cited does NOT make a paper a dud -- 7 of the 10
                     cited score-3 papers are judged actionable, including chgnet's own
                     paper, PyG 2.0 for graph and FAISS for ann -- so the shipped rule drops
                     7 actionable to spare 3, net@2 -1 over 25 repos. Also caught that a bar
                     in percentage POINTS is not judge-comparable when base rates differ.

  rank_stability.py
                     $0, offline, judge-free: re-ranks the control and treatment pools and asks
                     whether adding a source changes the ORDER of the papers that were already
                     there -- which a bioRxiv preprint has no bearing on. RESULT (§27): mean
                     Kendall tau 0.906, but only 58/90 (64%) of the control top-15 survives in
                     the treatment's arXiv-only top-15, so the churn concentrates where a digest
                     is drawn from. Cause isolated: with hybrid RRF off the score is per-paper
                     and tau is exactly 1.0000, 0 discordant of ~140k. RRF is the whole of it --
                     a design consequence of rank fusion, not a bug, now measured.

  score3_mechanism.py
                     $0 primary (~$0.40 with --validity): tests WHY gate-score 3 behaves
                     differently on scientific software, over all 85 labelled score-3 papers.
                     RESULT (§26): the tool-name mechanism §0 and §6 G1 asserted since §5 is
                     REFUTED as stated -- among score-3 papers, naming the tool predicts
                     non-actionability at 0.119 vs 0.231, i.e. the OPPOSITE direction, under
                     both judges. Half of it survives: naming strongly predicts the gate
                     EMITTING 3 (21.1% vs 6.6%, p=1e-06). Also decomposes §18.5 and finds the
                     emission asymmetry is MATSCI (27.8%, p<0.0001), not scientific software
                     (bio 12.2%/13.3%, both non-significant across two draws).

  window_arm.py
                     ~$5-11: analyses a --rr-window 30 arm to answer whether output.top_n=15
                     truncates good material. Runs a KILL CHECK first and exits before
                     printing any number if it fails: the re-run must overlap the shipped
                     window by >=11/15, because the gate is sampled and exact reproduction is
                     not available. Per-paper endpoint (90 vs 90), both judges. RESULT (§24):
                     a sharp cliff at rank 15 -- 0.822 -> 0.344 under GPT, 0.489 -> 0.144
                     under Sonnet, Fisher p~0 both -- so 15 cuts where the quality does and
                     raising top_n costs about a point per paper added.

  displacement_probe.py
                     $0, offline, judge-free: re-ranks a frozen pool under each
                     ranking.absent_category mode and reports how much of the top-15 window
                     each source holds. Built to test whether the shipped 'omit' rule --
                     which score_paper's own comment says advantages uncategorised papers,
                     0.600 vs 0.567 -- explains §21.4's displacement. It does NOT: omit
                     gives Europe PMC 51% of the window and impute gives it 50%, keeping 85
                     of 90 slots. Hypothesis refuted for nothing, because the pools were
                     seeded to disk. 'zero' (19%) is not the corrected number -- it asserts
                     a bioRxiv paper has zero topical match rather than a different taxonomy.

  second_judge_arm.py
                     ~$0.60: second-judges the papers a benchmark arm actually SHOWED and
                     splits them by origin, so "is the new source any good" is answered
                     within one arm rather than across sessions. Built for the Europe PMC
                     arm (RESEARCH §21.2), where it found Europe PMC papers at precision
                     1.000 (GPT) / 0.724 (Sonnet) against arXiv's 0.897 / 0.586 in the same
                     digests -- higher under both judges, CIs overlapping under both, so the
                     claim is "not worse" and not "better". Wilson intervals, because a
                     precision of 1.000 has a zero-width Wald CI.

  second_judge_band.py
                     ~$3: Sonnet over all 324 score-2 band papers of the 37-case cohort-3
                     session, after verifying all 34 prompt hashes. Pre-registered bars, and
                     the result landed on the one the prediction ruled out. The withheld
                     papers are 26% actionable against a 67% break-even, but the SHOWN ones
                     are 57% against Sonnet's 22% base rate -- a +31 point separation, so the
                     map discriminates. Recomputing net@2 under each judge REVERSES the sign
                     of the stage's value (-1.250/case under GPT, +3.750 under Sonnet on the
                     scientific 12), which is why "true by construction" is not the same as
                     "durable". Judges the shown arm too, on purpose: a withheld-only number
                     sits at Sonnet's base rate and cannot be read. kappa on this band is
                     0.199 against 0.507 globally -- the band is where the judges part.
  mine_adoptions.py  $0 + ~$1, P6: ground truth no model produced. An arXiv id in a repo's
                     docs at HEAD and absent 24 months earlier is a technique it actually
                     adopted. 31 such adoptions across 6 repos; the judge calls 61% of them
                     actionable against the repo AS IT WAS at T0 (2% is the random-arXiv
                     floor), and the citation hop reaches 68% of them from the T0
                     bibliography alone. Clones are blobless and SEPARATE from .work/<case>,
                     whose working-tree state gates the verdict cache
  label_pool.py      ~$10, P5: the first labels drawn from the candidate pool itself rather
                     than from what the ranker surfaced. 1,200 papers through the shipped
                     gate, 320 through the judge, six strata plus a uniform-random-arXiv
                     floor. Established that the pool is dense (top band 58% actionable vs
                     2% floor) and that the gate's failure is recall (0.60), not precision
                     (0.97). `--dry-run` shows the sample and cost without calling anything
  gate_full_pool.py  ~$1.20: what the gate does on REAL candidate pools rather than on what
                     a ranker surfaced. 300 papers balanced across all 22 repos; 11% admit
                     rate at 0.73 precision. Refuses to cache an empty fetch — seven pools
                     were once cached empty after an arXiv 429 storm and scored as zeros

  --- ranking the score-2 band (2026-08-07/08) ---
  band_testbeds.py   $0, no LLM: the frozen testbeds every E-experiment below scores
                     against, so they share one definition of the data and the metrics.
                     Testbed A reconstructs per-paper gate bands POSITIONALLY from a run
                     file's sweep counts (the files record judge scores but not gate
                     scores); the reconstruction is verified against every case's own
                     recorded net values in tests/. Also owns `repo_context_block`'s only
                     eval-side caller, so the benchmark prompt cannot drift from the
                     shipped one — the fine-scale probability map is fitted to that prompt
  exp_finescale.py   ~$1, E2 — THE WINNER, now shipped as src/reporadar/finescale.py.
                     Scores each paper 0-9 and reads the EXPECTATION over the answer
                     token's logprob distribution (gpt-4o-mini; Anthropic exposes no
                     logprobs). Band AUC 0.84, and through a frozen 2-parameter logistic
                     at P >= 2/3 it takes mean net@2 +1.91 -> +3.14. `--arm haiku` is the
                     Anthropic-native alternative — 10 samples per paper instead of exact
                     logprobs — measured at AUC 0.59 and rejected: 44% of papers return
                     the same digit on 9+ of 10 draws, so sampling re-reads the mode
                     rather than the distribution
  verify_iacr_deps.py
                     $0, keyless: stage-1 dependency checks for the IACR ePrint source,
                     run BEFORE the adapter existed. Also where the two-case subset
                     (crypto, encryption) was PRE-REGISTERED — on the 25-case mean a
                     perfect adapter caps at +0.68, under the 1.04 floor, so the whole
                     benchmark cannot see this change however good it is

  noise_floor.py     $0, reads two completed runs of the SAME config: what is the
                     smallest effect this benchmark can resolve? Measured 2026-08-10 on
                     the shipped path — per-case sd 1.73, SE of a 22-case mean 0.37,
                     MINIMUM RESOLVABLE EFFECT 1.03 net@2/case. Size experiments against
                     that number BEFORE running them: the stated-intent goal arms (+0.44,
                     +0.12) were below the floor before they started, so their nulls cost
                     ~$30 and told us nothing. Refuses to compare a frozen-pool run with
                     a live one

  ablation_report.py $0, reads run files: the thin-docs dose response. Pair with
                     `run_judge_eval.py --rr-ablate-docs CHARS`, which builds RepoRadar's
                     profile from a repo whose README is capped at CHARS and whose docs/
                     is withheld, while the JUDGE still sees the real repo — ablate that
                     too and the ground truth degrades with the treatment, so a confused
                     system and a confused judge agree and the arm measures nothing.
                     Manifests are copied verbatim: a repo with no docs still declares
                     its dependencies. Exists because the benchmark's thinnest README is
                     1,639 chars against a 300-char prose budget, so nothing here has
                     ever run in the regime the target user lives in. At CHARS >= 300 the
                     gate's prose block is IDENTICAL to the control's, which is what
                     separates retrieval degradation from prompt degradation — the older
                     prose-budget arms could not, since docs were abundant either way
  calibrate_finescale.py
                     ~$0.30 (then $0 with --analyse): is the shipped probability map still
                     where it was fitted? Re-gates and re-scores the 220 top-10 papers of a
                     live run and checks the map against judge verdicts already on disk.
                     Reports the REPRODUCTION first — 117/121 shown papers, 97% — because a
                     reconstruction that does not reach the live decision is measuring
                     itself. Verdict 2026-08-09: decalibrated (under-confident by -0.129,
                     CI [-0.187, -0.067]) and worth +0.00 net@2 to fix under LORO, against
                     an oracle-threshold ceiling of +0.27. Cannot tune the threshold: 2/3 is
                     derived from 3p-2, so "the threshold that scores best here" is the
                     metric fitted to itself, and the LORO refit is the only honest arm
  bigram_report.py   $0, reads three run files: the phrase-query arms. `build_queries`
                     paired each keyword with its TF-IDF NEIGHBOUR and sent the pair as a
                     quoted phrase, with nothing requiring the two words to belong
                     together — "use page" for duckdb, "data cd" for redis. Verdict
                     2026-08-12 on 25 cases: `verified` (only phrases the repo actually
                     contains) +0.04 net@2/case vs the old behaviour, p = 0.55, INSIDE the
                     1.04 floor; `none` (no phrase queries) -0.48 and precision 0.914 ->
                     0.880, so deleting them is refuted rather than untested. The reason
                     nothing resolves is that arXiv's category clause keeps results in the
                     right field however meaningless the phrase — the benchmark measures
                     the one channel where the bug does not bite. Checks arm VALIDITY
                     (top-10 divergence) before believing any delta, so a flag that
                     changed nothing reads VOID rather than "no effect", and refuses an arm
                     whose run file records a different `bigram_mode` than its label
  source_funnel.py   $0, judge-free, offline: §20.7's PRIMARY endpoint as code rather than
                     by hand -- per case, how many of a new source's papers enter the pool,
                     survive into the ranked window, pass the gate and reach Top Picks, split
                     by paper origin. With --control it adds §21.4's displacement table, and
                     it always runs a cross-scheme DUPLICATE check: token-Jaccard >= 0.70 on
                     titles, every claimed pair PRINTED because title matching is what §30
                     failed on. RESULT (§39.5): on the matsci OpenAlex arm it found the same
                     paper shown twice in 5 of 5 cases that received one -- an arXiv preprint
                     beside its own journal version, which dedup_id cannot merge -- against
                     ZERO in the control arm. Also reports net@2 with the duplicates dropped,
                     which moved the mean +5.833 -> +6.000, so the defect costs a reader a
                     slot without inflating the metric.

  source_ab_report.py
                     $0, reads two run files: does adding a paper source help? Verifies the
                     arms from their CONTENT (a source stamps `ss:`/`dblp:`/`iacr:` on what
                     it contributes, so a swapped pair is caught even though run files do
                     not record their --sources), then reports the mean THREE ways: all
                     cases, excluding negative controls, and controls only — read from
                     benchmark.yaml, never hardcoded. For the controls it prints the
                     judge's score distribution on exactly the papers the treatment added,
                     because `gold_n: 0` encodes "no gold ARXIV papers" and Tier B never
                     sees the label. Verdict 2026-08-13 for Semantic Scholar: -1.05
                     net@2/case on the 22 real cases, precision 0.908 -> 0.854, two repos
                     net-negative where the control had none. Distinguishes "past the
                     floor" from "established" — a mean beyond the MRE whose CI still spans
                     zero is suggestive, not resolved
  (arXiv cache)      Not a script: importing `harness` enables `reporadar.arxiv_cache`
                     into evals/.work/arxiv-cache, so every eval and diagnostic shares one
                     set of arXiv responses. A 25-case sweep is 174 queries, byte-identical
                     between runs, and on 2026-08-12 four sweeps in a day (~760 requests)
                     had their last two cases refused after 930s of waiting out throttles —
                     the rate limiter was correct throughout, nothing tracked VOLUME.
                     Measured on `rag`: cold 5 requests / 12.2s, warm 0 requests / 0.1s,
                     identical 150 papers. Keyed on query + max_results + sort_by;
                     lookback_days is NOT in the key because it filters after the fetch, so
                     one all-time response serves any window. OFF in the product — a
                     six-hour-old answer to a daily digest is an unmeasured behaviour change
  s2_yield.py        $0, no LLM, needs SEMANTIC_SCHOLAR_API_KEY: can S2's papers reach a
                     ranked top-10 at all? The stage-1 gate before the ~$26 judged A/B —
                     the same check that, run earlier, would have caught DBLP returning
                     nothing before four attempts to benchmark it. Verdict 2026-08-12 on
                     23 of 25 cases (arXiv throttled the other two, reported FAILED rather
                     than empty): S2 delivers ~211 new papers per case, ~175 of them
                     non-arXiv, and 73 reach a top-10 across 16 cases. But 22 of those 73
                     land in the three NEGATIVE CONTROLS — `webdev` took 10/10 slots,
                     `http` 9/10 — where the correct output is nothing. Optimistic by
                     construction: no HyDE (~100 more competing candidates) and no triage
                     rerank, so treat the counts as an UPPER bound
  openalex_venue_mix.py
                     $0, judge-free: collects with sources.openalex UNCHANGED, then resolves
                     every returned DOI for its venue, work type and OpenAlex's own
                     primary_topic.field. Written because openalex_yield.py can say "OpenAlex
                     competes" and cannot say WHAT competed -- the adapter selects only the
                     fields the pipeline needs and venue is not one of them. RESULT (§38.4-5)
                     over 1747 matsci papers: 90.8% peer-reviewed JOURNAL literature (npj
                     Computational Materials, Computer Physics Communications, JCTC), 0.5%
                     preprint servers and exactly ONE ChemRxiv paper -- so §20.12's "ChemRxiv
                     via OpenAlex" named the right gap and the wrong server. Also finds only
                     24.2% of the pool is Materials Science or Chemistry by OpenAlex's own
                     field label, because `search=` has no domain filter the way Europe PMC's
                     SRC:PPR does; and that supporting-information files enter as papers
                     (an ACS `.s001` record shares mat-chgpot's top-10 with its own parent).
  openalex_yield.py  $0, no LLM, needs OPENALEX_API_KEY: the same stage-1 question for the
                     one source of five never measured in any form. Verdict 2026-08-14 on
                     25/25 cases (no refusals, 0 arXiv requests — the response cache served
                     all 174): OpenAlex delivers ~230 papers per case, ~229 of them
                     genuinely non-arXiv (only 32 across the whole sweep are a pool paper
                     re-badged under an `oa:` id), and **14 reach a ranked top-10 across 7
                     cases**. But 6 of those land in the three NEGATIVE CONTROLS and 5 in
                     `numerics`, whose arXiv pool (55) is a quarter of the median — leaving
                     THREE won on merit across 25 cases. Do not spend on the A/B.
                     THAT VERDICT IS STALE AND SCOPED (§38.1): it predates
                     `type:article|preprint` (§12.1, which excluded every preprint until
                     2026-08-19) and the 5->8 query-cap raise, and it never ran a `mat-*` or
                     `bio-*` case. Re-run 2026-08-22 on the matsci-6: **26 reach a top-10
                     across 6/6 cases**, 4.3 per case against 0.56 on the legacy 25, and 25
                     of the 26 are non-arXiv. A judged A/B on matsci IS justified — §38.
                     Reports a case with any refused request as UNMEASURED, never zero:
                     the adapter returns [] for both a refusal and an empty answer, so this
                     wraps its request function and counts None returns. `--from-json`
                     re-derives the summary and verdict at $0 from a stored run, which is
                     how the FIRST verdict here got corrected — it read `cases_with >= n/4`,
                     cleared it by three quarters of a case, and said "a judged A/B is
                     justified" while 11 of the 14 slots sat where placing is worthless
  audit_product_divergence.py
                     $0, no network, no LLM: where does the benchmark stop measuring the
                     PRODUCT? C-9 (the query bridge at five call sites) and C-12 (the
                     version-strip fixed in cli.py, not in harness.py) are the same defect
                     — one invariant, two implementations — and both were found by
                     accident while looking for something else. Three passes: the WIRING
                     (every arXiv-id normalisation, source merge and digest-window
                     derivation, read out of the AST, with which of the competing rules it
                     uses), the CONFIGURATION (shipped
                     defaults against the benchmark's headline flags, where a difference is
                     fine and an UNDECLARED one fails a test), and the BLAST RADIUS (how
                     much of it reached a published number, read off evals/results/).
                     Verdict 2026-08-14: five divergences, of which one was a live product
                     bug (an ungated paper could reach Top Picks on the 0.5 heuristic —
                     the threshold Feature 6 replaced at net@2 -11) and one was C-12 again,
                     unfixed in run_eval.py because the guard named harness.py explicitly.
                     Zero published numbers move: the gate never once failed on a paper
                     across 87 runs and 6,420 top-10 records. Run it before believing a
                     benchmark number
  audit_query_transform.py
                     $0, no LLM, free APIs: what did the broken arXiv-to-keyword bridge
                     (C-9) actually do to each non-arXiv source? Runs REAL build_queries
                     output through the old and new transforms and asks DBLP, bioRxiv and
                     optionally S2 for both. Verdict 2026-08-12: DBLP returns 0 for every
                     malformed query (0 -> 1 and 0 -> 4 hits once repaired, at all-time
                     lookback so its year filter is not what is being measured), while
                     bioRxiv keeps its ENTIRE window — its local filter admits any query
                     word over two characters, and the surviving word was the boolean
                     operator AND, matching 90/90 abstracts where every real term matched
                     0/90. Enabling bioRxiv did not add biology papers, it turned the
                     topical filter off. Treats a refused request as unmeasured, never as
                     a zero: the first pass at this reported "0 vs 0" for DBLP after it
                     silently refused 12 of 18 requests.
                     `--sources s2` needs SEMANTIC_SCHOLAR_API_KEY in evals/.env (keyless
                     callers share one pool with every unauthenticated user and were
                     refused 20/20 twice). Verdict 2026-08-12 on the 12 original cases:
                     S2 returns 0 papers for the malformed query in 11 of 12, 20 for the
                     repaired one in 12 of 12, ZERO overlap — so RESULTS.md finding 3
                     ("adding Semantic Scholar did not help") measured an arm that
                     contributed no papers. VOID, not null
  compare_finescale_baseline.py
                     $0, calls nothing: the head-to-head against the Opus baseline on all
                     22 repos. The baseline's picks and their verdicts are already in the
                     frozen run file, so both systems are scored on the same candidates by
                     the same judge. +3.14 vs +1.82, paired +1.32, 10/6/6 — sign test
                     p = 0.45, so ahead on the mean and NOT established per repo. Uses the
                     same model family as the shipped map, deliberately (see its docstring)
  exp_select.py      ~$6 (Sonnet) / ~$0.50 (Haiku), E1: shuffled subset selection ("select
                     what maintainers should act on — possibly none", R=15 shuffles, vote
                     share as the score). NEGATIVE: AUC 0.64/0.62, policy below show-all.
                     Abstention fires correctly but both models are far too strict —
                     Sonnet selected nothing in 15/15 shuffles on two net-positive repos
  exp_ensemble.py    ~$3, E3: 10 Haiku votes per paper under 10 different reviewer personas,
                     each stating the strongest reason NOT to act, plus a verbalized
                     probability. KILLED by its own pre-registered bar at ECE 0.425 — and
                     in the direction the literature did not predict: chronic
                     UNDER-confidence, P-hat collapsing toward 0 regardless of label
  exp_pairwise.py    ~$3, E4: full round-robin pairwise comparison in BOTH orders (Claude
                     position bias is severe), Bradley-Terry by MLE, plus template anchors
                     meant to give the scale an absolute zero. Band AUC 0.64 misses the
                     0.70 bar; the anchors failed outright — 128/128 real papers beat the
                     borderline anchor, so it discriminates nothing
  exp_features.py    $0, E5: L2 logistic over free metadata (age, S2 citations, HyDE rank,
                     hop coupling), leave-one-repo-out throughout. Features alone reach
                     AUC 0.585 — below the pre-registered 0.60, confirming the
                     practitioner-relevance literature's warning that citation counts do
                     not predict what engineers act on. `--combined` adds E1-E4 as columns
                     and is beaten by E2 alone on every axis. NOTE: its inner-CV picks the
                     L2 strength by AUC, which is rank-only and therefore blind to where
                     P crosses a threshold — see RESULTS.md "Correction" before reusing it
                     to evaluate a thresholded policy

  why_case.py
                     $0, offline: where a benchmark case's ranked papers stopped, and where
                     the gate and the judge DISAGREE -- reported as disagreement, because
                     second_judge.py measured kappa 0.507 on the >=2 cut and only 8 of 48
                     papers GPT scored 2 were scored >=2 by Sonnet. `rr why` answers this
                     against a product store; the eval harness writes none, which is why
                     this adapter exists. Not available from an artifact: score_total and
                     rrf_score. finescale_p IS carried, for score-2 band papers -- an earlier
                     version of this file said otherwise; see RESEARCH §18.1.

  finescale_domains.py
                     $0, offline: is the fine-scale map still calibrated on the new domains?
                     Reads finescale/finescale_p from a results artifact and hands them to
                     calibrate_finescale.analyse, so no clone, no cache and no API key. Prints
                     the judge-free half and the judge-dependent half under separate headings
                     and projects every judged conclusion through second_judge.py's transition
                     table BEFORE stating it -- the check that would have caught RESEARCH
                     §17.2 before it was written.

  gate_prose_sensitivity.py
                     $0, no new calls: joins the four diagnose_triage runs that scored the SAME
                     602 labelled papers under four repository descriptions, and asks how much
                     the gate depends on what it is told the repo is. Written because §44 saw
                     ONE repository handed marketing prose gate 15 of 15 papers actionable.
                     RESULT (§45): the effect generalises and is monotone -- no prose admits
                     25.1% of the pool, the packaging one-liner 22.1%, the shipped 300 chars
                     20.8% -- and it is not merely strictness, since precision rises 0.828 ->
                     0.920 and AUC 0.918 -> 0.930 alongside. 6000 chars reverses every column.
                     The new part is the DECOMPOSITION: the known +22 net@2 for prose is not the
                     gate finding more good papers (recall FALLS, 74.4% -> 68.5%) but refusing
                     better. CORRECTED by §46: the four conditions §45 skipped DO give the gate
                     a present-but-uninformative description, and the sign inverts. An LLM
                     paraphrase is the LEAST permissive condition measured (16.1%), recall
                     collapses to 52.4%, and net@2 +70 falls BELOW no description at all. So
                     amount and fidelity are separate axes pushing opposite ways, and selection
                     barely matters once the words are verbatim (extractive +91 vs the
                     positional prefix +95, against paraphrase's +70).

  gate_shape.py
                     $0, judge-free: the gate's score distribution per case and its emission
                     rate per population. Exists as the control RESEARCH §17.4 never ran, and
                     refutes it -- the median case puts 73% of a ranked window in one bucket
                     and two cases are at 100%, so concentration alone is not a defect. What
                     survives needs no judge: the gate emits score 3 on 20.0% of scientific
                     papers against 8.0% of ML/CS ones (Fisher p=7.7e-05) and score 0 never.

  probe_score3_band.py
                     ~$0.03, pre-registered in RESEARCH-scientific-software.md §9: on six
                     scientific-software repositories the benchmark's finding about the gate
                     INVERTED -- its score-3 papers were actionable 25/36 while score-2
                     papers clearing the fine-scale rescore were 28/29. Two candidate fixes,
                     both scored against judge verdicts already cached (nothing is
                     re-judged, so the labels cannot drift to suit the answer). BOTH FAILED
                     their pre-registered bars: the rescore over the score-3 band ranks it at
                     AUC 0.710 against 0.84 on the band it was fitted to and drops 2 of 8
                     misses (bar 4) though it costs nothing; a rubric clause catches 8 of 9
                     misses and takes 14 of 52 actionable papers with it, killed by its own
                     >5 clause, worth +0.33 net@2/repo against a 1.03 floor for a 36% smaller
                     digest. The useful finding is that the gate and the rescore fail
                     TOGETHER -- MACE's own paper scores gate 3 and P 0.926 -- so the rescore
                     is not an independent second opinion on what the gate admits
  verify.py          resolve proposed papers against real arXiv (hallucination guard)
  .env.example       template for API keys (copy to .env)
  repos/<case>/      realistic mini-repos profiled in Tier A offline mode
  fixtures/<case>.json   frozen labeled arXiv pools (committed)
  cache/, results/   Tier B verdict cache + run outputs (gitignored)
```
