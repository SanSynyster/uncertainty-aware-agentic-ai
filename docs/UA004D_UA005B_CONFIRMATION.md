# UA-004D / UA-005B combined independent confirmation

## Design and population

This same-dataset-family confirmation uses the pinned HotpotQA distractor validation population (revision `1908d6afbbead072334abe2965f91bd2709910ab`). Retrieval is restricted to each question's supplied distractor paragraphs; this is not open-domain retrieval. The frozen v2 historical collector attributed 650 unique exposed question IDs, excluding 650 rows by ID and a further 854 rows by normalized source-title overlap. The eligible pool contained 5,028 bridge and 873 comparison questions. Deterministic hash selection yielded 400 of each type with zero ID or normalized-title overlap. The superseded original preparation is preserved; the selection was not chosen by support or model outcomes.

The frozen Qwen3 4B digest was `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`, using Ollama 0.40.11, temperature 0, seed 17, thinking disabled, context 8,192 and output 384. Retrieval was the existing deterministic BM25 implementation over five initial passages, continued for three more. The answer prompt was `investigator-fixed-v1` (prompt SHA-256 `969d7d4a2109d1d2bae792bf14e1a2e192f61a5a630581509e3471d415d2fba2`; schema SHA-256 `3dade14cde55638655a8ec5aa153fc54e491cc50f86ce3698f673c4daff2148c`). The frozen development-model artifact hash was `77c7276daa8e628c26ac19e517399665d29d3032f14a1c6c4549079e4e292d08`. Fitted models used only the original 138 cases; no confirmation labels were used for fitting, calibration or policy selection. The primary outcomes were fixed in the versioned configuration before acquisition: newly complete annotated support per 100 added unique passages at 25%, and all-assignment token F1 for offline-composed answer policies.

## Acquisition and data quality

All 800 questions have five- and eight-passage evidence snapshots. The expanded snapshot preserves the initial five identities and order, then appends the three ranked unique passages using the same canonical formatter. The 1,600 answer assignments completed: five-passage responses had 798 successful provider responses and two generation-limit truncations; eight-passage responses had 800 successful provider responses. No answer response was retried selectively. Answer generation produced 640 structurally valid candidates at five passages and 701 at eight; 789 and 799 respectively had valid visible citations. Candidate validity, citation validation and operational acceptance remain separate. Lexical outcomes do not establish semantic correctness.

The simplified requirement pipeline made 800 decomposition calls (797 schema-valid, three rejected) and 797 coverage calls (780 schema-valid, 17 rejected); there were no provider failures. It used 567,559 reported tokens and 8,186.7 seconds summed provider latency. Answer generation used 1,600 calls, 1,210,784 reported tokens and 14,664.8 seconds summed provider latency. Total measured provider usage was 3,197 calls and 1,778,343 tokens. These are aggregate provider measurements, not end-to-end wall time. Retrieval took approximately 0.213 seconds summed over the population. Raw requests, responses, evidence and per-assignment records remain in the ignored local run directory.

The first offline scoring attempt exposed a result-shape assumption: canonical evidence record keys are nested under `reference`. The scorer was corrected and the saved 1,600 responses were rescored offline. A second report serialization issue was corrected in the same offline path. Neither correction changed raw provider responses or required inference.

## Evidence-completeness prediction

Complete annotated support was present in 330/800 initial evidence snapshots (prevalence .4125). Frozen development-only models scored the whole confirmation set:

| Frozen predictor | AUROC | AP | Brier | Log loss |
|---|---:|---:|---:|---:|
| Constant development prevalence | .500 | .413 | .242 | .678 |
| Retrieval-only | .536 | .449 | .242 | .677 |
| Supported fraction with missing-value imputation | .685 | .550 | .216 | .621 |
| Supported fraction with retrieval-only fallback | .710 | .572 | .208 | .605 |

These two supported-fraction rows are the same fitted logistic model with different handling of missing coverage, not a comparison of a simple and richer feature set. Twenty questions lacked coverage; only two had complete annotated support. The missing-value imputer assigns those cases a prediction that differs from the retrieval-only fallback, accounting for the AUROC difference (.685 versus .710). On the 780 covered questions the model scored .711 AUROC. The genuinely richer `all_simplified_secondary` model from UA-003F was not evaluated here; no incremental benefit from richer features is established. Retrieval-only AUROC fell from .623 in the previous replication to .536 here. This is a replication of a reference-annotation target, not semantic sufficiency, answer correctness, or calibrated probability. Calibration-in-the-large is descriptive only; no mapping was fitted.

Observed paired metric differences (principal estimates; intervals are source-document-group bootstrap quantiles over fixed predictions, 5,000 resamples): the missing-value-imputed supported-fraction model versus retrieval-only was +.149 AUROC, +.100 AP, −.026 Brier and −.055 log loss; versus constant it was +.185 AUROC, +.137 AP, −.026 Brier and −.056 log loss. The retrieval-only-fallback version versus retrieval-only was +.174 AUROC, +.123 AP, −.033 Brier and −.073 log loss; versus constant it was +.210 AUROC, +.159 AP, −.034 Brier and −.073 log loss. The paired intervals are preserved in `support-policy-summary-v2.json` in the local run. These estimates do not account for development-model fitting uncertainty.

Bridge prevalence was 131/400 (.328), versus 199/400 (.498) for comparison. The retrieval-only-fallback model AUROC was .697 for bridge and .735 for comparison. Its calibration-in-the-large was −.543 for bridge and +.325 for comparison; the missing-value-imputed model's corresponding values were −.567 and +.273. These subgroup point estimates do not establish causal moderation. The coarse supported-fraction distribution was missing 20, zero 187, intermediate 240, and one 353. Model-assessed “fully supported” still gave false reassurance on 136 cases whose gold support was incomplete (95 bridge, 41 comparison), demonstrating that schema validity and model judgment are not semantic labels.

## Annotated-support allocation

The three-passage fixed action made 138 cases newly complete and produced positive annotated-support gain in 184. The primary 25% allocation selected 200 questions and requested 600 added passages; shortfalls yielded about 594–599 realized unique passages depending on ranking/policy. Exact tie-averaged estimates were:

| Policy | Newly complete | Added unique passages | Complete per 100 passages | Mean support recall |
|---|---:|---:|---:|---:|
| Random | 34.50 | 598.5 | 5.76 | .723 |
| Retrieval-only uncertainty | 41.00 | 594.0 | 6.90 | .727 |
| Structured uncertainty | 37.79 | 598.0 | 6.32 | .733 |
| Raw supported fraction | 37.79 | 598.0 | 6.32 | .733 |
| Unmet-requirement rule | 40.72 | 599.1 | 6.80 | .730 |
| Retrieval-only expected benefit | 18.00 | 600.0 | 3.00 | .713 |
| Structured expected benefit | 35.00 | 598.0 | 5.85 | .732 |

“Retrieve for everyone” completed 138 cases while using 2,394 added unique passages over all 800 questions. The retrospective support oracle is not operational and is only an upper bound. Full budget curves are in the generated `support-policy-summary-v1.json` and `policy-curves-v1.svg` within the local run directory.

Tie-averaged newly complete counts across the predefined budget curve were:

| Policy | 10% | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|---:|
| Random | 13.80 | 34.50 | 69.00 | 103.50 | 138 |
| Retrieval-only uncertainty | 12.00 | 41.00 | 70.00 | 112.00 | 138 |
| Structured uncertainty | 14.97 | 37.79 | 80.00 | 111.37 | 138 |
| Unmet-requirement rule | 16.29 | 40.72 | 81.43 | 111.37 | 138 |
| Retrieval-only expected benefit | 9.00 | 18.00 | 56.00 | 88.00 | 138 |
| Structured expected benefit | 11.00 | 35.00 | 77.00 | 108.00 | 138 |

At 100%, all policies select every case and therefore coincide. Lower-budget tie averaging is used for additive case counts; deterministic hash selection remains available for inspecting one reproducible operational allocation.

The observed structured-minus-random effect was +0.55 newly complete cases per 100 passages (10,000 connected-source-group bootstrap 95% interval [−0.97, 2.06]; bootstrap mean +0.52). The observed structured-minus-retrieval-only effect was −0.58 (interval [−2.66, 1.76]; bootstrap mean −0.44). Intervals condition on fixed development-fitted predictions and omit model-fitting uncertainty. The observed differences are small and uncertain; they do not show structured allocation superiority or equivalence.

## Paired answers and offline policy composition

Across all assignments, five versus eight passages gave token F1 .2464 versus .2605 (observed difference +.0141; 10,000-group-bootstrap interval [.0002, .0281], bootstrap average +.0140). Exact match was 81/800 (.1013) versus 88/800 (.1100), observed +.00875 (interval [−.00625, .02375], bootstrap average +.00869). Operational answer availability rose from 640/800 (.800) to 701/800 (.876), observed +.07625 (interval [.05395, .09899]). Valid visible citations rose from 789 to 799. The saved scorer's normalized whole-token contiguous reference containment was 289/800 for five passages and 309/800 for eight; historical substring counts (306 and 326) remain versioned separately. The one-case difference from the review's five-passage count of 290 is question `5ae4988655429970de88d9c1`, with reference `The The`. The project normalizer removes articles, so this reference normalizes to an empty token sequence and is not counted as contained. The review apparently counted the literal phrase. We retain the normalized metric and do not treat empty normalized references as matches.

There were 22 incorrect-to-correct and 15 correct-to-incorrect exact-match transitions (66 correct in both, 697 incorrect in both). Answer text changed for 316 questions; availability increased on 74 and decreased on 13. Among the **627 questions operationally accepted in both conditions in this 800-question confirmation**, mean F1 changed by −.0005. This is separate from the **105 jointly answered questions in the 138-question UA-005A formatting-sensitivity experiment**. Thus about 72% of the overall F1 gain is arithmetically associated with increased availability; conditioning on answered cases is descriptive and not a causal decomposition. Prompt A frequently produces explanatory sentences rather than short reference answers, particularly for yes/no questions. Deferred claims are discarded by the operational answer contract. Reference containment is a lexical diagnostic, not semantic correctness. The 138 newly complete-support cases had mean F1 .2304 at five passages and .2995 at eight (difference +.0691); their exact-match rates were .1014 and .1304. Among all 184 positive support-gain cases, F1 rose .0541; among 616 with no support gain, it rose .0021. Initially complete cases (n=330) had +.0105 F1 and initially incomplete cases (n=470) +.0166. Bridge F1 moved from .2703 to .2826 and comparison from .2225 to .2383. Annotated support gain and lexical answer improvement co-occurred more in these subgroups, but this is not semantic mediation evidence.

At the 25% budget, offline composition selected the eight-passage answer for allocated cases and the five-passage answer elsewhere. The primary endpoint was all-assignment F1:

| Policy | Composed F1 | Exact match |
|---|---:|---:|
| Random | .2499 | .1034 |
| Retrieval-only uncertainty | .2523 | .1050 |
| Structured uncertainty | .2554 | .1037 |
| Raw supported fraction | .2554 | .1037 |
| Unmet-requirement rule | .2509 | .1029 |
| Retrieval-only expected benefit | .2524 | .1075 |
| Structured expected benefit | .2566 | .1062 |
| Initial evidence only | .2464 | .1013 |
| Retrieve for everyone | .2605 | .1100 |

Observed structured-minus-random F1 was +.00555 (10,000-group interval [−.00067, .01238]; bootstrap mean +.00573); observed structured-minus-retrieval-only was +.00312 (interval [−.00560, .01251]; bootstrap mean +.00327). Borderline intervals are not definitive evidence. The overall paired F1 interval is sensitive to resampling: the connected-group interval was [.00016, .02811], while question-iid sensitivity was [.00023, .02827]. The structured expected-benefit policy had a higher point F1 (.2566), but all secondary policy comparisons are exploratory and multiplicity-unadjusted. The raw supported-fraction and fitted supported-fraction policies had equal tie-averaged outcomes at the primary budget, though their full rankings were not identical. All policy outcomes are offline compositions, not live sequential policies.

Among initially incomplete cases, structured allocation selected about 83% incomplete cases, of which 23% became complete; random selected 59% incomplete and completed 29% of those; retrieval-only selected 63% incomplete and completed 33%. Within the gold-defined initially incomplete diagnostic subset, raw low supported fraction had recoverability AUROC about .431 and structured expected benefit about .404. These retrospective subsets are not operational routing labels. Current completeness, recoverability and answer utility are distinct: the completeness predictor does not reliably identify which incomplete cases are recoverable. Retrieval-only expected benefit did not transfer reliably. The unmet-requirement rule is an interesting secondary finding, not a confirmed discovery. Retrospective perfect support-recovery targeting reached about .2585 F1 at the 25% budget, the answer-improvement oracle about .2850, and the current structured policy .2554. These upper bounds use outcomes unavailable to operational policies.

## Costs, review and limits

In the separate 800-case confirmation, five-passage answer generation used 800 calls, 409,444 prompt +104,838 completion =514,282 tokens, and 6,870.8 seconds. Eight passages used 800 calls, 591,444 prompt +105,058 completion =696,502 tokens, and 7,794.0 seconds. At 25% structured allocation, composed answer generation used about 559,033 tokens and 7,078.5 seconds. Charging the full structured assessment adds 567,559 tokens and 8,186.7 seconds, for about 1,126,592 tokens and 15,265 seconds. Retrieve-for-everyone achieved higher F1 (.2605 versus .2554) and lower total provider cost than structured allocation when uncertainty acquisition is charged. To match retrieve-for-everyone's quality-resource point, the uncertainty acquisition would need approximately 76% fewer tokens and 91% lower provider latency; against random at approximately matched F1, about 87% fewer tokens and 95% lower latency. These are composed cost comparisons, not measured live policy latency. With uncertainty already available, only marginal action and answer composition are considered. No newly acquired evidence was passed to a reasoner.

A deterministic, stratified 150-question staged review packet was exported: 75 bridge and 75 comparison, enriched for transitions and changed answers. It contains 240 deduplicated correctness pairs and 300 grounding presentations, with inclusion probabilities/weights and a separate private condition map. All human ratings are blank. Answer style and evidence volume can reveal conditions, so this is not complete blinding. No human semantic validation is yet available.

The main positive result is that the frozen structured predictor retained useful discrimination for complete annotated support on 800 historically screened fresh questions. Allocation differences between structured and random or retrieval-only remain uncertain; downstream eight-passage answers improved average lexical F1 modestly and increased availability, while quality among jointly accepted answers was essentially unchanged. This does not establish semantic correctness, calibrated uncertainty, causal benefit from evidence, or a deployed adaptive agent. The run is a same-family confirmation and does not access or score the reserved calibration or internal-test populations.

## Reproduction

The frozen configuration and historical selection manifest are under `experiments/configs/`. The local ignored run directory is `evaluations/local_llm_runs/ua004d-ua005b/combined-confirmation-v1`. Offline scoring and plots can be regenerated with:

```bash
uv run python scripts/run_ua004d_ua005b_confirmation.py --phase score --resume --overwrite-scores
uv run python scripts/export_ua005b_semantic_review.py
```

Scoring version `ua005a-lexical-answer-scoring-v3` uses normalized whole-token contiguous containment and writes new v2-derived files; it does not overwrite v1 score files or raw ledgers. Offline scoring now loads the saved assignment ledger directly and does not require the original absolute corpus paths. A relocated artifact directory is accepted only when the saved assignment identities, call manifests, visible-evidence hashes, model digest, and ledger hash remain compatible. This is a narrow portability change; historical request identities are unchanged.

No precise numerical go/no-go threshold for UA-005A-R was frozen. It proceeded as a bounded formatting sensitivity because all appended passages in the historical expanded condition had a concrete duplicated-prefix defect. The corrected generation changed outcomes, but formatting cannot be separated from ordinary run-to-run generation variation. No retrospective threshold is asserted.

These commands do not perform inference. The acquisition command is documented by `uv run python scripts/run_ua004d_ua005b_confirmation.py --help`; compatible records can be resumed without replacing completed assignments.
