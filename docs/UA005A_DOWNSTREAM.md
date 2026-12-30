# UA-005A — paired downstream reasoning

## Design and execution

UA-005A asks whether the three passages recovered by the UA-004B fixed-BM25 action help the shared reasoner produce better answers. It uses all 138 UA-003A development questions across 133 connected source-document groups. Each question has a saved five-passage evidence snapshot and the exact three saved action passages appended in their retrieval order. There was no new retrieval, and the calibration and internal-test partitions were not read or scored.

One concise candidate-only prompt was tried on a deterministic, balanced 24-question diagnostic: six bridge and six comparison questions in each initial annotated-support completeness stratum. It yielded 16/24 structurally meaningful candidates, eight null candidates, 16/24 with valid visible citations, 9/16 lexical exact matches and mean token F1 .638 among the 16. Its 12,346 reported tokens and 75.4 seconds summed provider latency were measured. It missed the predeclared 18/24 engineering viability threshold. The single predefined fallback used the unchanged `investigator-fixed-v1` prompt and schema: 20/24 structural candidates, 23/24 with citation IDs resolving to visible evidence, and 20 accepted answers. Its structural candidates had 5/20 exact matches and mean token F1 .382. These small diagnostics select an answer-generation configuration by structural availability only, not correctness; the candidate-only prompt's lexical scores are not evidence of superior semantic quality.

The fallback was frozen for the 276 primary assignments. It reused its 24 compatible five-passage diagnostic responses and generated the remaining 252 responses. The conditions were interleaved in deterministic hash order; each provider request was independent and received only the question and that condition's evidence. The model did not receive answers from another condition, reference answers, support annotations, uncertainty scores, or allocation membership.

| Setting | Value |
|---|---|
| Model | Qwen3 4B, digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` |
| Runtime | Ollama 0.40.11 |
| Generation | temperature 0, seed 17, thinking false, context 8192, output 384, timeout 120 s |
| Selected prompt/schema | `investigator-fixed-v1`; SHA-256 `969d7d4a…d2fba2` / `3dade14c…2148c` |
| Conditions | saved five passages; same five plus three saved unique passages |
| Completed primary assignments | 276/276; no transport failures |

The active provider-response ledger preserves all raw outputs. A derived trace view corrects the first implementation's trace-event `prompt_version` field from the enclosing recorded prompt identity; the original ledger was not rewritten. Five-passage and eight-passage evidence identities are hashed in the run manifest.

## Answer outcomes

The endpoint is lexical normalized exact match against the benchmark answer, not a semantic correctness judgment. The all-assignment denominator is 138; invalid, null, echo and generation-limit outcomes count as unsuccessful there. Token F1 also uses all 138 assignments in its operational aggregate, assigning zero to unavailable answers. Conditional exact match uses only operationally accepted answers. Candidate-only metrics are kept separately.

| Metric | Five passages | Eight passages |
|---|---:|---:|
| Structural candidates / accepted answers | 106/138 | 123/138 |
| All-assignment exact match | 22/138 (15.9%) | 27/138 (19.6%) |
| Exact match among accepted answers | 22/106 (20.8%) | 27/123 (22.0%) |
| Mean token F1, all assignments | .288 | .356 |
| Mean token F1 among structural candidates | .375 (n=106) | .399 (n=123) |
| Responses with citation IDs resolving to visible evidence | 132/138 | 137/138 |
| Prompt tokens | 71,129 | 107,145 |
| Completion tokens | 18,746 | 17,980 |
| Summed reported tokens | 89,875 | 125,125 |
| Summed provider latency | 1,153.9 s | 1,263.5 s |

All 138 eight-passage calls returned a provider response. Three five-passage calls ended at the generation limit; their reported usage is included. Other non-accepted five-passage results were 28 null candidates and one question echo. Eight-passage results included 13 nulls and two echoes. There were no schema-invalid outputs. Every structurally valid candidate had valid visible citation identifiers (106/106 and 123/123). Citation visibility is not evidence entailment. Reference-answer containment was 59/106 and 76/123 among structural candidates. This is a lexical diagnostic, not semantic correctness: candidates containing the normalized reference can still contradict it, and correct paraphrases may fail. Prompt A frequently produces explanatory sentences instead of short reference-shaped answers, especially for yes/no questions. Deferred claims are discarded by the operational answer contract.

Answer text changed in 57/138 pairs. Operational answer availability became available in 18 cases and unavailable in one. Citation validity became valid in five cases and invalid in none. Exact-match transitions were 7 incorrect-to-correct, 2 correct-to-incorrect, 20 correct-to-correct and 109 incorrect-to-incorrect. The paired increase was 5/138 = 3.62 percentage points (2,000 source-document-group bootstrap interval [0.00, 8.09] points). Mean all-assignment token F1 increased .0676 (interval [.0290, .1148]). These intervals do not turn lexical metrics into semantic correctness. About 72% of the overall F1 gain is arithmetically associated with answer-availability changes (18 newly available, one newly unavailable); this is not a causal decomposition. Among the 105 questions answered in both conditions, mean F1 rose by about .027 (10,000 source-document-group bootstrap interval [−.010, .070]); exact match rose by about 1.9 percentage points (interval [−2.7, 6.7]). Nine exact-match pairs were discordant (seven improved, two regressed); the two-sided sign test is about p=.18 if pairs are treated as independent. Connected source groups make that assumption imperfect, and a larger group bootstrap interval includes zero. Conditioning on both answered cases does not isolate a causal evidence or prompt effect.

### Evidence and answer changes

All 24 cases that became complete under the annotated support set had a five-passage exact match in 4/24 and an eight-passage exact match in 7/24: three moved from incorrect to correct and none moved from correct to incorrect. Their mean token-F1 difference was .229. Across the other 114 cases, four moved to exact match and two moved away, for a net gain of two. Among all 33 cases with any annotated-support gain, four moved to exact match and none moved away. Among the 105 without annotated-support gain, three improved and two worsened. Support gain and answer change can occur together, but this observational decomposition is not a mediation or causal estimate.

The initially incomplete group (81 cases) had 11/81 exact matches at five passages and 17/81 at eight; six improved and none worsened. Initially complete cases (57) went from 11 to 10 exact matches, with one improvement and two regressions. By question type, bridge cases went from 14/77 to 19/77 (five improvements, no regressions); comparison cases remained 8/61 overall (two improvements and two regressions). These subgroups are small, and annotated completeness is not semantic sufficiency.

## Offline policy composition

The policy exercise composes saved answers: selected questions use their eight-passage answer; unselected questions use their five-passage answer. Each composed policy has one final answer call per question. This is not a live sequential policy and the newly retrieved evidence was not passed through a later reasoner after an initial answer. The learned policy scores are existing grouped OOF scores from these development questions; source-group bootstrap intervals condition on those fixed predictions and do not include model-fitting uncertainty.

At the primary 25% budget, `floor(.25 × 138) = 34` questions receive three extra passages (102 unique passages). Equal-score boundary cases receive equal inclusion probability for expected additive outcomes; a deterministic allocation remains available for inspection. Random allocation's exact expectation is primary. The separate 5,000-draw simulation showed random allocation variability; its Monte Carlo mean is not substituted for the exact expectation.

| Policy | All-assignment EM | Mean token F1 | Answer coverage | Expected incorrect→correct | Expected correct→incorrect |
|---|---:|---:|---:|---:|---:|
| Initial only | .1594 | .2881 | .7681 | 0 | 0 |
| Random, exact expectation | .1683 | .3048 | .7985 | 1.725 | .493 |
| Retrieval-only uncertainty | .1667 | .3023 | .7971 | 2 | 1 |
| Structured uncertainty | .1891 | .3317 | .8228 | 4.091 | 0 |
| Raw supported fraction | .1874 | .3303 | .8241 | 3.864 | 0 |
| Unmet-requirement rule | .1748 | .3139 | .8205 | 2.125 | 0 |
| Retrieval-only expected benefit | .1667 | .2983 | .7826 | 2 | 1 |
| Structured expected benefit | .1884 | .3223 | .8116 | 4 | 0 |
| Retrieve for everyone | .1957 | .3557 | .8913 | 7 | 2 |
| Retrospective answer-improvement oracle | .2101 | .3405 | .8111 | 7 | 0 |

The oracle uses observed answer changes and is only a retrospective upper bound; its selected cases are not operationally available. It maximizes exact-match improvements, not token F1 or coverage.

Tie-averaged structured uncertainty minus exact random allocation was +2.07 percentage points in all-assignment exact match; the 2,000-resample source-document-group interval was [+0.12, +4.22]. Versus retrieval-only uncertainty, the difference was +2.24 points with interval [−1.03, +5.71]. Allocations were reconstructed within each bootstrap population. The first interval is conditional on these fixed OOF predictions; neither comparison establishes independent superiority. Random's 5,000-draw SD was about 1.28 net exact-match cases.

Pooled score ranking selected 34 cases, all with supported fraction zero (44 cases had zero). Within-fold ranking to avoid cross-fold score-scale comparisons tie-averaged 3.35 additional exact matches (all-assignment EM .1837), versus 4.09 pooled. Fold-local retrieval-only uncertainty tie-averaged one additional exact match (.1667), and fold-local random expectation was 1.19 (.1680). The pooled advantage is sensitive to fold score scales and must not be interpreted as learned recoverability.

Benefit capture is secondary and unstable, not the principal policy result. The original point estimate remains 4.09 of five net exact-match improvements (81.8%), with a small denominator. Recomputing a 10,000-draw connected-group bootstrap with allocations rebuilt within each resample gave 6.1% of draws with nonpositive total EM improvement; the capture-ratio interval, conditional on a positive total-improvement denominator, was 27.3%–280.0%. This differs modestly from the independent review's approximate 29%–271% under its temporary analysis settings; neither interval is a stable population parameter. Ratios can exceed 100% when selected gains coexist with harms elsewhere. Token-F1 benefit capture was 64.5%, and answer-coverage benefit capture was 44.4%. These ratios remain secondary summaries. Structured allocation avoided an expected 0.49 harmful EM transitions relative to random and one relative to retrieval-only, while saving 312 passages against retrieve-for-everyone. Passage savings do not imply total computation savings.

Across allocation fractions 10%, 25%, 50%, 75% and 100%, all-assignment exact match was:

| Policy | 10% | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|---:|
| Random exact expected | .1628 | .1683 | .1775 | .1865 | .1957 |
| Retrieval-only uncertainty | .1667 | .1667 | .1739 | .1739 | .1957 |
| Structured uncertainty | .1638 | .1891 | .1957 | .1884 | .1957 |
| Unmet-requirement rule | .1653 | .1748 | .1907 | .1957 | .1957 |
| Structured expected benefit | .1667 | .1884 | .1957 | .1957 | .1957 |
| Retrospective oracle | .2101 | .2101 | .2101 | .2101 | .1957 |
| Retrieve for everyone | .1957 | .1957 | .1957 | .1957 | .1957 |

The oracle curve's 100% endpoint equals retrieve-for-everyone because selecting all cases also includes answer regressions; at lower budgets the outcome-based oracle takes only beneficial cases and fills its remaining slots by a deterministic rule. That is why it is a retrospective bound and not an operational policy. Reusable SVGs are generated with `uv run python scripts/plot_ua005a_policy.py` into the ignored local run directory.

## Resource interpretation

The actual 276 primary answer calls reported 215,000 tokens and 2,417.4 seconds of summed provider latency; measurements were present for all calls, including the three generation-limit responses. The additional failed-viability prompt diagnostic used 24 more calls, 12,346 tokens and 75.4 seconds. The Prompt A fallback diagnostic's 24 calls are already part of the 276 primary records. No monetary inference cost is assigned.

At 25%, structured uncertainty's composed answer calls use an expected 98,335 reported tokens and 1,173.6 seconds provider latency, plus 34 retrieval actions / 102 unique passages. New evidence volume is estimated at 5,819 UTF-8 bytes divided by four; this is not a tokenizer measurement. Retrieve-for-everyone uses 125,125 answer tokens, 1,263.5 seconds and 414 added passages. Retrieval is local and fast, but these provider latencies are not end-to-end wall-clock measurements.

Two feature-cost scenarios matter:

* **Features already available:** the structured policy's coverage-acquisition cost is sunk for this marginal comparison. It does not reduce answer-generation cost compared with retrieval-only allocation, though its composed answer outcome is better on this development sample.
* **Coverage acquired specifically for routing:** summing the saved UA-003E decomposition and coverage records verifies 276 responses, 100,023 reported tokens and 1,451.708 seconds provider latency. Structured allocation therefore composes to about 414 provider responses, 198,358 reported tokens and 2,625.4 seconds provider latency including answer generation. It uses fewer passages than retrieve-for-everyone but has lower lexical EM (.1891 versus .1957) and entails the additional LLM assessment cost. The current method does not demonstrate a total computational advantage when uncertainty is acquired solely for routing.

## Review and confirmation readiness

`scripts/prepare_ua005a_review.py` preserves the earlier packet and generates corrected v3 materials over the same 100-question population: all 57 changed-answer cases plus 43 hash-selected unchanged cases (55 bridge/45 comparison). It deterministically shuffles candidate presentation and within-question condition order, uses opaque IDs, and places the private condition mapping separately. Stage 1 contains 156 deduplicated question/candidate pairs; stage 2 contains 200 grounding presentations. Inclusion probabilities and inverse-probability weights are recorded in the local selection/mapping files; ratings are blank. The changed-answer enrichment means unweighted packet outcomes are not population estimates. Answer style and evidence volume can reveal conditions, so blinding is limited.

`scripts/prepare_ua004d_confirmation.py` preserves the earlier selection as a superseded preparation artifact and freezes a corrected v2 population. Its attributed identity manifest contains 650 historically exposed question IDs; those exclude 650 pinned rows directly, while title overlap excludes 854 additional rows. The eligible population is 5,028 bridge and 873 comparison questions. The 800 selected cases are hash-ordered 400/400 with zero ID or normalized source-title overlap. The collection includes UA-002, UA-003A partitions and smoke runs, DEV-011A/B, DEV-012A, executed diagnostics, and all 300 UA-003F replication questions plus disclosed exposure exceptions. Identities are used for exclusion only; calibration/internal-test outcomes are not inspected. Four existing models remain frozen on the original 138 development cases. This protocol is preparation only; the confirmation acquisition follows in the next work package.

The historical eight-passage condition had a formatting defect: each of the 414 appended passages had a duplicated `Source: … Sentence:` prefix. The original raw requests, responses, hashes and scores remain unchanged. An explicit legacy reconstruction mode reproduces all 276 original evidence hashes; new evidence uses the shared idempotent canonical formatter and one prefix per passage. UA-005A-R regenerates all 138 eight-passage answers as a separate sensitivity experiment.

## Interpretation

The eight-passage condition improved lexical answer yield by five cases, increased answer coverage by 17 net cases, and improved average token F1. Most of the exact-match gain was among initially incomplete cases and the 24 cases made complete by annotated support. However, fixed-larger retrieval performed best on all-assignment EM and F1 in this paired sample; structured allocation did not exceed it. The apparent structured-policy gain over random is development-only, tie-sensitive and conditional on fold-fitted predictions. The experiment does not show that semantic correctness improved, that annotated support caused answer improvement, that uncertainty is calibrated, or that a sequential adaptive investigator is beneficial.

The next useful step is independent human review of the staged answers and grounding, followed by a fresh paired downstream confirmation only if that review supports the automatic labels. The prepared UA-004D population can test support allocation, but it does not by itself confirm answer quality. A sequential policy needs evidence that action selection improves actual answers under a measured acquisition-cost budget.

## UA-005A-R formatting sensitivity

The separate canonical-format run completed all 138 corrected eight-passage calls. All-assignment F1 was .3049 for corrected eight passages and .2881 for reused five passages, a +.0168 difference (the historical duplicated-prefix comparison was +.0676). Exact match was 22/138 in each corrected condition, with four gains and four losses. Corrected eight-passage accepted coverage was 121/138. A new execution cannot distinguish the format correction from ordinary generation variability. The corrected-versus-historical eight-passage comparison declined by .0508 F1 and five exact matches. The frozen allocation composition retained a positive structured-versus-random point estimate; structured versus retrieval-only remained uncertain. Full metrics and costs are in [UA005A_FORMATTING_SENSITIVITY.md](UA005A_FORMATTING_SENSITIVITY.md). The combined independent confirmation proceeds with canonical evidence formatting and the existing frozen models and policies.
