# UA-009C-A — Final uncertainty-aware decision-policy feasibility

## Decision and scope

**Verdict: INSUFFICIENT COUNTERFACTUAL DATA.** The saved records do not support evaluating the full stop / ordinary continuation / entity-conditioned choice on a matched population. They do support an exploratory paired comparison of ordinary and entity-conditioned retrieval. That comparison favors entity conditioning on bridge lexical F1, but the available inexpensive selector signals do not identify the six cases where it lost, and no saved initial-eight-only answer exists for each UA-009B question.

This is an offline analysis of saved records only. No inference, retrieval, human assessment, or production-policy change was made. Any policy choice based on UA-009B outcomes is post hoc and is not a new prospective validation.

## Decision targets

The investigation decision has two boundaries:

1. After initial retrieval: stop and read; continue ordinary BM25; or use the simple evidence-conditioned entity query.
2. After the reader: operationally accept a structurally valid, visible-citation candidate, or return unavailable/rejected status under the existing contract.

Operational acceptance, citation validity, answer availability, and a model uncertainty field do not establish semantic correctness. The saved records support distinct, incomplete analyses of these targets:

| Target | What saved data can establish | What they cannot establish |
|---|---|---|
| Annotated-support completeness | Historical support prediction and retrieval outcomes, with their stated populations and annotation limits | Semantic sufficiency of evidence |
| Additional evidence acquisition | Fixed BM25 allocation studies and UA-009B matched ordinary/entity support outcomes | Whether a newly acquired fact improves a reader for an unobserved question |
| Downstream lexical answer improvement | Matched ordinary/entity outcomes on UA-009B | Semantic correctness or generalization beyond the evaluated scope |
| Computational cost | Measured latency and tokens for recorded actions | A universally preferred quality-cost weight or all counterfactual route costs |
| Semantic correctness | No completed population-level human endpoint; UA-008A is still pending | A semantic correctness predictor or calibration claim |

## Historical compatibility inventory

| Records | Available evidence | Compatibility for action selection |
|---|---|---|
| UA-003E/F | Structured requirement and coverage outputs; OOF support-completeness prediction and a separate 300-question replication | Support-completeness signal only. Not matched reader outcomes for stop, ordinary, and entity actions. |
| UA-004B/C | Offline fixed-BM25 evidence acquisition and support-gain allocation, including grouped development comparisons | Measures support recovery, not downstream answer improvement. It does not provide reader counterfactuals. |
| UA-004D/UA-005B | Large reader and structured-assessment confirmation with five/eight evidence conditions | Useful evidence-count and support-prediction context, but different population/configuration and no UA-009B-matched 8-only, 8+3 ordinary, and 8+3 entity arms. |
| UA-005A | Five/eight reader and formatting-sensitivity records | Different historical populations and conditions; no matched UA-009B action set. |
| UA-006A/B | Factorial and reader-confirmation outputs, including five/eight passage conditions | Reader/model/contract and population differ. Five/eight results cannot supply an initial-eight-only counterfactual for UA-009B. |
| UA-007A | Thirty-question fixed-five, fixed-eight, and requirement-guided adaptive pilot with answer and resource records | Adaptive starts from five passages and uses a different requirement-assessment path. It does not provide the missing UA-009B initial-eight-only result. |
| UA-007D | Matched retrieval outcomes and annotated-support results | No answer-generation outcomes; cannot stand in for downstream answer value. |
| UA-009B | 400 bridge and 60 comparison questions, paired ordinary and simple entity-conditioned 8+up-to-3 retrieval, same Qwen3 8B direct reader, scorer, and execution contract | Compatible for the ordinary-versus-entity comparison only. No matched initial-eight-only reader output. |

No incompatible reader, prompt, corpus, population, or budget results were pooled as if they were a controlled action comparison.

## Runtime-observable signals

Potential low-cost signals at the initial retrieval boundary include passage count, distinct source-document count, BM25 score distribution/gaps, question-to-evidence lexical overlap, and evidence redundancy. These can be computed from the acquired initial evidence, but the UA-009B scoring records do not provide a prospective policy evaluation of them.

After deterministic entity selection, the existing path exposes whether a title was selected, its origin (question, acquired passage text, or visible source-title metadata), fallback reason, exact/normalized title resolution, and remaining budget. Entity origin is an observable routing signal, not evidence that the selected document will help. Selector execution itself has a measured cost.

Additional retrieval outcomes and annotated-support gain are available only after the action; gold support labels are evaluation-only and cannot be policy inputs. Reader acceptance and citation checks occur later still. They are operational outcomes, not calibrated correctness probabilities. No signal in this analysis uses gold labels or final answer scores as a runtime input.

## Matched ordinary/entity results and action-selection headroom

All 400 bridge pairs and all 60 comparison pairs were included. These values reproduce the frozen UA-009B score rows:

| Population | Ordinary F1 | Entity F1 | Paired difference | F1 gains / losses / ties | Ordinary / entity exact match |
|---|---:|---:|---:|---:|---:|
| Bridge, n=400 | .486752 | .534938 | +.048186 | 32 / 6 / 362 | .3650 / .4100 |
| Comparison, n=60 | .633056 | .633056 | .000000 | 0 / 0 / 60 | .5667 / .5667 |
| Combined, n=460 | .505835 | .547736 | +.041901 | 32 / 6 / 422 | .3913 / .4304 |

The bridge primary interval remains the frozen grouped 95% interval [.026057, .071934]. This report does not rescore or replace UA-009B's primary endpoint.

An outcome oracle that chooses the higher-F1 saved action separately for every bridge question reaches .544236, only **.009298 F1 above always entity-conditioned**. It is not deployable: it uses the answer outcomes it is meant to predict. Relative to always ordinary, the same oracle is +.057484. The small remaining headroom over the already successful entity action, together with 362 ties, leaves little demonstrated room for a learned selector.

The saved entity-origin signal is not a help-versus-harm discriminator. On bridge questions, evidence-text origin occurred 353 times and contained all 32 gains, all six losses, and 315 ties. The 41 `mentioned_title_already_acquired` fallbacks, five visible-source-title selections, and one question-origin selection were all F1 ties. This pattern may separate “an outcome changed” from “no observed change” in this already examined sample; it does not distinguish which changed outcomes are gains versus losses. Ordinary and entity arms each made one reader invocation per assignment, and entity discovery used no LLM call.

### Candidate policies

| Candidate | Bridge F1 | Decision frequency | Interpretation |
|---|---:|---:|---|
| A. Always ordinary | .486752 | 0 entity actions | Matched baseline |
| B. Always entity-conditioned | .534938 | Entity selected on 359/400 bridge questions; ordinary fallback on 41 | Observed successful retrieval strategy |
| C. Existing entity-conditioned fallback | .534938 | Same 359/400 and 41/400 split as B | Operationally identical to B, not a separate improvement |
| D. Post hoc: use entity action only for evidence-text origin | .534938 in saved outcomes | 353/400 entity actions | Non-evidence-origin cases tied, so this recreates B's F1 here; it is outcome-inspected, not validated |
| Outcome oracle | .544236 | Per-question hindsight | Non-deployable upper bound |

For D, the measured selector still runs to learn origin. Its route cost is reconstructed as entity-arm time for evidence-text origin and ordinary-arm time plus measured selector latency otherwise. Estimated bridge time above ordinary is +.5330 seconds/question, versus measured +.5297 seconds for always entity. This is not a live measurement and shows no useful resource saving. No compact predictor was fit: there are only six bridge losses, most pairs tie, and the population has already been used to examine the result.

## Quality and cost

For bridge pairs, entity minus ordinary differences were:

| Measure | Mean difference | Median | 90th percentile | Positive / negative / tie |
|---|---:|---:|---:|---:|
| Provider-reported total tokens | +0.45 tokens | 0 | 34 | 135 / 133 / 132 |
| └ prompt tokens | +0.15 tokens | 0 | 32 | — |
| └ completion tokens | +0.31 tokens | 0 | 3 | — |
| Provider latency | +0.034 s | +0.023 s | +0.611 s | 212 / 188 / 0 |
| Retrieval latency | −0.005 s | +0.008 s | +0.249 s | 201 / 199 / 0 |
| Total assignment elapsed time | +0.530 s | +0.521 s | +1.151 s | 349 / 51 / 0 |
| Entity-selection latency | +0.503 s | +0.414 s | +0.635 s | entity path only |

Across all 460 questions, the mean elapsed difference was +.531 seconds and the mean token difference was +.533 tokens. The observed quality result is therefore accompanied by approximately half a second more elapsed time per assignment, mostly local selector work, while provider latency and token differences are small. These quantities remain separate; retrieval, provider, selector, tokens, and end-to-end elapsed time are not interchangeable.

For an explicit cost-preference illustration only, let utility difference be `delta F1 - lambda * delta elapsed seconds`, where lambda is F1 units assigned to one extra second per question. Using the bridge mean differences, the net is +.04819 at lambda 0, +.04289 at .01, +.02170 at .05, and −.00479 at .10. The break-even lambda is about .091 F1/second. This range does not select a preferred cost weight or establish a universal utility function.

## Stop versus continue

The full three-action question cannot be answered offline. UA-009B contains ordinary 8+up-to-3 and entity-conditioned 8+up-to-3 reader outcomes, but no matched initial-eight-only reader outcome for each question. UA-007A has a small fixed-eight arm but its adaptive path starts at five passages and incurs requirement decomposition/coverage calls; UA-006B and earlier studies use different populations or reader/configurations. Support completeness cannot be used to fabricate an initial-only answer.

An independent reviewer initially estimated, post hoc, that an initial-only bridge action might save about **2.8 seconds out of 17.7 seconds (16%)** and **9% of tokens**. **Correction dated 2026-12-29:** the token estimate omitted passage identifiers and formatting and is superseded by the measured initial-only diagnostic: 178,329 reader tokens versus 230,980 ordinary and 231,251 entity-conditioned, approximately **23% fewer tokens** than entity-conditioned (or equivalently, entity-conditioned uses approximately **30% more** tokens than initial-only). The reviewer’s revised timing reconstructions are approximately **3.7 seconds per stopped question (22%)** relative to ordinary continuation and **4.3 seconds (24%)** relative to entity-conditioned continuation. These estimates assume comparable model-loading duration and roughly equal costs for the two historical retrieval searches, which were not separately timed. They are reconstructions, not measured end-to-end savings. Structured requirement assessment in UA-007A cost about 19 seconds per question, substantially more than these estimated savings.

The after-reader choice is also bounded: the existing reader contract determines whether a candidate is accepted or returned unavailable/rejected. The saved UA-009B run has no matched extra reader attempt or semantic adjudication counterfactual. Operational acceptance should remain distinct from correctness.

## Structured uncertainty assessment

The simplified coverage component predicts how much annotated support appears covered. UA-003E had schema-valid coverage on 134/138 cases; on grouped development folds, all simplified features reached AUROC .789 and AP .713 versus retrieval-only .528/.469. UA-003F's separate 300-question replication had 293 valid coverage assessments and reported supported-fraction AUROC .707 versus .623 for retrieval-only. These are support-completeness findings, not semantic-correctness or expected-action-benefit estimates. OOF discrimination does not establish calibrated probabilities or transport to another reader/action setting.

In UA-004B/C's offline 25% allocation, structured uncertainty yielded 8 newly complete cases per 100 additional passages versus a random-allocation mean 5.91; the grouped difference from random was +3.12 with 95% interval [−.91, 7.11]. Against retrieval-only uncertainty the difference was +4.01 [−1.79, 8.33]. Those intervals include zero, the action target was support completion rather than answer improvement, and fit/acquisition uncertainty was not fully represented.

The exact UA-004B/C tie-averaged counts at this budget are **9.0909** newly complete cases for structured uncertainty and **5.91** for random, each across **34 selected investigations × 3 additional passages = 102 passages**. These counts differ from the original single hash-selected allocation (8 versus 5.905 expected random). Normalized explicitly, the tie-averaged rates are 8.9127 and 5.7941 newly complete cases per 100 passages; their difference is 3.1185 per 100. The grouped bootstrap's observed rate difference was 3.1156 per 100 (bootstrap mean 3.12; 95% interval [−.9052, 7.1078]). The random-allocation average and structured tie average are not the original single allocation counts.

The separate UA-004D/UA-005B 800-question confirmation measured support-completeness AUROC **.7100** for supported fraction with retrieval-only fallback versus **.5362** retrieval-only. At the 25% structured allocation, the composed reader F1 was **.255447** versus **.260457** for retrieve-for-everyone. With assessment treated as already available, answer-generation cost was 7,078.5 seconds and 559,033 tokens for structured allocation versus 7,794.0 seconds and 696,502 tokens for retrieve-for-everyone; this is the answer-only scenario. When the assessment acquisition is charged to structured routing, its total was 15,265.3 seconds, 1,126,592 tokens, and 2,397 provider calls. Retrieve-for-everyone requires no assessment and remains at 7,794.0 seconds, 696,502 tokens, and 800 calls. Under that end-to-end accounting, retrieving for everyone had both higher F1 and lower total provider cost. The 25% F1 differences were small and uncertain: structured minus random observed +.005552 (group-bootstrap mean +.005734, 95% interval [−.000673, .012377]); structured minus retrieval-only observed +.003116 (bootstrap mean +.003269, interval [−.005602, .012512]). This evidence does not establish an allocation advantage over the simpler alternatives.

Assessment failure/missingness must not be interpreted as evidence of complete support. In UA-007A, decomposition took about 286 seconds and coverage about 295 seconds; together they were about 79% of adaptive provider latency and 44% of tokens. Its 30-case adaptive pilot had lower F1 than fixed eight and substantially greater cost; acquisition order and prefix caching limit direct timing comparison. No coverage call was repeated here.

**Recommendation:** retain structured coverage as an optional diagnostic or experimental input, disabled by default. Do not use it as a default stop/continue or entity-routing policy. The successful deterministic entity-conditioned strategy remains opt-in; ordinary continuation remains the baseline and fallback.

## Proposed bounded follow-up, not authorized or executed

The recommended UA-009C-B is a matched fixed-action diagnostic on **200 existing UA-009B bridge questions**, requiring 200 initial-eight-only reader calls and reusing the ordinary and entity-conditioned outcomes already saved for those same questions. It is a practical precision choice, not a formal power calculation. It requires no new retrieval campaign and no comparison extension. This design directly supplies the missing initial-only outcomes and compares three fixed actions; it does not prospectively validate a deployable stopping policy. The population and expanded outcomes have already been examined, so the new contrast remains exploratory.

## Preservation and validation

All 920 UA-009B raw assignment files match their per-file manifest and aggregate SHA-256 `d5da3b8106663307ae4018d22f9ae45a6bdce2c0523d65b4daa8871b2299ad85`. The frozen score JSONL remains SHA-256 `64b81106170019a33fe9a3f811edcc468f98b97761e86d335547326acd526718`; the original frozen summary remains `42981cbce7384422f3b6055d89f7f219b61055703cadc6ff420859b130da621f`; the versioned descriptive correction remains `a0f84de4e4d0fdfe6629c1b4d2e304a693d374129026f90fc765488a14979540`. UA-007D raw retrieval and corrected v4 score hashes still match `dec956d67b546584d636faa287d9a6938dc7c37928a6d6870530207f58a9cbbb` and `b289b2bc5afc05cb92c4d66f3cafd50fa5c5f12d8120a2a93a1110b3a7d75884`. The UA-009B artifacts were read only; UA-007D, UA-009A demonstration, and UA-008A assessment materials were not edited.

The reproducible analysis is `scripts/analyze_ua009c_a_policy_feasibility.py`; focused synthetic tests verify matched-pair/oracle arithmetic and reject incomplete pairs. Its default invocation reads saved UA-009B records and writes JSON to standard output only. UA-009C-A closed before the initial-only diagnostic; its report correction and analysis remain part of the historical record.
