# Research results and scientific narrative

## Research question and final engineering position

The project began by asking whether an uncertainty-aware agent could assess evidence, decide what to retrieve next, and improve investigation quality at acceptable cost. The work gradually separated several targets that are easy to conflate: predicting annotated evidence completeness, estimating answer correctness, predicting the benefit of another retrieval action, and deciding whether a candidate should be returned or deferred.

The evidence does not establish a calibrated uncertainty-aware decision system or general multi-agent superiority. Structured requirement coverage contains information about annotated support completeness, but that target is not answer correctness, semantic sufficiency or expected retrieval benefit. Model-based assessment was costly, and allocation results did not consistently improve resource use or downstream answer quality. A simpler entity-conditioned retrieval policy later produced a positive, prospectively evaluated lexical answer result on bridge questions. The final system therefore keeps fixed retrieval choices explicit and leaves structured assessment optional.

## Structured evidence assessment and resource allocation

### Early allocation work

UA-004B/C compared structured-uncertainty-guided allocation with random allocation in a small, development-only, support-completion setting. At the 25% allocation setting, the pooled structured ranking yielded a tie-averaged 9.09 newly complete cases, versus 5.91 for random allocation, across 102 additional passages. The fold-local structured ranking averaged 7.39 newly complete cases under its separately defined fold-local allocation. These are different allocation constructions; neither is answer quality, and the small study did not establish a robust allocation advantage. See [UA-004B/C](UA004B_UA004C.md).

### Confirmation of completeness prediction

The UA-004D/UA-005B work used 800 questions to assess whether structured coverage features helped predict annotated-support completeness. A supported-fraction model with retrieval-only fallback had AUROC about **.710**, versus **.536** for retrieval-only features. This is evidence that structured coverage can discriminate this benchmark proxy. It does not show that the assessment predicts semantic correctness or the value of another retrieval.

Earlier UA-003F work reported a same-family replication signal on 300 questions (supported-fraction AUROC .707 vs .623 for retrieval-only), with later exposure audit exceptions for two cases; it is not external validation. See the [UA-003F findings in the uncertainty research record](UNCERTAINTY.md). In UA-004D, among initially incomplete cases, **raw low supported fraction** had recoverability AUROC about .431 and structured expected benefit about .404. Neither score demonstrated useful discrimination of which initially incomplete cases would benefit from further retrieval in the evaluated direction. These below-chance point estimates are not positive evidence of useful retrieval-benefit prediction, and the analysis did not establish statistically significant inverse prediction.

Allocation did not clearly improve on simpler alternatives. At the reported 25% allocation setting, composed reader F1 was .255447 for the structured allocation policy and .260457 for retrieving for everyone. When assessment acquisition cost was included, retrieving for everyone also used fewer provider resources in that comparison (about 7,794 seconds / 696,502 tokens / 800 calls vs about 15,265 seconds / 1,126,592 tokens / 2,397 calls for structured allocation). These quantities belong to that experiment's defined allocation and cost accounting; they should not be combined with other studies' estimands. Calibration, missingness and failure behavior limit the interpretation. See [UA-004D/UA-005B confirmation](UA004D_UA005B_CONFIRMATION.md).

This result informed the product boundary: requirement coverage is an optional diagnostic, not a mandatory prelude to every answer and not an automatic routing signal.

## Reader and answer-contract development

UA-006 examined direct answer reading and related configurations. Results were model, prompt and evidence-contract dependent; for example, the 8B/direct/eight vs 4B/Prompt-A/eight comparison changed both model and answer contract, so it cannot isolate a model effect. Some answer-format changes also affected lexical availability. The work established a versioned direct-answer reader contract used later by UA-009B, but did not establish human semantic correctness. The [UA-006A diagnostic](UA006A_REASONING_DIAGNOSTIC.md) and [UA-006B reader confirmation](UA006B_READER_CONFIRMATION.md) retain the exact historical context.

UA-008A implementation and diagnostic preparation are closed, but its human semantic assessment is still pending and independent. Blank or unfilled packets are not completed ratings. No public claim here treats operational structural validation as human verification.

## Evidence-conditioned retrieval development

### UA-007D: corrected descriptive result, invalid prospective confirmation

UA-007D tested whether an entity discovered in acquired evidence could guide the next retrieval. The corrected descriptive results showed the simple first-title selector recovering 47 more annotated bridge support passages and producing 35 net additional newly complete bridge investigations, with completion gains across 41 connected source-document groups compared with ordinary continuation.

However, a post-freeze scoring identity defect required correction. An AI-assisted review using Claude, separate from the implementation process, recomputed the corrected results from saved records; the experiment itself was not independently replicated. The formal prospective-confirmation status remains **INVALID**. These findings motivated a prospective matched end-to-end test; they are not themselves that confirmation. See [UA-007D report](UA007D_CONFIRMATION.md).

### UA-009B: prospective matched end-to-end evaluation

UA-009B compared ordinary BM25 continuation and simple entity-conditioned continuation using the same shared Investigator, reader, initial evidence, context limits, corpus and matched additional passage budget. The prospective protocol froze before fresh scoring. An AI-assisted review using Claude, separate from the implementation process, recomputed endpoints from saved records and found no material protocol deviation; prospective validity is retained for unaffected endpoints. The experiment itself was not independently replicated. Two defects in descriptive summary fields were corrected in a separately versioned summary. The original frozen summary and scorer were preserved. The owner oversaw the research process; that oversight is distinct from the AI-assisted review and from independent experimental replication.

| Primary bridge measure (n=400) | Ordinary continuation | Entity-conditioned |
| --- | ---: | ---: |
| All-assignment token F1 | .48675209 | .53493842 |
| Exact match | 36.5% | 41.0% |
| Annotated-support recall | approximately .6502 | approximately .7302 |

The paired F1 effect was **+.04818633**, with a connected-source-group paired-bootstrap 95% interval **[+.026057, +.071934]**. The frozen analysis used 10,000 resamples, seed 900009 and the project's UA-002 scoring v2 normalization (not the official HotpotQA normalizer). Relative to ordinary's F1, the point estimate is about 9.9%. The effect interval excludes zero, but includes effects below the +.03 practical reference; the study does not establish an improvement of at least .03.

The primary endpoint contains 400 bridge questions in 396 connected groups. The full population contains 460 questions (400 bridge and 60 comparison) in 453 groups. The resource comparison below is across all 460 questions, not the 400-question primary endpoint: the arms used 530,261 and 530,506 total reported tokens and summed assignment elapsed times of 7,857.14 and 8,101.56 seconds, respectively (about 3.1% more for entity-conditioned, approximately .53 seconds per question). These are summed assignment elapsed values; the report separately records actual wall-clock span.

The 60 comparison questions showed no token-F1 or exact-match improvement. The sample was a practical choice, not a formal power calculation. Freshness means no overlap with recorded historical evaluation and reserved identities/titles under the specified policy; some selected contexts had previously contributed background passages to the pooled corpus.

The result supports a retrieval-quality claim only within its scope: one dataset family, one Qwen3 8B generation configuration and pooled supplied contexts. Evaluation contexts were present in that corpus, which is not unrestricted open-domain retrieval. Token F1 and exact match are lexical measures, not semantic correctness. Annotated support recall is not semantic sufficiency. Citation validity is not semantic grounding. The implementation was developed in a Codex-assisted workflow; separate AI-assisted review using Claude recalculated from saved experimental records, rather than independently rerunning the experiment. Owner oversight and the later owner-run functional acceptance of the Studio are separate activities. Human semantic assessment remains pending. See the [corrected UA-009B report](UA009B_EVALUATION_REPORT.md) and [review record](UA009B_INDEPENDENT_REVIEW.md).

## UA-009C: exploratory initial-only counterfactual diagnostic

UA-009C-B added 200 initial-eight-only reader outcomes for a deterministic, outcome-blind subset of the already examined UA-009B bridge population and reused the existing ordinary and entity-conditioned expanded outcomes. It was a useful fixed-action counterfactual diagnostic, but not a fresh prospective confirmation: population and expanded outcomes had already been examined, execution occurred in a different period, and scorer corrections were versioned after the initial freeze.

On that 200-question subset, F1 was .4438076 initial-only, .4557295 ordinary continuation and .5184853 entity-conditioned. Entity-minus-initial-only was +.0746777 (grouped 95% interval [.038783, .114175]); ordinary-minus-initial-only was +.0119219 ([-.012685, +.037571]). The latter interval includes zero and does not establish equivalence or non-inferiority. Initial-only used approximately 23% fewer reader tokens than entity-conditioned in this selected subset. The diagnostic reused saved initial evidence, so it did not measure a fresh initial-only end-to-end retrieval runtime. It does not validate a deployable stop-versus-continue policy. See [UA-009C-B report](UA009C_B_DIAGNOSTIC_REPORT.md).

## What the results support

- BM25 retrieval, evidence identity, context visibility, structured citations and bounded resource accounting can be integrated into one inspectable Investigator execution path.
- Structured coverage can help predict annotated-support completeness, but this target has not been validated as correctness uncertainty or expected action value.
- The simple entity-conditioned strategy has a prospectively supported lexical bridge-question improvement over ordinary continuation in UA-009B, with the stated pooled-context and single-reader limits.
- Initial-only, ordinary continuation and entity-conditioned continuation are useful explicit fixed configurations with different observed costs and evidence behavior.
- Negative and inconclusive findings argue against forcing an expensive uncertainty assessment or claiming a learned adaptive policy.

## Claims not established

The evidence does not establish calibrated answer correctness, semantic superiority, semantic sufficiency from complete annotations, a validated adaptive stopping/routing policy, general multi-agent superiority, unrestricted open-domain generalization, or effectiveness on real financial-crime investigations. Human semantic assessment remains pending. The examples in the Studio are fictional functional demonstrations, not benchmark evidence.

## Source documents

- [UA-004B/C](UA004B_UA004C.md)
- [UA-004D/UA-005B confirmation](UA004D_UA005B_CONFIRMATION.md)
- [UA-006A](UA006A_REASONING_DIAGNOSTIC.md) and [UA-006B](UA006B_READER_CONFIRMATION.md)
- [UA-007D](UA007D_CONFIRMATION.md)
- [UA-009B evaluation](UA009B_EVALUATION_REPORT.md) and [independent review](UA009B_INDEPENDENT_REVIEW.md)
- [UA-009C-A feasibility analysis](UA009C_A_DECISION_POLICY_FEASIBILITY.md), [UA-009C-B diagnostic](UA009C_B_DIAGNOSTIC_REPORT.md), and [UA-009C-R independent review](UA009C_R_INDEPENDENT_REVIEW.md)
- [Scientific assessment](SCIENTIFIC_ASSESSMENT.md)
