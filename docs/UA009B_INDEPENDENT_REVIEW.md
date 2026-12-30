# UA-009B independent scientific review summary

**Verdict:** PASS WITH CORRECTIONS. **Prospective validity:** retained for the unaffected endpoints. The reviewer independently reproduced the primary endpoint, secondary answer metrics, evidence metrics and grouped intervals from the saved raw records. No material protocol deviation was identified.

## Corrected descriptive fields

The original frozen summary is preserved unchanged. Two descriptive fields were wrong:

1. `structural_validation_rejection_count` treated every status other than the literal `accepted` as rejection. Actual successful status is `valid_visible_citations`. Derived from saved records, the strata are ordinary bridge 366 valid / 33 unavailable / 1 structurally invalid; entity bridge 379 / 21 / 0; ordinary comparison 58 / 2 / 0; entity comparison 58 / 2 / 0. Totals: 861 valid, 58 unavailable, one structurally invalid.
2. `provider_latency_seconds_total` read an unpopulated field and returned zero. The correct source is `provider_latency_seconds`, the field used by the scorer's mean and paired latency calculations. Corrected totals are ordinary bridge 5,322.8266 s, entity bridge 5,336.4838 s, ordinary comparison 784.8835 s, and entity comparison 788.8084 s.

Both defects are descriptive only. They do not affect F1, exact match, accepted-answer coverage, failure treatment, evidence metrics, paired transitions, bootstrap inputs or intervals. The versioned v2 correction is derived from saved score rows; no frozen code or output was changed.

## Endpoint and interpretation

For all 400 bridge pairs, ordinary F1 was .48675209 and entity-conditioned F1 was .53493842; paired difference +.04818633, grouped 95% interval [+.026057, +.071934], gains/losses/ties 32/6/362. The bridge bootstrap uses 396 connected groups; the whole population has 453 groups. The independent official-style normalization sensitivity was +.0505 [+.0278, +.0750], a post hoc robustness calculation rather than a replacement endpoint.

The project metric is UA-002 scoring v2 normalization, not the official HotpotQA normalizer. The point estimate exceeds the +.03 practical reference, but the interval includes effects below +.03. Entity-conditioned cost was about 3.1% higher elapsed time, approximately .53 s per question; costs were not equal.

Bridge question `5a7265825542997f827839a3` reached the context limit in both arms: nine of eleven acquired passages were visible. The omitted passages were not annotated support, and both answers scored zero. Acquired and visible support summaries therefore match, although not every acquired passage was visible.

The named subgroup categories were in the protocol, but their executable calculations were not fully frozen. They are descriptive and selection-dependent. Support gain in the original n=96 subgroup means improved support from the entity arm's initial evidence. An alternative post hoc definition (entity final recall exceeding ordinary final recall) gives n=76 and mean paired F1 +.27755.

## Changed-answer diagnostic and claims

The reviewer performed an unblinded model-assisted inspection, not human semantic annotation. Of 32 F1 gains, 26 selected a missing support document, 29 acquired more annotated support than ordinary, 28 cited newly acquired annotated support, and nine had an unavailable ordinary answer. Of six losses, three had less support than ordinary; two selected “June,” apparently from a date. The reviewer assessed about 28 gains as recovered facts and four as mainly wording. Zeroing those four gains gives approximate F1 sensitivity +.044. These observations did not relabel candidates or change the selector.

Supported conclusion: on 400 fresh HotpotQA bridge questions with pooled supplied contexts, simple entity-conditioned retrieval improved lexical answer F1 by .048 (grouped 95% interval .026 to .072) over ordinary continuation with the same Qwen3 8B reader and matched passage budgets, at approximately 3% more elapsed time. Freshness means no recorded historical answer-evaluation or reserved-data overlap; some selected contexts had previously supplied background passages. Comparison questions showed no lexical answer improvement.

Limitations remain: one dataset family, one reader and generation configuration, pooled supplied-context retrieval, lexical rather than human semantic correctness, and annotated-support completeness rather than semantic sufficiency. The sample size was not power-calculated. No general multi-agent, uncertainty calibration, unrestricted open-domain or financial-crime claim is supported. The local reflog corroborates freeze/push ordering; saved artifacts cannot establish the absence of every possible unsaved invocation.
