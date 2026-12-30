# UA-006B independent reader confirmation

## Purpose and frozen design

UA-006B tests whether Qwen3 8B with the existing UA-006A direct-answer contract improves answer outcomes on fresh questions, and whether eight visible passages help over five. This is a same-dataset-family confirmation on HotpotQA's question-specific supplied distractor contexts, not open-domain retrieval. The primary scientific endpoint is human-assessed operational answer correctness on the frozen 100-question review subset. Those human ratings are not yet available; the lexical results below are secondary diagnostics, not a substitute.

The pinned validation population was selected by deterministic hash order, 100 bridge and 100 comparison questions. The historical exposure manifest attributes 1,450 question IDs and 14,117 normalized source titles; 1,487 additional dataset rows were excluded by title overlap. The selected population has zero historical ID and normalized-title overlap under that manifest. It uses 195 transitive source-document groups (190 singleton, five pairs). Calibration and internal-test outcomes were not examined; identities were used only for exclusion.

Each question has three independent calls:

| Condition | Reader | Contract | Visible passages |
|---|---|---|---:|
| A | Qwen3 4B | Historical Prompt A (`investigator-fixed-v1`) | 8 |
| B | Qwen3 8B | UA-006A direct answer | 5 |
| C | Qwen3 8B | UA-006A direct answer | 8 |

Both model artifacts are Q4_K_M, using Ollama 0.40.11 on the user-provided MacBook Pro M1 with 16 GB unified memory. Qwen3 4B digest is `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` (2,497,293,931 bytes); Qwen3 8B digest is `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` (5,225,388,164 bytes; 8.2B parameters). All used temperature 0, seed 17, thinking disabled, context 8192 and output limit 384. No model was downloaded for this experiment.

The schedule uses two deterministic blocks, each containing 50 bridge and 50 comparison questions. In each block, the 4B/A/eight assignments run first, followed by 8B direct five/eight calls interleaved by question. This requires three model switches. Requests are independent and contain no reference answers, annotated support, uncertainty scores, or other-condition outputs. The protocol hash is `60babffaa15af40e556d6f3aeb854186938d3f6de9ca3089c98007b32a792380`.

The 8B/direct reader remains opt-in: the existing `Investigator.generate_answer(..., prompt_version="ua006a-direct-answer-v1")` exposes it with an explicitly selected `model="qwen3:8b"`. The default Investigator reader and decision policy are unchanged. The acquisition runner uses the shared answer-generation function behind that Investigator method with an explicitly digest-checked provider.

## Acquisition and validation outcomes

All 600 planned assignments completed. Every provider response was successful; no generation-limit or transport failures occurred. The acquisition ledger is append-only and contains 600 unique assignment IDs. Initial/expanded evidence, question identities, model/prompt/schema identities and request hashes were checked by the scorer.

| Condition | Nonempty | Structurally valid | Operationally accepted | Exact match | Token F1, all assignments | Whole-token reference containment | Yes/no compliant / 47 | Yes/no exact / 47 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: 4B / Prompt A / 8 | 188 | 186 | 186 | 33/200 | .3089 | 83/200 | 0/47 | 0/47 |
| B: 8B / Direct / 5 | 185 | 185 | 185 | 110/200 | .6487 | 122/200 | 42/47 | 39/47 |
| C: 8B / Direct / 8 | 193 | 193 | 193 | 113/200 | .6854 | 127/200 | 45/47 | 39/47 |

The distinction matters: A had 12 null candidates and two nonempty structurally invalid candidates; B had 14 nulls; C had seven nulls. Citation visibility is separate from candidate validity and acceptance. The scorer records citation IDs resolving to visible evidence for 200/200 A assignments, 188/200 B, and 194/200 C. Some null candidates carried citation fields, so citation visibility does not imply an accepted answer. It also does not establish semantic grounding.

Corrected v3 evaluation metadata identifies 47 genuine yes/no questions. It removes three prefix-matched either/or comparisons and adds one elliptical yes/no question (“Dichroa and Lathyrus, both native to Europe?”) missed by the prefix heuristic. This metadata is evaluation-only and never enters a model request. Yes/no format compliance is distinct from exact match and semantic correctness: compliance was 0/47, 42/47 and 45/47 for A, B and C; exact match was 0/47, 39/47 and 39/47. These exact matches are lexical and reference-dependent, not human semantic judgments. Of C's +44 whole-token containment count difference from A, 40 occur in these 47 yes/no cases; the other 153 questions contribute four.

One B response was the literal string `null`. The v3 derived scorer treats this sentinel as unavailable: B acceptance is 185/200, not 186/200. Raw response and v1/v2 outputs are unchanged. Recomputed B-versus-C acceptance transitions are nine gained and one lost; jointly accepted n is 184 and conditional F1 difference is +.0155 (95% group interval [−.0181, .0490]). B cost per accepted answer is 616.96 reported tokens and 5.69 summed provider seconds. The C-versus-A primary F1 difference remains +.3764 (interval [.3129, .4421]); its jointly accepted denominator remains 185. Candidate availability, operational acceptance, lexical metrics and semantic correctness remain separate.

## Paired lexical outcomes

Group bootstrap intervals use 10,000 resamples of the 195 connected source-document groups, seed 66006. Models and outputs remain fixed in these intervals; runtime/model variability and model-fitting uncertainty are not represented.

| Comparison (left minus right) | Token F1 difference (95% group interval) | EM difference | Containment difference | Acceptance difference | Jointly accepted F1 difference |
|---|---:|---:|---:|---:|---:|
| C vs A, both at 8 passages | +.3764 [.3129, .4421] | +.400 [.3299, .4726] | +.220 [.1429, .2961] | +.035 [.0099, .0653] | +.3880, n=185, [.3196, .4563] |
| C vs B, 8 vs 5 passages | +.0367 [−.0001, .0736] | +.015 [−.0201, .0500] | +.025 [−.0102, .0640] | +.040 [.0101, .0707] | +.0155, n=184, [−.0181, .0490] |

For C versus A, exact-match transitions were 83 incorrect-to-correct, three correct-to-incorrect, 30 correct in both and 84 incorrect in both. C gained eight accepted answers and lost one. Candidate text changed on 149 questions. The large lexical difference is confounded between model size and answer contract; it cannot isolate a model-only or prompt-only effect.

For C versus B, exact-match transitions remain eight incorrect-to-correct, five correct-to-incorrect, 105 correct in both and 82 incorrect in both. Under corrected null handling, C gained nine accepted answers and lost one; citation visibility gained on seven and lost on one. Candidate text changed on 36 questions. The all-assignment F1 interval and jointly accepted F1 interval include zero. This is suggestive, not conclusive evidence that three extra passages help this reader.

The C-minus-B association was larger among questions with positive annotated-support gain (n=47; F1 +.1504, 95% interval [.0381, .2719]) than among questions without positive gain (n=153; +.0017 [−.0286, .0317]). Among the 34 questions that became complete under the annotated support labels, F1 was +.1591 [+.0152, +.3127]. These subgroup differences are descriptive: support gain was not randomized, annotation completeness is not semantic sufficiency, and no causal mediation is established. The C-minus-A F1 difference was also positive in both the newly complete subgroup (n=34, +.4105) and the no-support-gain subgroup (n=153, +.3790), underscoring that the reader/contract change dominates that contrast.

By question type, C's F1 was .6247 for bridge and .7460 for comparison; A's was .4262 and .1917. For the within-reader evidence comparison C minus B, bridge F1 was +.0541 (n=100; interval [−.0014, .1123]) and comparison F1 was +.0192 (n=100; [−.0289, .0657]). These are exploratory subgroup estimates.

## Resource use

Provider-reported usage is measured per condition. Provider-latency totals are sums of response durations, not wall-clock policy latency.

| Condition | Calls | Prompt tokens | Completion tokens | Total tokens | Provider latency sum | Median / p90 latency | Tokens / accepted | Provider seconds / accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: 4B / Prompt A / 8 | 200 | 150,580 | 25,929 | 176,509 | 1,949.8 s | 9.26 / 11.67 s | 949.0 | 10.48 |
| B: 8B / Direct / 5 | 200 | 110,801 | 3,336 | 114,137 | 1,052.0 s | 5.17 / 6.03 s | 613.6 | 5.66 |
| C: 8B / Direct / 8 | 200 | 157,980 | 3,518 | 161,498 | 747.7 s | 3.64 / 4.36 s | 836.8 | 3.87 |

The full acquisition used 452,144 reported tokens and 3,749.5 summed provider-latency seconds (62.5 minutes). Ledger timestamps span 10:29:30 to 17:17:03 UTC on 2026-12-27 (6 h 47 min 33 s); this includes idle/suspended periods, not just computation. An independent Mac power-log review found about 43 sleep events during acquisition. Do not attribute the full timestamp span to active compute. The eight-passage 8B requests followed the corresponding five-passage requests and had 68.2% prompt-token reuse (`prompt_eval_cached_count` / `prompt_eval_count`). Their 3.64 s median is a cached sequential measurement. Five-passage median was 5.17 s; an approximately 7.2 s standalone eight-passage median is an estimate, not a direct UA-006B measurement. Cache state can matter in iterative investigations where evidence grows across requests. The 4B/A/eight median was 9.26 s. Memory and swap observations across the full acquisition were not saved in reproducible artifacts; the separately timestamped synthetic smoke is not a full-run profile.

One selected comparison question (`5ae4bcfc55429913cc2044eb`) had six passages rather than eight because only one additional unique passage was available. Thirty-eight selected questions also appeared in earlier unexecuted draft selections; audit found no corresponding outcome exposure in historical run ledgers. The comparison changes both model and answer contract. Semantic superiority remains unconfirmed.

## Human review packet and interpretation

The 100 primary-review questions were hash-selected before acquisition, balanced 50 bridge/50 comparison. Corrected scoring/export v3 preserves raw responses and v1/v2 derived outputs. It adds the explicit 47-question evaluation-only binary set and literal-null unavailable handling. The corrected v3 local packet has:

- Stage 1: 196 deduplicated question/candidate pairs for semantic correctness; ratings blank.
- Stage 2: 300 separate condition/evidence/citation presentations for grounding; ratings blank.
- Stage 3: 196 reference/support comparison records; ratings blank.
- Second-rater overlap: 25 preselected questions represented in 52 candidate records; ratings blank.

Condition labels are held in a separate local mapping. Candidate order is shuffled. Stage 1 now shows raters the question, anonymous candidate and reference answer, without model/condition identities or other candidates. Stage 2 is separate grounding review; Stage 3 compares support annotations and metrics. The primary human endpoint is format-independent operational correctness: the candidate must unambiguously establish the requested conclusion; supportive facts without the conclusion are insufficient, and an explicitly wrong conclusion is wrong. Partial correctness is not primary success. Direct responsiveness is secondary. Unavailable/rejected outputs automatically fail. Raters flag and independently check questionable references; a documented common correction applies to all conditions, otherwise the entire question is excluded from the applicable paired semantic denominator. Report exclusions and sensitivity. On the predefined binary endpoint, report pre-adjudication percentage agreement and Cohen's kappa among jointly ratable items, while preserving multicategory ratings and adjudicating disagreements. These rules were finalized after acquisition but before annotation. No ratings have been collected.

The automatic metrics show a large lexical advantage for 8B/Direct over 4B/Prompt A on this fresh sample, with 3.5 percentage points more accepted answers and much shorter answers. Since model and contract both change, and the primary endpoint is human-assessed correctness, semantic superiority remains unconfirmed until the staged ratings are completed. The five-to-eight result for 8B/Direct is modest and uncertain overall, with a stronger descriptive association in support-gain cases. Citation visibility is slightly lower for C than A and still does not establish grounding. The next focused step is to complete blinded semantic and grounding review before wider practical integration; no new prompt/model campaign is justified by this diagnostic alone.

## Reproduction

The frozen protocol check and resume-safe acquisition commands are:

```bash
uv run python scripts/prepare_ua006b_reader_confirmation.py --check
uv run python scripts/run_ua006b_reader_confirmation.py --resume
uv run python scripts/run_ua006b_reader_confirmation.py --score-only
uv run python scripts/run_ua006b_reader_confirmation.py --review-only
```

The source protocol is `experiments/configs/ua006b_reader_confirmation_v1.json`; binary evaluation metadata v3 is `experiments/configs/ua006b_binary_evaluation_v3.json`. Historical exclusions are recorded in `experiments/configs/ua006b_historical_exposure_v1.json`. Raw responses, evidence, labels, scorer outputs and review packets are Git-ignored under `evaluations/local_llm_runs/ua006b/reader-confirmation-v1/`. Resume checks the frozen protocol, schedule, question/evidence hashes, corpus identities, prompt/schema hashes and model digests before appending missing assignments. UA-006B is committed; the later UA-007A closure is also committed. These local artifacts remain Git-ignored.
