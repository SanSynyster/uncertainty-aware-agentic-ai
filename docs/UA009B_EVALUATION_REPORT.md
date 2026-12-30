# UA-009B — Matched end-to-end evaluation

**State:** complete. Independent scientific review passed with two descriptive-summary corrections. The primary endpoint was independently reproduced, no material protocol deviation was identified, and prospective validity is retained for the unaffected endpoints. The corrected descriptive report was prepared after study closure; its later publication does not change the experiment's prospective status.

## Freeze and execution integrity

The frozen protocol's canonical identity is `5f2e0f6a51a492883960b2b2d476d565d7eb705baf84fe87eb921134cc244d5f` (protocol JSON byte SHA-256 `b2af5876d836f1d5ac60e79cffd28c6fb1cf739f218efc86f6bde5bdbb652610`); the freeze-manifest SHA-256 is `3fd601a1113412147a7c25651e3dadd8d31c819a0bbdabeff04abc5f8b476a7a`; the corpus SHA-256 is `b17c938b5c96e253da85d20ba390b2843716348f1666dd17a13e1bfa965c7df3`. Frozen validation-only was run before execution and again before scoring. Both reported 460 questions, 920 assignments, the expected corpus and model digest, and zero inference calls.

The pinned population is 400 bridge and 60 comparison questions in 453 connected source-document groups. Population-manifest SHA-256: `a6086030e10bb88cdfc63431085f471765c3df58a66af7b815e5c26f9150533c`; schedule SHA-256: `34bdb118b0df1897868019aabe48a1094e203eda8007cbdecc13bcab5440e2e9`. The schedule contains 460 adjacent pairs; ordinary ran first for 200 bridge and 30 comparison pairs, and entity-conditioned ran first for the other 200 and 30. All 1,110 support references were mapped in the frozen corpus manifest. The all-population grouping has 453 groups; the bridge primary bootstrap contains 400 paired questions in 396 groups.

All 920 scheduled assignments have one start marker and one terminal `completed` record. There are no missing, duplicate, interrupted, or failed assignments, and each assignment invoked the provider exactly once. Initial evidence identities and order match in all 460 pairs: eight passages per arm. Each assignment acquired three additional unique passages (2,760 total). The runner's paired identity checks and the scorer's independent checks both passed. No selective retries or prompt changes occurred.

The installed model was Qwen3 8B Q4_K_M, digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`, Ollama 0.40.11, temperature 0, seed 17, thinking disabled, context 8192, output maximum 384. Both policies used the frozen UA-006A direct-answer prompt/schema and the same Investigator, index, context limits and answer validation.

## Primary bridge answer endpoint

| Policy | All-assignment token F1 | Exact match | Accepted answer coverage | Newly complete acquired support |
|---|---:|---:|---:|---:|
| Ordinary continuation | .48675209 | 146/400 (36.50%) | 366/400 (91.50%) | 11/400 |
| Entity-conditioned | .53493842 | 164/400 (41.00%) | 379/400 (94.75%) | 73/400 |

The frozen primary paired effect, entity-conditioned minus ordinary, is **+.04818633 token F1**, grouped 95% interval **[+.026057, +.071934]**. All 400 bridge pairs were included. Paired F1 transitions were **32 gains, 6 losses and 362 ties**. The interval is entirely above zero, meeting the frozen interpretation for positive lexical answer improvement. The point estimate exceeds the +.03 practical reference, but the interval includes effects below +.03; an improvement of at least three percentage points is not established.

The frozen metric uses the project's **UA-002 scoring v2 normalization**, not the official HotpotQA normalizer. As a post hoc robustness check, the independent reviewer recalculated with an official-style normalization: difference +.0505, 95% interval [.0278, .0750]. This does not replace the frozen primary endpoint.

## Secondary answer and evidence results

| Population / measure | Ordinary | Entity-conditioned | Paired difference (grouped 95% interval) |
|---|---:|---:|---:|
| Bridge token F1 | .486752 | .534938 | +.048186 [.026057, .071934] |
| Bridge exact match | .365000 | .410000 | +.04500 [.02250, .06983] |
| Bridge accepted coverage | 91.50% | 94.75% | +13 accepted assignments |
| Bridge initial support recall | .61725 | .61725 | identical initial evidence |
| Bridge final acquired/visible support recall | .65017 | .73017 | +.08000 [.06047, .10008] |
| Bridge initial complete | 122/400 (30.50%) | 122/400 (30.50%) | identical |
| Bridge final acquired/visible complete | 133/400 (33.25%) | 195/400 (48.75%) | +.15500; 65 gains, 3 losses, 332 ties |
| Bridge additional support passages | 33 | 106 | +73 passages |
| Comparison token F1 | .633056 | .633056 | .00000 [0, 0] |
| Comparison exact match | 34/60 (56.67%) | 34/60 (56.67%) | .00000 [0, 0] |
| Comparison accepted coverage | 58/60 (96.67%) | 58/60 (96.67%) | no net change |
| Comparison initial support recall | .80278 | .80278 | identical initial evidence |
| Comparison final acquired/visible support recall | .87500 | .85417 | −.02083 [−.05604, +.00862] |
| Comparison final acquired/visible complete | 45/60 (75.00%) | 44/60 (73.33%) | −.01667; 1 gain, 2 losses, 57 ties |
| Comparison additional support passages | 12 | 8 | −4 passages |

The intervals use the frozen connected-group, paired, row-weighted procedure (10,000 resamples, seed 900009). Comparison findings are descriptive.

Entity selection occurred for 359/400 bridge questions (89.75%) and 49/60 comparison questions (81.67%). The remaining cases used the ordinary-continuation fallback. Each arm acquired three additional unique passages per assignment.

Citation IDs were valid and visible for every accepted answer (366 and 379 bridge answers; 58 in each comparison arm). Mean annotated-support citation overlap among rated cases was .4181 ordinary and .4666 entity-conditioned for bridge, and .5330 and .5244 for comparison. These are mechanical citation/support overlap measures, not semantic grounding assessments.

Acquired and reader-visible support metrics agree overall. One bridge question, `5a7265825542997f827839a3`, reached the context limit in both arms: each acquired 11 passages and the reader saw nine. The two omitted passages were not annotated support, and both answers scored zero, so support recall/completeness did not change. Not every acquired passage was visible in every assignment.

## Descriptive subgroups

Subgroup categories were named in the protocol, but their executable calculations were not fully frozen; these calculations were run outside the frozen scorer. They are descriptive associations, not causal effects. “Support gain” in the original subgroup means annotated-support improvement in the entity-conditioned arm relative to its initial evidence.

| Bridge subgroup | n | Ordinary F1 | Entity F1 | Difference |
|---|---:|---:|---:|---:|
| Initially complete support | 122 | .79527 | .78980 | −.00546 |
| Initially incomplete support | 278 | .35136 | .42309 | +.07173 |
| Context previously included in UA-007D background corpus | 206 | .46953 | .51263 | +.04310 |
| No recorded UA-007D background inclusion | 194 | .50504 | .55862 | +.05359 |
| Entity selected | 359 | .48096 | .53465 | +.05369 |
| Ordinary fallback | 41 | .53747 | .53747 | .00000 |
| Annotated-support gain over initial evidence | 96 | .37680 | .59652 | +.21973 |
| No annotated-support gain over initial evidence | 304 | .52147 | .51549 | −.00598 |

Under an alternative post hoc definition—entity-conditioned acquired support recall greater than the ordinary arm—76 bridge questions qualify. Their mean paired F1 difference is **+.27755**. This differs from the original n=96 subgroup because it compares final support across arms rather than improvement from initial evidence. Both definitions are outcome-conditioned and descriptive.

The background-inclusion subgroup was reconstructed from question IDs represented in the saved UA-007D pooled corpus: 239 selected contexts had prior background inclusion (206 bridge, 33 comparison), and 221 had no recorded inclusion. Prior corpus inclusion is not prior answer evaluation.

The independent reviewer made an unblinded model-assisted changed-answer inspection. Among 32 F1 gains, 26 selected a missing supporting document, 29 acquired more annotated support than ordinary continuation, 28 cited newly acquired annotated support, and nine had an unavailable ordinary answer. Among six F1 losses, three acquired less annotated support than ordinary continuation; two selected “June,” apparently originating from a date. The reviewer interpreted about 28 gains as recovered facts and four as mainly wording. Setting those four wording-related gains to zero gave an approximate +.044 F1 sensitivity result. These interpretations are not human ratings; no outputs were relabelled and the selector was not tuned.

## Resources and runtime

The runner built one shared index in **2.403 seconds** and reused it across all 920 assignments and both policies. Provider-reported totals were:

| Resource | Ordinary (460) | Entity-conditioned (460) | Total |
|---|---:|---:|---:|
| Prompt tokens | 521,955 | 522,049 | 1,044,004 |
| Completion tokens | 8,306 | 8,457 | 16,763 |
| Total tokens | 530,261 | 530,506 | 1,060,767 |
| Provider latency | 6,107.71 s | 6,125.29 s | 12,233.00 s |
| Retrieval latency | 1,146.05 s | 1,145.15 s | 2,291.20 s |
| Summed assignment elapsed time | 7,857.14 s | 8,101.56 s | 15,958.70 s |

Across assignments, median provider latency was 13.169 s (p90 14.528 s), median retrieval latency 2.582 s (p90 2.930 s), and median end-to-end assignment latency 17.225 s (p90 18.763 s). Mean bridge end-to-end latency was 17.169 s ordinary and 17.699 s entity-conditioned; paired difference +.5297 s [+.4727, +.5859]. Entity selection added about .503 s mean bridge time. Entity-conditioned execution required approximately 243 seconds more summed assignment time, about **3.1%** or **0.53 seconds per question**. Computational cost was not equal.

Actual wall-clock span from first durable start marker to last completion was **16,008.93 seconds (4h 26m 49s)**. This is distinct from summed provider latency and assignment elapsed time. Raw Ollama responses reported zero cached prompt tokens across 920 calls; cumulative model-load duration metadata was 1,460.28 seconds (median 1.584 seconds per response). No prompt-cache reuse was observed. No memory or disk failure interrupted acquisition; after execution the Mac had 25 GiB free disk and 77% system memory free, with about 5.9 GiB swap in use.

## Versioned descriptive-summary correction

The original frozen summary remains unchanged. Its `structural_validation_rejection_count` checked for the literal status `accepted`, but the actual successful status is `valid_visible_citations`; it consequently counted every assignment in a stratum as rejected. The separate v2 correction derives validation status counts from saved score rows: ordinary bridge 366 valid, 33 unavailable, 1 structurally invalid; entity bridge 379, 21, 0; ordinary comparison 58, 2, 0; entity comparison 58, 2, 0. Totals are **861 valid, 58 unavailable, and one structurally invalid**.

The frozen summary also reads unpopulated `model_latency_seconds` for `provider_latency_seconds_total`, yielding zero. The v2 correction sums the saved `provider_latency_seconds` field used by the existing mean and paired latency calculations: bridge ordinary **5,322.8266 s**, bridge entity **5,336.4838 s**, comparison ordinary **784.8835 s**, comparison entity **788.8084 s** (totals 6,107.7101 s and 6,125.2922 s). Independent review confirmed neither defect affects primary F1, exact match, coverage, failure treatment, evidence metrics, transitions, bootstrap inputs/intervals or subgroup values.

Corrected summary: `evaluations/local_llm_runs/ua009b/matched-evaluation-v1/derived-corrected-v2/ua009b-summary-v2.json`; correction metadata is alongside it. Original summary SHA-256: `42981cbce7384422f3b6055d89f7f219b61055703cadc6ff420859b130da621f`. Corrected summary byte SHA-256: `a0f84de4e4d0fdfe6629c1b4d2e304a693d374129026f90fc765488a14979540`; corrected canonical summary SHA-256: `b6c2e002a72d0e57c12893833f6fbd6678a3620cdbcae5068061108a62c252f4`; correction-metadata SHA-256: `ed33bc981f587fce252852a580fd4daafd110f0ed77f8a494ba20fe2580bfb3d`. Field comparison found only the two corrected fields plus the summary self-hash changed. The frozen scorer and original summary were not modified.

## Independent review and supported claim

The independent scientific review passed with descriptive corrections. It reproduced the primary endpoint, secondary answer measures, evidence measures and grouped intervals from raw records; it identified no material protocol deviation. Its official-style normalization sensitivity and changed-answer inspection above are explicitly post hoc reviewer calculations. The local reflog corroborates that the prospective freeze preceded execution/push timing. Saved records alone cannot prove the absence of every possible unsaved call.

**Supported claim:** On 400 fresh HotpotQA bridge questions with pooled supplied contexts, simple entity-conditioned retrieval improved lexical answer F1 by .048 (95% grouped interval .026 to .072) over ordinary BM25 continuation, using the same Qwen3 8B reader and matched passage budgets, at approximately 3% more elapsed time. Freshness refers to recorded historical evaluation and reserved-data exclusions; some evaluation contexts had previously supplied background passages. This is one dataset family, one reader/configuration and lexical evaluation, not human semantic correctness. The sample size was practical rather than formally power-calculated. Comparison questions showed no lexical answer improvement. No calibrated answer uncertainty, general multi-agent superiority, unrestricted open-domain generalization or financial-crime effectiveness is established.

UA-009B is closed. Entity-conditioned retrieval remains opt-in; ordinary continuation remains baseline and fallback. UA-008A human semantic assessment remains pending. UA-009C is the next substantive development milestone. The corrected report records the historical endpoint and its post-study descriptive corrections; publication does not make those corrections prospective evidence.
