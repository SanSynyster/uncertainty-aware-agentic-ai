# UA-006A — reasoning capability and evidence utilization

## Result

The frozen 48-question factorial completed on 2026-12-27. It compares Qwen3 4B and Qwen3 8B, Prompt A and one direct-answer contract, and the saved five- and corrected eight-passage snapshots. All 384 assignments were executed fresh and contemporaneously within each model block. No historical answer was reused, no prompt was changed, and no assignment was selectively retried. The 4B block ran first, followed by unloading 4B and running 8B; model-size comparisons therefore have a temporal block difference.

The strongest observed cell was Qwen3 8B with the direct-answer contract: 45/48 accepted at five passages and 46/48 at eight, with all-assignment F1 .6692 and .7065. Qwen3 8B with historical Prompt A accepted 40/48 and 41/48 but had F1 .1808 and .1734 and 0/48 exact matches in both evidence conditions. Its longer answers often missed the lexical references. Qwen3 4B's direct contract accepted 32/48 at five passages but only 4/48 at eight; 44 eight-passage responses explicitly returned a null candidate. This sharply negative result is preserved. It suggests a model-by-contract-by-evidence interaction in this sample; it does not identify the cause of the nulls.

## Frozen setup and model/runtime record

The population is the deterministic, hash-selected 48-question development subset: 12 questions in each bridge/comparison × initial-support-complete/incomplete stratum. It excludes calibration and internal-test cases. Five-passage and eight-passage evidence snapshots were loaded from the saved acquisition; initial passage order and appended fixed-BM25 continuation were preserved. Retrieval was not repeated. The exact protocol, population, question/source-group identities, evidence hashes, prompt/schema hashes and schedule are in `experiments/configs/ua006a_reasoning_diagnostic_v1.json`.

Both model blocks used Ollama 0.40.11, on a MacBook Pro M1 with 16 GB unified memory. Generation was temperature 0, seed 17, thinking disabled, context 8192, output limit 384, one request at a time. The deterministic schedule hash-interleaved prompt and evidence cells within each question, and ran all 192 Qwen3 4B assignments before all 192 Qwen3 8B assignments, unloading the first model before loading the second.

| Model | Observed identity | Artifact | Quantization | Digest |
|---|---|---:|---|---|
| `qwen3:4b` | 4.0B parameters | 2,497,293,931 bytes | Q4_K_M | `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` |
| `qwen3:8b` | 8.2B parameters | 5,225,388,164 bytes | Q4_K_M | `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` |

The Qwen3 8B synthetic hardware smoke succeeded with both response contracts and the 8192 context. Its direct-answer response cited canonical `smoke:e1` rather than the visible `E1` alias and failed citation validation. No equivalent alias error occurred in the 192 primary direct-contract assignments. In the primary run, memory free percentage was manually observed between about 19% and 40%, with swap use around 13.8 GB at its high point. Those observations were not written to timestamped run artifacts and are not reproducible from the manifest. Inference completed without provider failures; this establishes completion for this bounded run, not comfortable headroom for larger workloads.

## Cell results

All metrics below use 48 assignments per cell. F1 and exact match are all-assignment operational lexical scores: unavailable or rejected answers score zero. `Accepted` counts answers passing the structural candidate and visible-citation acceptance contract. Whole-token reference containment is a lexical diagnostic, not semantic correctness. Human semantic ratings were not available.

| Model | Contract | Evidence | Accepted | EM | Token F1 | Whole-token containment | Binary EM |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3 4B | Prompt A | 5 | 39/48 | 8/48 | .3131 | 24/48 | 1/6 |
| Qwen3 4B | Prompt A | 8 | 42/48 | 8/48 | .3291 | 26/48 | 1/6 |
| Qwen3 4B | Direct answer | 5 | 32/48 | 15/48 | .4177 | 18/48 | 2/6 |
| Qwen3 4B | Direct answer | 8 | 4/48 | 3/48 | .0625 | 3/48 | 1/6 |
| Qwen3 8B | Prompt A | 5 | 40/48 | 0/48 | .1808 | 26/48 | 0/6 |
| Qwen3 8B | Prompt A | 8 | 41/48 | 0/48 | .1734 | 28/48 | 0/6 |
| Qwen3 8B | Direct answer | 5 | 45/48 | 27/48 | .6692 | 29/48 | 6/6 |
| Qwen3 8B | Direct answer | 8 | 46/48 | 28/48 | .7065 | 31/48 | 6/6 |

The six binary questions are `hotpot-148`, `hotpot-173`, `hotpot-210`, `hotpot-214`, `hotpot-219`, and `hotpot-223`. Their type is detected from question text for scoring. Reference labels are used only to evaluate binary exact match and were not included in requests. Binary answer compliance and reference agreement are separate.

One Qwen3 4B Prompt A five-passage response hit the generation limit. All other 383 assignments had successful provider responses. Structural validity, operational acceptance, lexical correctness and semantic correctness are distinct. Prompt A returns a richer decision/claim object; the direct contract returns only nullable answer and citations, so the comparison bundles prompt and schema differences. Visible citation validity is not entailment.

## Paired effects and factorial contrasts

Grouped paired bootstrap intervals use 5,000 resamples of connected source-document groups, seed 66006, with fixed answers and no model refitting. They do not include uncertainty from model fitting or runtime variation.

Eight versus five passages:

| Model/contract | F1 difference (95% group-bootstrap interval) | EM difference |
|---|---:|---:|
| 4B / Prompt A | +.0160 [−.0393, .0771] | .0000 [−.0625, .0625] |
| 4B / Direct answer | −.3552 [−.4829, −.2342] | −.2500 [−.3750, −.1250] |
| 8B / Prompt A | −.0074 [−.0319, .0153] | .0000 [0, 0] |
| 8B / Direct answer | +.0373 [.0051, .0771] | +.0208 [0, .0625] |

At five passages, 8B minus 4B F1 was −.1324 [−.2303, −.0431] under Prompt A and +.2515 [.1329, .3803] under the direct contract. At eight passages those differences were −.1557 [−.2556, −.0686] and +.6440 [.5273, .7578]. The direct-contract acceptance differences (8B minus 4B) were +2/48 at five passages and +42/48 at eight. These large observed contrasts are specific to this selected 48-question development sample and the two frozen contracts.

The model-by-evidence interaction in operational F1 was −.0234 [−.0766, .0287] for Prompt A and +.3925 [.2725, .5150] for the direct contract. The contract-by-evidence interaction was −.3712 [−.5070, −.2395] for 4B and +.0447 [.0073, .0909] for 8B. The result is consistent with stronger evidence helping the 8B direct-answer cell modestly while the same larger context is associated with a severe 4B direct-answer failure. This is an exploratory interaction, not a general capability law.

Paired eight-versus-five transitions show how acceptance and answer quality differ:

| Model/contract | EM gained/lost | Accepted gained/lost | Containment gained/lost | Both accepted; F1 change (95% interval) |
|---|---:|---:|---:|---:|
| 4B / Prompt A | 1 / 1 | 4 / 1 | 4 / 2 | n=38; −.0089 [−.0624, .0397] |
| 4B / Direct answer | 0 / 12 | 0 / 28 | 0 / 15 | n=4; .0000 [0, 0] |
| 8B / Prompt A | 0 / 0 | 3 / 2 | 4 / 2 | n=38; −.0210 [−.0473, .0012] |
| 8B / Direct answer | 1 / 0 | 1 / 0 | 2 / 0 | n=45; +.0398 [.0055, .0813] |

Transitions are explicitly five-passage “before” to eight-passage “after.” For 4B/direct answer, exact match was lost on 12 cases and gained on none; acceptance fell by 28 cases, and the four answers accepted in both conditions had unchanged mean F1. For 8B/direct answer, 45 cases were accepted in both conditions; one additional answer became accepted. Prompt A answer text changed in 16/48 4B and 22/48 8B pairs; direct-contract answer text changed in 28/48 4B and 6/48 8B pairs. These comparisons use exact text changes; normalized-equivalent text changes are separately recorded in the saved summary.

For the factorial interactions, the model-by-contract difference in evidence effect was +.3838 at five passages (95% group-bootstrap interval [.2344, .5405]) and +.7997 at eight ([.6389, .9637]); the three-way interaction was +.4159 ([.2823, .5496]). About 90% of the +.3925 direct-answer model-by-evidence interaction is attributable to the 4B direct-answer collapse at eight passages. That interaction is not evidence that 8B substantially improves evidence utilization. The five-passage model-by-contract interaction is more informative because it does not depend on the eight-passage collapse.

All 96 Qwen3 4B / Prompt A requests reproduced their earlier answers exactly: 48/48 at five passages and 48/48 at corrected eight passages. This strengthens, but does not conclusively establish, the interpretation that the prior formatting sensitivity reflects input changes rather than execution variability.

The paired-answer denominators in earlier milestones refer to different populations: 105 jointly answered cases in the original UA-005A pilot, 104 in UA-005A-R corrected-format sensitivity, and 627 jointly accepted cases in the 800-question UA-005B confirmation. None is the 48-question UA-006A sample.

For Qwen3 8B / Direct, five cases improved F1 and none worsened (two-sided sign-test p≈.0625): `hotpot-83` had the right university but incorrect citation grounding; `hotpot-11` changed to the supported date after annotated support was recovered; `hotpot-68` changed although support was already complete; `hotpot-167` gained lexical overlap but remained incorrect; and `hotpot-161` improved wording. Only `hotpot-11` directly demonstrates the identified recovered-support benefit. This small effect is promising but fragile.

Among the 24-case subgroups, F1 at five versus eight passages was: bridge .5976→.6620; comparison .7407→.7510; initially complete .7233→.7510; initially incomplete .6151→.6620; newly complete .7500→.8125 (n=8); positive support gain .6364→.6818 (n=11); no support gain .6789→.7138; and missing coverage .3333→.5556 (n=2). These are descriptive, small-sample contrasts. The prior 800-question confirmation’s offline allocation results remain separate: at 25%, structured allocation reached operational F1 .2554, versus random .2499 and retrieval-only uncertainty .2523, with no established superiority; this UA-006A experiment did not refit or reevaluate allocation policies.

The six binary questions were `hotpot-148`, `hotpot-173`, `hotpot-210`, `hotpot-214`, `hotpot-219`, and `hotpot-223`. Binary exact-match counts are in the cell table. Question-text classification is used to form the evaluation subset; the reference answer is used only to score yes/no agreement, never in the inference request.

All 44 Qwen3 4B/direct eight-passage nulls were genuine raw model outputs `{"answer":null,"citations":[]}` and stopped normally. No parser or evidence-rendering defect was found. Maximum recorded input usage was 918 tokens, far below the 8192 context; context overflow is ruled out. Twenty-eight nulls had complete annotated support, and other readers answered most of those cases. Schema enforcement remains a possible contributor, but is unresolved. These nulls are not calibrated abstentions. Do not interpret the 4B direct/eight short responses as computational efficiency: this cell used 9,560 reported tokens and 43.15 provider seconds per accepted answer.

The 8B Prompt A outputs often contain explanatory sentences instead of short references, particularly for yes/no questions. Discarding deferred claims under the operational answer contract also lowers answer availability. Claude’s model-assisted, unblinded qualitative estimates were 31/48 clearly correct for 4B/Prompt A/eight, 34/48 for 8B/Prompt A/eight, 36/48 for 8B/Direct/five and 38/48 for 8B/Direct/eight. These are not human annotations. They suggest much of the lexical gain comes from concise formatting, with a smaller plausible improvement in correctness.

## Resource use

Per-cell costs show why short null responses are not useful efficiency. Cost per accepted answer divides the cell's measured token or provider-latency total by accepted answers.

| Cell | Prompt tokens | Completion tokens | Median latency | p90 latency | Accepted | Tokens / accepted | Seconds / accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B / Prompt A / 5 | 24,253 | 6,465 | 7.61 s | 9.40 s | 39 | 787.6 | 9.77 |
| 4B / Prompt A / 8 | 35,973 | 6,351 | 9.39 s | 11.53 s | 42 | 1,007.7 | 10.69 |
| 4B / Direct / 5 | 25,741 | 1,048 | 2.59 s | 3.52 s | 32 | 837.2 | 3.74 |
| 4B / Direct / 8 | 37,461 | 780 | 3.87 s | 4.59 s | 4 | 9,560.2 | 43.15 |
| 8B / Prompt A / 5 | 24,541 | 4,724 | 12.21 s | 15.91 s | 40 | 731.6 | 14.34 |
| 8B / Prompt A / 8 | 36,261 | 4,993 | 13.95 s | 17.45 s | 41 | 1,006.2 | 16.79 |
| 8B / Direct / 5 | 26,029 | 901 | 4.90 s | 6.61 s | 45 | 598.4 | 4.67 |
| 8B / Direct / 8 | 37,749 | 884 | 6.90 s | 9.22 s | 46 | 839.8 | 6.82 |

Across both evidence sizes, 4B/Prompt A used 73,042 tokens and 829.8 provider seconds (81 accepted); 4B/Direct used 65,030 and 292.2 seconds (36 accepted); 8B/Prompt A used 70,519 and 1,262.2 seconds (81 accepted); and 8B/Direct used 65,563 and 524.1 seconds (91 accepted). Total: 274,154 tokens, 2,908.3 summed provider seconds, 289/384 accepted.

The total observed wall time was about 48.5 minutes. Provider-latency totals are measurements from the requests, not an end-to-end throughput guarantee. Direct-answer responses generally used fewer completion tokens, while Prompt A often produced explanatory text. The 8B model cost more provider latency than 4B within both prompt blocks. Costs are not compared across hardware because both model blocks ran on the same M1.

## Interpretation and limitations

The diagnostic gives a strong lexical signal for pairing Qwen3 8B with the direct-answer contract in this development subset. It does not show that the direct contract improves semantic correctness; no human correctness or grounding ratings were completed. The preserved v1 review packet is unchanged. V2 contains 101 deduplicated question/candidate pairs for correctness and 192 evidence-specific grounding presentations, with blank rating fields and a separate private mapping; records are shuffled and opaque identifiers do not encode condition order. Answer style can reveal the contract during review. A future annotation template should include “reference answer incorrect or ambiguous” as an explicit option. The Qwen3 8B Prompt A results show that higher model size alone did not improve lexical answer quality under the existing verbose contract. The 4B direct-contract eight-passage null pattern needs independent replication before architectural interpretation.

The sample is small, public HotpotQA development data, with 24 bridge and 24 comparison questions. Lexical exact match and F1 can penalize correct explanatory answers; containment is also lexical. Annotated support completeness is not semantic sufficiency. Subgroup comparisons are descriptive and not causal. No answer-reliability model, calibration map, adaptive policy or additional large acquisition was fit or run.

## Reproduction

Preparation/configuration check (offline):

```bash
uv run python scripts/prepare_ua006a_diagnostic.py --check
```

The run and scoring commands are:

```bash
uv run python scripts/run_ua006a_diagnostic.py --resume
uv run python scripts/run_ua006a_diagnostic.py --score-only
```

The first command verifies protocol, model, evidence and assignment identities before continuing; after completion it makes no additional inference. Raw responses, manifest, scored summary and review files are local ignored artifacts under `evaluations/local_llm_runs/ua006a/reasoning-factorial-v1/`, not committed. The v2 summary and review packet are deterministic for the saved ledger and protocol; historical v1 outputs remain preserved. The project answer normalizer is unchanged, including the documented “The The” containment discrepancy.
