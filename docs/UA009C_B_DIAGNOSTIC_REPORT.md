# UA-009C-B — Initial-only counterfactual diagnostic

## Scope and status

This exploratory diagnostic adds initial-eight-only reader outcomes for 200 questions from the already examined UA-009B bridge population. Ordinary 8+up-to-3 and simple entity-conditioned 8+up-to-3 outputs are reused from the original UA-009B score records. The three fixed actions were not selected or tuned on this result. The diagnostic does not validate a deployable stopping policy.

The population, evidence references, reader configuration, runner, original scorer and analysis configuration were frozen and privately pushed before the new calls. A post-freeze defect in the frozen scoring script required a separately versioned analysis correction after acquisition; raw execution was unaffected. The independent reviewer passed with corrections and reproduced answer, evidence and token results. Thus the reported estimates are exploratory descriptive results from corrected post-freeze scoring, not a fresh prospective confirmation.

## UA-009C-A closure

The offline feasibility result remains **INSUFFICIENT COUNTERFACTUAL DATA** for evaluating stop versus continuation. Corrected/reproduced UA-009B bridge values are ordinary F1 .486752, entity-conditioned F1 .534938, and a two-action hindsight oracle F1 .544236. The oracle is only .009298 above always entity-conditioned; it cannot show the value of stopping. The 400-question entity-versus-ordinary result remains 32 gains, six losses and 362 ties.

The separately verified UA-004D/UA-005B confirmation reports support-completeness AUROC .7100 versus .5362 for retrieval-only. Allocation did not clearly improve on simpler policies. At the 25% allocation, retrieve-for-everyone achieved F1 .260457 versus .255447 for structured uncertainty and cost 7,794 seconds / 696,502 tokens / 800 reader calls. Charging structured-assessment acquisition gives 15,265 seconds / 1,126,592 tokens / 2,397 calls. UA-004B/C tie-averaged completion counts are 9.09 structured and 5.91 random per 102 passages (8.91 and 5.79 per 100; difference 3.12 per 100, interval [−.91, 7.11]). The earlier 2.8-second / 16% / 9%-token stopping estimate has been superseded by the dated 2026-12-29 correction in the feasibility report: measured reader tokens and revised assumption-dependent timing reconstructions are given below. Structured assessment cost about 19 seconds per question in UA-007A.

UA-009C-A closed before the UA-009C-B diagnostic. Its offline analysis reproduced after UA-009C-B execution.

## Population and frozen inputs

- 200 bridge questions selected from the existing 400 UA-009B bridge questions using ascending SHA-256 of `ua009c-b-initial-eight-only-question-id-order-v1 + NUL + question_id`.
- 199 connected source-document groups; no question was replaced.
- 102 selected questions have a recorded presence in the UA-007D pooled corpus through `source_question_ids`; 98 have no such recorded inclusion. This subgroup was not used for selection.
- Each question’s eight initial passages were loaded from both saved UA-009B arms. All 200 pairs matched exactly in canonical passage identity, runtime identity, order, source title, text, document provenance and E1–E8 aliases. The reader saw all eight passages for every assignment.
- No question labels, reference answers or support annotations entered reader input. There were zero retrieval calls.
- The executable diagnostic was frozen before inference. Population manifest self-hash: `128b5e7346582462ea0c797f1244bfb822640d671228195c8bca80de7d8f7cef`; population file SHA-256: `a735a5aa3ecfc8b8e3693170468944a6aeb81b7e3f24df2bac58c42a740374d0`. Protocol self-hash: `6a94120a49dfdc918dd585eace5e2a8a2d73528fc9469f5c5ffd427346a85ab5`; protocol file SHA-256: `3f512a0ddf35220675bf8350ea2be6bacac124b71318f9c92c022c6e8b47f97b`. Freeze-manifest SHA-256: `e01d64f99cf159d1762a9b2abfa109f170ea7d53d1b7a7420f7b3e03f5145bad`.

All 16 frozen file identities still match the pre-execution freeze manifest. The 200 raw initial-only assignment records remain unchanged and their aggregate identity is recorded above.

## Execution accounting

All 200 assignments reached a terminal completed record: 200 known reader invocations, zero retries, zero unresolved start markers and zero retrieval/coverage calls. Each initial-only assignment used the shared Investigator direct-answer method, frozen UA-006A prompt/schema and Qwen3 8B Q4_K_M digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`, Ollama 0.40.11, temperature 0, seed 17, thinking disabled, context 8192 and output cap 384. No warm-up inference was run.

Raw-ledger aggregate SHA-256: `b8bacb1d7d02f6d6cae1e21f4585623e92e2c1a741165a89e41b4e7291c301c9`. Verification found zero paired-evidence mismatches, zero prompt/schema mismatches, eight visible passages in all 200 records, and zero duplicate assignment IDs. The runner’s serial execution loop took 2,613.7 seconds (43m 33.7s). Summed direct reader replay elapsed was 2,610.1 seconds; summed provider latency was 2,608.2 seconds. The first two are different timing boundaries. The saved evidence was reused, so this did not measure fresh initial retrieval.

## Three fixed actions on the same 200 questions

Token F1 uses the project’s UA-002 scoring v2 normalization. Unavailable, structurally rejected and failed answers score zero. The table uses all 200 assignments per action.

| Fixed action | All-assignment token F1 | Exact match | Accepted | Unavailable | Structural rejection | Provider failure | Support recall: initial → acquired / visible | Complete initial → acquired / visible | Newly complete acquired / visible | Extra annotated support passages |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial eight only | .443808 | .325 | 186 (93.0%) | 13 | 1 | 0 | .6007 → .6007 / .6007 | 55 → 55 / 55 | 0 / 0 | 0 |
| Ordinary 8+up-to-3 | .455729 | .345 | 187 (93.5%) | 12 | 1 | 0 | .6007 → .6340 / .6340 | 55 → 61 / 61 | 6 / 6 | 18 |
| Entity-conditioned 8+up-to-3 | .518485 | .400 | 195 (97.5%) | 5 | 0 | 0 | .6007 → .7386 / .7386 | 55 → 101 / 101 | 46 / 46 | 66 |

Citation references were valid and visible for 186, 187 and 195 answers respectively. Mean citation overlap with annotated support, counting unaccepted answers as zero across all assignments, was .3506, .3643 and .4468. Among accepted answers only it was .3770, .3897 and .4583. UA-009B reported accepted-only overlap, so values with different denominators should not be compared directly. Citation overlap is not a semantic-grounding judgment. Acquired and visible support matched in this sample; every initial-only assignment presented all eight saved records.

### Paired answer differences

| Contrast | Mean paired F1 difference | Grouped 95% interval | F1 gains / losses / ties | Exact-match gains / losses / ties |
|---|---:|---:|---:|---:|
| Entity-conditioned − initial-only | +.074678 | [+.038783, +.114175] | 24 / 6 / 170 | 15 / 0 / 185 |
| Ordinary − initial-only | +.011922 | [−.012685, +.037571] | 10 / 7 / 183 | 5 / 1 / 194 |
| Entity-conditioned − ordinary | +.062756 | [+.034248, +.095516] | 18 / 2 / 180 | 11 / 0 / 189 |

The intervals use 10,000 paired connected-source-group bootstrap resamples, seed 900010, with 199 groups represented. The entity-conditioned interval is above zero for this reused subset. The ordinary-versus-initial interval includes zero; it does not establish equivalence or non-inferiority. These are lexical answer comparisons, not human semantic correctness results.

## Descriptive subgroups and oracle

The support-complete subgroup was 55 questions. Mean F1 was .7994 initial-only versus .7905 for each expanded action; entity minus initial averaged −.0089 (1 gain, 3 losses, 51 ties). The 145 initially incomplete questions averaged .3089 initial-only, .3288 ordinary and .4153 entity-conditioned; entity minus initial averaged +.1064 (23 gains, 3 losses, 119 ties). These categories use annotated support after execution and cannot serve as runtime stopping signals.

By prior UA-007D background-corpus inclusion, the 102 included questions averaged .4203 initial-only, .4260 ordinary and .4765 entity-conditioned; the 98 with no recorded inclusion averaged .4682, .4867 and .5621. This is descriptive and non-causal. For the post-retrieval support-gain subgroup, 58 entity-conditioned questions acquired additional annotated support and 142 did not; their entity-minus-initial mean differences were +.2688 and −.0046. This is also outcome-selected and not a policy feature.

The three-action maximum-F1 hindsight oracle reached F1 .5315316, .0130463 above always entity-conditioned. This indicates little hindsight headroom **for lexical answer F1 only**; it says nothing comparable about computational-efficiency headroom. The maximum-action sets were: all three actions tied on 168 questions, two actions tied on nine, and one unique action had the maximum on 23. Entity-conditioned was among the maximum actions 193 times, initial-only 175 and ordinary 177 (memberships overlap because of ties). An independent reviewer also suggested a post hoc cost-aware diagnostic: among actions attaining each question's maximum observed F1, choose the one with the fewest reader tokens. This retained the maximum oracle F1, selected initial-only on 175 questions, and used 185,004 total reader tokens—about 20% fewer than always entity-conditioned. This uses outcomes unavailable at runtime, is not a deployable stopping policy, and does not establish measured runtime savings. No tested runtime signal identifies those 175 cases; no predictor or heuristic was fitted.

The diagnostic uses one dataset family, one reader model and one generation configuration, and a practical 200-question subset rather than a power-calculated sample. The population and two expanded outcomes were examined previously, the initial-only reader calls occurred in a later execution period, and hardware/provider timing can vary. Lexical F1 and annotated-support completeness do not establish semantic correctness or evidence sufficiency. UA-008A human assessment remains pending.

## Resources and timing boundaries

| Action | Prompt tokens | Completion tokens | Total tokens | Provider latency | Model loading | Provider latency excluding loading | Retrieval | Entity selection | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial-only reader replay | 174,796 | 3,533 | 178,329 | 2,608.2s | 756.4s | 1,851.7s | 0 (saved evidence) | 0 | 2,610.1s replay sum; 2,613.7s runner loop wall time |
| Ordinary expanded action (historical) | 227,339 | 3,641 | 230,980 | 2,664.5s | 320.1s | 2,344.4s | 504.3s | 0 | 3,430.8s |
| Entity expanded action (historical) | 227,531 | 3,720 | 231,251 | 2,673.0s | 318.6s | 2,354.4s | 506.0s | 100.1s | 3,540.8s |

Model-loading and latency values were independently reproduced by parsing provider response envelopes from all 600 saved reader records. All 600 report zero cached tokens. The raw envelopes also preserve prompt-processing duration, but these resource totals use provider total duration and model load duration as shown. Model loading was substantially higher in the initial-only execution period, which distorts direct total-provider-latency comparisons. Provider latency excluding model loading is included for context, but it is not a controlled same-period timing experiment. Initial-only used 52,651 fewer reader tokens than ordinary and 52,922 fewer than entity-conditioned: approximately **23% fewer tokens than entity-conditioned**. Equivalently, entity-conditioned used approximately **30% more tokens than initial-only**; the denominator differs. The expanded records come from another execution period, and the new run did not measure initial BM25 retrieval. Do not interpret reader replay elapsed time as full initial-only investigation time or as measured end-to-end latency savings.

The earlier independent-review reconstruction of 2.8 seconds / 16% elapsed / 9% tokens saved by stopping is superseded. The reviewer’s revised post hoc reconstruction estimates about 3.7 seconds per stopped question (22% of ordinary elapsed time) versus ordinary continuation, or about 4.3 seconds (24%) versus entity-conditioned continuation. It assumes comparable model-loading duration and roughly equal costs for two historical retrieval searches that were not timed separately. These are reconstructed estimates, not measured initial-only end-to-end savings. The measured reader-token comparison above does not require that timing assumption.

## Post-freeze scorer correction

The first run of the frozen scorer halted before producing a score because it looked for dataset SHA/revision fields at protocol top level; the freeze stores them in the population manifest. A separately versioned corrected scorer resolves those keys from the population manifest. A later edit added propagation of raw `validation_status` and `provider_completion_status` into derived rows; v3 retained that change to count structural rejection and provider failure from the actual raw status. The provider-failure count remains zero here, but status propagation can affect that counter on other data. Original frozen scorer, exact v2 correction, later edited v2 variant, v3 correction and saved v2/v3 outputs are all preserved separately.

The correction sequence is: (1) frozen scorer failed before scoring on dataset identity lookup; (2) v2 corrected lookup from the population manifest; (3) a later edit propagated raw status fields; and (4) v3 kept status propagation and corrected descriptive status accounting. Independent review verified the correction did not alter selection, historical joins, reference labels, normalization, failure treatment, bootstrap code, or introduce outcome-dependent exclusion/substitution. The v2 source now restored at its original path has the full recorded SHA-256 `f4346f920914e10417e647b0e2eb261c3a6bca4a8185f59c5826216646a8f11b`; the later edited variant is separately preserved with SHA-256 `353cbf695dbb3261479968eb0a4ca246068e432195dbe83aa226a0e1a4f94f3f`. The v3 output remains unchanged.

The first corrected attempt is preserved at `derived-corrected-v2/ua009c-b-scores-corrected-v2.json` (SHA-256 `10f38ed90fa15d713ea8cded83ae3e5cd5c76695c9a9ed840f11279a8ecf72b0`). The final separately versioned descriptive output is `derived-corrected-v3/ua009c-b-scores-corrected-v3.json` (SHA-256 `68474fdeb0e86dfa8a544abe00f39e7b8c57b013b94cbce017981c05dadbd2ed`), with correction metadata in `scorer-correction-v3.json`. Re-running the corrected scorer reproduced the same output SHA-256. Its current source SHA-256 is `be25b057c54074c3f9a7241fb4adcfac6153d912a8395814275b80850eb663c8`; a small refactor exposed the already-used population identity and status propagation as testable helpers, without changing the score output. The correction did not change F1, exact match, support metrics, paired differences or bootstrap inputs; it corrected dataset identity lookup and status accounting. Because scoring required a post-freeze correction, the result remains explicitly exploratory. No raw records, UA-009B scores, UA-007D artifacts, UA-009A demonstration files or UA-008A assessment files were modified.

## Interpretation and next direction

On an exploratory matched subset of 200 previously evaluated HotpotQA bridge questions, entity-conditioned continuation improved lexical answer F1 by approximately .075 relative to stopping after the initial eight passages. Ordinary continuation showed a smaller, statistically inconclusive difference. Entity-conditioned continuation used approximately 30% more reader tokens than initial-only execution and approximately the same number as ordinary continuation. Entity-minus-ordinary F1 was +.0628 on the selected 200, compared with +.0336 on the remaining 200 of the original 400 bridge questions; the hash-selected subset was outcome-blind but relatively favourable to entity conditioning by chance, so its estimate should not be generalized to all 400. UA-009B remains the principal prospective result.

This is an exploratory fixed-action comparison, not fresh prospective confirmation or a deployable stopping policy. The actions use one dataset family, pooled supplied contexts, one reader configuration and lexical metrics; human semantic assessment remains pending. Outcomes from the two expanded actions were previously examined, execution periods differed, and scorer corrections were made after the diagnostic freeze. No measured initial-only end-to-end latency or validated stopping policy is available.

The 200 new raw records all carry metadata label `strategy: entity_conditioned`, although execution used initial-only action with no follow-up; the label has no effect on scoring. Preserve the records unchanged. All 200 completed records are unique and in schedule order, each records one reader invocation, and none records retrieval or assessment events. Successful completion removes start markers. Saved records cannot prove the absence of every possible repeated or pre-run unsaved call. The independent reviewer did not query the remote repository; local reflog data corroborates freeze/push ordering.

Keep initial-only as an available fixed configuration, ordinary continuation as baseline and fallback, and entity-conditioned retrieval as opt-in. Keep structured uncertainty assessment optional and disabled by default. Do not fit a stopping model, change production defaults, or launch another retrieval/adaptive experiment. UA-008A human semantic assessment remains pending and separate. After the focused review of this diagnostic, proceed toward final project integration and release preparation.

## Reproducibility locations

- Protocol and commands: [UA009C_B_PROTOCOL.md](UA009C_B_PROTOCOL.md)
- Frozen population/configuration: `experiments/configs/ua009c_b_population_v1.json`, `ua009c_b_protocol_v1.json`, and `ua009c_b_freeze_manifest_v1.json`
- Raw assignments and integrity manifest: `evaluations/local_llm_runs/ua009c/initial-only-counterfactual-v1/`
- Corrected descriptive scorer: `scripts/score_ua009c_b_initial_only_corrected_v3.py`
- Corrected derived output: `evaluations/local_llm_runs/ua009c/initial-only-counterfactual-v1/derived-corrected-v3/`
- Scorer-version identities: `evaluations/local_llm_runs/ua009c/initial-only-counterfactual-v1/scorer-provenance-v1.json` (SHA-256 `f3949fcce97421d455689327dcec2c94e2b6a2f4f6be845d61a74136339e95f4`)
- Final independent-review corrections are summarized in [UA009C_R_INDEPENDENT_REVIEW.md](UA009C_R_INDEPENDENT_REVIEW.md). The pre-execution freeze remains a separate commit and was not rewritten.
