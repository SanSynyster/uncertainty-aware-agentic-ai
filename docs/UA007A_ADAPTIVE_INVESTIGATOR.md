# UA-007A — live adaptive Investigator engineering pilot

## Implementation

The opt-in `Investigator.investigate_adaptive()` method and CLI strategy `adaptive_requirement_guided` use the existing Investigator corpus, BM25 retriever, Ollama provider, answer-generation component, simplified requirement/coverage prompts, `ExecutionController`, budget ledger, trace and `InvestigationResult`. The ordinary `fixed` and `iterative` strategies remain defaults and keep their existing prompts and control flow. The adaptive method uses the already evaluated `ua006a-direct-answer-v1` reader contract with Qwen3 8B by default.

The path retrieves up to five initial unique passages, generates a candidate, decomposes the question without reference labels, assesses the generated requirements against visible evidence, and selects the first unsupported or partially supported requirement. It searches once with the original question plus that information need, excludes acquired evidence, and adds up to three new unique passages. It then generates a second candidate. The accepted follow-up answer wins; if it is null, invalid, or rejected, an earlier accepted answer is retained. If neither passes operational validation, the result has no accepted answer but retains its candidate observations and traces. The heuristic does not estimate answer correctness or expected retrieval benefit.

Example:

```sh
uv run uaai investigate "What time did Ivo Renn leave the west workshop?" \
  --corpus examples/investigation_corpus.json --strategy adaptive_requirement_guided \
  --model qwen3:8b --max-follow-up-retrievals 1 --follow-up-retrieval-size 3 --json
```

On the fictional corpus, `What time did Ivo Renn leave the west workshop?` stopped without follow-up and returned `09:05` in three model calls. `What battery diagnostic was recorded for west workshop sensor W-3 on 14 March?` triggered one targeted search and returned no accepted answer in four calls because the corpus contains no battery diagnostic. These two explicitly synthetic CLI checks are not benchmark observations; raw structured results are preserved under `evaluations/local_llm_runs/ua007a/fictional-smoke-v1/`.

## Bounded development pilot

The prepared selection contains 30 original development questions. Deterministic hash ordering sampled 15 bridge and 15 comparison questions, with 15 cases initially complete and 15 incomplete for annotated support. Selection used only those strata and question identity. The frozen protocol is `evaluations/local_llm_runs/ua007a/engineering-pilot-v1/protocol.json`; labels are kept in a separate local file and never enter requests. The output directory is ignored by Git.

All 90 assignments completed: a fresh fixed-five answer, fixed-eight answer, and adaptive run for each question. The acquisition saved 164 model invocations, below its 180-call ceiling. The runner resumed nine flushed assignments after its first progress-printing attempt stopped; it did not repeat those assignments. No provider failure or generation-limit response occurred. Two structured assessments failed schema validation: one decomposition and one coverage response. Qwen3 8B used the frozen digest, Ollama runtime and temperature 0, seed 17, context 8192 and output 384. Requests were independently generated in a deterministic per-question permutation of the three strategies. Summed per-assignment end-to-end time was 968.8 seconds (16m09s); the resumed runner segment took 14m26s plus the initial interrupted segment. All 164 response timestamps are recoverable from the preserved raw Ollama envelopes. Summed provider-reported latency was about 965 seconds. These are separate timing measurements.

| Strategy | Accepted | All-assignment token F1 | Exact match | Valid visible citations | Total tokens | Provider latency |
|---|---:|---:|---:|---:|---:|---:|
| Fixed five | 30/30 | .5825 | 15/30 | 30/30 | 16,769 | 94.6 s |
| Fixed eight | 30/30 | .6937 | 17/30 | 30/30 | 23,686 | 138.7 s |
| Adaptive | 30/30 | .6152 | 16/30 | 30/30 | 50,447 | 731.4 s |

Against fixed eight, adaptive F1 was −.0786 and exact match was −1/30. F1 fell on four questions and was unchanged on 26; exact match had zero gains and one loss. Against fixed five, adaptive F1 was +.0327 and exact match +1/30. Fixed eight versus fixed five was +.1113 F1 and +2/30 exact matches. These are small descriptive development comparisons, not significance tests or semantic correctness ratings.

The policy stopped on 15 questions and requested one follow-up on 15. It added 45 unique passages, with 75 already-acquired retrieval candidates excluded. Corrected scoring reads the live trace's `acquired_round` field: 15/45 follow-up passages were outside the corresponding ordinary fixed-eight sets, and ten of the 15 follow-ups contained at least one novel passage. Five follow-ups acquired the same passage set as fixed eight, and two matched the fixed-eight order. One genuinely useful annotated-support passage beyond fixed eight was recovered. Eight of 30 cases had positive additional annotated-support recall and seven became complete according to the reference annotations. Mean final annotated-support recall was .7587 for fixed five, .9099 for fixed eight, and .8698 for adaptive; adaptive's mean gain over its initial five was .1111. Fixed eight already had complete annotated support in 24/30 cases; five of the six cases with annotated support beyond eight did not trigger follow-up. This is a development-only annotation diagnostic, not semantic sufficiency.

Question-type results were mixed. On bridge questions (n=15), all-assignment F1 was .400, .618 and .476 for fixed five, fixed eight and adaptive; EM was 6, 8 and 7. On comparison questions (n=15), F1 was .765, .770 and .755; EM was 9/15 for all three. In the initially incomplete stratum (n=15), F1 was .450, .628 and .516, with EM 5, 7 and 6. In initially complete cases (n=15), F1 was .715, .759 and .715, and EM 10/15 in each strategy. The adaptive support-recall gain was confined to initially incomplete cases in this sample.

The targeted path did not beat fixed eight in answer metrics and did not improve average evidence recall over fixed eight. Its F1 was .6152 versus .6937 (difference −.0786); four questions degraded and none improved. Candidate selection caused none of the four observed F1 losses. A representative harmful answer change was hotpot-97: fixed eight returned “Innviertel” (lexical EM) while adaptive returned “Austria” (not EM) despite no annotated-support gain. hotpot-62 changed from a fixed-eight answer with F1 .824 to an adaptive answer with F1 .133, also with no support gain. The offline query diagnostics on these existing cases found: original question, 0 novel passages/8 support passages/8 newly complete; current combined query, 15/8/7; requirement only, 30/4/3; question plus requirement weighted three times, 22/8/7; requirement content words, 30/4/3. These are exploratory query-ranking diagnostics, not independent tests. “Unannotated” does not mean irrelevant: annotations may omit valid evidence.

In the question-specific corpus setting, nine of 15 selected requirements introduced no new content word present in that question's supplied corpus, limiting their ability to redirect BM25. This observation does not refer to the later shared-corpus benchmark. Assessment took approximately 286 seconds for decomposition and 295 seconds for coverage; together this was about 79% of adaptive provider latency and 44% of its tokens. Adaptive end-to-end time was approximately 735.3 seconds versus 94.8 seconds fixed five and 138.8 seconds fixed eight. Acquisition order and prompt caching affect these measurements. The pilot shows neither a quality/resource advantage nor a lower total computational cost over fixed eight. Adaptive used 50,447 tokens and 104 calls versus 23,686 tokens and 30 calls for fixed eight; requirement assessment overhead dominated the small local BM25 retrieval time.

## Interpretation and remaining assessment

Candidate availability and visible citation checks were 30/30 in each strategy. These structural checks do not establish semantic correctness or grounding. The automatic reference-answer metrics are lexical and may mis-score explanatory or differently phrased answers. No human ratings were collected; the UA-006B semantic correctness endpoint also remains pending. Do not describe the adaptive strategy as successful based solely on support recovery or reduced evidence count. The most salient next improvement is validating requirement/coverage quality and why targeted retrieval failed to add evidence outside fixed eight before considering a larger live pilot. This 30-case result is not independent validation.

Reproduce the pilot score from preserved local responses with:

```sh
uv run python scripts/run_ua007a_pilot.py --score
```

The live runner can continue compatible missing assignments with `--run --resume`; it checks the frozen protocol hash and existing assignment identities before appending.

## Closure corrections and implementation limits

UA-007A was rescored from the preserved raw traces into `derived-v2/`; raw responses and the earlier score files were not modified. The defect was a field-name mismatch (`acquired_round` in the actual trace, `acquired_in_round` in the scorer). Corrected identities show 15/45 novel follow-up passages, not zero. The frozen protocol file remains byte-for-byte unchanged; the deterministic question-strategy schedule and all 90 assignment/evidence identities reproduce from the runner.

The CLI now prints `acquired_round` and the adaptive decision details. Per-search payloads/results are cleared before each attempt; a controller-blocked retrieval is recorded as budget exhausted and adds no evidence. The existing accepted candidate remains selected when follow-up cannot produce an accepted answer. `--max-model-calls` is enforced across answer, decomposition, and coverage requests. Requirement IDs are assigned by the application as `r1`…`rN` from validated distinct requirement text; model-provided IDs are not used to join coverage, and coverage must map exactly to those application IDs. The historical prompt and schema identities are unchanged.

A decomposition failure stops after the initial candidate. A coverage failure or unclear-only coverage stops without targeted retrieval. An unavailable initial answer alone does not trigger retrieval without a specific unmet requirement. These are limitations of the historical UA-007A policy; it is not upgraded by this closure into an unvalidated failure-escalation policy.

The independent review also compared offline query variants on the earlier pilot's question-specific corpora. This is distinct from the later 138-question pooled-corpus analysis:

| Query variant | Novel passages | Annotated support passages | Newly complete cases |
|---|---:|---:|---:|
| Original question | 0 | 8 | 8 |
| Current combined query | 15 | 8 | 7 |
| Requirement only | 30 | 4 | 3 |
| Question + requirement weighted ×3 | 22 | 8 | 7 |
| Requirement content words | 30 | 4 | 3 |

These are exploratory diagnostics over existing cases. Unannotated passages cannot be called irrelevant because support annotations are incomplete.

Measured provider latency for adaptive runs was about 731.4 seconds, of which decomposition was approximately 286 seconds and coverage approximately 295 seconds (about 79% of adaptive provider latency and 44% of its provider tokens). Summed end-to-end assignment time was approximately 735.3 seconds adaptive, 94.8 seconds fixed five, and 138.8 seconds fixed eight. The acquisition order and cached prompt prefixes affect those comparisons. The corrected 15/45 novelty finding does not reverse the answer-quality result: adaptive F1 remained .6152, fixed eight .6937, a difference of about −.0786; four questions degraded and none improved. Candidate selection was not responsible for those losses.
