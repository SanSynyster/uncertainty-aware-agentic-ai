# UA-007D — Evidence-conditioned retrieval confirmation

## Protocol and population

Local records place the executable protocol freeze before the raw retrieval ledger; that chronology was not independently corroborated by a remote copy at execution time. The protocol uses the pinned HotpotQA distractor validation dataset (`1908d6afbbead072334abe2965f91bd2709910ab`, SHA-256 `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`), hash salt `ua007d-prospective-bridge300-comparison100-v1`, and 10,000 paired connected-document-group bootstrap resamples with seed 70704.

The exact manifest has 3,619 eligible bridge and 188 eligible comparison questions. The prior review estimate of 3,618 bridge questions was approximate; the pinned data and frozen identity/title rules leave one more bridge question. The selected population is 300 bridge and 100 comparison questions in 384 connected source-document groups (289 bridge, 97 comparison). Historical exclusions contain 1,850 question IDs and 18,057 normalized source-title keys; reserved calibration/internal-test identities contribute 102 IDs and 991 titles. Selected IDs and titles have zero overlap with either set. One UA-007C eligibility ledger listed selected and unselected rows; only its 200 executed selected identities were treated as exposure.

The pooled supplied-context corpus contains exactly 4,000 contexts: all 400 evaluation contexts and 3,600 deterministic eligible background contexts. Its entry accounting is 164,814 raw sentence-passage entries = 152,773 retained canonical passages + 11,851 true duplicate entries + 190 omitted punctuation-only entries. The 190 omitted raw entries correspond to 175 unique punctuation-only passages; 20 omitted entries came from evaluation contexts. Their sentence text normalized to no BM25 body tokens, but the indexed records would still have included source-title tokens. The independent review restored all 175 unique passages as a sensitivity analysis: initial top-eight evidence changed for three questions, simple-selector additions for three, ordinary-continuation additions for five, and no selected queries changed. All support counts, completion counts, and mean recalls remained unchanged. These sensitivity figures are from the independent review, not a Codex rerun. The omission is a literal but empirically immaterial protocol deviation and remains part of the formal INVALID status. The serialized corpus is 98,117,069 bytes; the previously recorded 2.40-second corpus and 2.65-second in-memory index build values lack a reproducible timing artifact and should be treated as rough historical observations. Support labels were used only for the post-construction integrity check and after retrieval for scoring. The corpus is pooled supplied HotpotQA contexts, not unrestricted open-domain Wikipedia retrieval. BM25 retains the corrected UA-007C behavior: title terms occur in the formatted passage text and in the `source_title` metadata field, so they are indexed twice.

## Methods and retrieval headroom

All four methods used the same top-eight initial evidence and up to three additional unique passages: ordinary BM25 continuation, the simple first-matching-undiscovered-title selector, the corrected principal entity selector, and deterministic question-only reformulation. No LLM inference was used. All methods returned three additional passages for every question.

| Type | k | Complete | Mean support recall | Missing support passages |
|---|---:|---:|---:|---:|
| Bridge | 5 | 71/300 | .5538 | 336 |
| Bridge | 8 | 93/300 | .6205 | 286 |
| Bridge | 11 | 111/300 | .6692 | 251 |
| Bridge | 20 | 141/300 | .7284 | 203 |
| Bridge | 50 | 170/300 | .7917 | 156 |
| Comparison | 5 | 50/100 | .7483 | 63 |
| Comparison | 8 | 68/100 | .8383 | 41 |
| Comparison | 11 | 78/100 | .8892 | 28 |
| Comparison | 20 | 92/100 | .9692 | 9 |
| Comparison | 50 | 99/100 | .9950 | 1 |

All annotations are represented in the corpus. At k=8, 207 bridge and 32 comparison questions are incomplete. There are 286 and 41 mapped support passages beyond k=8, respectively. Under a three-passage ceiling, the theoretical maximum support gain is 285 bridge and 41 comparison passages; 206 bridge and 32 comparison questions have at most three missing support passages and could therefore be completed in principle. These are availability bounds, not expected retrieval outcomes.

## Corrected descriptive results

The original v1 scorer confused BM25 composite evidence IDs with canonical passage IDs when comparing initial evidence to support annotations. It consequently treated initial support as absent and undercounted newly complete cases. The raw retrieval ledger and v1 score are preserved unchanged. The corrected scorer uses canonical `passage_id` values from saved evidence records and is versioned separately. Since the defect was found after scoring began, corrected results are **post-scoring descriptive results, not prospective confirmation**.

| Population and method | Added support passages | Newly complete | Final complete | Mean final support recall |
|---|---:|---:|---:|---:|
| Bridge — ordinary continuation | 35 | 18 | 111/300 | .6692 |
| Bridge — simple first-title | 82 | 53 | 146/300 | .7387 |
| Bridge — principal entity | 78 | 51 | 144/300 | .7338 |
| Bridge — question reformulation | 44 | 17 | 110/300 | .6767 |
| Comparison — ordinary continuation | 13 | 10 | 78/100 | .8892 |
| Comparison — simple first-title | 12 | 9 | 77/100 | .8883 |
| Comparison — principal entity | 10 | 8 | 76/100 | .8800 |
| Comparison — question reformulation | 14 | 9 | 77/100 | .8933 |

The simple selector versus ordinary continuation on bridge questions has +47 support passages, +35 net newly complete investigations (41 gains, six losses, 253 ties), and mean paired support-recall improvement +.06944 with a 95% grouped bootstrap interval [.04790, .09213]. Gains occur in 41 connected groups. On comparison questions the net completion difference is −1 (two gains, three losses, 95 ties); the recall difference is −.00083 [−.01937, .01898].

The original v1 artifact already contained the correct paired bridge recall contrast, +.06944 with grouped interval [.04790, .09213]. The identity error incorrectly reduced initial support for each arm but canceled in this paired recall difference. Completion calculations depended on initial completeness and required correction; those corrected completion results are descriptive.

The simple selector recovered 47 more bridge support passages and produced 35 net additional bridge completions over ordinary continuation. Positive completion gains occurred in 41 connected source-document groups. It lost one net comparison completion and satisfies all four numeric engineering thresholds after correction. No additional LLM inference was used. It does not pass as prospective confirmation because the initial-support scoring defect was corrected only after scoring. The primary experimental conclusion is therefore **INVALID as prospective confirmation**; the corrected result is descriptive and promising, not confirmatory. The advanced selector newly completes two fewer bridge questions than the simple selector (51 versus 53), recovers four fewer bridge support passages (78 versus 82), and does not meet its adoption criterion. Its paired recall difference versus the simple selector is −.00483 [−.01467, .00432] on bridge questions and −.00833 [−.02189, 0] on comparison questions. The simple method remains the preferred candidate for a future optional Investigator integration.

The question-only reformulation comparator recovered 44 bridge support passages versus 35 for continuation and newly completed 17 versus 18; its paired recall interval [−.00617, .02125] includes zero. On comparison questions it recovered one more support passage but completed one fewer question than continuation.

## Entity mechanism and novelty

### Mechanism denominators (independent review correction)

The original machine-readable v4 mechanism summary used the selected-entity count as the denominator for document discoverability. The independent review corrected the interpretation; those counts are preserved in a separate diagnostic metadata file and the hash-locked v4 score is unchanged. Among 400 questions, 188 lacked at least one supporting document from the initial evidence: 169 bridge and 19 comparison. A required missing title was discoverable from permitted inputs for 105/188 questions (93/169 bridge; 12/19 comparison) and not discoverable for 83/188. An eligible entity was selected for 169/188; no eligible entity was selected for 19/188.

Among the 169 selected-entity questions, the simple selector chose the correct missing support document in 57; support was recovered after that choice in 50, while seven correct choices did not retrieve the support passage. It selected an incorrect document in 112 cases. Among those incorrect selections, the required title was nevertheless discoverable in 48 cases and not discoverable in 64. These are question-level document-selection diagnostics; “support recovered” refers to passage-level retrieval.

There were also 84 questions where a support document was already represented in initial evidence but an annotated support passage was missing. This set overlaps the 188 missing-support-document questions in 33 cases. Their union is 239 questions, equal to all initially incomplete questions. Therefore 84 is not a disjoint additional population. Document availability, passage availability, entity selection, and support retrieval are distinct quantities. The corrected mechanism metadata is `evaluations/local_llm_runs/ua007d/entity-confirmation-v1/ua007d-mechanism-denominator-correction-v1.json` and is explicitly attributed to the independent review.

The independent review also identified a title-normalization collision for question `5a8ec7cc5542995a26add518`: “Popular Science” and “Popular science” normalize to the same key although they refer to different documents. One annotated support reference was mapped to the wrong document. Both relevant passages were in the initial eight, so no reported metric changes. Thus the previous 965/965 statement means all references mapped to a corpus identity, not that all mappings were unambiguous or identity-correct. A future mapper must prefer exact source-title identity before normalized-title fallback and explicitly handle ambiguity. The frozen mapper and historical corpus were not changed.

Across the full 400-question run, selectors found 3,247 title candidates (8.12 per question); 350 questions had an eligible undiscovered entity and 50 fell back. Selected entity origins were acquired passage text in 347 cases, the question in two, and visible source-title metadata in one. Candidate discovery and support-sentence retrieval remain distinct failure points.

Compared with ordinary continuation, the simple selector supplied a different three-passage set in 207/300 bridge cases and 58/100 comparison cases. It supplied 435 bridge and 116 comparison passages outside the continuation set. For bridge questions it gained 55 annotated support passages and lost eight relative to continuation; for comparison it gained two and lost three. Novelty alone does not establish evidence usefulness. The advanced selector produced different evidence in 215 bridge and 59 comparison cases; its additional complexity did not improve the main outcomes.

A deterministic 20-case diagnostic sample includes gains and losses. Observable examples include the simple selector targeting `Regional Rural Bank` and acquiring the passages that completed support for one bridge case, while targeting `Saturday Night Live` in another case displaced a support passage and turned an ordinary-continuation completion into an incomplete result. Other selected titles include broad or ambiguous strings such as `United States`, `March`, and `÷ (album)`. Seven cases selected the correct missing support document but did not retrieve the missing support passage. These are retrieval observations, not judgments about answer quality or hidden reasoning.

## Cost and artifacts

The run completed 400 questions in approximately 25 minutes of wall time. Summed initial-query latency was 433.0 seconds; simple-title and principal-entity follow-up queries took 445.4 and 445.5 seconds, question-only reformulation took 169.4 seconds, and entity discovery/selection took 12.9 seconds. Ordinary continuation reused the shared initial ranking and made no extra search call. These sums are measured search timings in one serial run, not separately measured wall latency for each counterfactual strategy. The index was built once.

Frozen manifests and method code are preserved in the historical research record. The local pooled corpus and raw output remain ignored artifacts. Raw retrieval ledger SHA-256: `dec956d67b546584d636faa287d9a6938dc7c37928a6d6870530207f58a9cbbb`. Original v1 scores remain preserved. Corrected v4 derived scores are in `evaluations/local_llm_runs/ua007d/entity-confirmation-v1/ua007d-scores-passage-identity-correction-v4.json`, SHA-256 `b289b2bc5afc05cb92c4d66f3cafd50fa5c5f12d8120a2a93a1110b3a7d75884`; the separate reproduction is byte-identical. The corrected executable regression now exercises actual `_retrieve_question` output through canonical passage scoring and the progression calculation. No answer-generation or semantic endpoint was tested. UA-006B human assessment materials were not touched.
