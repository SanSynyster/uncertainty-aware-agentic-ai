# UA-007C — evidence-conditioned entity retrieval

> **Correction after independent review:** The original evaluation omitted the canonical passage body when converting BM25 hits to entity-selector evidence. The selector therefore saw blank evidence text for all 1,600 initial passages. The original v1–v4 scores and corpus artifacts are retained, but the original negative conclusion about evidence-conditioned entity retrieval is invalid. The corrected evidence-text result below supersedes that conclusion. It is a post-scoring software correction, not prospective confirmation.

## Question and frozen design

UA-007C tested whether a deterministic, evidence-conditioned entity rule could recover more missing annotated support than ordinary BM25 continuation under the same three-passage budget. This was retrieval evaluation only; no answer model was called and no semantic answer-correctness claim is made.

The prospective protocol and its population, historical-exposure and corpus manifests were frozen before scoring. Protocol SHA-256: `8fd7b8f7a4f05e828a5e46782c578be1b0b1422e273ca744e8f6c1099f567d0a`. The primary rule discovers exact title-token sequences in the question and initial visible evidence, excludes already acquired source documents, then ranks candidates by visible-evidence origin, number of distinct evidence passages mentioning the title, earliest retrieval rank, title specificity, mention position and normalized key. It queries with the original question plus the selected title, falling back to the original question if no candidate exists. Comparators were ordinary continuation, a first-matching undiscovered title, and deterministic question-only content-token reformulation. Every method started from the same BM25 top eight and acquired three unique passages.

## Pooled corpus and fresh population

The pinned HotpotQA distractor validation/development revision was `1908d6afbbead072334abe2965f91bd2709910ab` (source SHA-256 `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`; CC BY-SA 4.0). From 7,303 non-reserved source contexts, 2,000 were selected by a fixed hash ordering. The resulting pool had 82,392 sentence rows after the reserved-title filter, 79,057 unique passages, 3,335 duplicates (4.05%), and 19,297 unique normalized source titles. The serialized corpus was 50,780,772 bytes; construction took 1.15 seconds. It is a pooled supplied-context benchmark, not open-domain Wikipedia retrieval.

Historical exclusions covered 1,650 unique previously exposed question IDs and 16,083 normalized source-title keys. The separate UA-003A calibration/internal-test identity ledger contributed 102 question IDs and 991 title keys; no outcomes were read. Strict exclusions left 3,868 bridge and 249 comparison candidates. Hash selection produced 150 bridge and 50 comparison questions. The 200 selected questions had zero direct historical-ID overlap and zero historical or reserved source-title overlap under the protocol's documented grouping normalizer. They formed 198 transitive source-document groups and contained 1,974 distinct normalized source titles.

## Corpus availability and selection

Across the 200 questions there were 481 annotated support sentence references. The original frozen pool contained 158/481 (32.8%); all annotated support was present for 62/200 questions. This low availability is distinct from retrieval ranking. The pool therefore leaves a meaningful support-availability limitation despite its scale.

The fixed initial eight contained all available annotated support for 25 questions. A mapped support passage was still missing from the initial set in 38 questions; in 13, its source document was already represented in the initial evidence. A missing support document title was outside the initial evidence in 29 questions. Only one of those titles was discovered in visible question/evidence text and selected. The rule fell back to ordinary question retrieval in 146/200 cases; it selected an evidence-origin entity in 45 and a question-only entity in nine. The title match is an evaluation proxy: an intermediate entity can help retrieve a useful document without matching a gold support title, while a gold title can be absent from the visible text.

## Original equal-budget retrieval results (invalid: blank entity input)

All methods returned 600 unique passages (three per question), with no shortfalls or empty searches. The table reports total mapped support references recovered among those added passages, final support recall over all annotated support references (including references absent from the pool), and cases newly made complete from an initially incomplete evidence set.

| Method | Bridge support added | Bridge newly complete | Bridge mean final recall | Comparison support added | Comparison newly complete | Comparison mean final recall |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary BM25 continuation | 2 | 1 | .2230 | 2 | 2 | .2567 |
| First matching undiscovered title | 3 | 1 | .2247 | 2 | 2 | .2567 |
| Cross-passage evidence entity (primary) | 3 | 1 | .2247 | 2 | 2 | .2567 |
| Question-only reformulation | 7 | 3 | .2380 | 2 | 2 | .2567 |

These are the saved v1–v4 findings from the defective run and are not valid entity-rule estimates. The corrected results superseding them appear in the evidence-text correction section below.

The predefined question-only reformulation comparator recovered five more bridge support passages than ordinary continuation across five questions, with no losses, and two more newly complete bridge cases. Its mean paired support-recall difference was +.015 (95% group-bootstrap interval [.0033, .030]). It still missed the frozen three-newly-complete threshold and did not improve comparison questions. This was a predefined secondary comparator, not the entity rule, and is an exploratory result rather than a reason to retune the primary method.

Of the 600 added passages, 135 principal-rule passages were outside ordinary fixed eleven (appearing in 50 questions); the simple title comparator had the same evidence. Question reformulation returned 352 passages outside fixed eleven (179 questions). “Outside fixed eleven” describes retrieval-set novelty, not irrelevance. None of the methods used gold labels to choose or rank passages; labels were joined only for scoring.

## Original blank-evidence corpus-scale sensitivity (invalid)

With the saved initial evidence held fixed, the title-catalogue sensitivity varied the deterministic background pool:

| Background contexts | Unique passages | Unique titles | Annotated support mapped | Questions with all support in pool | Missing support titles in catalogue |
|---:|---:|---:|---:|---:|---:|
| 500 | 20,368 | 4,937 | 46/481 (9.6%) | 15 | 8 |
| 1,000 | 40,121 | 9,787 | 92/481 (19.1%) | 34 | 18 |
| 2,000 | 79,022 | 19,288 | 158/481 (32.8%) | 62 | 29 |

These v1–v3 scale results used the same defective blank-text conversion as the original evaluation and are invalid as evidence about evidence-conditioned selection. They remain preserved solely as historical outputs. They show the old extraction result of one selected support title at each scale; the corrected 4/7/10 results are reported below.

## Reserved-title normalization correction

After scoring, an audit found that the frozen preparation used legacy casefold/strip title keys when filtering reserved documents, while corpus keys used NFKC/casefold Unicode word-token normalization. Nine normalized reserved titles consequently remained in the original index. None appeared among any saved initial or added passages, but their presence could have affected document frequencies and rankings. The original protocol, corpus, raw assignments and v1–v4 scores are preserved. A separately versioned corrected corpus removes those nine titles and 35 passages (79,022 unique passages and 19,288 titles remain). The corrected-evidence assignments were rescored against it as a post-scoring sensitivity, not prospective confirmation. Two initial evidence sets, three ordinary-continuation added sets, and one added set for each entity/query method changed. Support-passage recovery, newly complete outcomes and the corrected entity progression result did not change. The old v1–v4 gate-failed conclusion applies to the blank-text defect and is withdrawn.

Across the correction rescore, 158/481 support references remained mapped to the pool and all-support corpus availability stayed at 62/200. Every strategy's support passage count and newly complete count was unchanged. The correction changed ranked evidence identities, so it is a meaningful corpus implementation sensitivity even though these evaluated support endpoints were invariant.

## Cost, limits and decision

The original corpus build took 1.15 seconds in the saved preparation manifest. An earlier report quoted about 2.47 seconds for BM25 index construction, but that timing has no saved measurement artifact and is withdrawn. The corrected-evidence score records 200 untimed initial searches and 800 timed additional searches: summed query times were 110.17 seconds for ordinary continuation, 112.86 for first-title, 111.38 for the evidence-conditioned selector, and 41.91 for question-only reformulation. Entity discovery/selection took 3.26 seconds total. Ordinary continuation and no-entity fallback repeated the question search; no ranking cache was used. These are local retrieval-only diagnostics, not end-to-end agent costs.

The frozen progression threshold required, on the 150 bridge cases, at least five more support passages, three more newly complete questions, a positive mean paired support-recall difference and gains across at least three questions. The original blank-text score v4 appeared to fail this gate, but that evaluation is invalid. Corrected principal entity retrieval passes all four numerical conditions (+10 support passages, +8 newly complete cases, positive mean recall and nine positive questions). The correction is post-scoring, not prospective confirmation. The predeclared question-only comparator remains below the completion condition (+5 passages, +2 newly complete cases). No live adaptive experiment or model inference follows.

The corrected result merits independent fresh retrieval confirmation. It does not show comparison-question benefit, answer-quality benefit, or superiority of the advanced selector over the simpler first-title rule. Corpus availability remains a major limitation. Human correctness annotations from UA-006B remain a separate pending endpoint.

## Reproduction

Verify the committed protocol and local original corpus identity without rescoring:

```sh
uv run python scripts/verify_ua007c_protocol.py --verify
```

The original row-level query assignments and scores are preserved under `evaluations/local_llm_runs/ua007c/entity-retrieval-v1/`. `fresh-retrieval-scores-v1.json` is the original saved scoring output; `fresh-retrieval-scores-v4.json` corrects support-document selection and newly complete semantics. `fresh-retrieval-scores-reserved-title-correction-v1.json` preserves the same 200 questions rescored against the separately corrected corpus. The correction manifest binds its source protocol SHA, corrected corpus SHA and filtered reserved title keys. Older derived versions remain preserved.

The protocol and corrected UA-007C closure are preserved in the historical research record. The correction fixes the evidence conversion defect without changing BM25 indexing or the frozen selection rules. No model inference occurred.

## Evidence-text correction and corrected evaluation

The frozen BM25 retriever returns an indexed record with a formatted `text` field and `source_title`; the canonical source sentence is stored in the corpus record's `content` field. The old `_evidence_rows()` conversion queried `content` on the BM25 indexed record, got no value, and replaced it with `""`. All 200 × 8 initial evidence rows consequently lacked the text that the entity-discovery rule was intended to inspect. This did not change BM25 indexing, identities, scores, or ordering. The corrected adapter resolves `reference.record_key` against the canonical passage table, passes its source sentence and source title, preserves the formatted text and provenance, and raises on missing or blank text. A saved derived score version reruns the original 200-question frozen rule and all equal-budget comparators; no model inference or original-ledger rewrite occurred.

On the 150 bridge questions, ordinary continuation recovered 2 added annotated support passages and newly completed 1 question. Corrected principal entity retrieval recovered 12 support passages and newly completed 9: **+10 passages**, **+8 newly complete cases**, and paired support-recall difference **+.02867** (95% source-group bootstrap interval **[.01066, .04889]**). There were **9 gaining, 1 losing and 140 tied** bridge questions. The simple first-matching-title rule recovered the same 12 support passages but newly completed **10** cases; its paired recall difference was +.03089 [ .01267, .05111 ], with 10 gains, 1 loss and 139 ties. The two selectors chose the same additional evidence on 195/200 questions. Thus the evidence-conditioned ranking has not shown an advantage over the simpler rule.

On the 50 comparisons, ordinary continuation recovered 2 support passages and newly completed 2 cases. Both entity selectors recovered 1 support passage and newly completed 1 case: one question lost, 49 tied, and mean paired recall difference −.010 (interval [−.02885, 0]). A comparison-question benefit is not established.

With actual evidence text, the principal selector fell back to ordinary question search in 48 cases; selected an entity mentioned in evidence text in 144, from the question in one, and from a visible source title only in seven. The opportunity denominator is 29 questions whose mapped missing supporting-document title was in the pooled corpus but absent from initial eight. Such a title appeared in visible question/evidence for 15/29 and the principal selector chose the correct title in 10/29. By type, bridge questions had 26 opportunities, with a title visible in 15 and selected in 10; comparisons had three opportunities, with none visible or selected. These are document-identity evaluation proxies, not a complete definition of a useful intermediate entity. Many titles were generic or ambiguous. Evidence-text mentions accounted for the change from the old 45 “evidence-origin” count; the old category incorrectly grouped source-title-only mentions with passage-body mentions.

## Corpus availability and scale correction

For the original 2,000-context pool, bridge support availability was: all support in pool 49, some support 5, none 96; complete at k=8, 16; mapped support passages available but unretrieved, 50. There were 34 bridge questions with some recoverable support, 33 still completable, 31 completable with three passages, and a maximum possible gain of 47 support passages under that budget. For comparisons the corresponding values were 13, 2, 35; 9; 5 passages; 4, 4, 4; and 5 passages. The pool was sampled independently of the fresh evaluation population: 60 of its source contexts overlap an evaluation question by chance and 140 do not. All 323 annotated references unavailable in the pool belong to source documents absent from it. The pool also contains 412 previously used development contexts as background material; those contexts were not fresh evaluation cases.

The corrected actual-evidence scale sensitivity, preserving the same sizes, initial evidence and rules, selected the correct missing support title in **4, 7 and 10** cases for 500, 1,000 and 2,000 contexts respectively. The prior 1, 1 and 1 results remain in the older scale files and are the defective blank-text result. This scale diagnostic was not expanded or tuned.

The reserved-title normalization correction is separate from the evidence-text correction. The original pool retained nine reserved normalized title keys and 35 passages because the exclusion and corpus identity keys differed. All nine titles and 35 passages are removed from the corrected corpus; no reserved outcomes were read, and no reserved passage appeared in original acquired initial evidence. Their presence could still change document frequencies and rankings. The corrected evidence-text result on the original corpus is therefore reported separately from a fresh offline rescore against the reserved-title-clean corpus. The clean-corpus sensitivity retains the corrected entity finding; its changed passage identities and exact scores are reported in its own output.

The saved reserved-title-clean score file retains its original embedded schema label for byte-level history. A separately versioned metadata sidecar (`fresh-retrieval-scores-evidence-text-reserved-title-correction-metadata-v2.json`) supplies the unambiguous canonical artifact ID and binds it to the unchanged score file SHA-256; no score or raw record was rewritten.

## Protocol and timing limitations

The configuration protocol and population were committed before scoring, but the executable entity method was not included in that commit and its source changed shortly afterward. Source titles were indexed twice in BM25: once inside formatted passage text and once in the metadata field. The `newly_complete` definition also changed after v1; the v4 definition—complete after retrieval and incomplete initially—is the appropriate corrected definition. Therefore the entire implementation was not prospectively frozen. Future confirmation must commit executable method code and configuration together before scoring.

The original procedure made 200 untimed initial searches and 800 timed additional searches. Ordinary continuation and no-entity fallback each repeated the original-question search; no ranking cache was used. The earlier index-construction time is withdrawn because no measurement artifact was saved. Reported query timings are from the corrected run's saved per-search timings.

The corrected principal rule meets all four numerical progression thresholds: +10 support passages, +8 newly complete cases, positive mean paired recall, and nine gaining bridge questions. This does **not** convert the original run into prospective confirmation or change the gate after the fact. It indicates a promising corrected result that needs independent fresh confirmation. There is no live progressive retrieval experiment, and there are no answer-quality findings from UA-007C.
