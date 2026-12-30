# UA-007B — pooled development-corpus retrieval gate

## Frozen offline diagnostic

UA-007B pooled the supplied HotpotQA distractor passages from the 138-question UA-003A development population into one BM25 search corpus. The corpus is constructed once from eligible development rows, rather than limiting each query to its own supplied passages. No calibration or internal-test question rows were included. Gold support annotations were used only after retrieval to score passage recovery; they were not indexed, queried, or used for ranking. The saved UA-003E requirements had been generated from each question alone. For the retrieval comparison, only the first nonempty saved requirement was searched; historical coverage statuses were not used because they referred to a different evidence context.

The source artifact is the pinned HotpotQA distractor validation/development parquet at revision `1908d6afbbead072334abe2965f91bd2709910ab`, covered by CC BY-SA 4.0. This is a pooled development-corpus benchmark, not full open-domain Wikipedia retrieval. The historical protocol and progression criterion are described here; its machine-readable config is omitted because it contains benchmark-derived material. No model inference was performed.

## Corpus and retrieval headroom

| Measure | Result |
|---|---:|
| Source question contexts | 138 |
| Raw sentence passages | 5,573 |
| Unique pooled passages | 5,495 |
| Deduplicated passages | 78 (1.40%) |
| Unique source-document titles | 1,339 |
| Serialized index payload | 3,449,143 bytes |
| Construction time | 0.44 s |
| Annotated support fully present in pool | 138/138 questions |
| Annotated support references mapped | 343/343 |

At k=8, 78 questions were incomplete: 56 lacked one annotated support passage, 19 lacked two, and three lacked more than two (two lacked three; one lacked four).

All annotation-referenced passages were present in the pooled index. The remaining headroom below is therefore a BM25 ranking result, not corpus absence.

| BM25 depth | Mean annotated-support recall | Complete-support questions | Questions with at least one available support passage still below k |
|---:|---:|---:|---:|
| 5 | .651 | 47/138 | 91 |
| 8 | .712 | 60/138 | 78 |
| 11 | .783 | 73/138 | 65 |
| 20 | .862 | 96/138 | 42 |
| 50 | .931 | 115/138 | 23 |

“Complete support” means all annotated reference passages were retrieved. It does not establish semantic sufficiency. The pooled development corpus provides substantial deeper-retrieval headroom beyond both eight and eleven passages.

## Equal-budget query comparison

Each method began with the pooled corpus’s ordinary question-based top eight, then received up to three unique additional passages. Search candidates were limited to the first 100 ranked passages for every method; already acquired passages were excluded. All five methods realized exactly 414 additional passages (3 × 138) and had no empty retrieval. Query-conditioned variants used one previously saved requirement per question; they did not use its historical coverage status. Methods are paired on the same questions.

| Method | Additional support passages recovered | Questions with any support gain | Newly complete questions | Final mean support recall | Added passages outside fixed top eleven |
|---|---:|---:|---:|---:|---:|
| Ordinary question continuation to eleven | 26 | 25 | 13 | .783 | 0 |
| Question + saved requirement | 22 | 21 | 11 | .774 | 189 |
| Question + requirement repeated three times | 21 | 20 | 10 | .772 | 231 |
| Requirement only | 18 | 17 | 9 | .763 | 263 |

Relative to ordinary continuation to eleven, question-plus-requirement recovered four fewer annotated support passages total, or −0.029 additional support passages per question across 138 paired questions. Its mean normalized per-question support-recall difference was −0.0085 (each question's support count is its denominator). Seven questions had fewer recovered support passages under question-plus-requirement and four had more; the remainder tied. It produced two fewer newly complete questions. Repeating the requirement produced five fewer support passages and three fewer newly complete questions. Requirement-only produced eight fewer support passages and four fewer newly complete questions. Targeted variants often found passages outside fixed eleven, but those passages were less likely to contain the annotated support. New to a retrieval set is not the same as irrelevant; these are incomplete annotations.

## Progression decision

The criterion was frozen before scoring: (1) at least 20 questions must have annotated support available in the pool beyond fixed eight; (2) a targeted strategy at the same three-passage budget must exceed ordinary continuation to eleven by at least five annotated support passages; and (3) it must yield at least three more newly complete cases.

The first criterion passed: 78 questions had at least one annotated support passage ranked below eight. The strongest targeted variant by total support recovery was question plus saved requirement, selected by a label-blind query definition. It was **four support passages and two newly complete cases worse** than fixed eleven. The progression gate failed. UA-007B therefore stops before live inference: no progressive live strategy or additional model calls were run.

## Protocol timing and independent review diagnostics

The preserved run-directory protocol file has a recorded timestamp before the first result file. The repository protocol copy was created after the first results. The progression thresholds are identical in both files, but this timestamp history does not support a stronger claim that the repository copy prospectively froze the rule. The requirements themselves were question-only; one saved requirement per question was used. The statement elsewhere that nine of fifteen requirements added no corpus content word applies to UA-007A's smaller question-specific corpus, not this pooled-corpus benchmark.

The independent review performed a separate exploratory entity diagnostic after the original UA-007B results were available. On its diagnostic records, ordinary continuation recovered 26 support passages and newly completed 13 cases; an entity-guided rule recovered 42 passages and newly completed 25. For bridge questions the figures were 14 versus 29 passages and six versus 17 newly complete cases. The rule activated on 66 questions; 20 gained and six lost support relative to ordinary continuation. A source-document expansion variant recovered 24 passages and newly completed 16, including ten comparison completions versus seven under ordinary continuation. These results are post-result exploratory analysis, not fresh confirmation, and do not change the failed original progression gate.

In a larger-title-list sensitivity, correct bridge-document selection fell from 26/35 to 11/35. Capitalized-phrase extraction without a title list recovered 27 support passages versus 26 under ordinary continuation. These diagnostics motivate UA-007C but do not establish that an entity rule generalizes to a larger shared corpus or fresh questions.

This negative result does not mean requirement-guided retrieval can never help. It shows that these saved requirements and these simple query variants did not beat ordinary BM25 continuation under this fixed budget. Requirements were generated earlier and may omit useful hops; an extra passage can also be useful without matching an annotated supporting fact. The next focused investigation should address observable bridge-hop and query formulation failures or inspect semantic answer/verdict errors, rather than launch a live progressive pilot on this evidence.

## Reproduction and local artifacts

Rebuild the corpus and regenerate all headroom and query assignments without inference:

```sh
uv run python scripts/run_ua007b_corpus_diagnostics.py
```

The deterministic corpus, historical identity map, per-question headroom and per-method assignments, and summary are preserved in the ignored local directory `evaluations/local_llm_runs/ua007b/shared-corpus-v1/`. Historical raw UA-007A assignments remain unchanged; its corrected derived scores are in `evaluations/local_llm_runs/ua007a/engineering-pilot-v1/derived-v2/`.

The UA-006B `--review-only` path now regenerates from corrected v3 score records, so literal-null candidates stay unavailable. Score-only and review-only use the same v3 scoring identity. Review regeneration refuses to replace any packet with populated human-rating fields; a separate `--review-output-dir` can create a new blank packet. The current packet remains unannotated.
