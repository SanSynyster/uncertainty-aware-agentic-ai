# UA-004A — Requirement-guided evidence acquisition

## Design

This offline pilot uses the 138 UA-003A development questions and the saved UA-003E five-passage evidence snapshots. The 76 eligible questions were selected using only valid model-generated requirement coverage: at least one requirement was marked unsupported or partially supported. The 58 valid assessments with no such requirement and four invalid coverage records were ineligible. After eligibility was fixed, the reference labels showed 15 initially complete and 61 initially incomplete annotated-support sets. This retrospective split was not used for routing.

Four label-blind retrieval policies start from exactly the same five passages:

- **No additional retrieval** retains the initial evidence.
- **Larger fixed** continues BM25 ranking with the original question.
- **Generic follow-up** uses the deterministic UA-002 v2 question-plus-evidence-content expansion rule, with adapter prefixes removed.
- **Requirement-guided** queries the text of requirements marked unsupported or partially supported. For a budget of *b*, it makes at most *b* retrieval attempts, considers at most the first *b* eligible requirements in stable generated order, and round-robins their ranked candidate lists.

The additional passage budgets are 1, 3 and 5. Each fixed or generic condition uses at most one retrieval attempt per case; requirement-guided uses no more attempts than the passage budget. Duplicate initial passages count as inspected candidates but are not acquired again. All ranking is restricted to each question's supplied HotpotQA distractor corpus. No reference answer or support label enters a query. Newly acquired passages were **not** sent to a model; there was no answer generation and no answer-improvement outcome.

## Results

The mean initial positive annotated-support recall on the eligible subset was 0.575. Mean final acquired recall was:

| Additional passage budget | No additional | Larger fixed | Generic follow-up | Requirement-guided |
| --- | ---: | ---: | ---: | ---: |
| 1 | .575 | .646 | .646 | .633 |
| 3 | .575 | .731 | .712 | .712 |
| 5 | .575 | .767 | .747 | .764 |

At the primary three-passage budget, requirement-guided minus larger-fixed mean recall was −.019 (76 paired questions; source-document-group bootstrap 95% interval [−.073, +.036]). At budgets one and five the differences were −.013 [−.056, +.031] and −.003 [−.058, +.052]. All 5,000 bootstrap resamples were valid. The eligible subset contained 76 document-overlap groups, so the effective group count equalled the paired case count. These intervals describe this development sample and are not equivalence tests.

At budget three, both requirement-guided and larger-fixed retrieval added three unique passages per case on average, with positive support gain in 25 cases each. Requirement-guided made 124 calls across 76 cases; larger-fixed made 76. At budget five, both added 4.97 unique passages per case on average. Requirement-guided had positive support gain in 32 cases versus 31 for larger-fixed, and completed annotated support in 21 versus 22 cases. The requirement-guided attempt count was 128 versus 76. BM25 calls were local and fast in this in-memory corpus, but additional attempts still represent extra retrieval work. Duplicate candidates and shortfalls are recorded per assignment.

Bridge cases (n=49) had .710 versus .718 mean final recall for requirement-guided versus larger-fixed at budget three. Comparison cases (n=27) had .715 versus .755. In the initial-support-incomplete subset (n=61), means were .641 versus .665; both methods remained at 1.0 in the 15 initially complete cases. These retrospective strata do not establish a routing rule.

One illustrative gain was bridge case `hotpot-41`: requirement queries about the photographer and architect recovered one annotated support passage that the original-question fixed extension did not. Conversely, in `hotpot-11`, both methods recovered annotated support, with the larger-fixed extension recovering one additional support passage at budget three. In `hotpot-13`, the model marked the single generated requirement supported while the retrieved evidence still lacked complete annotated reference support. This is an observable annotation mismatch, not proof that the model judgment was semantically wrong.

## Interpretation and limits

Requirement-guided retrieval did not outperform larger fixed retrieval on mean annotated support recall in this sample; the three-passage point estimates were equal to generic follow-up and slightly below larger fixed. At five passages, requirement-guided nearly matched larger fixed. The estimates remain uncertain, and annotated support is not semantic sufficiency. Requirement text can collapse hops, miss a useful query, or mark a requirement supported when another annotated support sentence is absent. Larger fixed retrieval also consumes duplicate candidates and can fail to fill its requested budget. No new answers were generated, so this pilot cannot establish whether retrieved support changes answer correctness.

The result supports continuing with retrieval-value measurement, not deploying a policy. A later action-benefit model can use the initial retrieval features, requirement coverage, chosen retrieval action, unique evidence gained, support gain and retrieval cost. Prediction of complete annotated support must remain separate from prediction of positive retrieval gain or gain per unit cost.

Reproduce with `uv run python scripts/run_ua004a_retrieval.py`. Per-question queries, attempted/returned candidate counts, stable passage IDs, duplicate counts, support outcomes and latency are in the ignored `evaluations/local_llm_runs/ua004a/requirement-retrieval-v1/results-v2.json` artifact.

## Cost and accounting interpretation

The comparison matches the number of unique added passages, not every search operation. At budget three, fixed and requirement-guided acquired three new passages per eligible case (228 each across 76 cases), while requirement-guided made 124 retrieval attempts versus 76. The fixed continuation re-inspected the original five passages in its candidate ranking; its duplicate count therefore includes those initial passages and is not a count of wasted new passages. Search counts can differ even when realized unique-passage budgets match. At budgets one and five, requested budgets were likewise capped at the stated number of additional unique passages, with shortages retained rather than filled by unbounded retries.

Requirement generation and coverage-assessment costs are excluded from this retrieval-only comparison. The simplified structured acquisition that supplied the requirements used 276 provider responses and 100,023 reported tokens over 138 cases (about 10.6 seconds per case in aggregate provider latency). If those features must be acquired solely to route retrieval, that full overhead matters. In contrast, the local in-memory BM25 retrieval latency was about 0.3–0.4 ms per operation, too small to support meaningful end-to-end efficiency claims from this pilot. Newly acquired passages were never presented to a model; support outcomes here are acquired-set annotations, not model-visible evidence or answer improvement.
