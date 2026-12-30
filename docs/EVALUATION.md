# UA-002 evaluation workflow and corrected pilot

`uaai evaluate` runs each evaluation case through the UA-001 `Investigator`. Reference answers, required facts and support annotations remain in the scorer; the investigator receives only the question and that case's corpus. Assignments are written to JSONL with experiment manifests and summaries in JSON. Raw HotpotQA and generated runs remain local under ignored `evaluations/`.

## Datasets and strategy identities

The original 48-case fictional development dataset is `benchmarks/datasets/ua002_synthetic_v1.json`, version `1.1.0`, SHA-256 `2a6601a5fb3cba81e8f10c6b991c7d6450d403e9e878ec607992d8bf3867ede3`. It was used for both completed synthetic pilots and remains unchanged. Its limited retrieval opportunity matters: 26/48 cases have three or fewer records, and top-five retrieval contained all annotated support in 46/48 cases. The later pilot selected 12 cases from this original version; 15/24 model-directed assignments had complete initial annotated support under the original convention, including four unanswerable cases. Nine had incomplete support; one unblinded reviewer judged three of those answers correct, leaving about six plausible missed-investigation opportunities. Incomplete labels do not establish that another retrieval would improve an answer.

The corrected authoring version is `benchmarks/datasets/ua002_synthetic_v1_2.json`, version `1.2.0`, SHA-256 `6fecb7d592467888f3da205a4790449b96968f20028deb024ed77f64403abb04`. It fixes eight reference answers with unnecessary filler, irrelevant required facts in `syn-38`–`syn-42`, four purported conflicts that were not conflicts, an overlarge support set for `syn-14`, and conspicuous distractor wording. It is not independently validated and was not used to rerun the pilot.

HotpotQA is the official `distractor/validation-00000-of-00001.parquet` at revision `1908d6afbbead072334abe2965f91bd2709910ab`, pinned by the adapter hash, under CC BY-SA 4.0; cite Yang et al. (2018), *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*. Retrieval occurs only over each case's supplied distractor paragraphs, split into sentence records. It is not open-domain retrieval. Supporting-fact labels are incomplete references, not a complete definition of semantic sufficiency. The pilot selected six bridge and six comparison cases by deterministic hash ordering (selection `UA-002-HOTPOT-FINAL-001`); these are development-exposed cases, not held-out validation.

The four pilot configurations shared the investigator and BM25 evidence path: `fixed_small` retrieved 3 once; `fixed_large` retrieved 10 once; `model_directed_iterative` started at 5 and allowed up to two follow-ups; `forced_follow_up` started at 5 and ran one deterministic follow-up when the model did not ask for one. The historic forced rule (`question-evidence-terms-v1`) included adapter-generated words such as “Source” and “Sentence”; it produced the pilot results below. New experiments use `forced_follow_up_v2` and `question-evidence-content-terms-v2`, which strip adapter prefixes and titles before extracting evidence terms. The v2 rule does not retroactively describe or alter the pilot. Follow-up also changes retrieval and reasoning schedules, so the strategy comparison is not perfectly controlled.

## Scoring definitions

Scoring version `ua002-scoring-v2` is applied offline to the preserved pilot executions. Exact match (EM) and token F1 are lexical reference-answer metrics, not semantic correctness. Normalisation casefolds, removes punctuation and articles, preserves explicit negation, and preserves numeric sign, decimal, percentage and unit distinctions (`5%` is distinct from `5` and equivalent to `5 percent`). This changes prior normalization behaviour; historical values remain in each rescored row's `legacy_scores` under scoring v1.

- **Answered-case EM**: exact lexical matches / answered cases with an applicable reference answer. Abstentions and invalid outputs are outside this denominator.
- **Labeled-assignment EM**: exact lexical matches / all assigned cases with an applicable reference answer. A nonanswer is a miss. Cases with no applicable reference (including unanswerable cases) are excluded rather than assigned fabricated labels.
- **EM answer yield**: successful exact lexical matches / all assigned investigations. This is yield, not overall decision accuracy.
- **Answer coverage**: ACT answers / all assigned investigations. Token F1 is averaged only over answered cases with applicable references; its denominator is shown.
- **Required-fact lexical phrase coverage** is only a lexical diagnostic. It is unavailable when no required facts were annotated and is not fact correctness or semantic completeness. The pilot's earlier fact-completeness conclusions are withdrawn.
- **Positive support recall** is computed only where positive annotated support applies. Its denominator excludes cases with no applicable positive support. Status distinguishes unavailable annotations, no applicable positive support, empty requirements, not retrieved, partial and complete annotated support. Empty support is not treated as proof of sufficiency. Acquired and model-visible support are separate; annotated overlap does not prove entailment.
- Citation presence, identifier validity, visibility, annotated-reference alignment and semantic assessment are separate. Semantic support remains `not_assessed`.
- Model-selected ACT/DEFER, model-requested follow-up, rejected follow-up, application DEFER, retained candidate, invalid output, provider failure and budget rejection are distinguished. A model DEFER is not automatically an appropriate abstention.

Paired differences align on case IDs and use 5,000 case-level bootstrap resamples (seed `20261225`). Metric-specific `n` is the number of paired cases with that metric. A `[0, 0]` interval means observed paired values were identical; it is not evidence of population equivalence.

## Reproduction and offline rescoring

```sh
uv run uaai evaluate --help
uv run uaai evaluate --config experiments/configs/ua002_synthetic_pilot.json
uv run uaai evaluate --config experiments/configs/ua002_hotpotqa_pilot.json
uv run uaai evaluate --config experiments/configs/ua002_synthetic_pilot.json --resume
uv run uaai rescore --config experiments/configs/ua002_synthetic_pilot.json \
  --source-dir evaluations/local_llm_runs/ua002/synthetic_qwen3_4b_revised
uv run uaai rescore --config experiments/configs/ua002_hotpotqa_pilot.json \
  --source-dir evaluations/local_llm_runs/ua002/hotpotqa_qwen3_4b_corrected
```

Offline rescoring writes a versioned score view and provenance manifest without changing the raw assignment ledger or calling a model. Resume checks dataset/case contents, labels, strategy, prompts, generation and execution configuration. Truncated final JSONL bytes are quarantined before the incomplete assignment is rerun; malformed middle records stop recovery.

## Corrected primary pilot

The primary pilot consists of 48 completed assignments per dataset (12 cases × four strategies), all on the locally installed `qwen3:4b` through Ollama. The observed digest was `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`; runtime `0.40.11`, GGUF Q4_K_M. Temperature was configured to 0, context to 8,192 and output limit to 384; seed was unavailable. Fixed prompts were `investigator-fixed-v1` (SHA-256 `969d7d4a2109d1d2bae792bf14e1a2e192f61a5a630581509e3471d415d2fba2`), iterative prompts `investigator-iterative-v1` (`d6fad816dd5aa32a93af92d092210a6641dc8f180ed527c8038ea9a2e546f382`). Each investigation had ceilings of 12,000 reported tokens, 180 seconds and 20 operations; actual resources differed.

| Dataset / strategy | Answered EM | Labeled-assignment EM | EM yield / all 12 | Coverage / all 12 | Positive support recall, initial → final | Complete annotated support / applicable cases | Model DEFER | Mean calls / retrievals | Mean tokens | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic fixed-small | 4/7 | 4/8 | 4/12 | 9/12 | .958 → .958 (n=8) | 7/8 | 3 | 1 / 1 | 599 | 8.8 |
| Synthetic fixed-large | 3/7 | 3/8 | 3/12 | 9/12 | 1.000 → 1.000 (n=8) | 8/8 | 3 | 1 / 1 | 855 | 9.9 |
| Synthetic model-directed | 1/5 | 1/8 | 1/12 | 7/12 | .958 → .958 (n=8) | 7/8 | 5 | 1 / 1 | 732 | 9.5 |
| Synthetic forced-follow-up | 1/5 | 1/8 | 1/12 | 7/12 | .958 → .958 (n=8) | 7/8 | 5 | 2 / 2 | 1,503 | 19.2 |
| HotpotQA fixed-small | 2/10 | 2/12 | 2/12 | 10/12 | .611 → .611 (n=12) | 2/12 | 1 | 1 / 1 | 877 | 15.5 |
| HotpotQA fixed-large | 1/10 | 1/12 | 1/12 | 10/12 | .944 → .944 (n=12) | 10/12 | 1 | 1 / 1 | 2,092 | 21.1 |
| HotpotQA model-directed | 2/10 | 2/12 | 2/12 | 10/12 | .722 → .722 (n=12) | 4/12 | 1 | 1 / 1 | 1,239 | 17.8 |
| HotpotQA forced-follow-up | 2/10 | 2/12 | 2/12 | 10/12 | .722 → .764 (n=12) | 5/12 | 1 | 1.92 / 1.92 | 2,490 | 26.0 |

Across the 24 model-directed assignments, the model requested no follow-up. The nested Ollama response correction identifies 20 model-selected DEFERs across all 96 assignments (16 synthetic, four HotpotQA); these are model decisions, not application-imposed deferrals. There were no application-imposed deferrals in the synthetic sample and one in each Hotpot strategy. Hotpot also had one invalid output per strategy; there were no provider failures. On the synthetic set, four cases have no applicable positive support, so revised positive-support recall has denominator eight rather than the former convention's 12. On HotpotQA all 12 have positive support labels. Compared with the old Hotpot convention, the fixed-small and model-directed support means remain .611 and .722; forced follow-up is .764. Fixed-large is .944. Token F1 uses answered labeled cases only (synthetic denominators 7, 7, 5, 5; HotpotQA 10 each). EM's wording sensitivity is visible in the gap between lexical matches and the one-reviewer judgments below.

Before correction, synthetic answered-case EM was reported as 4/9, 3/9, 1/7 and 1/7; the corrected denominator excludes answers on unanswerable cases, yielding 4/7, 3/7, 1/5 and 1/5, with numerators unchanged. HotpotQA remains 2/10, 1/10, 2/10 and 2/10. The corrected all-assignment EM yields are 4/12, 3/12, 1/12, 1/12 synthetic and 2/12, 1/12, 2/12, 2/12 HotpotQA. These are lexical yield scores, not overall decision accuracy.

An independent reviewer gave indicative, unblinded judgments: on eight answerable synthetic cases per strategy, fixed-small 7/8, fixed-large 7/8, model-directed 5/8 and forced 5/8; on twelve HotpotQA cases per strategy, 6/12, 3/12, 6/12 and 6/12 respectively. These are observations from one reviewer, not validated labels. The reviewer judged the `syn-06` answer correct; it must not be described as an established reasoning failure. In this sample fixed-large retrieved more annotated Hotpot support than fixed-small while yielding fewer EM matches and fewer reviewer-judged correct answers. This is a small descriptive result, not evidence of general fixed-large inferiority or context distraction.

### Direct model-directed versus forced-follow-up pairing

Both strategies start at retrieval size five. Differences below are model-directed minus forced-follow-up, paired by case; schedules still differ. On synthetic cases, EM yield and coverage were 0 (95% CI `[0,0]`, `n=12` each), answered EM was 0 (`n=5`), positive-support initial/final recall and gain were 0 (`n=8`), model calls and retrieval attempts were −1 (`[-1,-1]` each), known tokens were −771 (`[-940,-605]`), and latency was −9.68 seconds (`[-10.65,-8.74]`). On HotpotQA, EM yield and coverage were 0 (`[0,0]`, `n=12` each), answered EM was 0 (`n=10`), initial support difference was 0 (`[0,0]`, `n=12`), final support and incremental gain were −.042 (`[-.125,0]`, `n=12`), model calls and retrieval attempts were −.917 (`[-1,-.75]` each), known tokens were −1,251 (`[-1,420,-997]`), and latency was −8.17 seconds (`[-10.24,-5.23]`). For exact and coverage metrics, `[0,0]` means the observed paired outcomes were identical, not population equivalence. Forced follow-up acquired additional annotated support in one HotpotQA case; the final answer did not improve. The deterministic v1 query rule was weak and often retrieved duplicates; this result says nothing general about stronger follow-up query methods.

### Interpretation, provenance and limitations

No model-directed follow-up was observed, including on cases with incomplete initial support. Forced follow-up added annotated support in one HotpotQA case without improving that answer. Incomplete annotated support is not proof that another retrieval would help. The reviewer judged about six of the nine synthetic model-directed incomplete-support cases as plausible missed opportunities, but that assessment is not causal evidence. Semantic correctness, semantic sufficiency and appropriate abstention remain incompletely assessed.

The earlier completed 48-assignment synthetic run `synthetic_qwen3_4b_corrected` is preserved. It was replaced after the synthetic selection and dataset annotations were revised; it is not part of the primary pilot. Both final pilot `assignments.jsonl` ledgers have observed modification time `2026-12-25 14:41:46 UTC`. The recorded post-run rewrite added derived accounting and outcome classifications from stored traces after inference and recomputed summaries; no model outputs were regenerated. Whether any other rewriting occurred cannot be established from available artifacts. The corrected v2 score views are offline and preserve source ledgers by SHA-256. No inference was performed for this correction.

The corrected authored dataset still has limited retrieval opportunity and is not independently validated. HotpotQA is a small, development-exposed distractor-context sample. Exact match is lexical, reviewer judgments are single-rater and unblinded, supporting facts can be incomplete, and prompt/schedule differences remain. The pilot does not establish semantic correctness, calibrated uncertainty, causal mechanisms, a general strategy advantage, or a general inability of language models to request evidence.
