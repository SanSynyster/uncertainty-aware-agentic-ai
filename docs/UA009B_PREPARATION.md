# UA-009B — prospective matched end-to-end evaluation preparation

## Status

Preparation and executable protocol freeze are complete. No UA-009B retrieval outcome was scored and no live inference was run. Execution is intentionally deferred until explicitly requested. This is a pooled supplied-context HotpotQA benchmark, not unrestricted open-domain retrieval. UA-008A human semantic assessment remains separate and pending.

## Exposure and population

The pinned HotpotQA distractor validation/development revision is `1908d6afbbead072334abe2965f91bd2709910ab` (dataset SHA-256 `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`). The historical inventory contains 1,850 previously executed IDs plus UA-007D's 400 selected evaluation IDs, for 2,250 executed IDs and 21,986 normalized source-title identities. UA-007D's 7,405-row eligibility ledger is not treated as executed exposure: 400 selected rows are included and 7,005 unselected rows are not. The reserved calibration/internal-test inventory is 102 IDs and 991 normalized titles; no reserved outcome was opened for this preparation.

After the established historical ID and normalized-title exclusions, 3,104 bridge and 79 comparison questions remain eligible. Hash selection with salt `ua009b-fresh-matched-end-to-end-400-60-v1` freezes 400 bridge and 60 comparison questions, grouped into 453 connected source-document groups (396 containing bridge questions, 58 containing comparison questions; one group spans both types). Selected IDs and group membership are in `experiments/configs/ua009b_population_manifest_v1.json`. Historical evaluation overlap is zero under the recorded ID/title rule. Separately, 1,629 eligible bridge and 42 eligible comparison contexts supplied background passages to the UA-007D corpus. Background inclusion is not prior answer evaluation; the frozen analysis will report this as a descriptive subgroup.

## Shared corpus and support integrity

The local ignored corpus uses all 460 evaluation contexts plus 3,540 hash-selected background contexts (salt `ua009b-background-contexts-3540-v1`), for exactly 4,000 complete supplied contexts. Background selection is label-independent and excludes selected evaluation IDs, reserved IDs, contexts containing reserved title keys, and contexts with missing/blank/tokenless titles. The pinned dataset itself includes previously used development contexts as permissible background; that exposure is recorded separately. No passage was selected using supporting-fact labels.

Corpus accounting: 165,340 raw sentence entries; 229 tokenless entries omitted (211 unique); 165,111 tokenizable entries; 11,659 true duplicate entries; 153,452 retained canonical passages. There are 37,588 exact source titles, 37,585 normalized title keys, and three normalized collisions. Source titles are indexed only through the intended `text` and separately weighted `source_title` fields, so the title occurs in both representations as in UA-009A/UA-007D. BM25 remains `k1=1.5`, `b=0.75`. Exact-title-first support mapping resolved all 1,110 annotated support references across the 460 selected questions; unresolved references: zero. Tokenless support references cause preparation to stop rather than changing the corpus policy. Corpus SHA-256: `b17c938b5c96e253da85d20ba390b2843716348f1666dd17a13e1bfa965c7df3` (114,210,248 bytes). Full identities and construction statistics are in `experiments/configs/ua009b_corpus_manifest_v1.json`.

## Matched arms and reader

Both arms use the same shared Investigator, ExecutionController, cached immutable BM25 index, initial eight ranked passages, evidence-context limits, canonical identity mapping, reader, answer validation, failure handling, resource accounting, and scorer. The only intended difference is the follow-up query policy:

- `ordinary`: the original-question BM25 ranking, selecting up to the next three unique passages.
- `entity_conditioned`: the evaluated simple first eligible undiscovered-title selector, querying with original question plus selected visible title; it falls back to ordinary continuation when no eligible unambiguous entity is found.

Each assignment has at most one direct-reader call. No requirement decomposition, coverage assessment, critic or verifier is enabled. Paired initial passage identities and order are checked during acquisition and again by the scorer.

The installed reader metadata was inspected without inference: Qwen3 8B, 8.2B parameters, Q4_K_M, 5,225,388,164 bytes, digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`, Ollama `0.40.11`. Existing UA-006A direct-answer prompt/schema are retained. Settings: temperature 0, seed 17, thinking disabled, context 8192, output maximum 384, timeout 120 seconds, `keep_alive=0`. Prompt/schema hashes, model information, Apple M1/16 GB hardware record and 24-record/12,000-byte evidence-context limits are in `ua009b_reader_config_v1.json`. No inference was used to verify these settings.

## Schedule, endpoint and analysis

The frozen schedule has 920 adjacent paired assignments. SHA-256 ordering within type gives 200 bridge pairs ordinary-first and 200 entity-first, plus 30 comparison pairs in each order. Order salt: `ua009b-counterbalanced-paired-order-v1`. No answer or support label was used in assignment ordering.

Primary endpoint: paired difference `entity_conditioned - ordinary` in all-assignment token F1 for the 400 bridge questions. Existing UA-002 normalization and scorer are used. Unavailable, rejected, interrupted and failed answers receive zero and remain in the denominator. Exact match, answer coverage/failure types, initial/acquired/visible support recall and completeness, citations, paired gains/losses and costs are secondary. Citation validity/visibility and annotated-support citation overlap are mechanical measures, not semantic grounding judgments.

Paired intervals resample connected source-document groups with replacement, preserving every paired question in each sampled group and computing a row-weighted mean. There are 10,000 resamples using seed `900009` and the frozen `numpy.random.default_rng` implementation. Bridge results are primary; comparison results are reported separately and primarily descriptively. Prespecified descriptive subgroups are initial support completeness, prior UA-007D background inclusion, entity selection versus fallback, and support gain versus no gain. Post-retrieval subgroups are potentially selection-dependent and not causal effects. The sample size is practical, not power-calculated. An interval wholly above zero is evidence of positive lexical improvement; one including zero leaves improvement unestablished; one wholly below zero is evidence of worse lexical performance. `+0.03` token F1 is a practical reference only, not a formal minimum meaningful effect. Token F1 does not establish semantic correctness.

## Freeze and safe execution

Protocol SHA-256 is recorded in `experiments/configs/ua009b_protocol_v1.json`; executable/configuration hashes and the corpus, population, reader and schedule identities are in `ua009b_freeze_manifest_v1.json` and its `.sha256` sidecar. The runner checks frozen identities before execution. An atomic start marker is persisted before an assignment; completed assignment files are immutable. A start marker without a completed result becomes an explicit `interrupted_unknown_provider_completion` failure on resume and is not retried. Rejected/unavailable answers are not selectively retried. Scoring writes to a new destination and is separate from acquisition.

After the freeze commit is available locally, the future commands are:

```bash
uv run python scripts/run_ua009b_matched_evaluation.py --validate-only
uv run python scripts/run_ua009b_matched_evaluation.py --execute
# After an interruption, preserve existing files and continue with:
uv run python scripts/run_ua009b_matched_evaluation.py --execute --resume
# After acquisition is complete, derive scores separately:
uv run python scripts/score_ua009b_matched_evaluation.py --score
```

`--validate-only` verifies the model metadata and frozen files without inference. It does not imply that the experiment has run. The scoring command requires all 920 assignment records and refuses to overwrite an existing derived-output directory.

## Runtime planning

One production index build measured 13.90 seconds and 1.22 GB traced Python allocation peak. Index reuse was verified across the ordinary/entity policy check; the runner constructs one Investigator/index for all assignments. These are preparation measurements, without a model resident. On the 16 GB M1, inference and index memory coexistence was not tested here. At the earlier estimated standalone 8B latency of about 7.2 seconds per assignment, 920 reader calls imply roughly 1 hour 50 minutes of provider latency before retrieval, pauses and system variation; this is a planning estimate, not a measured UA-009B runtime. Reserve a few hundred MB for raw responses and derived outputs, in addition to the 114 MB corpus. No cloud provider or new model download is involved.
