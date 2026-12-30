# UA-009C-B — Frozen initial-only counterfactual diagnostic

## Purpose and scope

This bounded exploratory diagnostic supplies the missing initial-eight-only reader outcomes for 200 questions from the already examined UA-009B bridge population. It joins those new outcomes to the saved ordinary and entity-conditioned 8+3 outcomes. It compares fixed actions; it does not prospectively validate a deployable stopping policy. The UA-009B results and its primary endpoint are not changed.

## Frozen population and evidence

The population is the first 200 bridge question IDs under ascending `SHA-256(salt + NUL + question_id)`, with question ID as a tie-break. The salt is `ua009c-b-initial-eight-only-question-id-order-v1`. Selection reads question IDs, bridge type and source-document group only. No answers, support labels, correctness results, retrieval outcomes or entity-selection results enter selection. The selected groups and each question's saved initial-evidence identity are recorded in `experiments/configs/ua009c_b_population_v1.json`.

For every selected question, the runner loads the initial eight passages from the saved UA-009B ordinary and entity-conditioned raw assignments and verifies that identities, order, content, source titles and E1–E8 aliases match. It applies the existing evidence-context limits (`max_records=24`, `max_bytes=12000`) to those saved records and calls the existing `Investigator.generate_answer` method with the frozen UA-006A direct-answer prompt. It performs zero retrieval calls and does not load reference answers or support labels into reader input.

## Reader and persistence

The required reader is local Qwen3 8B Q4_K_M, digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`, through Ollama 0.40.11. Temperature is 0, seed 17, thinking disabled, context 8192, and maximum output 384. The runner checks installed metadata before inference.

The maximum is one reader invocation for each of the 200 selected questions. Assignments are atomically persisted. A saved completed assignment is never repeated. A durable start marker without a result becomes an explicit `interrupted_unknown_provider_completion` failure record on resume and is not retried. Unavailable, rejected, provider-failed and interrupted outcomes remain in all-assignment analyses and receive zero answer score. The new records are stored under `evaluations/local_llm_runs/ua009c/initial-only-counterfactual-v1/`; UA-009B files are read-only inputs.

## Frozen analysis

The primary diagnostic contrast is mean all-assignment UA-002 scoring v2 token F1, `entity_conditioned - initial_only`. Secondary contrasts are `ordinary - initial_only` and ordinary versus entity-conditioned on the selected subset. All 200 selected questions remain in each comparison. A question's ordinary and entity-conditioned scores are reused from the saved UA-009B v1 scores. No expanded-action score is recomputed for a new primary endpoint.

Intervals use 10,000 connected-source-document-group bootstrap resamples, seed 900010, sampling group IDs with replacement and retaining paired question records for each sampled group. The connected group count is frozen in the population manifest. Score failures, unavailable candidates and rejected candidates receive zero. The grouped interval is exploratory because both selected questions and expanded outcomes were examined before this diagnostic.

Resource results distinguish directly measured initial-only reader replay over saved evidence from historical full-investigation elapsed time. Replay does not measure a fresh initial retrieval. Any reconstructed full initial-only cost will state its assumptions. Hindsight action choice is reported only as a non-deployable descriptive upper bound.

## Freeze and commands

The executable hashes, reader config, population, historical source identities, analysis configuration and invocation limit are recorded in `experiments/configs/ua009c_b_freeze_manifest_v1.json`; its file hash is in the adjacent `.sha256` file. The runner validates these identities before execution.

Validation-only, with model metadata checks and no inference:

```bash
uv run python scripts/run_ua009c_b_initial_only.py --validate-only
```

Execute the frozen diagnostic once:

```bash
uv run python scripts/run_ua009c_b_initial_only.py --execute
```

Resume only after interruption:

```bash
uv run python scripts/run_ua009c_b_initial_only.py --resume
```

Score completed saved records without inference:

```bash
uv run python scripts/score_ua009c_b_initial_only.py
```

Do not rerun completed calls, selectively retry candidates, change the population, alter scoring or initiate retrieval. A material implementation defect stops the run; preserve records and report the affected scope.
