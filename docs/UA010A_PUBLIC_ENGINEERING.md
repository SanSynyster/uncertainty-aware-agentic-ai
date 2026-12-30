# UA-010A — Public-facing engineering contract

## Implementation plan and supported components

UA-010A keeps one authoritative runtime path. `packages.agent_core.investigator.Investigator` owns the corpus snapshot and shared BM25 index. `ExecutionController` enforces operation and time limits. `BM25EvidenceTool` retrieves evidence; the direct reader in `answer_generation` produces a candidate; operational validation checks its structure and citation references. `EvidenceContext` and the entity retrieval adapter preserve runtime references, canonical passage IDs, source-document identity and citation aliases. `InvestigationResult` is the result and trace contract. The optional requirement-coverage path remains in the existing `investigate_adaptive` diagnostic.

This release-facing layer makes the three fixed direct-reader configurations easy to select and documents the existing contracts. Historical `fixed`, `iterative`, and `adaptive_requirement_guided` identifiers remain available. The historical default remains `iterative`. The entity selector and its fallback are unchanged.

## Installation

The package targets Python 3.12 or later and registers the `uaai` command. Core runtime dependencies are declared separately from development and historical research tools.

```sh
uv sync --locked
uv run uaai investigate --help
```

For repository development and tests:

```sh
uv sync --locked --group dev --group baseline --group audit
uv run pytest -q
```

The core command above does not install historical research or model-fitting dependencies. The supported structured coverage diagnostic itself uses the core runtime and does not require NumPy or scikit-learn. Offline requirement-support model analyses do require the existing `baseline` group; install it with `uv sync --locked --group baseline` (or use the full test command above). The optional diagnostic is never run by a fixed strategy.

Ollama is an external local service for the default provider. Install and start it separately, then make the selected model available locally. UA-010A does not download a model. The Python API also accepts an existing provider implementing the project provider contract.

## Corpus format

The supported input is UTF-8 JSON: either an array of records or one JSON record per line. Each record requires a unique, nonblank string `id` and a string `text`. Optional fields such as `source_title`, `canonical_passage_id`, and `source_document_id` carry provenance and identity metadata. On the integrated direct-reader path, only `text` and `source_title` contribute to BM25 indexing; other fields remain available for provenance, entity discovery and evaluation mapping.

The fictional corpora in `examples/` are functional demonstrations. They contain no benchmark data and are not research evaluations. `examples/public_investigation_corpus.json` combines the existing fictional Alder Works and Veyra records into one self-contained demonstration corpus. It supports direct-answer questions, a multi-hop question where route evidence names Nilo Venn, insufficient-evidence cases, citation inspection and ordinary fallback. The original demonstration files are preserved.

## Python API

```python
from pathlib import Path

from packages.agent_core import Investigator

investigator = Investigator(
    Path("examples/public_investigation_corpus.json"),
    model="qwen3:8b",
    max_context_records=24,
    max_context_bytes=12_000,
)
result = investigator.investigate(
    "Which building did the cartographer of the Veyra route found?",
    strategy="entity_conditioned",
    initial_passages=8,
    additional_passages=3,
    max_output_tokens=384,
)
print(result.decision, result.answer, result.reason_code)
print(result.to_dict())
```

The supported fixed direct-reader strategies are:

| Strategy | Behavior |
| --- | --- |
| `initial_only` | Retrieve the configured initial batch and read it once. |
| `ordinary_continuation` | Retrieve initial evidence, then continue the original-question BM25 ranking for up to three additional unique passages by default. |
| `entity_conditioned` | Retrieve initial evidence, select an eligible undiscovered title from the question and acquired evidence, and search with the existing question-plus-title query. If no eligible title is available, continue with the original question. |

The direct-reader public defaults are eight initial passages and up to three additional passages. `initial_only` rejects a nonzero `additional_passages` value. Retrieval and context limits are bounded and validated by the existing implementation. Historical strategy names and the historical `iterative` API default are retained; they use their existing reasoning prompts and call schedules.

`InvestigationResult` exposes the candidate and accepted answer, operational decision and reason, validated claims and citation checks, ordered trace, resource measurements, corpus/provider metadata, execution and generation configuration, prompt identity, and evidence records. Evidence records include runtime evidence identity, canonical passage identity, source-document identity, source reference, text, citation alias, acquisition round, and model-visible call information where collected. The `adaptive_details` object contains entity-selection and fallback details for the direct retrieval path.

For direct-reader results, `reader_visible_in_calls` is the public visibility field; `model_visible_in_calls` is retained as a compatibility alias and has the same values on that path. A context-truncated follow-up can acquire evidence that is not retained for the reader; acquired and reader-visible counts are reported separately. If the reader was not invoked, no evidence is marked reader-visible.

An accepted result means that the candidate passed the configured structural and citation checks. It does not mean the answer is semantically correct. Citation visibility and validity are observable checks; they do not establish grounding.

## CLI

Verified fictional demonstration presets (functional examples only; outputs are model-dependent):

| Purpose | Question | Suggested strategy |
| --- | --- | --- |
| Direct answer | `Who founded Ardent Observatory?` | `initial_only` |
| Multi-hop entity discovery | `Which building did the cartographer of the Veyra route found?` | `entity_conditioned` |
| Ordinary fallback | `What evidence concerns Ivo Renn on 14 March?` | `entity_conditioned` |
| Insufficient evidence | `What battery diagnostic was recorded for sensor W-3?` | `initial_only` |
| Citation inspection | `When was valve V-7 replaced?` | `initial_only` |

The deterministic entity selector can select an irrelevant title. In the combined fictional corpus, the valve citation-inspection question may lead it to select Nilo Venn; use `initial_only` for that preset. The conflicting leak report and inspection summary are retained as an example of conflicting evidence. No preset guarantees an answer or abstention.

Ordinary continuation:

```sh
uv run uaai investigate \
  "Which building did the cartographer of the Veyra route found?" \
  --corpus examples/entity_conditioned_investigation_corpus.json \
  --strategy ordinary_continuation --initial-passages 8 --additional-passages 3 --json
```

Entity-conditioned continuation:

```sh
uv run uaai investigate \
  "Which building did the cartographer of the Veyra route found?" \
  --corpus examples/entity_conditioned_investigation_corpus.json \
  --strategy entity_conditioned --entity-initial-retrieval-size 8 \
  --entity-follow-up-passages 3 --model qwen3:8b --json
```

Initial-only retrieval uses `--strategy initial_only`. Common options include `--corpus`, `--model`, `--endpoint`, `--initial-passages`, `--additional-passages`, `--max-context-records`, `--max-context-bytes`, `--max-output-tokens`, `--max-model-calls`, `--max-operations`, `--max-tokens`, `--max-seconds`, and `--json`. Run `uaai investigate --help` to see the complete option list. `uaai --help` retains historical research commands; `evaluate`, `rescore`, uncertainty acquisition and diagnostics are advanced research workflows.

Missing or malformed corpus files, invalid settings and unknown strategies return a command error. Provider connection failures and malformed model responses are returned as explicit investigation outcomes. A missing local model is reported by the provider when a request is attempted; model metadata verification is recorded when supported.

## Budgets and measurements

Retrieval sizes, context record/byte limits, provider output limits, operation limits and controller deadlines are configured through the Investigator and its existing `ResourceBudget`. Shared-operation and deadline checks can prevent work before a call. Prompt token limits use an estimate where provider token counts are not yet known. Provider-reported token usage is accounted after a response; an over-budget response may be rejected after the provider has already spent tokens. In-flight requests cannot be cancelled by the application. Unknown measurements are represented as unavailable rather than as measured zero. Cost is not reported unless a provider supplies a reliable cost measure.

## Optional structured evidence-coverage diagnostic

`Investigator.investigate_adaptive(...)` and the historical `adaptive_requirement_guided` CLI strategy expose the existing requirement and evidence-coverage workflow. It is opt-in and is not invoked by any fixed strategy. Coverage describes apparent support for generated information requirements. It is not a calibrated answer-correctness probability, semantic-sufficiency detector, expected retrieval-benefit estimate, or validated stopping policy. Its extra model calls have material cost; it remains disabled by default.

## Scientific claims suitable for public documentation

The principal prospective result is UA-009B. On 400 fresh HotpotQA bridge questions under the recorded historical evaluation and reserved-data exclusions, using pooled supplied contexts and one Qwen3 8B direct reader, ordinary continuation had all-assignment token F1 .48675209 and entity-conditioned continuation .53493842. The paired difference was +.04818633 (grouped 95% interval [.026057, .071934]); annotated-support recall improved by .080. The entity-conditioned arm used about 3.1% more elapsed time and no additional reader invocation. Comparison questions showed no lexical answer improvement. Freshness refers to recorded evaluation and reserved-data exclusions; some evaluation contexts had previously been background corpus material.

This result is specific to one dataset family, one reader configuration and pooled supplied-context retrieval. Token F1 is lexical answer agreement, not human semantic correctness; annotated-support completeness is not semantic sufficiency. The sample size was a practical choice, not a formal power calculation. UA-008A human semantic assessment remains pending.

UA-007D's original prospective-confirmation status is formally invalid because a post-freeze scoring correction was required; its independently verified corrected descriptive findings are not a replacement prospective result. UA-009C-B is an exploratory reused-population counterfactual diagnostic with post-freeze scorer corrections, not a fresh confirmation and not validation of an adaptive stopping policy. The project does not establish general multi-agent superiority, unrestricted open-domain retrieval, calibrated uncertainty, or financial-crime effectiveness.

## Historical reproduction

Frozen checks bind each historical experiment to its original source and executable artifacts. The matching historical revisions are preserved in the authoritative research history, but they are not part of this curated clone and cannot be checked out from it. Historical data, licensed corpora and local raw artifacts also remain external. The public release preserves documented results and limitations; it does not claim that the full historical experiments can be rerun from this clone alone.

## Demonstration application contract (UA-010B)

## Demonstration application contract (UA-010B)

The UI should use the real `Investigator` and render `InvestigationResult`/`to_dict()`; it must not implement retrieval, prompts or answer generation itself. Use Streamlit as an optional dependency and reuse an Investigator when corpus and provider configuration are compatible. Select a public retrieval strategy explicitly in the UI; the UI may preselect entity-conditioned while the historical Python API default remains `iterative`. Synchronous execution should show a waiting state. Display trace events after execution in their recorded list order; do not sort them by iteration number. Use `reader_visible_in_calls` as the authoritative direct-reader visibility field.

Show requested strategy, actual follow-up behavior, evidence counts and fallback reason. Distinguish acquired evidence from reader-visible evidence, operational acceptance from correctness, and citation validity from semantic grounding. Render unavailable resource measurements as unavailable. Streaming callbacks are not required: progress can be shown as a waiting state and the complete trace after execution.

Structured uncertainty assessment is a separately triggered investigation with its own retrieval and resource use. Do not present it as assessing exactly the evidence displayed in the primary result. Its evidence schema differs from the direct-reader path, which uses the reader's visible evidence context; the diagnostic's decomposition and coverage workflow assembles its own diagnostic evidence records. Keep it optional and disabled by default.

A lightweight Python UI (Streamlit as an optional application dependency) is the simplest fit. Keep it outside core runtime dependencies and have it instantiate the shared Investigator. A separate frontend/backend stack has no concrete benefit for this local-first demonstration.

## Distribution and reproduction boundary

This curated repository includes the shared runtime, fictional examples, selected tests and public-facing research documentation. Licensed datasets, private raw outputs, human-assessment packets and local archives are not included. Historical benchmark results are documented with their scope and reproduction requirements; a clean clone alone does not restore the external data or original private source history.

