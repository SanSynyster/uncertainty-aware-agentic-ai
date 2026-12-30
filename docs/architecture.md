# System architecture

This guide describes the current implementation. The authoritative runtime is the shared `packages.agent_core.investigator.Investigator`; the CLI and Streamlit app call it rather than implementing retrieval or answer generation independently.

## Components and public surfaces

```mermaid
flowchart TB
    subgraph Interfaces
      PY[Python Investigator API]
      CLI[uaai CLI]
      UI[Investigation Studio]
    end
    PY --> INV[Investigator]
    CLI --> INV
    UI --> INV
    INV --> CTRL[ExecutionController]
    CTRL --> BUD[ResourceBudget and operation/deadline checks]
    INV --> BM25[BM25EvidenceTool / shared index]
    INV --> STRAT[Investigation strategy]
    STRAT --> EC[EvidenceContext]
    EC --> READER[Direct-answer reader]
    READER --> VALID[Candidate and citation validation]
    VALID --> RESULT[InvestigationResult]
    RESULT --> TRACE[Ordered trace, evidence and resource metadata]
    INV -. separate opt-in path .-> REQ[Requirement decomposition and coverage assessment]
```

- **Investigator** loads a corpus snapshot, owns the configured provider and shared index lifecycle, selects a supported strategy, and returns an `InvestigationResult`.
- **ExecutionController** runs strategy actions and manages registered retrieval-tool operations against the investigation's budget ledger. The Investigator's direct-reader path separately checks/reserves the shared budget before invoking the reader; the controller does not invoke that reader.
- **BM25 retrieval** ranks records from the configured corpus. On the integrated direct-reader path the indexed text is the passage `text` and `source_title`; other identity and provenance metadata remains available without being treated as indexed text.
- **EvidenceContext** carries passage records and citation aliases into a reader call subject to context record/byte limits.
- **Direct reader** uses the existing versioned UA-006A answer prompt and response schema. It produces a candidate; the application checks required structure and whether cited aliases were among evidence visible to the call.
- **Direct-reader budget checks** estimate serialized prompt tokens before a reader call and pass the remaining investigation time as the provider timeout. The prompt estimate is not a tokenizer and actual provider-reported use is only available after the response, so token overspend remains possible; an in-flight provider call is not forcibly cancelled.
- **Result and trace** preserve observable decisions, records, statuses and measurements. They do not expose hidden model reasoning or establish answer correctness.

The core package has no Streamlit dependency. The CLI entry point is registered as `uaai`; the optional Studio is `apps/investigation_studio.py` and uses Streamlit only when its `demo` dependency group is installed.

## Fixed direct-reader strategies

```mermaid
sequenceDiagram
    actor Caller
    participant I as Investigator
    participant C as ExecutionController
    participant B as Shared BM25 index
    participant S as Strategy
    participant R as Direct reader
    participant V as Structural/citation validation
    Caller->>I: investigate(question, explicit strategy)
    I->>C: run retrieval strategy against shared budget
    C->>S: request next strategy action
    C->>B: invoke initial BM25 tool action
    B-->>C: initial ranked evidence
    C->>S: observe retrieval result
    alt initial_only
      S->>S: do not request follow-up
    else ordinary_continuation
      S-->>C: original-question follow-up action
      C->>B: rank original question over full index
      B-->>C: next eligible canonical passages
      C->>S: observe follow-up result
    else entity_conditioned
      S->>S: inspect question and acquired evidence text/title metadata
      alt eligible undiscovered title
        S-->>C: question-plus-selected-title action
      else no eligible title / concrete fallback
        S-->>C: ordinary original-question fallback action
      end
      C->>B: invoke follow-up BM25 tool action
      B-->>C: unique additional evidence
      C->>S: observe follow-up result
    end
    C-->>I: retrieval trace and acquired evidence
    I->>I: accumulate evidence, apply context limits, assign visible aliases
    I->>I: estimate prompt tokens and check/reserve shared reader budget
    I->>R: invoke reader with question and visible evidence
    R-->>V: candidate, citations and provider usage
    V-->>I: operational validation outcome
    I-->>Caller: result, evidence, trace and resource usage
```

The three direct-reader strategy names are `initial_only`, `ordinary_continuation` and `entity_conditioned`. Direct-reader defaults are eight initial passages and up to three additional unique passages, with at most one entity-conditioned follow-up. Limits can be configured through the public Investigator/CLI options. Initial-only has no continuation. Ordinary continuation ranks against the full index before excluding already acquired canonical passage identities, preserving the next eligible positions in the original-question ranking. Entity-conditioned uses the same corpus/index statistics and excludes previously acquired passages after ranking.

The entity selector is deterministic and uses permitted question, acquired passage text and source-title metadata as distinct inputs. It selects the first eligible undiscovered title in the existing order and constructs the evaluated question-plus-title query. If no entity can be used, the path falls back to ordinary continuation. The selector is not an LLM call. A title can be irrelevant; the implementation is preserved as evaluated and does not filter generic or surprising titles.

Historical `fixed`, `iterative` and `adaptive_requirement_guided` strategies remain supported. The historical API default remains `iterative`; public examples should select a direct-reader strategy explicitly. Historical prompt and call schedules differ from the three fixed strategies, so comparisons across those modes are not controlled experiments.

## Evidence identities, accumulation and visibility

Runtime retrieval IDs, canonical passage IDs, source-document IDs and citation aliases have different jobs. Retrieval exclusion uses the appropriate runtime/canonical identity mapping; support scoring uses canonical passage identity; citations use aliases such as `E1` that refer to evidence in a particular reader context. The result retains structured identity fields rather than deriving one identity from another through string edits.

```mermaid
flowchart LR
    RET[BM25 result] --> ACQ[Acquired evidence]
    ACQ -->|identity deduplication| ACC[Accumulated evidence]
    ACC -->|record/byte context limits| RETAIN[Evidence retained in context]
    RETAIN -->|reader call permitted| VISIBLE[Evidence actually visible in reader call]
    RETAIN -->|reader call prevented| NONE[No evidence marked reader-visible]
    ACQ --> IDS[Runtime ID / canonical passage ID / source-document ID]
    VISIBLE --> ALIAS[Call-scoped citation alias]
    ALIAS --> CHECK[Validate citation reference and visibility]
    CHECK --> OUT[Operational citation check]
```

An acquired passage may be removed by context limits. Evidence retained in a prepared context is not considered reader-visible when no reader call occurred. The authoritative direct-reader visibility field is `reader_visible_in_calls`; `model_visible_in_calls` is retained as a compatibility alias on that path. Citation validity means a reference resolves to visible evidence; it is not semantic grounding.

The pre-call prompt-token estimate and remaining-time timeout described above apply to the integrated direct-reader path. The historical requirement-guided diagnostic checks its budget before each call but does not use the same prompt-token estimate or pass the remaining investigation time as a timeout; diagnostic provider calls use the provider's own configured timeout. Provider-reported token use is still accounted after calls.

`InvestigationResult` serializes the question, strategy, operational decision and reason, answer/candidate where available, citation validation, structured evidence, ordered trace, resource usage, runtime/provider metadata, effective configuration, generation settings and optional adaptive details. Missing measurements are represented as unavailable. A valid structural result is not proof of correctness.

## Optional requirement-guided diagnostic

```mermaid
sequenceDiagram
    actor Caller
    participant I as Investigator
    participant C as ExecutionController
    participant B as Diagnostic BM25 retriever
    participant R as Existing reader/provider
    participant A as Requirement/coverage assessment
    Caller->>I: explicit adaptive_requirement_guided request
    I->>C: run diagnostic's initial retrieval action under its budget
    C->>B: invoke diagnostic BM25 query
    B-->>C: initial evidence
    C-->>I: initial retrieval result and trace
    I->>I: check diagnostic budget before reader call
    I->>R: initial answer over diagnostic evidence
    I->>A: decompose question into information requirements
    A-->>I: structured requirements
    I->>A: assess requirement coverage using diagnostic evidence schema
    A-->>I: supported/partial/unsupported/unclear status
    opt existing diagnostic logic elects bounded follow-up
      I->>C: submit bounded follow-up retrieval action
      C->>B: invoke query for selected unmet requirement
      B-->>C: additional diagnostic evidence
      C-->>I: follow-up retrieval result and trace
      I->>I: check diagnostic budget before follow-up reader call
      I->>R: follow-up answer over accumulated evidence
    end
    I-->>Caller: result with separate diagnostic details and resource use
```

This path is separately triggered and not enabled by default. It retrieves initial evidence with its diagnostic BM25 retriever, then invokes the answer reader, requirement decomposition and coverage assessment; it may make one bounded requirement-guided retrieval and a further reader call. It may use diagnostic evidence records that differ from the direct reader's visible evidence context. It checks its budget before calls, but does not implement the direct-reader pre-call prompt-token estimation or remaining-time timeout; provider calls use the provider's configured timeout. It assesses apparent support for generated information requirements. It is not a calibrated answer-correctness probability, semantic-sufficiency detector, expected retrieval-benefit predictor or validated stopping policy. Do not present its coverage output as an assessment of the exact displayed reader evidence unless the actual result establishes that relationship.

## Application integration

Investigation Studio's Investigate, Evidence, Trace, Compare and Uncertainty Lab views render `InvestigationResult` and the existing diagnostic result. It calls the shared Investigator after an explicit user action. Compare runs selected strategies sequentially under comparable configuration. The UI owns session state and presentation only; it does not implement BM25, entity selection, prompt construction, validation or budget enforcement. See the [Studio guide](UA010B_INVESTIGATION_STUDIO.md) for usage and owner-reported functional examples.
