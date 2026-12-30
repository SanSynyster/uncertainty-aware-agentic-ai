# Uncertainty-Aware Agentic AI

**Evidence-aware investigation with explicit retrieval strategies, provenance and resource accounting.**

Uncertainty-Aware Agentic AI is a Python investigation framework for answering questions from a supplied evidence corpus. It retrieves passages with BM25, sends a bounded evidence context to a reader, validates candidate structure and citation references, and returns the answer together with evidence visibility, execution trace and measured resource use. The same `Investigator` is available through Python, the `uaai` CLI and the optional Streamlit Investigation Studio.

The system offers three direct-reader configurations: initial evidence only, ordinary BM25 continuation, and deterministic entity-conditioned continuation. Entity-conditioned retrieval is opt-in and falls back to ordinary continuation when the selector finds no eligible entity. The project does not implement a validated learned stopping policy, and operational answer acceptance is not semantic verification.

## Principal result

In the prospectively frozen UA-009B evaluation, entity-conditioned continuation improved all-assignment token F1 over ordinary continuation on 400 HotpotQA bridge questions:

| Metric | Ordinary continuation | Entity-conditioned |
| --- | ---: | ---: |
| All-assignment token F1 | 0.4868 | 0.5349 |
| Exact match | 36.5% | 41.0% |
| Annotated-support recall | approximately 0.6502 | approximately 0.7302 |

The absolute paired F1 improvement was approximately **+0.0482** (grouped 95% interval **[+.02606, +.07193]**), about **9.9% relative** to ordinary continuation. The experiment used the same Qwen3 8B reader, eight initial passages and matched budgets of up to three additional passages. Across the full 460-question study, entity-conditioned execution used nearly the same total tokens and about 3.1% more summed assignment elapsed time; this resource comparison covers 400 bridge plus 60 comparison questions, unlike the 400-question primary bridge endpoint.

This is a result for one dataset family, one reader configuration and pooled supplied contexts. All annotated supporting passages were available in the constructed corpus; this was not unrestricted open-domain retrieval. Token F1 is a lexical metric, not human semantic correctness; annotated-support recall is not semantic sufficiency. Comparison questions did not show the same answer-quality improvement. The interval excludes zero but includes effects below the +.03 practical reference. See [Research results](docs/research-results.md) and the [corrected evaluation report](docs/UA009B_EVALUATION_REPORT.md) for definitions and qualifications.

For UA-009B, implementation was Codex-assisted. A separate AI-assisted review using Claude recomputed endpoints from saved records; the experiment itself was not independently replicated. Owner oversight and the later owner-run Studio functional acceptance were separate from that review. Pending human semantic assessment is not represented as completed.

## Interactive recorded demo

Explore the static **Interactive Investigation Studio** from [`web-demo/`](web-demo/README.md). It replays actual saved framework results in the browser; it does not run model inference or retrieval. No Python environment, Ollama installation, model weights, backend, API key, or paid service is required to use the browser replay.

To inspect it locally, follow the [frontend setup](web-demo/README.md). The repository includes a disabled GitHub Pages workflow template; activating deployment is a separate owner-approved action. Screenshots and a demonstration video are optional supporting material, not prerequisites for the release.

The browser demo is distinct from the real [Streamlit Investigation Studio](docs/UA010B_INVESTIGATION_STUDIO.md), Python API and CLI, which execute investigations against a supplied corpus and configured reader.

## Investigation Studio

The optional Streamlit app is a workbench for running the actual Investigator and inspecting its result. It includes **Investigate**, **Evidence**, **Trace**, **Compare** and **Uncertainty Lab** views. The Lab runs a separate, optional requirement-coverage diagnostic; it does not assess exactly the same evidence packet as the direct reader and does not estimate calibrated answer correctness.

The fictional Veyra route preset demonstrates a two-hop evidence path: one passage identifies Nilo Venn as the cartographer who mapped the route, and another says Venn founded Ardent Observatory. In owner-reported live functional testing, entity-conditioned continuation returned “Ardent Observatory”; the final answer cited the second-hop passage alone even though the full chain was present. The comparison below is an illustrative manual observation, **not a scientific benchmark**:

| Strategy | Result | Visible passages | Tokens | Elapsed |
| --- | --- | ---: | ---: | ---: |
| Initial-only | Answer unavailable | 8 | 575 | 11.50 s |
| Ordinary continuation | Answer unavailable | 11 | 756 | 12.71 s |
| Entity-conditioned | Ardent Observatory | 11 | 732 | 11.92 s |

The fictional W-3 battery-diagnostic preset returned an unavailable answer with a null candidate and `DEFER`. Owner-reported manual checks also exercised evidence and trace navigation, JSON exports and a separately budgeted Uncertainty Lab. These examples illustrate application behavior; outputs and timing vary and do not establish accuracy. Details are in the [Investigation Studio guide](docs/UA010B_INVESTIGATION_STUDIO.md).

## Architecture

```mermaid
flowchart LR
    U[Python API / uaai CLI / Investigation Studio] --> I[Investigator]
    I --> C[ExecutionController and budgets]
    I --> R[BM25 evidence retrieval]
    R --> S[Initial-only / ordinary / entity-conditioned policy]
    S --> E[EvidenceContext and provenance]
    E --> G[Shared direct-answer reader]
    G --> V[Structural and citation validation]
    V --> O[InvestigationResult, trace and resource usage]
    I -. optional separate diagnostic .-> D[Requirement and coverage assessment]
```

This overview is intentionally compact; the [architecture guide](docs/architecture.md) documents the implemented components, identity/visibility distinctions and execution flows.

## Strategies

| Strategy | Behavior | Typical use |
| --- | --- | --- |
| `initial_only` | Retrieve the configured initial batch, then invoke the direct reader once. | Lower reader-input cost or a fixed evidence snapshot. |
| `ordinary_continuation` | Retrieve initial passages, then continue the original-question BM25 ranking for additional unique passages. | Conventional baseline and fallback. |
| `entity_conditioned` | Discover the first eligible undiscovered title from permitted question/evidence inputs and search with the existing question-plus-title query; fall back to ordinary continuation when appropriate. | Evaluated experimental retrieval option for multi-hop questions. |

The Python API historically defaults to `iterative`; explicitly choose a direct-reader strategy for the configurations above. Historical `fixed`, `iterative` and `adaptive_requirement_guided` identifiers remain available for reproducibility. No entity-selection behavior or historical prompt contract is changed by the Studio.

## Quick start

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and, for the default local reader, an Ollama service and model made available by the user. The core runtime has no Streamlit requirement.

```sh
uv sync --locked
uv run uaai investigate --help
```

The repository does not download or start a model. For example, install and start Ollama separately, then explicitly acquire a model if it is not already available:

```sh
ollama pull qwen3:8b
```

Run the fictional Veyra multi-hop example:

```sh
uv run uaai investigate \
  "Which building did the cartographer of the Veyra route found?" \
  --corpus examples/public_investigation_corpus.json \
  --strategy entity_conditioned \
  --initial-passages 8 --additional-passages 3 --json
```

Launch the optional Studio on localhost:

```sh
uv sync --locked --group demo
uv run streamlit run apps/investigation_studio.py --server.address 127.0.0.1
```

See [Reproducibility and installation](docs/reproducibility.md) for core, demo and full test environments, model/provider setup, corpus format and historical experiment boundaries.

## Python API

```python
from pathlib import Path

from packages.agent_core import Investigator

investigator = Investigator(
    Path("examples/public_investigation_corpus.json"),
    model="qwen3:8b",
)
result = investigator.investigate(
    "Which building did the cartographer of the Veyra route found?",
    strategy="entity_conditioned",
    initial_passages=8,
    additional_passages=3,
    max_output_tokens=384,
)

print(result.decision, result.answer, result.reason_code)
payload = result.to_dict()
```

`InvestigationResult` exposes operational status, candidate/accepted answer, citation checks, evidence identities and text, acquisition/visibility information, ordered trace, effective configuration and resource metadata. Missing measurements remain unavailable. See [Public engineering contract](docs/UA010A_PUBLIC_ENGINEERING.md) and [Architecture](docs/architecture.md).

## CLI

The CLI uses the same `Investigator` path. For ordinary continuation:

```sh
uv run uaai investigate \
  "Which building did the cartographer of the Veyra route found?" \
  --corpus examples/public_investigation_corpus.json \
  --strategy ordinary_continuation \
  --initial-passages 8 --additional-passages 3 --max-seconds 180 --json
```

Initial-only uses `--strategy initial_only` and `--additional-passages 0`. `uaai investigate --help` lists reader, context, generation and resource-budget options. JSON output is the serialized investigation result, not a benchmark score.

## Research findings and limits

The research began with the question of whether structured uncertainty assessment could improve adaptive evidence acquisition. Requirement coverage showed useful discrimination of annotated evidence completeness, but completeness did not reliably predict answer correctness, semantic sufficiency or expected retrieval benefit. Assessment calls were costly and allocation policies did not consistently improve answer quality or resource use. Those negative findings shaped the final fixed-strategy architecture: preserve an optional diagnostic, but do not require it for each investigation.

Later work found a prospective, matched lexical answer improvement for simple entity-conditioned retrieval on bridge questions. This supports an opt-in retrieval capability in the evaluated scope; it does not validate an adaptive policy or general multi-agent superiority. UA-007D’s corrected results are descriptive because a post-freeze scorer defect invalidated prospective confirmation. UA-009C’s initial-only comparison is exploratory and reuses a previously examined population and expanded-action outcomes. See the [research narrative and stage-by-stage evidence](docs/research-results.md).

Additional limitations:

- One benchmark family, one direct-reader model/configuration and one pooled supplied-context setup.
- Lexical answer metrics do not establish semantic correctness; valid citations do not establish semantic grounding.
- A complete annotated support set does not establish that evidence is semantically sufficient.
- No calibrated answer-correctness estimate, validated learned routing policy or validated stopping policy is available.
- Human semantic assessment remains pending; blank review packets are not completed ratings.
- No agentic effectiveness on real financial-crime investigations is established.

## Reproducibility

The public fictional examples are self-contained and can be run through the documented API, CLI and Studio. Historical evaluations require their pinned data, matching source revision, and separately retained local artifacts; a Git checkout alone does not supply licensed datasets or ignored raw ledgers. Frozen checks intentionally reject a mismatched working tree. The [reproducibility guide](docs/reproducibility.md) gives non-destructive worktree examples and clarifies what is and is not included.

## Repository map

| Path | Contents |
| --- | --- |
| `packages/agent_core/` | Shared Investigator, retrieval, evidence, reader, validation, result contracts and reusable evaluation utilities. |
| `apps/` | Optional Streamlit Investigation Studio. |
| `examples/` | Fictional functional demonstration corpora. |
| `benchmarks/datasets/ua002_synthetic_v1.json` | Authored fictional evaluation fixture; not an independent benchmark. |
| `experiments/configs/ua002_synthetic_pilot.json` | Configuration for the authored synthetic fixture. |
| `tests/` | Selected deterministic runtime and application tests. |
| `docs/` | Architecture, scientific results, reproducibility and milestone context. |

## Documentation

- [Architecture and execution flows](docs/architecture.md)
- [Research results and scientific narrative](docs/research-results.md)
- [Installation and reproducibility](docs/reproducibility.md)
- [Investigation Studio guide](docs/UA010B_INVESTIGATION_STUDIO.md)
- [Public engineering contract](docs/UA010A_PUBLIC_ENGINEERING.md)
- [Corrected UA-009B evaluation report](docs/UA009B_EVALUATION_REPORT.md)
- [Scientific assessment](docs/SCIENTIFIC_ASSESSMENT.md)
- [Release notes](RELEASE_NOTES_v0.1.0.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)

## Engineering quality

The repository uses typed Python contracts, deterministic test providers, integration tests, Ruff and focused mypy checks. The authoritative research checkout passed 911 tests with one artifact-dependent skip at UA-010B closure. This curated candidate retains a selected deterministic runtime/application test set; it does not include the full historical research suite or the ignored artifact needed by that skip. See the reproducibility guide for the boundary.

## Licensing and attribution

Original project code and documentation in this distribution are licensed under the Apache License 2.0; see [LICENSE](LICENSE). Copyright attribution is recorded in [NOTICE](NOTICE). Third-party files and dependencies retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md). HotpotQA, FEVER, Elliptic and other external datasets are not bundled. Model weights and Ollama are also obtained separately and are not relicensed by this project. See the notices and reproducibility guide before acquiring external material.
