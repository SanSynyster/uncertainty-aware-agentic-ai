# Installation and reproducibility

## Requirements and installation profiles

The project targets Python 3.12 or later and uses [uv](https://docs.astral.sh/uv/) with the committed lockfile. Core runtime dependencies are deliberately small; Ollama is an external provider, not installed by uv.

Core Investigator and CLI:

```sh
uv sync --locked
uv run uaai investigate --help
```

Optional Streamlit Investigation Studio:

```sh
uv sync --locked --group demo
uv run streamlit run apps/investigation_studio.py --server.address 127.0.0.1
```

Full repository development/test environment, including baseline and audit dependencies:

```sh
uv sync --locked --group dev --group baseline --group audit --group demo
uv run pytest -q
uv run ruff check packages apps tests
```

The `demo` group is optional and includes Streamlit. The `baseline` group supplies offline support-model tooling; it is not needed for the core Investigation Studio or runtime structured coverage diagnostic. The `audit` group is for repository audits. The combined current lock resolves `pyarrow` to 26.0.1 because Streamlit requires a version below 27 while the baseline group allows 27; historical runs must use their matching commit and environment metadata rather than assuming this current lock describes older runs.

## Local reader

The default direct-reader configuration uses an Ollama provider and suggests `qwen3:8b`. Install and run Ollama separately, and acquire the model explicitly if needed:

```sh
ollama pull qwen3:8b
```

Then run a question with an explicit strategy and the included fictional corpus:

```sh
uv run uaai investigate \
  "Which building did the cartographer of the Veyra route found?" \
  --corpus examples/public_investigation_corpus.json \
  --strategy entity_conditioned --initial-passages 8 \
  --additional-passages 3 --max-seconds 180 --json
```

This command performs live inference when executed. `--help`, imports and configuration inspection do not. No command in this guide downloads a model automatically. The app can use a non-local configured inference endpoint; in that case, questions and reader-visible evidence may be sent to that endpoint.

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
print(result.to_dict())
```

The direct-reader strategies are `initial_only`, `ordinary_continuation` and `entity_conditioned`. The historical API default remains `iterative`, so examples choose a strategy explicitly. See [`Investigator` public contract](UA010A_PUBLIC_ENGINEERING.md) and run `uv run uaai investigate --help` for supported options.

## Corpus format and fictional examples

`examples/public_investigation_corpus.json` is a fictional combined corpus for direct, multi-hop, fallback, insufficient-evidence and citation-inspection demonstrations. `examples/investigation_corpus.json` preserves the Alder Works corpus. A compatible JSON corpus can be a UTF-8 JSON array or JSONL, with each record containing a unique nonblank string `id` and string `text`. Optional `source_title`, `canonical_passage_id` and `source_document_id` preserve identity and provenance. Uploaded examples in the Studio are parsed locally and are not sent to a remote service except for question/evidence content later passed to a configured reader endpoint.

These corpora are functional examples, not scientific datasets. Do not treat their output as a benchmark. Licensed HotpotQA data and other research data are not bundled for redistribution.

## Result interpretation and exports

CLI `--json` and Studio exports serialize result/configuration/evidence/trace/resource fields according to the current engineering contract. They are execution records, not answer-score files. Check the actual visibility fields: acquired and retained evidence may differ from evidence sent in a reader call. Resource values not measured are unavailable rather than zero. On the integrated direct-reader path, prompt-token preflight is an estimate and provider usage is only known after a response. The historical requirement-guided diagnostic performs its own budget checks but does not use that same prompt estimate or remaining-time timeout; its calls use the provider-configured timeout. Citation reference validity does not imply semantic grounding or correctness.

## Historical scientific reproduction

The reports in this distribution preserve the methods and results of the historical studies, but this curated clone does not include licensed benchmark datasets, row-level population manifests, raw ledgers, historical runner scripts/configurations or the original private source history. Historical command examples under `docs/` that name `scripts/`, `experiments/configs/` or `evaluations/local_llm_runs/` describe the research checkout and are not all directly runnable from this distribution. Reproduction requires the exact source revision and separately obtained data and artifacts identified by each study's frozen records; those private revision objects and local archives are not presented here as publicly available checkout targets. UA-009B remains the prospectively valid primary endpoint with its separately corrected descriptive summary; UA-009C-B is exploratory, and UA-007D is formally invalid as prospective confirmation.

## Validation commands

```sh
uv lock --check
uv run pytest -q
uv run ruff check packages apps tests
uv run mypy --ignore-missing-imports packages/agent_core/investigator.py packages/agent_core/cli.py apps/investigation_studio.py
git diff --check
```

These Ruff and mypy commands are deliberately scoped to the curated runtime, application and selected tests. They avoid omitted fixture-preparation scripts and historical modules outside the public validation target. The curated test selection does not require private research files.

## Public distribution boundary

The curated v0.1.0 distribution contains selected runtime code, fictional examples, public-facing research documentation and relevant tests. Original project code/documentation use Apache-2.0; third-party files retain their separate terms. This distribution does not include licensed benchmark corpora, raw private ledgers, human-assessment packets, local archives, model weights, credentials or personal local paths. A public clone cannot reproduce every historical score without separately acquired datasets and preserved artifacts. See [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [third-party notices](../THIRD_PARTY_NOTICES.md).
