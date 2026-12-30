# Uncertainty-Aware Agentic AI v0.1.0

Initial release of the evidence-aware Investigator and optional Investigation
Studio.

## Included

- Shared Python Investigator, `uaai` CLI, and three fixed direct-reader
  strategies: `initial_only`, `ordinary_continuation`, and
  `entity_conditioned`.
- Evidence provenance, reader-visibility reporting, operational citation
  validation, resource accounting, and execution traces.
- Optional structured requirement-coverage diagnostic.
- Optional Streamlit Investigation Studio and fictional demonstration corpora.
- Architecture, reproducibility, and research-results documentation with the
  UA-009B primary result and its limitations.
- Relevant deterministic tests, dependency metadata, and third-party notices.

## Principal research result

On 400 HotpotQA bridge questions with pooled supplied contexts, the prospectively
frozen matched evaluation found a paired token-F1 improvement of +0.04818633
(grouped 95% interval [+0.026057, +0.071934]) for entity-conditioned over
ordinary continuation. This is one dataset family, one reader configuration,
and lexical answer evaluation; see `docs/research-results.md` for scope and
qualifications. The result does not establish semantic correctness or a
validated adaptive stopping policy.

## Requirements and data

Python 3.12+ and `uv` are required. Live inference requires a separately
installed provider and model; neither is downloaded by this project. Licensed
benchmark datasets, raw research records, and external model weights are not
included. See `docs/reproducibility.md` and `THIRD_PARTY_NOTICES.md`.

