# UA-009A — Integrated Investigator: Evidence-Conditioned Retrieval

## Status and evidence

UA-009A adds an experimental `entity_conditioned` strategy to the existing `Investigator`. Ordinary fixed and iterative behaviour remains the default. The strategy uses the independently evaluated simple first-title selector; it does not use the principal selector or an LLM for entity discovery.

UA-007D's corrected descriptive results support trying this integration: simple selection recovered 47 more annotated bridge support passages, produced 35 net additional bridge completions, and improved paired bridge support recall by .06944 (grouped interval [.04790, .09213]) across 41 connected source-document groups. The formal prospective-confirmation status remains **INVALID** because the scoring correction occurred after the freeze. Retrieval execution was independently reproduced, but no answer-quality or semantic-sufficiency benefit was established.

## Execution path

The two matched policies use the same shared `Investigator`, `ExecutionController`, `ToolRegistry`, `BM25EvidenceTool`, `BM25Retriever`, `EvidenceContext`, direct-answer reader and scorer. Both retrieve eight passages by default and may retrieve up to three new unique passages in one follow-up. `entity_conditioned` discovers a title mentioned in the question or actual acquired passage text and uses the evaluated question-plus-title query. `ordinary` explicitly continues with the original question. If entity selection finds no eligible title, the entity policy also uses ordinary continuation, with a distinct no-title or ambiguity reason. Policy choice is recorded; historical fixed, iterative and adaptive strategies retain their defaults and execution paths.

The integrated BM25 index projects only `text` and `source_title`. Canonical IDs, hashes, question IDs, duplicate `content` fields and other provenance remain available to the Investigator but do not enter BM25 terms. The in-memory cache is scoped to the loaded corpus identity and indexing configuration; per-investigation exclusions do not mutate it. Follow-up results are ranked with full-index corpus statistics and only then filtered by acquired canonical passage identity. Stable score ties retain the existing document-ID ordering.

Retrieval keeps its existing 512-character query limit. An entity-augmented follow-up that exceeds the limit explicitly falls back to the original question when that query is within limit; an overlong original question fails retrieval with `invalid_query`. Queries are not silently truncated.

Candidate titles are matched on whole-token boundaries. Exact source-title identity takes precedence where title variants share a normalized key. If an exact visible mention cannot disambiguate a normalized collision, the selector falls back rather than merging distinct source documents. Question text, passage content, and source-title metadata are passed as separate fields.

Runtime BM25 evidence IDs are composite references used in traces and citation mapping. Canonical passage IDs are structured `EvidenceReference.record_key` values, validated against any explicit corpus `canonical_passage_id`; support scoring uses canonical IDs, and exclusions translate canonical IDs to runtime records explicitly. Source-document identity and answer citation aliases remain separate. Retrieved/acquired passages, passages retained after context limits, and passages actually visible in a reader invocation are reported separately. A reader prevented by budget has zero visible passages; an invoked request retains its visibility record even if the provider fails.

The answer reader runs once over accumulated visible evidence. Its existing schema and prompt (`ua006a-direct-answer-v1`), provider failure handling, candidate validation and citation contract are unchanged. Structural acceptance means an operational candidate with valid visible citations; semantic correctness is `not_assessed`. Provider-reported token components are recorded separately from unavailable or estimated quantities. The token budget is checked after provider usage is returned: it can reject an over-budget result but cannot guarantee prevention of provider spend. Requirement decomposition and coverage assessment are not run by either policy. They remain optional capabilities and are not calibrated answer-correctness probabilities.

## Use

Python:

```python
from pathlib import Path
from packages.agent_core.investigator import Investigator

investigator = Investigator(
    Path("examples/entity_conditioned_investigation_corpus.json"),
    model="qwen3:8b",
)
result = investigator.investigate(
    "Which observatory did the cartographer of the Veyra route found?",
    strategy="entity_conditioned",
)
print(result.to_dict())
```

The matched ordinary-continuation arm uses the same direct-reader path:

```python
baseline = investigator.investigate(
    "Which observatory did the cartographer of the Veyra route found?",
    strategy="entity_conditioned",
    entity_retrieval_policy="ordinary",
)
```

CLI:

```bash
uv run uaai investigate \
  --corpus examples/entity_conditioned_investigation_corpus.json \
  --strategy entity_conditioned \
  --entity-retrieval-policy entity_conditioned \
  --model qwen3:8b \
  --entity-initial-retrieval-size 8 \
  --entity-follow-up-passages 3 \
  --json \
  "Which observatory did the cartographer of the Veyra route found?"
```

Set `--entity-retrieval-policy ordinary` on the same command to select the matched ordinary-continuation arm.

The fictional example contains a Veyra route record naming Nilo Venn and a separate Nilo Venn document naming Ardent Observatory. The question does not name the intermediate entity. A second question names Nilo Venn directly; because that document is already among the initial evidence, it is not eligible as an undiscovered entity and ordinary continuation is used:

```bash
uv run uaai investigate --corpus examples/entity_conditioned_investigation_corpus.json \
  --strategy entity_conditioned --entity-retrieval-policy entity_conditioned --model qwen3:8b --json \
  "What observatory did Nilo Venn found?"
```

To run an initial-evidence-only check when the caller already has a reason to stop, set `--entity-follow-up-passages 0`. This disables the follow-up action by configuration; the current strategy does not yet infer answer sufficiency before retrieving.

For JSON output, the selection rationale, origin, follow-up query, fallback reason, evidence identities, visibility, reader candidate, citations, resource counts, and controller trace are present in the result.

## UA-009B proposal (not executed)

The proposed fresh sample is 400 bridge and 60 comparison questions. Recompute eligibility at preparation time from the pinned data and complete exposure inventory; do not relax exclusions if counts change. Include UA-007D's 400 selected evaluation IDs and titles as prior evaluation exposure, but do not treat all 7,405 eligibility-manifest rows as executed. Separately disclose that 1,629 bridge and 42 comparison contexts supplied background passages to the UA-007D corpus, and report a sensitivity breakdown by this prior background-corpus inclusion.

The current inventory review reproduced 3,104 eligible bridge and 79 eligible comparison questions under existing prior-ID and source-title exclusions; 400/60 is feasible but must be independently recomputed during preparation. Pair ordinary continuation with simple entity-conditioned retrieval under identical eight-plus-three budgets, corpus/index, context limits, Qwen3 8B digest/settings, direct prompt/schema, validation and scorer. Counterbalance execution order. The primary endpoint is bridge all-assignment token F1 (unavailable, rejected and failed answers score zero), with connected-source-group paired intervals. Secondary endpoints include exact match, comparison lexical outcomes, accepted coverage, acquired and visible support recall/completeness, newly complete support, citation validity, answer transitions and retrieval/inference cost. The 60 comparison cases are mainly descriptive; this sample is not a formal power calculation. Before scoring, freeze the actual methods, reader config, scorer, canonical pooled case mapping, population, corpus/index, metric/analysis settings, bootstrap seed/count, order schedule and resume/failure rules. Both arms must pass real execution-to-score tests. UA-008A human assessment remains separate and untouched; UA-009B does not depend on completing it.

## Limitations

This is an integration foundation, not a validated multi-agent intelligence improvement or optimized uncertainty-aware policy. Retrieval support annotations are not semantic entailment. The reader can produce incorrect, incomplete, unavailable, or inadequately grounded answers despite operational acceptance. The small fictional demonstration is functional only and is not a performance benchmark.

## Bounded fictional demonstration

The saved local Qwen3 8B demonstration contains four fictional questions and eight answer assignments. Its ordinary arm predates the new matched production comparator; the follow-up-disabled pair is a configuration check, not matched-budget retrieval evidence. The saved assignments show the entity arm selecting `Nilo Venn` from passage text and retrieving that record. Preserve the original outputs; do not regenerate them. The saved files do not independently establish that no unsaved invocation occurred. The four cases were a discoverable multi-hop entity, an initial-evidence answer with follow-up disabled in both arms, a comparison question, and insufficient evidence. The second condition for the first question selected `Nilo Venn`, searched `question + Nilo Venn`, and retrieved the missing record. It returned and operationally accepted `Ardent Observatory`; the earlier ordinary arm returned unavailable. The comparison case fell back to ordinary continuation in the entity strategy. These observations are functional checks only, not semantic judgments or performance estimates; the comparison response was structurally accepted but did not state the requested date relationship.

The eight assignments completed without provider failures: five were operationally accepted, with 4,446 prompt tokens, 118 completion tokens, 4,564 total tokens, and 79.00 seconds summed provider latency. Ledger wall-clock span was 131.35 seconds (including a runner reporting exception after the first saved assignment; resume skipped that completed assignment and ran only the seven missing assignments). `qwen3:8b` is the installed 8.2B Q4_K_M model (5.2 GB), digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`, Ollama 0.40.11, temperature 0, seed 17, thinking disabled, context 8192, and output limit 384. Evidence snapshots, raw candidates, citations, identities, usage, latency, and the acquisition manifest are preserved under `evaluations/local_llm_runs/ua009a/fictional-demo-v1/`.

## Validation and preservation

The focused suite has 23 deterministic tests, including real Investigator-to-reader-to-scorer paths for both policies and canonical `p_` support identities. Full `pytest` passes 829 tests with one expected skip for an absent local acquisition artifact; full Ruff, focused mypy, `uv lock --check`, CLI help/policy parsing and `git diff --check` pass. A bounded offline timing check on 5,000 synthetic pooled records measured 45.8 ms for projected index construction and 8.9 ms for a cached lookup (including identity/projection hashing); the cached object was reused. This timing is not a production-corpus benchmark. SHA-256 checks confirm the UA-007D raw ledger (`dec956d67b546584d636faa287d9a6938dc7c37928a6d6870530207f58a9cbbb`) and corrected v4 score (`b289b2bc5afc05cb92c4d66f3cafd50fa5c5f12d8120a2a93a1110b3a7d75884`) remain unchanged. No saved demo assignment, historical prompt/schema or human-rating file was edited.
