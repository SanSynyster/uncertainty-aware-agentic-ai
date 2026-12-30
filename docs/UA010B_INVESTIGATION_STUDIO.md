# Investigation Studio

Investigation Studio is an optional local Streamlit workbench for the shared Investigator. It presents the actual investigation result, evidence visibility, citation references, resources and recorded trace. It is a functional demonstration, not a benchmark or a chatbot replacement.

## Install and launch

Requires Python 3.12+, uv, and an available local Ollama service for the default reader. The optional app dependency is in the `demo` group.

```sh
uv sync --locked --group demo
uv run streamlit run apps/investigation_studio.py --server.address 127.0.0.1
```

The entry point adds the repository package root itself; no `PYTHONPATH` setup is required. Streamlit usage statistics are disabled in `.streamlit/config.toml`.

The app defaults to `qwen3:8b` at `http://127.0.0.1:11434/api/chat`. It does not start Ollama or download a model. Change the reader model or endpoint in the sidebar if the local setup differs. A missing provider or model is reported after an explicit run request.

The selected app strategy defaults to `entity_conditioned`; this does not change the Python API’s historical `iterative` default. Initial-only retrieves the configured initial evidence and calls the reader once. Ordinary continuation continues the original-question ranking. Entity-conditioned continuation uses the deterministic title selector and its existing ordinary fallback.

Corpus parsing and retrieval happen locally. Questions and reader-visible evidence are sent to the configured inference endpoint; a non-local endpoint may receive them. The sidebar displays a notice for non-local endpoints. The app never downloads a model.

## Corpus and presets

The default is the fictional `examples/public_investigation_corpus.json`. Upload accepts a UTF-8 JSON array or JSONL file using the existing `id` and `text` corpus contract. Optional source title and canonical identity fields preserve provenance; supplied canonical passage IDs are checked through the existing identity helper before execution. Uploaded data is stored in a session-owned temporary directory. Clearing/replacing the upload or switching back to the included corpus deletes the old copy and invalidates its cached Investigator. Streamlit does not expose a dependable session-end callback, so abrupt browser closure cleanup cannot be guaranteed. Do not upload sensitive data.

| Preset | Question | Suggested strategy |
| --- | --- | --- |
| Direct answer | Who founded Ardent Observatory? | `initial_only` |
| Entity-conditioned multi-hop | Which building did the cartographer of the Veyra route found? | `entity_conditioned` |
| Ordinary fallback | What evidence concerns Ivo Renn on 14 March? | `entity_conditioned` |
| Insufficient evidence | What battery diagnostic was recorded for sensor W-3? | `initial_only` |
| Citation inspection | When was valve V-7 replaced? | `initial_only` |

Choosing a preset only fills the question and strategy. It does not run the reader. Entity selection is deterministic but can surface an irrelevant title: the valve citation preset can select Nilo Venn, so initial-only is recommended for that question. Outputs and abstentions can vary by model; the presets do not guarantee a response.

## Views

- **Investigate** runs one selected strategy only after the Run button. It shows operational outcome, candidate/accepted answer, actual follow-up behavior, entity details, evidence counts and available resources.
- **Evidence** filters acquired passages and shows source, runtime and canonical identities, citation alias, acquisition round, retained context and actual reader visibility. An acquired passage may have been removed by context limits. If the reader did not run, no evidence is marked as reader-visible.
- **Trace** renders saved events in their recorded list order and exposes each event’s recorded fields.
- **Compare** explicitly runs two or three selected strategies sequentially on the same question, corpus, reader and settings. Continuation allowance is independent of the standard strategy: initial-only receives 8+0 by default, and each continuation policy receives 8+3. The page displays effective settings before execution. Completed results are retained if a later strategy fails. This is a user demonstration, not a controlled research evaluation; answer quality is not scored without reference labels.
- **Uncertainty Lab** explicitly runs the existing `adaptive_requirement_guided` Investigator path as a separate investigation. It uses a separate budget, defaulting to 5 model calls, 12 operations, 24,000 tokens and 600 seconds. Three calls and four operations are required to attempt the initial answer, requirement decomposition and coverage stages. Existing diagnostic logic may use more if it follows up. Sufficient budget does not guarantee a successful provider response or valid assessment. Its evidence may differ from the standard run and resource use is separate. Coverage is apparent evidence support, not semantic correctness, calibrated confidence or a validated stopping policy.

The shared limits include initial/additional passage counts, context record and byte limits, output token limit, reader-call cap, shared operation budget, token budget and time budget. Initial-only disables additional passages. Runtime budgets remain enforced by the existing Investigator/controller. Prompt-token estimation is approximate; actual provider consumption is known only after a response, so the UI does not promise hard prevention of overspend.

## Results and export

Each completed investigation, comparison and diagnostic can be downloaded as JSON. Exports include an executed-settings snapshot, question, result, evidence, trace, resource accounting and operational status. Diagnostic exports use the effective 24-record / 12,000-byte context and separate budget, not unrelated sidebar settings. Evidence and Trace have an explicit shared selector for the standard run and each completed comparison result. Notices identify earlier question/configuration snapshots. Latest failures persist; preserved prior successes are labelled as previous results. Exports omit provider credentials and the local corpus path.

Question edits persist across navigation. Compare and Uncertainty Lab initially copy the Investigate question, then preserve their own edits.

Operational acceptance means the configured structural and citation checks passed. It does not establish correctness. Citation validity and visibility do not establish semantic grounding. Unmeasured resource values appear as unavailable, not zero.

## Owner-reported manual functional acceptance

The owner completed all eight live acceptance checks after the correction pass. These are illustrative functional observations, not scientific benchmark evidence:

1. The app launched and responded in a regular browser. An initial connection problem was resolved by restarting Streamlit on port 8502; its cause was not established.
2. `initial_only`, “Who founded Ardent Observatory?”: “Nilo Venn”; two visible passages, one reader call, 272 tokens, 9.00 seconds.
3. `entity_conditioned`, “Which building did the cartographer of the Veyra route found?”: “Ardent Observatory”; Nilo Venn was selected from acquired evidence text; eight initial plus three additional passages, one reader call, 732 tokens, 12.26 seconds.
4. Three-strategy comparison: initial-only and ordinary continuation returned unavailable (eight / 11 passages, 575 / 756 tokens, 11.50 / 12.71 seconds); entity-conditioned returned “Ardent Observatory” (11 passages, 732 tokens, 11.92 seconds). Each used one reader call.
5. Evidence/Trace inspection showed E3 for Nilo Venn mapping the Veyra route and E9 for founding Ardent Observatory. E9 was acquired in round two, retained, visible and cited. The complete two-hop evidence chain was available although the answer cited E9 alone. The selected run persisted across Evidence/Trace navigation and recorded event order was correct.
6. Uncertainty Lab used its independent budget (five model calls, 12 operations, 24,000 tokens, 600 seconds). Decomposition and coverage completed; two reader plus two assessment calls used 2,198 tokens and 56.61 seconds. Assessment completed operationally while the final answer remained unavailable.
7. `initial_only`, “What battery diagnostic was recorded for sensor W-3?” returned unavailable with a null candidate and `DEFER`; eight visible passages, one reader call, 734 tokens, 12.03 seconds.
8. The owner confirmed JSON export and state-persistence checks. Four supplied exports were parsed during acceptance; the two standalone W-3 exports were byte-identical, and comparison/diagnostic exports retained their executed configurations and results. This records the acceptance evidence; it does not claim those export files are stored in this repository.

The owner verified the app in a regular browser. No screenshot from that session is stored in this repository, and this documentation update did not independently inspect the rendered pixels. These observations do not establish answer correctness, semantic grounding or research performance.

## Troubleshooting and limits

- **Provider/model unavailable:** Start Ollama separately and confirm the model identifier exists locally; no model is downloaded by the app.
- **Non-local endpoint:** The configured endpoint may receive the question and reader-visible evidence. Use the local endpoint if those inputs should remain on this machine.
- **Invalid upload:** Supply a non-empty JSON array or JSONL file whose records have unique string `id` and string `text` fields.
- **Budget exhausted:** Increase the relevant configured budget and explicitly submit again. A prevented call records no provider expenditure; provider-reported use is post-call accounting.
- **Uncertainty Lab incomplete:** Inspect decomposition and coverage stage status. Increase its diagnostic-specific budget where appropriate; adequate budget does not guarantee valid structured responses.
- **No live streaming:** Investigations are synchronous. The app shows a waiting state and renders the complete trace after execution.
- **No accuracy claim:** Historical benchmark findings and live fictional demonstrations are shown separately. This one dataset family/reader study does not establish semantic superiority, unrestricted open-domain performance, financial-crime effectiveness or adaptive stopping quality. Human semantic assessment remains pending.

Remaining limits: the cause of the initial connection issue is unknown; the accepted browser rendering has no captured screenshot in this repository; abrupt browser-session cleanup is not guaranteed; and structurally valid citations do not establish semantic grounding.

## Suggested release visuals and short demonstration

No screenshot or screen recording is claimed by this documentation update. For a concise owner-captured presentation, use the running Studio with the public fictional corpus and capture these four states:

1. **Investigate:** the Veyra route question, `entity_conditioned`, eight initial and three additional passages; show the operational answer and selected entity without exposing endpoint credentials.
2. **Evidence:** select that completed run and show the round-two E9 passage as retained, reader-visible and cited; include E3 in the same view or adjacent card so the Nilo Venn route relationship and founding fact form a visible two-hop chain.
3. **Compare:** show the initial-only, ordinary and entity-conditioned results side by side with passage and resource counts. Caption these as owner-reported functional observations, not benchmark measurements.
4. **Uncertainty Lab:** show its separate budget and successful decomposition/coverage stage status alongside the unavailable final answer. Make clear that it is a separate investigation and not a calibrated correctness estimate.

An optional 60–90 second recording can move through these same screens: set the question and strategy, explicitly run the investigation, inspect E3/E9 in Evidence, inspect the recorded Trace, then open the already-completed comparison and diagnostic. Do not rerun the model merely to make the recording. If using the saved manual acceptance session is no longer possible, capture new functional footage only with separate owner authorization for live inference; otherwise use static screenshots of current non-inference UI states and label them accurately. Crop unrelated desktop content and avoid showing private corpus paths or endpoint secrets.

The core install does not require Streamlit. Install the app only when needed with `uv sync --locked --group demo`.

Streamlit 1.69 requires `pyarrow!=25.0.0,<27,>=12.0.0`; because the baseline group already allows `pyarrow>=20`, the combined current lock resolves pyarrow 26.0.1 rather than 27.0.0. The demo dependency is optional, and archived/historical experiments should use their matching Git revision and lockfile rather than this current development lock.

For the full repository test/development environment, install declared groups with `uv sync --locked --group dev --group baseline --group audit --group demo`. Streamlit is installed only when the `demo` group is requested.
