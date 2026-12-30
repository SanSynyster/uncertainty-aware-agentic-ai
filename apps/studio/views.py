"""Streamlit-native views for investigation, inspection and comparison."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from apps.studio.config import (
    PRESETS,
    STRATEGIES,
    StudioConfig,
    diagnostic_snapshot,
    execute_investigation,
    execute_uncertainty_diagnostic,
)
from apps.studio.presentation import (
    actual_follow_up_behaviour,
    candidate_details,
    comparison_export,
    diagnostic_requirements,
    evidence_rows,
    result_export,
    status_label,
    trace_rows,
)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _number(value: Any, unit: str = "") -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:,.2f}{unit}" if isinstance(value, float) else f"{value:,}{unit}"
    return "N/A"


def _duration(value: Any) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "N/A"
    if 0 < value < 1:
        return f"{value * 1000:.0f} ms"
    return f"{value:.2f} s"


def _sync_widget(durable_key: str, widget_key: str) -> None:
    st.session_state[durable_key] = str(st.session_state.get(widget_key, ""))


def _apply_compare_prefill() -> None:
    st.session_state["comparison_question_value"] = str(
        st.session_state.get("_comparison_question_widget", ""))
    st.session_state["comparison_question_initialized"] = True


def _apply_diagnostic_prefill() -> None:
    st.session_state["diagnostic_question_value"] = str(
        st.session_state.get("_diagnostic_question_widget", ""))
    st.session_state["diagnostic_question_initialized"] = True


def _resource_summary(result: Mapping[str, Any]) -> None:
    usage = _mapping(result.get("resource_usage"))
    trace = trace_rows(result)

    def sum_trace_tokens(field: str) -> int | None:
        values: list[int] = []
        for event in trace:
            value = event.get(field)
            if isinstance(value, int) and not isinstance(value, bool):
                values.append(value)
        return sum(values) if values else None

    reader_calls = usage.get("answer_model_calls", usage.get("provider_invocations", usage.get("model_calls")))
    other_calls = usage.get("uncertainty_assessment_calls")
    if other_calls is None and isinstance(usage.get("model_calls"), int) and isinstance(reader_calls, int):
        other_calls = max(0, usage["model_calls"] - reader_calls)
    prompt_tokens = usage.get("provider_reported_prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = sum_trace_tokens("input_tokens")
    completion_tokens = usage.get("provider_reported_completion_tokens")
    if completion_tokens is None:
        completion_tokens = sum_trace_tokens("output_tokens")
    cols = st.columns(6)
    metrics = (
        ("Reader calls", reader_calls), ("Other model calls", other_calls),
        ("Prompt tokens", prompt_tokens), ("Completion tokens", completion_tokens),
        ("Provider time", usage.get("provider_latency_seconds")),
        ("Elapsed", result.get("elapsed_seconds")),
    )
    for col, (label, value) in zip(cols, metrics, strict=True):
        with col:
            rendered = _duration(value) if "time" in label.lower() or label == "Elapsed" else _number(value)
            st.metric(label, rendered)
    total_reported = usage.get("tokens")
    known_subtotal = usage.get("known_token_subtotal")
    st.caption(
        f"Total reported tokens: {_number(total_reported)} · "
        f"Known token subtotal: {_number(known_subtotal)} · "
        f"Retrieval latency: {_number(usage.get('retrieval_latency_seconds'), ' s')} · "
        f"Entity-selection latency: {_number(usage.get('entity_selection_latency_seconds',
                                                       _mapping(result.get('adaptive_details')).get('selection', {}).get('selection_latency_seconds')
                                                       if isinstance(_mapping(result.get('adaptive_details')).get('selection'), Mapping) else None), ' s')}"
    )
    estimate = usage.get("estimated_reader_required_tokens")
    if estimate is not None or usage.get("reader_budget_check") is not None:
        st.caption(f"Pre-call prompt-plus-output estimate: {_number(estimate)} (approximate) · "
                   f"Budget check: {usage.get('reader_budget_check', 'Unavailable')}")


def render_result(result: Mapping[str, Any], config: Mapping[str, Any], *, label: str = "Investigation") -> None:
    st.subheader(label)
    st.caption(f"Executed question: {result.get('question', 'Unavailable')} · "
        f"Model: {config.get('model', 'Unavailable')} · Strategy: {config.get('strategy', result.get('strategy', 'Unavailable'))} · "
        f"Retrieval: {config.get('initial_passages', 'N/A')} initial + {config.get('additional_passages', 'N/A')} additional · "
        f"Context: {config.get('context_records', 'N/A')} records / {config.get('context_bytes', 'N/A')} bytes")
    decision = status_label(result)
    if decision == "Operationally accepted":
        st.success(decision)
    elif decision in {"Budget exhausted", "Provider failure"}:
        st.warning(decision)
    elif decision == "Candidate rejected":
        st.error(decision)
    else:
        st.info(decision)
    if result.get("answer") is not None:
        st.markdown("#### Accepted answer candidate")
        st.write(result["answer"])
    else:
        st.markdown("#### No accepted answer")
    candidate = candidate_details(result)
    if isinstance(candidate, Mapping):
        raw_answer = candidate.get("answer")
        raw_status = candidate.get("validation_status", candidate.get("candidate_status"))
        st.caption(f"Candidate status: {raw_status or 'recorded in trace'}")
        if raw_answer not in (None, "null", "") and result.get("answer") is None:
            st.markdown("#### Rejected candidate")
            st.write(raw_answer)
        citations = candidate.get("citation_aliases", candidate.get("citations", []))
        if isinstance(citations, (list, tuple)) and citations:
            st.markdown("#### Citation references")
            st.write(", ".join(str(value) for value in citations))
            st.caption("These references identify evidence aliases. Citation validity does not establish semantic support or correctness.")
        if candidate.get("execution_status") == "provider_failure" and candidate.get("error"):
            message = str(candidate["error"])
            st.error(f"Provider reported: {message}")
            if "not found" in message.lower() and "model" in message.lower():
                st.info("Check the configured model name and whether it is already available to the selected provider. The Studio will not download it.")
    st.caption(
        f"Reason: `{result.get('reason_code', 'unavailable')}` — "
        f"{result.get('reason', 'No reason was recorded.') }"
    )
    details = _mapping(result.get("adaptive_details"))
    selection = _mapping(details.get("selection"))
    if result.get("strategy") == "initial_only":
        followup = "Initial-only configuration; no follow-up was requested."
    else:
        followup = actual_follow_up_behaviour(result)
    st.markdown("#### Retrieval decision")
    c1, c2, c3 = st.columns(3)
    c1.write(f"**Requested strategy**  \n`{result.get('strategy', 'unavailable')}`")
    c2.write(f"**Follow-up behavior**  \n{followup}")
    c3.write(f"**Selected entity**  \n{selection.get('selected_entity') or 'None recorded'}")
    if selection.get("entity_origin"):
        st.caption(f"Entity origin: {selection['entity_origin']}")
    if selection.get("origin_evidence_reference"):
        st.caption(f"Origin evidence: `{selection['origin_evidence_reference']}`")
    if selection.get("execution_fallback_reason") or selection.get("fallback_reason"):
        st.caption(f"Fallback: {selection.get('execution_fallback_reason') or selection.get('fallback_reason')}")
    evidences = evidence_rows(result)
    initial_count = sum(item.get("acquired_in_round") == 1 for item in evidences)
    additional_count = sum(item.get("acquired_in_round") == 2 for item in evidences)
    visible_count = sum(item.get("_visibility_status") == "Visible to reader" for item in evidences)
    st.markdown("#### Evidence and resources")
    st.caption(f"Initial passages: {initial_count} · Additional acquired: {additional_count} · "
               f"Reader-visible: {visible_count}")
    _resource_summary(result)
    st.caption("Operational acceptance is a structural result, not a correctness judgment. "
               "Citation validity does not establish semantic grounding.")
    st.download_button("Export investigation JSON", result_export(result, config),
                       file_name="investigation-result.json", mime="application/json",
                       key=f"export-{label.lower().replace(' ', '-')}-{id(result)}")


def _apply_preset() -> None:
    selected = st.session_state.get("demo_preset")
    preset = PRESETS.get(str(selected))
    if preset is None:
        return
    st.session_state["studio_question"] = preset["question"]
    st.session_state["_studio_question_widget"] = preset["question"]
    st.session_state["studio_strategy"] = preset["strategy"]


def _run_settings(config: StudioConfig, strategy: str) -> dict[str, Any]:
    value = config.to_dict()
    value["strategy"] = strategy
    value["additional_passages"] = 0 if strategy == "initial_only" else config.continuation_passages
    value.pop("continuation_passages", None)
    return value


def render_investigate(config: StudioConfig) -> None:
    st.title("Investigate")
    st.write("Run one bounded evidence investigation through the shared Investigator.")
    st.selectbox("Fictional demonstration preset", ["Custom", *PRESETS], key="demo_preset",
                 on_change=_apply_preset, help="Selecting a preset changes the question and suggested strategy only.")
    if "_studio_question_widget" not in st.session_state:
        st.session_state["_studio_question_widget"] = st.session_state.get("studio_question", "")
    st.text_area("Investigation question", key="_studio_question_widget", height=110,
                 on_change=_sync_widget, args=("studio_question", "_studio_question_widget"),
                 placeholder="Ask a question grounded in the selected corpus.")
    st.caption("A model call occurs only when you press Run investigation. No model is downloaded or started automatically.")
    if st.button("Run investigation", type="primary", width="stretch", key="run-investigation"):
        try:
            with st.spinner("Investigating evidence with the selected local reader…"):
                result = execute_investigation(st.session_state, config,
                    str(st.session_state.get("_studio_question_widget", "")),
                    provider_override=st.session_state.get("_studio_provider_override"))
            st.session_state["last_investigation"] = {
                "result": result, "configuration": _run_settings(config, config.strategy),
                "question": str(st.session_state["_studio_question_widget"]),
                "run_id": uuid.uuid4().hex, "status": "completed",
            }
            st.session_state.pop("last_investigation_error", None)
        except Exception as exc:
            st.session_state["last_investigation_error"] = str(exc)
            st.error("Investigation could not be completed with this configuration.")
            with st.expander("Execution details"):
                st.code(str(exc))
    error = st.session_state.get("last_investigation_error")
    if error and st.session_state.get("last_investigation"):
        st.warning("The latest run failed. The completed result below is from the previous execution.")
    if error and not st.session_state.get("last_investigation"):
        st.error(f"No completed result is available: {error}")
    saved = st.session_state.get("last_investigation")
    if isinstance(saved, Mapping):
        current = _run_settings(config, config.strategy)
        is_current = saved.get("configuration") == current and saved.get("question") == st.session_state.get("studio_question")
        if not is_current:
            st.info("Showing the previous completed result. Current widgets have different settings.")
        render_result(_mapping(saved.get("result")), _mapping(saved.get("configuration")))


def _direct_run_choices() -> list[dict[str, Any]]:
    choices: list[dict[str, Any]] = []
    standard = st.session_state.get("last_investigation")
    if isinstance(standard, Mapping) and isinstance(standard.get("result"), Mapping):
        choices.append({"run_id": str(standard.get("run_id", "standard")),
            "label": f"Standard · {standard.get('question', 'question')} · {standard.get('configuration', {}).get('strategy', 'strategy')}",
            "question": standard.get("question"), "strategy": standard.get("configuration", {}).get("strategy"),
            "configuration": standard.get("configuration", {}), "result": standard["result"],
            "status": standard.get("status", "completed"), "source": "standard"})
    history = st.session_state.get("comparison_history", [])
    if isinstance(history, list):
        for compare_index, comparison in enumerate(history):
            if not isinstance(comparison, Mapping):
                continue
            for result_index, item in enumerate(comparison.get("results", [])):
                if not isinstance(item, Mapping) or not isinstance(item.get("result"), Mapping):
                    continue
                run_id = str(item.get("run_id", f"comparison-{compare_index}-{result_index}"))
                choices.append({"run_id": run_id,
                    "label": f"Compare {run_id[:8]} · {comparison.get('question', 'question')} · {item.get('strategy', 'strategy')}",
                    "question": comparison.get("question"), "strategy": item.get("strategy"),
                    "configuration": item.get("configuration", {}), "result": item["result"],
                    "status": item.get("status", "completed"), "source": "comparison"})
    return choices


def _select_direct_run(config: StudioConfig | None, view_name: str) -> dict[str, Any] | None:
    choices = _direct_run_choices()
    if not choices:
        return None
    by_id = {item["run_id"]: item for item in choices}
    selected = st.session_state.get("selected_run_id")
    if selected is not None and selected not in by_id:
        st.warning("The previously selected result is no longer in session history. Choose another saved run.")
        selected = None
    if selected is None:
        selected = choices[-1]["run_id"]
        st.session_state["selected_run_id"] = selected
    labels = {item["run_id"]: item["label"] for item in choices}
    current_label = labels[str(selected)]
    picked = st.selectbox(f"Result to inspect · {view_name}", list(labels.values()),
        index=list(labels.values()).index(current_label), key=f"inspect-run-{view_name.lower()}")
    selected_id = next(key for key, label in labels.items() if label == picked)
    st.session_state["selected_run_id"] = selected_id
    item = by_id[selected_id]
    current_question = (st.session_state.get("studio_question") if item.get("source") == "standard"
        else st.session_state.get("comparison_question_value"))
    stale = config is not None and (item.get("configuration") != _run_settings(config, str(item.get("strategy"))) or
        item.get("question") != current_question)
    st.caption(f"Question: {item.get('question')} · Strategy: {item.get('strategy')} · "
        f"Model: {_mapping(item.get('configuration')).get('model', 'Unavailable')} · "
        f"Status: {status_label(_mapping(item.get('result')))}")
    if stale:
        st.info("This is a saved result from an earlier question or configuration; current controls do not change it.")
    return item


def render_evidence(config: StudioConfig | None = None) -> None:
    st.title("Evidence")
    item = _select_direct_run(config, "Evidence")
    if item is None:
        st.info("Run an investigation or strategy comparison to inspect evidence.")
        return
    result, label = _mapping(item.get("result")), f"{item.get('source')} · {item.get('strategy')}"
    st.caption(f"Evidence from {label}. Acquired, retained and reader-visible states are distinct.")
    rows = evidence_rows(result)
    if not rows:
        st.info("No evidence records were returned.")
        return
    mode = st.selectbox("Evidence filter", ["All acquired", "Initial", "Additional",
        "Reader-visible", "Cited"], key="evidence-filter")
    filters = {
        "All acquired": lambda _: True,
        "Initial": lambda row: row.get("acquired_in_round") == 1,
        "Additional": lambda row: row.get("acquired_in_round") == 2,
        "Reader-visible": lambda row: row.get("_visibility_status") == "Visible to reader",
        "Cited": lambda row: row.get("_cited") is True,
    }
    filtered = [row for row in rows if filters[mode](row)]
    table_rows = [{"Citation": row.get("citation_alias") or "Unavailable",
        "Source": row.get("_source_title_display"), "Canonical passage": row.get("_canonical_display"),
        "Reader visibility": row.get("_visibility_status"), "Cited": row.get("_cited")}
        for row in filtered]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
    for index, row in enumerate(filtered, start=1):
        title = f"{row.get('citation_alias') or 'No alias'} · {row.get('_source_title_display')} · round {row.get('_round_display') or '?'}"
        with st.expander(title):
            st.write(row.get("content", "Unavailable passage text."))
            st.caption(f"Runtime identity: `{row.get('_runtime_display')}`")
            st.caption(f"Canonical passage: `{row.get('_canonical_display')}`")
            st.caption(f"Source document: `{row.get('source_document_identity') or 'Unavailable'}`")
            st.caption(f"Acquisition round: {row.get('_round_display') if row.get('_round_display') is not None else 'Unavailable'} · "
                f"Retrieval score: {_number(row.get('retrieval_score'))} · Retained: "
                f"{row.get('_retained_status') if row.get('_retained_status') is not None else 'Unavailable'}")
            st.caption(f"Reader-visible in calls: {row.get('reader_visible_in_calls', row.get('model_visible_in_calls', 'Unavailable'))}")
            if row.get("_cited"):
                st.success("Citation reference is associated with this passage. This is not a semantic-grounding judgment.")


def render_trace(config: StudioConfig | None = None) -> None:
    st.title("Trace")
    item = _select_direct_run(config, "Trace")
    if item is None:
        st.info("No completed run is available yet.")
        return
    result, label = _mapping(item.get("result")), f"{item.get('source')} · {item.get('strategy')}"
    st.caption(f"Recorded event order for {label}. Events are shown in saved list order.")
    events = trace_rows(result)
    if not events:
        st.info("This result has no recorded trace events.")
        return
    summary = [{"Order": index, "Event": event.get("event", "unavailable"),
        "Actor": event.get("actor", "unavailable"), "Status": event.get("outcome_code")
            or event.get("validation_outcome") or event.get("decision") or event.get("success"),
        "Purpose": event.get("purpose", "unavailable"), "Query": event.get("query") or "—",
        "Duration": event.get("reasoning_latency_seconds")}
        for index, event in enumerate(events, start=1)]
    st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
    for index, event in enumerate(events, start=1):
        with st.expander(f"{index:02d} · {event.get('event', 'event')} · {event.get('actor', 'unknown actor')}"):
            st.json(event, expanded=False)


def render_compare(config: StudioConfig) -> None:
    st.title("Compare strategies")
    st.write("Run a small, user-triggered functional comparison on one question. This is not a scientific benchmark.")
    if "_comparison_question_widget" not in st.session_state:
        initial = st.session_state.get("comparison_question_value")
        if not st.session_state.get("comparison_question_initialized"):
            initial = st.session_state.get("studio_question", "")
            st.session_state["comparison_question_value"] = initial
            st.session_state["comparison_question_initialized"] = True
        st.session_state["_comparison_question_widget"] = initial
    question = st.text_area("Comparison question", key="_comparison_question_widget",
        on_change=_apply_compare_prefill, height=90)
    strategies = st.multiselect("Strategies", list(STRATEGIES), default=["ordinary_continuation", "entity_conditioned"],
                                max_selections=3, key="comparison_strategies")
    if "initial_only" in strategies:
        st.caption("Initial-only uses zero additional passages; other selected strategies use the configured additional limit.")
    st.dataframe(pd.DataFrame([{"Strategy": strategy, "Initial passages": config.initial_passages,
        "Additional passages": 0 if strategy == "initial_only" else config.continuation_passages,
        "Model": config.model, "Generation limit": config.output_tokens} for strategy in strategies]),
        width="stretch", hide_index=True)
    with st.expander("Shared reader, context and resource settings"):
        st.json({"model": config.model, "context_records": config.context_records,
            "context_bytes": config.context_bytes, "generation_limit": config.output_tokens,
            "reader_call_budget": config.max_calls, "operation_budget": config.max_operations,
            "token_budget": config.max_tokens, "time_budget_seconds": config.max_seconds}, expanded=False)
    st.info(f"This action will request {len(strategies)} sequential investigation(s). Reader calls remain subject to the shared budget.")
    if st.button("Run selected comparison", type="primary", disabled=not 2 <= len(strategies) <= 3,
                 key="run-comparison"):
        run_record: dict[str, Any] = {"results": [], "question": question,
            "configuration": config.to_dict(), "requested_strategies": list(strategies),
            "run_id": uuid.uuid4().hex, "status": "running"}
        history = list(st.session_state.get("comparison_history", []))
        history.append(run_record)
        st.session_state["comparison_history"] = history
        for strategy in strategies:
            try:
                with st.spinner(f"Running {strategy}…"):
                    result = execute_investigation(st.session_state, config, question,
                        strategy=strategy,
                        provider_override=st.session_state.get("_studio_provider_override"))
                run_record["results"].append({"strategy": strategy, "result": result,
                    "configuration": _run_settings(config, strategy),
                    "run_id": uuid.uuid4().hex, "status": "completed"})
            except Exception as exc:
                run_record["results"].append({"strategy": strategy, "error": str(exc),
                    "configuration": _run_settings(config, strategy), "status": "failed",
                    "run_id": uuid.uuid4().hex})
            st.session_state["comparison_history"][-1] = run_record
        run_record["status"] = "completed" if all(item.get("status") == "completed"
            for item in run_record["results"]) else "partial_or_failed"
        st.session_state["comparison_history"][-1] = run_record
    history = st.session_state.get("comparison_history", [])
    if not isinstance(history, list) or not history:
        st.info("No comparison has been run in this session.")
        return
    current = history[-1]
    st.subheader("Most recent comparison")
    st.caption(f"Executed question: {current.get('question', 'Unavailable')} · Requested strategies: "
        f"{', '.join(str(value) for value in current.get('requested_strategies', []))} · "
        f"Model: {config.model} · Corpus: {config.corpus_sha256[:12]}")
    if current.get("question") != st.session_state.get("comparison_question_value") or \
            current.get("configuration") != config.to_dict():
        st.info("This saved comparison used an earlier question or configuration than the current controls.")
    rows = []
    for item in current.get("results", []):
        result_view = _mapping(item.get("result"))
        if result_view:
            evidences = evidence_rows(result_view)
            usage = _mapping(result_view.get("resource_usage"))
            selection = _mapping(_mapping(result_view.get("adaptive_details")).get("selection"))
            rows.append({"Strategy": item.get("strategy"), "Status": status_label(result_view),
                "Answer": result_view.get("answer") or "No accepted answer", "Citations": ", ".join(
                    str(value) for value in (_mapping(_mapping(result_view.get("adaptive_details")).get("reader_candidate")).get("citation_aliases", []))) or "Unavailable",
                "Initial": sum(row.get("acquired_in_round") == 1 for row in evidences),
                "Additional": sum(row.get("acquired_in_round") == 2 for row in evidences),
                "Visible": sum(row.get("_visibility_status") == "Visible to reader" for row in evidences),
                "Entity/fallback": selection.get("selected_entity") or selection.get("execution_fallback_reason") or "—",
                "Reader calls": usage.get("provider_invocations", usage.get("model_calls")),
                "Tokens": usage.get("tokens"), "Elapsed s": result_view.get("elapsed_seconds")})
        else:
            rows.append({"Strategy": item.get("strategy"), "Status": "Execution error", "Answer": item.get("error")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    for index, item in enumerate(current.get("results", []), start=1):
        if isinstance(item.get("result"), Mapping):
            render_result(item["result"], item.get("configuration", {}), label=str(item.get("strategy")))
        else:
            st.error(f"{item.get('strategy')}: {item.get('error')}")
    st.download_button("Export comparison JSON", comparison_export(current),
        file_name="investigation-comparison.json", mime="application/json",
        key=f"export-comparison-{len(history)}")


def render_uncertainty(config: StudioConfig) -> None:
    st.title("Uncertainty Lab")
    st.info("This is a separate requirement-guided investigation with its own retrieval and model calls. "
            "It does not necessarily assess the evidence shown in the main investigation.")
    st.caption("Coverage indicates apparent evidence support. It is not semantic correctness or a calibrated probability.")
    if "_diagnostic_question_widget" not in st.session_state:
        initial = st.session_state.get("diagnostic_question_value")
        if not st.session_state.get("diagnostic_question_initialized"):
            initial = st.session_state.get("studio_question", "")
            st.session_state["diagnostic_question_value"] = initial
            st.session_state["diagnostic_question_initialized"] = True
        st.session_state["_diagnostic_question_widget"] = initial
    question = st.text_area("Diagnostic question", key="_diagnostic_question_widget",
        on_change=_apply_diagnostic_prefill, height=90)
    st.caption("The existing diagnostic retains its historical 24-record / 12,000-byte evidence context.")
    st.warning("This diagnostic can make an answer-reader call, requirement decomposition, coverage assessment, and possibly follow-up retrieval plus another answer call. It uses more local compute than a standard fixed investigation; model/provider usage still applies.")
    b1, b2 = st.columns(2)
    with b1:
        diag_calls = st.slider("Diagnostic model-call budget", 1, 8,
            key="diagnostic_max_calls", help="At least 3 calls are needed to attempt answer, decomposition and coverage.")
        diag_ops = st.slider("Diagnostic operation budget", 0, 32, key="diagnostic_max_operations")
    with b2:
        diag_tokens = st.number_input("Diagnostic token budget", min_value=0, max_value=100_000,
            step=1000, key="diagnostic_max_tokens")
        diag_seconds = st.number_input("Diagnostic time budget (seconds)", min_value=0.0,
            max_value=3600.0, step=30.0, key="diagnostic_max_seconds")
    st.caption(f"Effective diagnostic budget: {diag_calls} model calls · {diag_ops} operations · "
        f"{diag_tokens:,} tokens · {diag_seconds:g} seconds. Minimum to reach both assessment stages: 3 calls and 4 operations.")
    if st.button("Run requirement and coverage diagnostic", type="primary", key="run-diagnostic"):
        attempt_id = uuid.uuid4().hex
        attempt = {"run_id": attempt_id, "question": question,
            "configuration": diagnostic_snapshot(config, question, max_calls=diag_calls,
                max_operations=diag_ops, max_tokens=diag_tokens, max_seconds=diag_seconds),
            "status": "running"}
        st.session_state["diagnostic_attempt"] = attempt
        try:
            if diag_calls < 3 or diag_ops < 4:
                raise ValueError("Increase the diagnostic budget to at least 3 model calls and 4 operations to attempt requirement decomposition and coverage.")
            with st.spinner("Running the separate structured diagnostic…"):
                diagnostic = execute_uncertainty_diagnostic(st.session_state, config, question,
                    provider_override=st.session_state.get("_studio_provider_override"),
                    max_calls=diag_calls, max_operations=diag_ops,
                    max_tokens=diag_tokens, max_seconds=diag_seconds)
            st.session_state["diagnostic_result"] = {
                "result": diagnostic, "configuration": attempt["configuration"], "question": question,
                "run_id": attempt_id, "status": "completed",
            }
            attempt["status"] = "completed"
            st.session_state.pop("diagnostic_error", None)
        except Exception as exc:
            attempt["status"] = "failed"
            attempt["error"] = str(exc)
            st.session_state["diagnostic_error"] = {"run_id": attempt_id, "question": question,
                "configuration": attempt["configuration"], "error": str(exc), "status": "failed"}
            st.error("The optional diagnostic could not be completed.")
            with st.expander("Diagnostic details"):
                st.code(str(exc))
        st.session_state["diagnostic_attempt"] = attempt
    saved = st.session_state.get("diagnostic_result")
    failed = st.session_state.get("diagnostic_error")
    if isinstance(failed, Mapping):
        st.error(f"Latest diagnostic attempt failed for: {failed.get('question')}")
        st.caption(f"Executed diagnostic settings: model { _mapping(failed.get('configuration')).get('model', 'Unavailable') } · "
            f"budget {_mapping(failed.get('configuration')).get('resource_budget', {})}")
        st.code(str(failed.get("error", "No error detail was recorded.")))
        if isinstance(saved, Mapping):
            st.warning("A previous successful diagnostic is preserved below; it is not the result of the failed latest attempt.")
    if not isinstance(saved, Mapping):
        if not isinstance(failed, Mapping):
            st.info("The diagnostic is disabled until you press its run button.")
        return
    result = _mapping(saved.get("result"))
    snapshot = _mapping(saved.get("configuration"))
    st.caption(f"Executed question: {saved.get('question', 'Unavailable')} · "
        f"Model: {snapshot.get('model', 'Unavailable')} · Type: {snapshot.get('diagnostic_type', 'Unavailable')} · "
        f"Budget: {snapshot.get('resource_budget', 'Unavailable')}")
    if saved.get("question") != st.session_state.get("diagnostic_question_value") or \
            snapshot.get("model") != config.model or snapshot.get("corpus_sha256") != config.corpus_sha256:
        st.info("This is a saved diagnostic from an earlier question or configuration.")
    details = _mapping(result.get("adaptive_details"))
    decomp_available = details.get("requirement_decomposition_available") is True
    coverage_available = details.get("coverage_available") is True
    status = "Assessment successful" if decomp_available and coverage_available else (
        "Assessment incomplete" if decomp_available else "Assessment unavailable")
    st.subheader(status)
    st.caption(f"Requirement decomposition: {'completed' if decomp_available else 'unavailable'} · "
        f"Coverage assessment: {'completed' if coverage_available else 'incomplete or unavailable'}")
    calls = details.get("coverage_calls", [])
    if isinstance(calls, list):
        blocked = [row.get("status") for row in calls if isinstance(row, Mapping) and "budget" in str(row.get("status", ""))]
        if blocked:
            st.warning(f"Assessment stopped by its budget: {', '.join(str(value) for value in blocked)}")
        with st.expander("Requirement and coverage stage records"):
            st.json(calls, expanded=False)
    st.caption(f"Policy reason: {details.get('policy_reason', 'Unavailable')}")
    requirements = diagnostic_requirements(result)
    if requirements:
        table = [{"Requirement": row.get("information_need", "Unavailable"),
            "Status": _mapping(row.get("coverage_assessment")).get("status", "Unassessed"),
            "Evidence references": ", ".join(str(x) for x in _mapping(row.get("coverage_assessment")).get("evidence_ids", []))}
            for row in requirements]
        st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
    else:
        st.warning("No validated requirements were recorded.")
    diagnostic_evidence = result.get("evidence", [])
    if isinstance(diagnostic_evidence, list):
        with st.expander(f"Diagnostic evidence ({len(diagnostic_evidence)})"):
            for item in diagnostic_evidence:
                if not isinstance(item, Mapping):
                    continue
                reference = _mapping(item.get("reference"))
                st.markdown(f"**Diagnostic reference:** `{item.get('evidence_id', 'Unavailable')}` · "
                            f"round {item.get('acquired_round', 'Unavailable')}")
                st.caption(f"Record key: {reference.get('record_key', 'Unavailable')}")
                st.write(item.get("content", "Unavailable"))
    _resource_summary(result)
    st.download_button("Export diagnostic JSON", result_export(result, snapshot),
        file_name="uncertainty-diagnostic.json", mime="application/json", key="export-diagnostic")


def render_about() -> None:
    st.title("Research context")
    st.write("The Studio demonstrates the completed research implementation; live examples are not benchmark runs.")
    st.markdown(
        "On 400 fresh HotpotQA bridge questions with pooled supplied contexts, entity-conditioned continuation "
        "improved lexical F1 by approximately **.048** over ordinary continuation (grouped 95% interval "
        "**[.026, .072]**) at approximately **3.1% additional elapsed time**. These are historical benchmark results, "
        "not results from this application. Initial-only remains a lower-reader-cost configuration. Structured "
        "requirement coverage predicted annotated-support completeness in prior work, but did not establish calibrated "
        "correctness uncertainty. No adaptive stopping policy has been validated. Human semantic assessment remains pending."
    )
    st.caption("One dataset family, one reader configuration, pooled supplied contexts and lexical metrics. "
               "No claim of general semantic superiority, unrestricted open-domain performance, financial-crime effectiveness, "
               "or calibrated answer correctness is supported.")
