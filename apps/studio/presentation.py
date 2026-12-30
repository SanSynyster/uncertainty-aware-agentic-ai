"""Pure result adapters shared by the Studio views and tests."""

from __future__ import annotations

import json
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit


def trace_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    trace = result.get("trace")
    if isinstance(trace, Mapping):
        events = trace.get("events")
        return [dict(event) for event in events if isinstance(event, Mapping)] \
            if isinstance(events, list) else []
    return [dict(event) for event in trace if isinstance(event, Mapping)] if isinstance(trace, list) else []


def status_label(result: Mapping[str, Any]) -> str:
    if result.get("decision") == "ACT" and result.get("answer") is not None:
        return "Operationally accepted"
    reason = str(result.get("reason_code", ""))
    details = result.get("adaptive_details")
    details = details if isinstance(details, Mapping) else {}
    if details.get("budget_failure") or details.get("budget_exhausted"):
        return "Budget exhausted"
    trace = trace_rows(result)
    if any("budget" in str(event.get("outcome_code", event.get("failure_code", ""))).lower()
           for event in trace):
        return "Budget exhausted"
    candidate = details.get("reader_candidate") or details.get("initial_candidate")
    candidate = candidate if isinstance(candidate, Mapping) else {}
    if "budget" in reason:
        return "Budget exhausted"
    if candidate.get("execution_status") == "provider_failure" or "provider_failure" in reason:
        return "Provider failure"
    if candidate.get("validation_status") not in (None, "valid_visible_citations", "candidate_unavailable"):
        return "Candidate rejected"
    if result.get("answer") is None:
        return "Answer unavailable"
    return "Candidate rejected"


def candidate_details(result: Mapping[str, Any]) -> Mapping[str, Any] | None:
    adaptive = result.get("adaptive_details")
    adaptive = adaptive if isinstance(adaptive, Mapping) else {}
    for key in ("reader_candidate", "initial_candidate", "follow_up_candidate"):
        value = adaptive.get(key)
        if isinstance(value, Mapping):
            return value
    for event in reversed(trace_rows(result)):
        raw = event.get("raw_model_output")
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, Mapping):
                return parsed
    return None


def evidence_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    resources = result.get("resource_usage")
    resources = resources if isinstance(resources, Mapping) else {}
    reader_invoked = int(resources.get("provider_invocations", resources.get("model_calls", 0)) or 0) > 0
    claims = result.get("claims")
    cited: set[str] = set()
    if isinstance(claims, list):
        for claim in claims:
            if not isinstance(claim, Mapping):
                continue
            references = claim.get("references", [])
            for reference in references if isinstance(references, list) else []:
                if isinstance(reference, Mapping) and isinstance(reference.get("record_key"), str):
                    cited.add(reference["record_key"])
    details = result.get("adaptive_details")
    details = details if isinstance(details, Mapping) else {}
    candidate = details.get("reader_candidate")
    if not isinstance(candidate, Mapping):
        candidate = details.get("initial_candidate")
    candidate_citations = candidate.get("citation_aliases", candidate.get("citations", [])) \
        if isinstance(candidate, Mapping) else []
    aliases = {str(value) for value in candidate_citations if isinstance(value, str)} \
        if isinstance(candidate_citations, (list, tuple)) else set()

    for source in result.get("evidence", []) if isinstance(result.get("evidence"), list) else []:
        if not isinstance(source, Mapping):
            continue
        row = dict(source)
        reference = row.get("reference")
        reference = reference if isinstance(reference, Mapping) else {}
        canonical = row.get("canonical_passage_id")
        title = row.get("source_title") or row.get("source_document_identity") or reference.get("record_key")
        visible_calls = row.get("reader_visible_in_calls")
        if visible_calls is None:
            visible_calls = row.get("model_visible_in_calls")
        is_visible = isinstance(visible_calls, (list, tuple)) and len(visible_calls) > 0
        if not reader_invoked:
            visibility_status = "Reader not invoked"
        elif is_visible:
            visibility_status = "Visible to reader"
        elif visible_calls is None:
            visibility_status = "Unavailable"
        else:
            visibility_status = "Not visible to reader"
        row["_source_title_display"] = title if isinstance(title, str) else "Unavailable"
        row["_canonical_display"] = canonical if isinstance(canonical, str) else "Unavailable"
        row["_runtime_display"] = row.get("runtime_evidence_id", row.get("evidence_id", "Unavailable"))
        row["_round_display"] = row.get("acquired_in_round")
        row["_visibility_status"] = visibility_status
        row["_retained_status"] = row.get("retained_in_final_context",
            row.get("retained_in_retrieval_context", None))
        alias = row.get("citation_alias")
        row["_cited"] = (alias in aliases if isinstance(alias, str) and aliases else
                          str(reference.get("record_key", "")) in cited)
        rows.append(row)
    return rows


def actual_follow_up_behaviour(result: Mapping[str, Any]) -> str:
    strategy = str(result.get("strategy", "unknown"))
    if strategy == "initial_only":
        return "No follow-up was requested."
    details = result.get("adaptive_details")
    details = details if isinstance(details, Mapping) else {}
    selection = details.get("selection")
    selection = selection if isinstance(selection, Mapping) else {}
    events = trace_rows(result)
    followups = [event for event in events if event.get("acquisition_round") == 2]
    if not followups and sum(event.get("event") == "tool_call" for event in events) > 1:
        followups = [event for event in events if event.get("event") == "tool_call"][1:]
    additional = [row for row in evidence_rows(result) if row.get("acquired_in_round") == 2]
    selected = selection.get("selected_entity")
    failure = details.get("follow_up_retrieval_failure")
    fallback = details.get("budget_failure") or selection.get("execution_fallback_reason") \
        or selection.get("fallback_reason")
    if not followups and not additional:
        if selected:
            reason = f" ({fallback})" if isinstance(fallback, str) and fallback else ""
            return f"Entity selected ({selected}), but no follow-up call was made{reason}."
        return str(fallback) if isinstance(fallback, str) and fallback else "Follow-up was not attempted."
    if failure:
        return f"Follow-up retrieval failed: {failure}"
    if not additional:
        return "Follow-up ran and returned no additional unique passages."
    retained = [row for row in additional if row.get("_retained_status") is True]
    if not retained:
        return "Additional passages were acquired but excluded by context limits."
    if strategy == "ordinary_continuation":
        return "Ordinary continuation retrieved additional evidence using the original question."
    if selected:
        return f"Entity-conditioned follow-up used {selected}."
    return "Ordinary continuation fallback retrieved additional evidence."


def result_export(result: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    def redact_endpoint(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        try:
            parsed = urlsplit(value)
            host = parsed.hostname
            if host is None:
                return "configured endpoint (details omitted)"
            netloc = host if parsed.port is None else f"{host}:{parsed.port}"
            return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
        except ValueError:
            return "configured endpoint (details omitted)"

    safe_config = dict(config)
    safe_config.pop("corpus_path", None)
    original_endpoint = safe_config.get("endpoint")
    if "endpoint" in safe_config:
        safe_config["endpoint"] = redact_endpoint(safe_config["endpoint"])

    safe_endpoint = safe_config.get("endpoint")

    def sanitize(value: Any, key: str = "") -> Any:
        if key.lower() in {"corpus_path", "local_path", "password", "api_key", "access_token"}:
            return "[redacted]"
        if isinstance(value, Mapping):
            return {str(child_key): sanitize(child_value, str(child_key))
                    for child_key, child_value in value.items() if str(child_key) != "corpus_path"}
        if isinstance(value, (list, tuple)):
            return [sanitize(child) for child in value]
        if isinstance(value, str) and isinstance(original_endpoint, str) and original_endpoint:
            clean = str(safe_endpoint)
            value = value.replace(original_endpoint, clean)
            if "@" in value and value.startswith(("http://", "https://")):
                value = str(redact_endpoint(value))
        return value

    safe_result = sanitize(dict(result))
    return json.dumps({"schema_version": "uaai-investigation-studio-export-v1",
                       "configuration": safe_config, "result": safe_result},
                      ensure_ascii=False, sort_keys=True, indent=2, default=str)


def comparison_export(comparison: Mapping[str, Any]) -> str:
    safe_results: list[dict[str, Any]] = []
    for item in comparison.get("results", []) if isinstance(comparison.get("results"), list) else []:
        if not isinstance(item, Mapping):
            continue
        result = item.get("result")
        config = _mapping_for_export(item.get("configuration"))
        if isinstance(result, Mapping):
            safe = json.loads(result_export(result, config))
            safe_results.append({"strategy": item.get("strategy"), **safe})
        else:
            safe_config = json.loads(result_export({}, config))["configuration"]
            safe_results.append({"strategy": item.get("strategy"), "configuration": safe_config,
                                 "error": "Execution failed; details are available in the application."})
    return json.dumps({"schema_version": "uaai-investigation-comparison-v1",
        "question": comparison.get("question"), "requested_strategies": comparison.get("requested_strategies"),
        "results": safe_results}, ensure_ascii=False, sort_keys=True, indent=2, default=str)


def _mapping_for_export(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def diagnostic_requirements(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    details = result.get("adaptive_details")
    if not isinstance(details, Mapping):
        return []
    requirements = details.get("requirements")
    coverage = details.get("coverage")
    requirement_rows = [dict(item) for item in requirements if isinstance(item, Mapping)] \
        if isinstance(requirements, list) else []
    coverage_by_id = {str(item.get("requirement_id")): dict(item) for item in coverage
                      if isinstance(item, Mapping)} if isinstance(coverage, list) else {}
    return [{**item, "coverage_assessment": coverage_by_id.get(str(item.get("requirement_id")))}
            for item in requirement_rows]
