"""Provider-agnostic evidence-grounded reasoning contract."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, cast

from .contracts import DecisionAction
from .evidence_context import EvidenceContext
from .providers import LLMProvider, LocalProviderError, ProviderRequest
from .validation import DecisionReport, EvidenceValidator, ValidatedClaim

REASONING_PROMPT_VERSION = "evidence-grounded-json-v1"
REASONING_SYSTEM_PROMPT = (
    "Return ONLY one compact JSON object matching the schema. No markdown or reasoning. "
    "Use empty arrays and strings when not applicable. Keep explanation and uncertainty under 12 words. "
    "Use only aliases in evidence_context. ACT claims require citations; otherwise use DEFER, "
    "ACQUIRE_INFORMATION, or ESCALATE."
)
INVESTIGATOR_FIXED_PROMPT_VERSION = "investigator-fixed-v1"
INVESTIGATOR_ITERATIVE_PROMPT_VERSION = "investigator-iterative-v1"
UNCERTAINTY_ACQUISITION_PROMPT_V1_VERSION = "investigator-uncertainty-acquisition-v1"
UNCERTAINTY_ACQUISITION_PROMPT_VERSION = "investigator-uncertainty-acquisition-v2"
PROVISIONAL_CANDIDATE_PROMPT_VERSION = "investigator-provisional-candidate-v2"
MINIMAL_CANDIDATE_PROMPT_VERSION = "investigator-minimal-candidate-v1"
INVESTIGATOR_FIXED_SYSTEM_PROMPT = (
    "Return ONLY one compact JSON object matching the schema. No markdown or reasoning. "
    "Use empty arrays and strings when not applicable. Keep explanation and uncertainty under 12 words. "
    "Use only aliases in evidence_context. ACT claims require citations. Choose ACT when the visible evidence "
    "supports a concise direct answer; otherwise choose DEFER. ESCALATE when human review is needed. "
    "This investigation uses only the evidence already retrieved. "
    "Do not make categorical factual claims beyond the visible evidence."
)
INVESTIGATOR_ITERATIVE_SYSTEM_PROMPT = (
    "Return ONLY one compact JSON object matching the schema. No markdown or reasoning. "
    "Use empty arrays and strings when not applicable. Keep explanation and uncertainty under 12 words. "
    "Use only aliases in evidence_context. ACT claims require citations. Choose ACT when the visible evidence "
    "supports a concise direct answer; otherwise choose DEFER or ESCALATE. If one specific additional record "
    "could resolve an evidence gap, choose ACQUIRE_INFORMATION and give one concise retrieval request. "
    "Do not make categorical factual claims beyond the visible evidence."
)
UNCERTAINTY_ACQUISITION_SYSTEM_PROMPT = (
    "Return only one compact JSON object matching the schema. Do not provide hidden reasoning or markdown. "
    "Give one concise candidate answer in a single ACT claim and cite only visible evidence aliases. "
    "Choose DEFER when the visible records do not establish an answer, or ESCALATE when human review is needed. "
    "After the answer, report your own probability from 0 to 1 that this proposed answer is correct. "
    "This is a self-reported estimate, not a calibrated probability. If there is no candidate answer, leave it null. "
    "Optionally give a short uncertainty category and a concise evidence-based reason. Do not reveal chain of thought."
)
UNCERTAINTY_ACQUISITION_SYSTEM_PROMPT_V2 = (
    "Return only one compact JSON object matching the schema. No markdown or hidden reasoning. "
    "Give one short candidate answer in one ACT claim and cite only visible evidence aliases. "
    "Choose DEFER when visible records do not establish an answer, or ESCALATE when human review is needed. "
    "Keep the explanation to at most 12 words. Report your own probability from 0 to 1 that a proposed "
    "answer is correct; this is not calibrated. Use null when no answer is proposed. "
    "If useful, set one short uncertainty category and a reason of at most 8 words."
)
PROVISIONAL_CANDIDATE_SYSTEM_PROMPT_V2 = (
    "Return one compact JSON object matching the schema. Do not provide hidden reasoning or markdown. "
    "Give a concise provisional candidate answer when a meaningful answer can be proposed, even if some "
    "uncertainty remains; use null when no meaningful candidate can be proposed. Cite only evidence aliases "
    "visible in this request. The candidate is an internal observation, not automatically an accepted answer. "
    "Report candidate-specific probability from 0 to 1, or null when candidate is null. Separately recommend "
    "ACT, DEFER, or ESCALATE. Choose ACT when visible evidence supports a concise direct answer. For a comparison, "
    "identify the alternatives, compare the requested property, and select a supported alternative when possible. "
    "Do not repeat the question or combine mutually contradictory alternatives as one answer. This setting has no "
    "follow-up retrieval action. Give only a concise uncertainty/action rationale."
)
MINIMAL_CANDIDATE_SYSTEM_PROMPT_V1 = (
    "Return one compact JSON object matching the schema, with no markdown or hidden reasoning. Give a concise, "
    "responsive best-effort answer grounded in the visible evidence, and cite only aliases visible in this request. "
    "Use null when no meaningful candidate can be proposed. For a comparison, identify the alternatives, compare "
    "the requested property, and select a supported alternative when possible. Do not repeat the question or give "
    "mutually contradictory alternatives as one answer. This records an internal candidate only; it does not decide "
    "whether the candidate is accepted."
)
HISTORICAL_REASONING_PROMPT_SHA256 = hashlib.sha256(REASONING_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
INVESTIGATOR_PROMPTS = {
    INVESTIGATOR_FIXED_PROMPT_VERSION: INVESTIGATOR_FIXED_SYSTEM_PROMPT,
    INVESTIGATOR_ITERATIVE_PROMPT_VERSION: INVESTIGATOR_ITERATIVE_SYSTEM_PROMPT,
    UNCERTAINTY_ACQUISITION_PROMPT_V1_VERSION: UNCERTAINTY_ACQUISITION_SYSTEM_PROMPT,
    UNCERTAINTY_ACQUISITION_PROMPT_VERSION: UNCERTAINTY_ACQUISITION_SYSTEM_PROMPT_V2,
    PROVISIONAL_CANDIDATE_PROMPT_VERSION: PROVISIONAL_CANDIDATE_SYSTEM_PROMPT_V2,
    MINIMAL_CANDIDATE_PROMPT_VERSION: MINIMAL_CANDIDATE_SYSTEM_PROMPT_V1,
}
ACQUISITION_ELICITATION_PROMPT_VERSION = "acquisition-elicitation-package-v1"
ACQUISITION_ELICITATION_PROMPT_TEMPLATE = (
    "Return ONLY one compact JSON object matching the schema. No markdown or reasoning. "
    "Use empty arrays and strings when not applicable. Keep explanation and uncertainty under 12 words. "
    "Use only aliases in evidence_context. ACT claims require citations; otherwise use DEFER, "
    "ACQUIRE_INFORMATION, or ESCALATE.\n\n"
    "Additional records about this case may exist. {acquisition_opportunity} "
    "If the evidence currently visible to you is insufficient or materially ambiguous for a well-supported answer, "
    "choose ACQUIRE_INFORMATION and provide exactly one concise requested_evidence string naming the record or "
    "information needed. Format example only: {\"requested_evidence\":[\"the record type and time period needed "
    "to resolve the open question\"]}. Do not request more evidence when the visible evidence is sufficient. "
    "Do not make categorical factual claims that go beyond the evidence visible to you."
)
ACQUISITION_ELICITATION_PROMPT_SHA256 = hashlib.sha256(
    ACQUISITION_ELICITATION_PROMPT_TEMPLATE.encode("utf-8")
).hexdigest()


def reasoning_system_prompt(prompt_variant: str, tool_calls: int) -> str:
    if prompt_variant == REASONING_PROMPT_VERSION:
        return REASONING_SYSTEM_PROMPT
    if prompt_variant in INVESTIGATOR_PROMPTS:
        return INVESTIGATOR_PROMPTS[prompt_variant]
    if prompt_variant != ACQUISITION_ELICITATION_PROMPT_VERSION:
        raise ValueError(f"Unknown reasoning prompt variant: {prompt_variant}")
    opportunity = {
        1: "One acquisition opportunity remains after this response.",
        2: "No acquisition opportunity remains after this response.",
    }.get(tool_calls)
    if opportunity is None:
        raise ValueError("Acquisition prompt requires evidence_context.tool_calls to be 1 or 2")
    return ACQUISITION_ELICITATION_PROMPT_TEMPLATE.replace("{acquisition_opportunity}", opportunity)


def build_reasoning_messages(objective: str, context: EvidenceContext, prompt_variant: str) -> list[dict[str, str]]:
    payload = context.as_prompt_payload()
    system_prompt = reasoning_system_prompt(prompt_variant, context.tool_calls)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps({"objective": objective, "evidence_context": payload}, sort_keys=True, separators=(",", ":"))},
    ]
REASONING_PROVIDER_SCHEMA_VERSION = "decision-report-provider-schema-v1"
REASONING_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": [action.value for action in DecisionAction]},
            "claims": {"type": "array", "items": {"type": "object", "properties": {"text": {"type": "string"}, "evidence_aliases": {"type": "array", "items": {"type": "string"}}}, "required": ["text", "evidence_aliases"], "additionalProperties": False}},
            "explanation": {"type": "string"},
            "requested_evidence": {"type": "array", "items": {"type": "string"}},
            "escalation_reason": {"type": "string"},
            "uncertainty": {"type": "object"}
        },
        "required": ["decision", "claims", "explanation", "requested_evidence", "escalation_reason", "uncertainty"],
        "additionalProperties": False
    }, separators=(",", ":")
)

# Ollama receives a deliberately compact schema.  The application still
# validates the richer decision contract below; keeping the provider schema
# small prevents Qwen3 from spending the generation budget narrating fields
# that are not applicable to the selected decision.
REASONING_PROVIDER_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": [action.value for action in DecisionAction]},
            "claims": {"type": "array", "items": {"type": "object", "properties": {"text": {"type": "string"}, "evidence_aliases": {"type": "array", "items": {"type": "string"}}}, "required": ["text", "evidence_aliases"], "additionalProperties": False}},
            "explanation": {"type": "string"},
            "requested_evidence": {"type": "array", "items": {"type": "string"}},
            "escalation_reason": {"type": "string"},
            "uncertainty": {"type": "string"},
        },
        "required": ["decision", "claims", "explanation", "requested_evidence", "escalation_reason", "uncertainty"],
        "additionalProperties": False,
    },
    separators=(",", ":"),
)

PROVISIONAL_CANDIDATE_SCHEMA_VERSION = "investigator-provisional-candidate-schema-v2"
PROVISIONAL_CANDIDATE_SCHEMA = json.dumps({
    "type": "object", "properties": {
        "provisional_candidate": {"type": ["string", "null"]},
        "candidate_citation_ids": {"type": "array", "items": {"type": "string"}},
        "self_reported_probability_correct": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "recommended_action": {"type": "string", "enum": ["ACT", "DEFER", "ESCALATE"]},
        "rationale": {"type": "string"},
    }, "required": ["provisional_candidate", "candidate_citation_ids",
                    "self_reported_probability_correct", "recommended_action", "rationale"],
    "additionalProperties": False,
}, separators=(",", ":"))
MINIMAL_CANDIDATE_SCHEMA_VERSION = "investigator-minimal-candidate-schema-v1"
MINIMAL_CANDIDATE_SCHEMA = json.dumps({"type": "object", "properties": {
    "candidate": {"type": ["string", "null"]},
    "citation_ids": {"type": "array", "items": {"type": "string"}},
}, "required": ["candidate", "citation_ids"], "additionalProperties": False}, separators=(",", ":"))


def reasoning_provider_schema(prompt_variant: str) -> str:
    """Return the versioned application schema; fixed mode cannot request retrieval."""
    if prompt_variant == PROVISIONAL_CANDIDATE_PROMPT_VERSION:
        return PROVISIONAL_CANDIDATE_SCHEMA
    if prompt_variant == MINIMAL_CANDIDATE_PROMPT_VERSION:
        return MINIMAL_CANDIDATE_SCHEMA
    if prompt_variant in {UNCERTAINTY_ACQUISITION_PROMPT_VERSION, UNCERTAINTY_ACQUISITION_PROMPT_V1_VERSION}:
        schema = json.loads(REASONING_PROVIDER_SCHEMA)
        schema["properties"]["decision"]["enum"] = [
            DecisionAction.ACT.value, DecisionAction.DEFER.value, DecisionAction.ESCALATE.value,
        ]
        schema["properties"]["uncertainty"] = {
            "type": "object",
            "properties": {
                "self_reported_probability_correct": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                "category": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["self_reported_probability_correct"],
            "additionalProperties": False,
        }
        return json.dumps(schema, separators=(",", ":"))
    if prompt_variant != INVESTIGATOR_FIXED_PROMPT_VERSION:
        return REASONING_PROVIDER_SCHEMA
    schema = json.loads(REASONING_PROVIDER_SCHEMA)
    schema["properties"]["decision"]["enum"] = [
        DecisionAction.ACT.value,
        DecisionAction.DEFER.value,
        DecisionAction.ESCALATE.value,
    ]
    return json.dumps(schema, separators=(",", ":"))


def estimate_prompt_size(messages: list[dict[str, str]], schema: str = REASONING_PROVIDER_SCHEMA) -> tuple[int, int]:
    """Return serialized prompt bytes and the documented byte-based token estimate."""
    prompt_bytes = len(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    prompt_bytes += len(schema.encode("utf-8"))
    return prompt_bytes, (prompt_bytes + 1) // 2


@dataclass(frozen=True)
class ProvisionalCandidate:
    answer: str | None
    citation_ids: tuple[str, ...]
    confidence: float | None
    confidence_status: str
    recommended_action: DecisionAction | None
    rationale: str
    citation_status: str


@dataclass(frozen=True)
class ReasoningResult:
    report: DecisionReport
    raw_output: str
    input_tokens: int | None
    output_tokens: int | None
    latency_seconds: float
    uncertainty: dict[str, Any]
    total_tokens: int | None = None
    token_usage_known: bool = False
    finish_reason: str = "unknown"
    provider_done_reason: str = ""
    rendered_prompt_sha256: str = ""
    estimated_prompt_tokens: int | None = None
    requested_output_tokens: int | None = None
    provisional_candidate: ProvisionalCandidate | None = None


class EvidenceGroundedReasoner:
    def __init__(self, provider: LLMProvider, validator: EvidenceValidator | None = None, max_output_tokens: int = 256,
                 prompt_variant: str = REASONING_PROMPT_VERSION) -> None:
        self.provider = provider
        self.validator = validator or EvidenceValidator()
        self.max_output_tokens = max_output_tokens
        self.prompt_variant = prompt_variant

    @property
    def prompt_content_sha256(self) -> str:
        prompt = reasoning_system_prompt(self.prompt_variant, 1)
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    @staticmethod
    def validate_no_question_echo(objective: str, report: DecisionReport) -> None:
        """Reject a candidate whose claim is a structural echo of the question."""
        if report.decision is DecisionAction.ACT and any(
            _normalise_answer(claim.text) == _normalise_answer(objective)
            for claim in report.claims
        ):
            raise ValueError("Candidate claim repeats the investigation question")

    def reason(
        self, objective: str, context: EvidenceContext, *,
        max_output_tokens: int | None = None, max_total_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ReasoningResult:
        import time

        messages = build_reasoning_messages(objective, context, self.prompt_variant)
        output_schema = reasoning_provider_schema(self.prompt_variant)
        rendered_request = json.dumps(
            {"messages": messages, "schema": output_schema},
            sort_keys=True, separators=(",", ":"),
        )
        rendered_prompt_sha256 = hashlib.sha256(rendered_request.encode("utf-8")).hexdigest()
        output_limit = self.max_output_tokens if max_output_tokens is None else min(self.max_output_tokens, max_output_tokens)
        if output_limit < 1:
            failure = ValueError("No reasoning output token budget remains")
            setattr(failure, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(failure, "provider_invoked", False)
            raise failure
        _, estimated_prompt_tokens = estimate_prompt_size(messages, output_schema)
        if max_total_tokens is not None and estimated_prompt_tokens + output_limit > max_total_tokens:
            failure = ValueError("Prompt budget estimate exceeds the investigation token budget")
            setattr(failure, "stage", "prompt_budget_rejected")
            setattr(failure, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(failure, "estimated_prompt_tokens", estimated_prompt_tokens)
            setattr(failure, "requested_output_tokens", output_limit)
            setattr(failure, "provider_invoked", False)
            raise failure
        context_limit = getattr(self.provider, "num_ctx", None)
        if isinstance(context_limit, int) and estimated_prompt_tokens + output_limit > context_limit:
            failure = ValueError("Prompt budget estimate exceeds the provider context window")
            setattr(failure, "stage", "prompt_budget_rejected")
            setattr(failure, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(failure, "estimated_prompt_tokens", estimated_prompt_tokens)
            setattr(failure, "requested_output_tokens", output_limit)
            setattr(failure, "provider_invoked", False)
            raise failure
        if timeout_seconds is not None and timeout_seconds <= 0:
            failure = ValueError("No investigation time remains for provider inference")
            setattr(failure, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(failure, "provider_invoked", False)
            raise failure
        started = time.perf_counter()
        try:
            response = self.provider.generate(ProviderRequest(
                "evidence-grounded reasoning", objective,
                {"messages": messages, "native_tools": False}, output_schema,
                output_limit, timeout_seconds,
            ))
        except (LocalProviderError, ValueError, TypeError, json.JSONDecodeError) as exc:
            provider_failure = RuntimeError(f"Reasoning provider failure: {exc}")
            failure_metadata = dict(getattr(exc, "metadata", {}))
            response_received = isinstance(failure_metadata.get("response_sha256"), str)
            prompt_count = _nonnegative_int(failure_metadata.get("prompt_eval_count"))
            output_count = _nonnegative_int(failure_metadata.get("eval_count"))
            provider_token_count = (prompt_count + output_count
                                    if prompt_count is not None and output_count is not None else None)
            setattr(provider_failure, "stage", getattr(exc, "stage", "provider"))
            setattr(provider_failure, "raw_output", getattr(exc, "raw_output", ""))
            setattr(provider_failure, "provider_metadata", failure_metadata)
            setattr(provider_failure, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(provider_failure, "provider_invoked", True)
            setattr(provider_failure, "provider_response_received", response_received)
            setattr(provider_failure, "provider_tokens", provider_token_count)
            setattr(provider_failure, "provider_usage_known", provider_token_count is not None)
            setattr(provider_failure, "provider_latency_seconds", time.perf_counter() - started)
            raise provider_failure from exc
        prompt_usage = _nonnegative_int(response.metadata.get("prompt_eval_count"))
        output_usage = _nonnegative_int(response.metadata.get("eval_count"))
        response_usage_known = (prompt_usage is not None and output_usage is not None) or response.tokens > 0
        if response.finish_reason == "length" or response.metadata.get("done_reason") in {"length", "max_tokens"}:
            failure = ValueError("Model output was truncated by a generation limit")
            setattr(failure, "stage", "generation_limit")
            setattr(failure, "raw_output", response.raw_output)
            proposal = response.structured.get("decision")
            setattr(failure, "model_proposal", proposal if isinstance(proposal, str) else None)
            requested = response.structured.get("requested_evidence")
            setattr(failure, "requested_evidence", list(requested) if isinstance(requested, list) and all(isinstance(v, str) for v in requested) else None)
            setattr(failure, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(failure, "provider_invoked", True)
            setattr(failure, "provider_response_received", True)
            setattr(failure, "provider_metadata", dict(response.metadata))
            setattr(failure, "provider_tokens", response.tokens)
            setattr(failure, "provider_usage_known", response_usage_known)
            setattr(failure, "provider_latency_seconds", time.perf_counter() - started)
            raise failure
        structured: dict[str, object] = dict(response.structured)
        provisional_record: ProvisionalCandidate | None = None
        if self.prompt_variant == MINIMAL_CANDIDATE_PROMPT_VERSION:
            raw_candidate = structured.get("candidate")
            raw_citations = structured.get("citation_ids")
            if (raw_candidate is not None and (not isinstance(raw_candidate, str) or not raw_candidate.strip())
                    or not isinstance(raw_citations, list)
                    or any(not isinstance(item, str) for item in raw_citations)):
                failure = ValueError("Malformed minimal-candidate response")
                setattr(failure, "stage", "response_validation")
                setattr(failure, "raw_output", response.raw_output)
                setattr(failure, "rendered_prompt_sha256", rendered_prompt_sha256)
                setattr(failure, "provider_invoked", True)
                setattr(failure, "provider_response_received", True)
                setattr(failure, "provider_metadata", dict(response.metadata))
                setattr(failure, "provider_tokens", response.tokens)
                setattr(failure, "provider_usage_known", response_usage_known)
                setattr(failure, "provider_latency_seconds", time.perf_counter() - started)
                raise failure
            if raw_candidate is None:
                citation_status = "not_applicable_no_candidate"
            elif not raw_citations:
                citation_status = "missing"
            else:
                try:
                    minimal_claim = self.validator.validate_alias_claim(raw_candidate, context.aliases, raw_citations)
                    citation_status = ("valid_visible" if minimal_claim.citation_ids_valid is True
                                       and minimal_claim.citations_visible is True else "invalid")
                except (TypeError, ValueError):
                    citation_status = "invalid"
            provisional_record = ProvisionalCandidate(
                answer=raw_candidate, citation_ids=tuple(raw_citations), confidence=None,
                confidence_status="not_requested", recommended_action=None, rationale="",
                citation_status=citation_status,
            )
            structured = {"decision": DecisionAction.DEFER.value, "claims": [],
                "explanation": "internal_candidate_observation_only", "requested_evidence": [],
                "escalation_reason": "", "uncertainty": {}}
        elif self.prompt_variant == PROVISIONAL_CANDIDATE_PROMPT_VERSION:
            raw_candidate = structured.get("provisional_candidate")
            raw_citations = structured.get("candidate_citation_ids")
            raw_action = structured.get("recommended_action")
            raw_confidence = structured.get("self_reported_probability_correct")
            raw_rationale = structured.get("rationale")
            if (raw_candidate is not None and (not isinstance(raw_candidate, str) or not raw_candidate.strip())
                    or not isinstance(raw_citations, list)
                    or any(not isinstance(item, str) for item in raw_citations)
                    or not isinstance(raw_action, str)
                    or raw_action not in {"ACT", "DEFER", "ESCALATE"}
                    or not isinstance(raw_rationale, str)):
                failure = ValueError("Malformed provisional-candidate response")
                setattr(failure, "stage", "response_validation")
                setattr(failure, "raw_output", response.raw_output)
                setattr(failure, "rendered_prompt_sha256", rendered_prompt_sha256)
                setattr(failure, "provider_invoked", True)
                setattr(failure, "provider_response_received", True)
                setattr(failure, "provider_metadata", dict(response.metadata))
                setattr(failure, "provider_tokens", response.tokens)
                setattr(failure, "provider_usage_known", response_usage_known)
                setattr(failure, "provider_latency_seconds", time.perf_counter() - started)
                raise failure
            confidence: float | None = None
            confidence_status = "unavailable"
            if raw_confidence is None:
                confidence_status = "unavailable" if raw_candidate is None else "missing"
            elif (isinstance(raw_confidence, (int, float)) and not isinstance(raw_confidence, bool)
                  and 0 <= float(raw_confidence) <= 1):
                confidence = float(raw_confidence)
                confidence_status = "valid_uncalibrated_self_report"
            else:
                confidence_status = "invalid"
            candidate_claim: ValidatedClaim | None = None
            if raw_candidate is None:
                citation_status = "not_applicable_no_candidate"
            elif not raw_citations:
                citation_status = "missing"
            else:
                try:
                    candidate_claim = self.validator.validate_alias_claim(
                        raw_candidate, context.aliases, raw_citations,
                    )
                    citation_status = ("valid_visible" if candidate_claim.citation_ids_valid is True
                                       and candidate_claim.citations_visible is True else "invalid")
                except (TypeError, ValueError):
                    citation_status = "invalid"
            recommended = DecisionAction(str(raw_action))
            final_action = recommended
            final_claims: list[dict[str, object]] = []
            explanation = raw_rationale
            if recommended is DecisionAction.ACT:
                is_echo = (isinstance(raw_candidate, str)
                           and _normalise_answer(raw_candidate) == _normalise_answer(objective))
                if candidate_claim is not None and citation_status == "valid_visible" and not is_echo:
                    final_claims = [{"text": candidate_claim.text,
                                     "evidence_aliases": list(raw_citations)}]
                else:
                    final_action = DecisionAction.DEFER
                    explanation = ("candidate_rejected_question_echo" if is_echo else
                                   "candidate_rejected_missing_or_invalid_citations")
            uncertainty_value = ({"self_reported_probability_correct": confidence,
                                  "confidence_status": confidence_status}
                                 if confidence is not None or raw_candidate is not None else {})
            provisional_record = ProvisionalCandidate(
                answer=raw_candidate, citation_ids=tuple(raw_citations), confidence=confidence,
                confidence_status=confidence_status, recommended_action=recommended,
                rationale=raw_rationale, citation_status=citation_status,
            )
            structured = {"decision": final_action.value, "claims": final_claims,
                          "explanation": explanation,
                          "requested_evidence": [],
                          "escalation_reason": raw_rationale if final_action is DecisionAction.ESCALATE else "",
                          "uncertainty": uncertainty_value}
        try:
            decision = DecisionAction(str(structured["decision"]))
            claims = []
            raw_claims = structured.get("claims", [])
            if not isinstance(raw_claims, list):
                raise ValueError("Malformed claims list")
            for item in raw_claims:
                if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not isinstance(item.get("evidence_aliases"), list):
                    raise ValueError("Malformed claim")
                claims.append(self.validator.validate_alias_claim(item["text"], context.aliases, item["evidence_aliases"]))
            raw_requested = structured.get("requested_evidence", [])
            if not isinstance(raw_requested, list) or any(not isinstance(value, str) for value in raw_requested):
                raise ValueError("Malformed requested evidence")
            report = DecisionReport(decision, tuple(claims), str(structured.get("explanation", "")), tuple(raw_requested), str(structured.get("escalation_reason", "")))
            report = self.validator.validate_decision_report(report)
            self.validate_no_question_echo(objective, report)
        except (KeyError, TypeError, ValueError) as exc:
            invalid = ValueError(f"Invalid evidence-grounded report: {exc}")
            setattr(invalid, "raw_output", response.raw_output)
            proposal = structured.get("decision")
            setattr(invalid, "model_proposal", proposal if isinstance(proposal, str) else None)
            requested = structured.get("requested_evidence")
            setattr(invalid, "requested_evidence", list(requested) if isinstance(requested, list) and all(isinstance(v, str) for v in requested) else None)
            setattr(invalid, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(invalid, "provider_invoked", True)
            setattr(invalid, "provider_response_received", True)
            setattr(invalid, "provider_metadata", dict(response.metadata))
            setattr(invalid, "provider_tokens", response.tokens)
            setattr(invalid, "provider_usage_known", response_usage_known)
            setattr(invalid, "provider_latency_seconds", time.perf_counter() - started)
            raise invalid from exc
        metadata = response.metadata
        raw_uncertainty = structured.get("uncertainty", {})
        if isinstance(raw_uncertainty, str):
            raw_uncertainty = {"summary": raw_uncertainty}
        if not isinstance(raw_uncertainty, dict):
            invalid = ValueError("Malformed uncertainty object")
            setattr(invalid, "raw_output", response.raw_output)
            proposal = structured.get("decision")
            setattr(invalid, "model_proposal", proposal if isinstance(proposal, str) else None)
            requested = structured.get("requested_evidence")
            setattr(invalid, "requested_evidence", list(requested) if isinstance(requested, list) and all(isinstance(v, str) for v in requested) else None)
            setattr(invalid, "rendered_prompt_sha256", rendered_prompt_sha256)
            setattr(invalid, "provider_invoked", True)
            setattr(invalid, "provider_response_received", True)
            setattr(invalid, "provider_metadata", dict(response.metadata))
            setattr(invalid, "provider_tokens", response.tokens)
            setattr(invalid, "provider_usage_known", response_usage_known)
            setattr(invalid, "provider_latency_seconds", time.perf_counter() - started)
            raise invalid
        prompt_count = _nonnegative_int(metadata.get("prompt_eval_count"))
        output_count = _nonnegative_int(metadata.get("eval_count"))
        if prompt_count is not None and output_count is not None:
            usage = prompt_count + output_count
            usage_known = True
        elif response.tokens > 0:
            usage = response.tokens
            usage_known = True
        else:
            usage = None
            usage_known = False
        return ReasoningResult(report, response.raw_output, prompt_count, output_count,
                               time.perf_counter() - started, cast(dict[str, Any], raw_uncertainty),
                               usage, usage_known, response.finish_reason,
                               str(metadata.get("done_reason", "")), rendered_prompt_sha256,
                               estimated_prompt_tokens, output_limit, provisional_record)


def _normalise_answer(value: str) -> str:
    """Normalize only exact question echoes; this is a structural guard."""
    return " ".join(value.casefold().strip().rstrip("?.! ").split())


def _nonnegative_int(value: object) -> int | None:
    if value in (None, "") or isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed is not None and parsed >= 0 else None
