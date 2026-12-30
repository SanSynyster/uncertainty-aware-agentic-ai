"""Versioned observation/interpretation/disposition reasoning contract."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from .contracts import DecisionAction
from .evidence_context import EvidenceContext
from .providers import LLMProvider, LocalProviderError, ProviderRequest
from .validation import EvidenceValidator, ValidatedClaim

REASONING_CONTRACT_V2 = "reasoning-contract-v2-observation-disposition"
REASONING_V2_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "observations": {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {"text": {"type": "string", "maxLength": 160}, "evidence_aliases": {"type": "array", "maxItems": 8, "items": {"type": "string"}}}, "required": ["text", "evidence_aliases"], "additionalProperties": False}},
        "interpretations": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {"text": {"type": "string", "maxLength": 160}, "evidence_aliases": {"type": "array", "maxItems": 8, "items": {"type": "string"}}}, "required": ["text", "evidence_aliases"], "additionalProperties": False}},
        "decision": {"type": "string", "enum": [action.value for action in DecisionAction]},
        "explanation": {"type": "string", "maxLength": 160},
        "requested_evidence": {"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 80}},
        "escalation_reason": {"type": "string", "maxLength": 160},
        "uncertainty": {"type": "string", "maxLength": 120}
    },
    "required": ["observations", "interpretations", "decision", "explanation", "requested_evidence", "escalation_reason", "uncertainty"],
    "additionalProperties": False
}, separators=(",", ":"))


@dataclass(frozen=True)
class RevisedReasoningReport:
    observations: tuple[ValidatedClaim, ...]
    interpretations: tuple[ValidatedClaim, ...]
    decision: DecisionAction
    explanation: str
    requested_evidence: tuple[str, ...]
    escalation_reason: str
    uncertainty: dict[str, Any]


@dataclass(frozen=True)
class RevisedReasoningResult:
    report: RevisedReasoningReport
    raw_output: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float


class RevisedEvidenceReasoner:
    """Reasoner where observation reporting does not imply ACT."""

    def __init__(self, provider: LLMProvider, validator: EvidenceValidator | None = None, max_output_tokens: int = 384) -> None:
        self.provider = provider
        self.validator = validator or EvidenceValidator()
        self.max_output_tokens = max_output_tokens

    def reason(self, objective: str, context: EvidenceContext) -> RevisedReasoningResult:
        payload = context.as_prompt_payload()
        messages = [
            {"role": "system", "content": "Return ONLY compact JSON. No reasoning or markdown. Separate direct OBSERVATIONS from INTERPRETATIONS and DECISION. Use max 2 observations, max 1 interpretation, each <=12 words. Explanation and uncertainty <=12 words. A direct observation alone does not justify ACT; use DEFER unless a limited disposition is supported. Never claim fraud, illicitness, intent or causality. Cite only provided aliases."},
            {"role": "user", "content": json.dumps({"contract_version": REASONING_CONTRACT_V2, "objective": objective, "evidence_context": payload}, sort_keys=True, separators=(",", ":"))},
        ]
        started = time.perf_counter()
        try:
            response = self.provider.generate(ProviderRequest("observation-disposition reasoning", objective, {"messages": messages, "native_tools": False}, REASONING_V2_SCHEMA, self.max_output_tokens))
        except (LocalProviderError, ValueError, TypeError, json.JSONDecodeError) as exc:
            failure = RuntimeError(f"Revised reasoning provider failure: {exc}")
            setattr(failure, "stage", getattr(exc, "stage", "provider"))
            setattr(failure, "raw_output", getattr(exc, "raw_output", ""))
            setattr(failure, "provider_metadata", getattr(exc, "metadata", {}))
            raise failure from exc
        try:
            observations = self._claims(response.structured.get("observations", []), context)
            interpretations = self._claims(response.structured.get("interpretations", []), context)
            decision = DecisionAction(str(response.structured["decision"]))
            requested = response.structured.get("requested_evidence", [])
            if not isinstance(requested, list):
                raise ValueError("Malformed requested evidence")
            uncertainty = response.structured.get("uncertainty", "")
            if not isinstance(uncertainty, str):
                raise ValueError("Uncertainty must be a string")
            report = RevisedReasoningReport(observations, interpretations, decision, str(response.structured.get("explanation", "")), tuple(str(value) for value in requested), str(response.structured.get("escalation_reason", "")), {"summary": uncertainty})
            self._validate(report)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid revised reasoning report: {exc}") from exc
        return RevisedReasoningResult(report, response.raw_output, int(response.metadata.get("prompt_eval_count") or 0), int(response.metadata.get("eval_count") or 0), time.perf_counter() - started)

    def _claims(self, raw: object, context: EvidenceContext) -> tuple[ValidatedClaim, ...]:
        if not isinstance(raw, list):
            raise ValueError("Malformed claims list")
        claims: list[ValidatedClaim] = []
        for item in raw:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not isinstance(item.get("evidence_aliases"), list):
                raise ValueError("Malformed claim")
            claims.append(self.validator.validate_alias_claim(item["text"], context.aliases, item["evidence_aliases"]))
        return tuple(claims)

    @staticmethod
    def _validate(report: RevisedReasoningReport) -> None:
        prohibited = ("fraud", "illicit", "criminal intent", "caused", "proof of")
        interpretation_text = " ".join(claim.text.lower() for claim in report.interpretations)
        if report.decision is DecisionAction.ACT:
            if not report.observations or not report.interpretations or any(not claim.references for claim in (*report.observations, *report.interpretations)):
                raise ValueError("ACT requires cited observations and a cited limited interpretation")
            if any(term in interpretation_text for term in prohibited):
                raise ValueError("ACT interpretation overstates evidence")
        elif report.decision is DecisionAction.ACQUIRE_INFORMATION:
            if not report.requested_evidence or not report.uncertainty["summary"].strip():
                raise ValueError("ACQUIRE_INFORMATION requires obtainable evidence and uncertainty")
        elif report.decision is DecisionAction.ESCALATE:
            if not report.escalation_reason.strip() or not report.observations:
                raise ValueError("ESCALATE requires grounded observations and a review reason")
        elif report.decision is DecisionAction.DEFER:
            if report.interpretations and any(not claim.references for claim in report.interpretations):
                raise ValueError("DEFER interpretations require references")
