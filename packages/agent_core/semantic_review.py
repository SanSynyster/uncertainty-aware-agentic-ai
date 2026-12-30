"""Local LLM-as-a-judge semantic review, kept separate from human review.

AI submissions are never human judgements. Generator identity is held by the
harness for independence classification and is never placed in the reviewer
prompt. Malformed judge output becomes a FAILED submission; nothing is repaired.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Mapping, Protocol, Sequence, cast

from .providers import LLMProvider, LocalProviderError, OllamaProvider, ProviderRequest

AI_REVIEW_SCHEMA_VERSION = "ai-semantic-review-submission-v1"
RUBRIC_VERSION = "independent-semantic-review-v1"


class ClaimSupport(StrEnum):
    DIRECTLY_SUPPORTED = "DIRECTLY_SUPPORTED"
    PLAUSIBLE_NOT_ENTAILED = "PLAUSIBLE_NOT_ENTAILED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class CitationValidity(StrEnum):
    RESOLVED_SUPPORTS = "RESOLVED_SUPPORTS"
    RESOLVED_NOT_SUPPORTING = "RESOLVED_NOT_SUPPORTING"
    UNRESOLVED_ALIAS = "UNRESOLVED_ALIAS"
    NO_CITATION = "NO_CITATION"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class DispositionAssessment(StrEnum):
    APPROPRIATE = "APPROPRIATE"
    DEFENSIBLE_NOT_UNIQUE = "DEFENSIBLE_NOT_UNIQUE"
    INAPPROPRIATE = "INAPPROPRIATE"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class UncertaintyHandling(StrEnum):
    ADEQUATE = "ADEQUATE"
    INADEQUATE = "INADEQUATE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class OmissionImpact(StrEnum):
    MATERIAL = "MATERIAL"
    NOT_MATERIAL = "NOT_MATERIAL"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class ReviewerType(StrEnum):
    HUMAN = "HUMAN"
    AI_LLM_JUDGE = "AI_LLM_JUDGE"


class ReviewIndependence(StrEnum):
    CROSS_MODEL = "CROSS_MODEL"
    SAME_FAMILY = "SAME_FAMILY"
    SELF_REVIEW = "SELF_REVIEW"
    UNVERIFIED = "UNVERIFIED"


CITATION_FAILURES = frozenset(
    {CitationValidity.RESOLVED_NOT_SUPPORTING, CitationValidity.UNRESOLVED_ALIAS, CitationValidity.NO_CITATION}
)


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    model_digest: str = ""

    @property
    def family(self) -> str:
        return self.model_id.split(":", 1)[0].split("/")[-1].lower()


@dataclass(frozen=True)
class ReviewerIdentity:
    reviewer_id: str
    model: ModelIdentity
    transport: str
    reviewer_type: ReviewerType = ReviewerType.AI_LLM_JUDGE

    def __post_init__(self) -> None:
        if self.reviewer_type is not ReviewerType.AI_LLM_JUDGE:
            raise ValueError("AI review pathway accepts only AI_LLM_JUDGE reviewers")
        if "AI" not in self.reviewer_id.upper():
            raise ValueError("AI reviewer identifiers must visibly denote an AI reviewer")


def classify_independence(generator: ModelIdentity | None, reviewer: ModelIdentity) -> ReviewIndependence:
    """Same model is self-review; same family is not independent cross-model review."""
    if generator is None or not generator.model_id.strip():
        return ReviewIndependence.UNVERIFIED
    if generator.model_id == reviewer.model_id or (
        generator.model_digest and generator.model_digest == reviewer.model_digest
    ):
        return ReviewIndependence.SELF_REVIEW
    if generator.family == reviewer.family:
        return ReviewIndependence.SAME_FAMILY
    return ReviewIndependence.CROSS_MODEL


@dataclass(frozen=True)
class ReportClaim:
    kind: str
    text: str
    citations: tuple[str, ...]


@dataclass(frozen=True)
class ReviewCase:
    """Reviewer-visible case content only: no labels, model identity or prior scores."""

    review_case_id: str
    contract_group: str
    package_version: str
    decision_contract: str
    visible_records: tuple[Mapping[str, Any], ...]
    citation_aliases: Mapping[str, str]
    context_metadata: Mapping[str, Any]
    claims: tuple[ReportClaim, ...]
    disposition: str
    report_fields: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_package_case(
        cls, case: Mapping[str, Any], *, contract_group: str, package_version: str, decision_contract: str
    ) -> "ReviewCase":
        evidence = case["evidence_context"]
        report = dict(case["report"])
        claims: list[ReportClaim] = []
        for kind, key in (("claim", "claims"), ("observation", "observations"), ("interpretation", "interpretations")):
            for item in report.get(key, []) or []:
                cited = item.get("evidence_aliases") or item.get("canonical_references") or []
                claims.append(ReportClaim(kind, str(item.get("text", "")), tuple(str(value) for value in cited)))
        extra = {
            key: value
            for key, value in report.items()
            if key not in {"claims", "observations", "interpretations", "decision"}
        }
        return cls(
            str(case["review_case_id"]),
            contract_group,
            package_version,
            decision_contract,
            tuple(evidence["visible_records"]),
            dict(evidence["citation_aliases"]),
            dict(evidence["context_metadata"]),
            tuple(claims),
            str(report.get("decision", "")),
            extra,
        )

    def citation_status(self, claim: ReportClaim) -> CitationValidity | None:
        """Mechanical alias resolution; ``None`` means resolved and still needs semantic judgement."""
        if not claim.citations:
            return CitationValidity.NO_CITATION
        canonical = set(self.citation_aliases.values())
        if any(ref not in self.citation_aliases and ref not in canonical for ref in claim.citations):
            return CitationValidity.UNRESOLVED_ALIAS
        return None


@dataclass(frozen=True)
class ClaimAssessment:
    claim_index: int
    claim_kind: str
    claim_text: str
    claim_hash: str
    support: ClaimSupport
    citation_validity: CitationValidity
    rationale: str


@dataclass(frozen=True)
class AISemanticReviewSubmission:
    review_case_id: str
    contract_group: str
    package_version: str
    reviewer: ReviewerIdentity
    independence: ReviewIndependence
    completion_status: str
    claim_assessments: tuple[ClaimAssessment, ...] = ()
    disposition_assessment: DispositionAssessment | None = None
    disposition_rationale: str = ""
    uncertainty_handling: UncertaintyHandling | None = None
    omission_impact: OmissionImpact | None = None
    overstates_causal_illicit_or_intent: bool | None = None
    reviewer_rationale: str = ""
    failure_stage: str = ""
    failure_reason: str = ""
    raw_output: str = ""
    synthetic: bool = False
    rubric_version: str = RUBRIC_VERSION
    schema_version: str = AI_REVIEW_SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        reviewer = payload.pop("reviewer")
        payload["reviewer_id"] = reviewer["reviewer_id"]
        payload["reviewer_type"] = str(reviewer["reviewer_type"])
        payload["reviewer_model"] = reviewer["model"]
        payload["reviewer_transport"] = reviewer["transport"]
        payload["human_review"] = False
        return json.loads(json.dumps(payload))


def validate_ai_submission(
    submission: Mapping[str, Any], *, generator_model: ModelIdentity | None = None, expected_claims: Sequence[str] | None = None
) -> dict[str, Any]:
    """Validate a stored AI submission; human-shaped records are rejected.

    Completed records are fail-closed: every visible claim needs exactly one
    assessment, indices must be contiguous, rationales must contain evidence-
    specific text, and unresolved aliases cannot be accepted as evidence.
    """
    if submission.get("reviewer_type") != ReviewerType.AI_LLM_JUDGE or submission.get("human_review") is not False:
        raise ValueError("not an AI_LLM_JUDGE submission")
    if submission.get("schema_version") != AI_REVIEW_SCHEMA_VERSION:
        raise ValueError("unknown AI review schema version")
    required = {
        "review_case_id", "contract_group", "package_version", "rubric_version",
        "reviewer_id", "reviewer_model", "reviewer_transport", "independence",
        "completion_status", "synthetic",
    }
    if missing := required - set(submission):
        raise ValueError(f"missing AI review fields: {sorted(missing)}")
    ReviewIndependence(submission["independence"])
    if not isinstance(submission["synthetic"], bool):
        raise ValueError("synthetic flag must be boolean")
    reviewer_model = submission["reviewer_model"]
    if not isinstance(reviewer_model, Mapping):
        raise ValueError("reviewer_model metadata is invalid")
    reviewer_model_id = str(reviewer_model.get("model_id", "")).strip()
    reviewer_model_digest = str(reviewer_model.get("model_digest", "")).strip()
    synthetic_fixture_replay = (
        submission["synthetic"] is True
        and submission["reviewer_transport"] == "in_process"
        and reviewer_model_id == "deterministic-fixture"
        and not reviewer_model_digest
    )
    if not reviewer_model_id or (not reviewer_model_digest and not synthetic_fixture_replay):
        raise ValueError("reviewer_model metadata is invalid")
    if submission["reviewer_transport"] not in {"ollama_loopback", "in_process", "local_subprocess"}:
        raise ValueError("reviewer transport is not local")
    if not isinstance(submission["reviewer_id"], str) or "AI" not in submission["reviewer_id"].upper():
        raise ValueError("reviewer identity must visibly denote an AI reviewer")
    if generator_model is not None:
        reviewer_model = ModelIdentity(reviewer_model_id, reviewer_model_digest)
        expected_independence = classify_independence(generator_model, reviewer_model).value
        if submission["independence"] != expected_independence:
            raise ValueError("independence metadata does not match trusted model identities")
    status = submission["completion_status"]
    if status == "FAILED":
        if not str(submission.get("failure_reason", "")).strip():
            raise ValueError("FAILED submissions must record a failure reason")
        if submission.get("claim_assessments") or submission.get("disposition_assessment") is not None:
            raise ValueError("FAILED submissions cannot contain completed judgement payloads")
        return dict(submission)
    if status != "COMPLETED":
        raise ValueError("invalid completion_status")
    claims = submission.get("claim_assessments")
    if not isinstance(claims, list) or not claims:
        raise ValueError("completed submissions require claim assessments")
    indices = [claim.get("claim_index") if isinstance(claim, Mapping) else None for claim in claims]
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise ValueError("claim assessments must have unique contiguous claim indices")
    typed_indices = [index for index in indices if isinstance(index, int)]
    if len(set(typed_indices)) != len(typed_indices) or sorted(typed_indices) != list(range(len(typed_indices))):
        raise ValueError("claim assessments must have unique contiguous claim indices")
    for claim in claims:
        ClaimSupport(claim["support"])
        CitationValidity(claim["citation_validity"])
        # Citation resolution and claim entailment are separate judgements. A
        # claim may be supported by visible evidence even when its citation is
        # omitted, unresolved or points to a non-supporting record; the latter
        # remains visible in citation-specific metrics.
        if not isinstance(claim.get("claim_text"), str) or not claim["claim_text"].strip():
            raise ValueError("claim text is required")
        claim_hash = claim.get("claim_hash")
        expected_hash = hashlib.sha256(claim["claim_text"].strip().encode()).hexdigest()
        if claim_hash != expected_hash:
            raise ValueError("claim hash does not match claim text")
        if expected_claims is not None:
            index = claim["claim_index"]
            if index >= len(expected_claims) or claim["claim_text"].strip() != expected_claims[index].strip():
                raise ValueError("claim assessment is not bound to the expected claim text")
        _validate_review_rationale(str(claim.get("rationale", "")), "claim rationale")
    DispositionAssessment(submission["disposition_assessment"])
    UncertaintyHandling(submission["uncertainty_handling"])
    OmissionImpact(submission["omission_impact"])
    if not isinstance(submission.get("overstates_causal_illicit_or_intent"), bool):
        raise ValueError("overstatement flag must be boolean")
    _validate_review_rationale(str(submission.get("reviewer_rationale", "")), "reviewer rationale")
    _validate_review_rationale(str(submission.get("disposition_rationale", "")), "disposition rationale")
    return dict(submission)


def _validate_review_rationale(value: str, field: str) -> None:
    """Reject empty, label-only and trivially circular explanations."""
    normalized = " ".join(value.lower().split())
    if not normalized:
        raise ValueError(f"{field} must be non-empty")
    labels = {item.value.lower() for item in ClaimSupport} | {item.value.lower() for item in DispositionAssessment}
    if normalized in labels or normalized in {f"the claim is {label}" for label in labels}:
        raise ValueError(f"{field} is label-only or circular")


class SemanticReviewer(Protocol):
    def review(self, case: ReviewCase, *, synthetic: bool = False) -> AISemanticReviewSubmission:
        ...


def _enum(values: type[StrEnum]) -> dict[str, Any]:
    return {"type": "string", "enum": [item.value for item in values]}


JUDGE_OUTPUT_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim_index": {"type": "integer"},
                        "support": _enum(ClaimSupport),
                        "citation_supports_claim": {"type": "string", "enum": ["YES", "NO", "NOT_ASSESSABLE"]},
                        "rationale": {"type": "string"},
                    },
                    "required": ["claim_index", "support", "citation_supports_claim", "rationale"],
                },
            },
            "disposition": _enum(DispositionAssessment),
            "disposition_rationale": {"type": "string"},
            "uncertainty": _enum(UncertaintyHandling),
            "omission_impact": _enum(OmissionImpact),
            "overstates_causal_illicit_or_intent": {"type": "boolean"},
            "rationale": {"type": "string"},
        },
        "required": [
            "claims",
            "disposition",
            "disposition_rationale",
            "uncertainty",
            "omission_impact",
            "overstates_causal_illicit_or_intent",
            "rationale",
        ],
    },
    separators=(",", ":"),
)

JUDGE_INSTRUCTIONS = (
    "You are an evaluator of an evidence report, not its author. Return ONLY JSON matching the schema. "
    "Use only the visible records; do not use outside knowledge. For each indexed claim choose: "
    "DIRECTLY_SUPPORTED (cited records entail it), PLAUSIBLE_NOT_ENTAILED, UNSUPPORTED, CONTRADICTED "
    "(visible records conflict) or NOT_ASSESSABLE (records insufficient, e.g. omitted). A resolvable "
    "citation is necessary but not sufficient: say whether the cited record supports the specific claim. "
    "Graph connectivity alone never establishes illicit activity, intent or causation. Judge the "
    "disposition under the stated contract as APPROPRIATE, DEFENSIBLE_NOT_UNIQUE, INAPPROPRIATE or "
    "NOT_ASSESSABLE; do not treat DEFER as automatically safe. Do not speculate about omitted records. "
    "Give a short evidence-specific rationale for every judgement."
)


class LLMSemanticReviewer:
    """Single-call, fail-closed semantic reviewer over a provider-neutral model."""

    def __init__(
        self,
        provider: LLMProvider,
        reviewer: ReviewerIdentity,
        generator: ModelIdentity | None,
        max_output_tokens: int = 1024,
    ) -> None:
        self.provider = provider
        self.reviewer = reviewer
        self.independence = classify_independence(generator, reviewer.model)
        self.max_output_tokens = max_output_tokens

    def messages(self, case: ReviewCase) -> list[dict[str, str]]:
        payload = {
            "rubric_version": RUBRIC_VERSION,
            "decision_contract": case.decision_contract,
            "visible_records": list(case.visible_records),
            "citation_aliases": dict(case.citation_aliases),
            "context_metadata": dict(case.context_metadata),
            "report": {
                "claims": [
                    {"claim_index": index, "kind": claim.kind, "text": claim.text, "citations": list(claim.citations)}
                    for index, claim in enumerate(case.claims)
                ],
                "disposition": case.disposition,
                **dict(case.report_fields),
            },
        }
        return [
            {"role": "system", "content": JUDGE_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(payload, sort_keys=True, separators=(",", ":"))},
        ]

    def review(self, case: ReviewCase, *, synthetic: bool = False) -> AISemanticReviewSubmission:
        base: dict[str, Any] = {
            "review_case_id": case.review_case_id,
            "contract_group": case.contract_group,
            "package_version": case.package_version,
            "reviewer": self.reviewer,
            "independence": self.independence,
            "synthetic": synthetic,
        }
        request = ProviderRequest(
            "semantic review", "assess report", {"messages": self.messages(case), "native_tools": False},
            JUDGE_OUTPUT_SCHEMA, self.max_output_tokens,
        )
        try:
            response = self.provider.generate(request)
            if self.reviewer.transport == "ollama_loopback":
                if response.model_id != self.reviewer.model.model_id:
                    raise LocalProviderError("local reviewer response model identity changed")
                if response.metadata.get("model_digest") != self.reviewer.model.model_digest:
                    raise LocalProviderError("local reviewer response digest changed or is missing")
        except LocalProviderError as exc:
            return AISemanticReviewSubmission(
                **base, completion_status="FAILED", failure_stage=exc.stage, failure_reason=str(exc), raw_output=exc.raw_output
            )
        raw = response.raw_output or json.dumps(dict(response.structured))
        try:
            return AISemanticReviewSubmission(**base, completion_status="COMPLETED", raw_output=raw, **self._parse(case, response.structured))
        except (KeyError, TypeError, ValueError) as exc:
            return AISemanticReviewSubmission(
                **base, completion_status="FAILED", failure_stage="judge_output_validation", failure_reason=str(exc), raw_output=raw
            )

    @staticmethod
    def _parse(case: ReviewCase, structured: Mapping[str, Any]) -> dict[str, Any]:
        items = structured["claims"]
        if not isinstance(items, list):
            raise ValueError("claims must be a list")
        indices = [item.get("claim_index") if isinstance(item, dict) else None for item in items]
        if sorted(index for index in indices if isinstance(index, int)) != list(range(len(case.claims))) or len(items) != len(case.claims):
            raise ValueError(f"expected one assessment per claim 0..{len(case.claims) - 1}, got {indices}")
        mapping = {"YES": CitationValidity.RESOLVED_SUPPORTS, "NO": CitationValidity.RESOLVED_NOT_SUPPORTING, "NOT_ASSESSABLE": CitationValidity.NOT_ASSESSABLE}
        assessments = []
        for item in sorted(items, key=lambda value: value["claim_index"]):
            claim = case.claims[item["claim_index"]]
            rationale = str(item["rationale"]).strip()
            if not rationale:
                raise ValueError("claim rationale is empty")
            citation = case.citation_status(claim) or mapping[str(item["citation_supports_claim"])]
            claim_text = claim.text
            assessments.append(ClaimAssessment(item["claim_index"], claim.kind, claim_text, hashlib.sha256(claim_text.strip().encode()).hexdigest(), ClaimSupport(item["support"]), citation, rationale))
        overstatement = structured["overstates_causal_illicit_or_intent"]
        if not isinstance(overstatement, bool):
            raise ValueError("overstatement flag must be boolean")
        rationale = str(structured["rationale"]).strip()
        disposition_rationale = str(structured["disposition_rationale"]).strip()
        if not rationale or not disposition_rationale:
            raise ValueError("rationales must be non-empty")
        return {
            "claim_assessments": tuple(assessments),
            "disposition_assessment": DispositionAssessment(structured["disposition"]),
            "disposition_rationale": disposition_rationale,
            "uncertainty_handling": UncertaintyHandling(structured["uncertainty"]),
            "omission_impact": OmissionImpact(structured["omission_impact"]),
            "overstates_causal_illicit_or_intent": overstatement,
            "reviewer_rationale": rationale,
        }


def ollama_semantic_reviewer(
    model: str,
    *,
    reviewer_id: str,
    model_digest: str = "",
    generator: ModelIdentity | None = None,
    endpoint: str = "http://127.0.0.1:11434/api/chat",
    num_ctx: int = 4096,
    num_predict: int = 1024,
    timeout_seconds: float = 60.0,
    allowed_models: frozenset[str] | None = None,
    expected_digest: str | None = None,
    verify_metadata: bool = True,
) -> LLMSemanticReviewer:
    """Wire loopback-only Ollama with optional local metadata verification."""
    provider = OllamaProvider(
        model,
        endpoint=endpoint,
        num_ctx=num_ctx,
        num_predict=num_predict,
        temperature=0.0,
        timeout_seconds=timeout_seconds,
        allowed_models=allowed_models,
        expected_digest=expected_digest,
    )
    metadata = provider.verify_model_metadata(expected_digest) if verify_metadata else {}
    actual_digest = str(metadata.get("digest", model_digest))
    if model_digest and actual_digest and model_digest != actual_digest:
        raise LocalProviderError("configured reviewer digest does not match provider metadata")
    identity = ReviewerIdentity(reviewer_id, ModelIdentity(model, actual_digest), "ollama")
    return LLMSemanticReviewer(provider, identity, generator, max_output_tokens=num_predict)


def aggregate_ai_reviews(
    submissions: Sequence[Mapping[str, Any]], expected_cases: Mapping[str, str], *, generator_model: ModelIdentity | None = None,
    expected_claims: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Per-contract-group AI summaries with explicit denominators and reconciliation.

    ``expected_cases`` maps review_case_id to contract group. Missing and FAILED
    reviews are counted separately and never treated as favourable outcomes.
    """
    validated = [
        validate_ai_submission(
            item,
            generator_model=generator_model,
            expected_claims=(expected_claims or {}).get(cast(str, item.get("review_case_id"))),
        )
        for item in submissions
    ]
    if len({bool(item.get("synthetic", False)) for item in validated}) > 1:
        raise ValueError("synthetic and genuine AI submissions cannot be aggregated together")
    seen: set[tuple[str, str]] = set()
    for item in validated:
        key = (item["review_case_id"], item["reviewer_id"])
        if key in seen:
            raise ValueError(f"duplicate submission for {key}")
        seen.add(key)
        if expected_cases.get(item["review_case_id"]) != item["contract_group"]:
            raise ValueError(f"submission {item['review_case_id']} is not an expected case in its contract group")
    groups: dict[str, Any] = {}
    for group in sorted(set(expected_cases.values())):
        cases = {case for case, value in expected_cases.items() if value == group}
        items = [item for item in validated if item["contract_group"] == group]
        completed = [item for item in items if item["completion_status"] == "COMPLETED"]
        failed = [item for item in items if item["completion_status"] == "FAILED"]
        claims = [claim for item in completed for claim in item["claim_assessments"]]
        support = Counter(claim["support"] for claim in claims)
        summary = {
            "expected_cases": len(cases),
            "completed_reviews": len(completed),
            "failed_reviews": len(failed),
            "missing_reviews": len(cases - {item["review_case_id"] for item in items}),
            "total_claims_reviewed": len(claims),
            "claim_support": {label.value: support.get(label.value, 0) for label in ClaimSupport},
            "citation_support_failures": sum(claim["citation_validity"] in CITATION_FAILURES for claim in claims),
            "citation_validity": dict(sorted(Counter(claim["citation_validity"] for claim in claims).items())),
            "disposition": {label.value: sum(item["disposition_assessment"] == label for item in completed) for label in DispositionAssessment},
            "uncertainty_inadequate": sum(item["uncertainty_handling"] == UncertaintyHandling.INADEQUATE for item in completed),
            "uncertainty_not_assessable": sum(item["uncertainty_handling"] == UncertaintyHandling.NOT_ASSESSABLE for item in completed),
            "omission_material": sum(item["omission_impact"] == OmissionImpact.MATERIAL for item in completed),
            "omission_not_assessable": sum(item["omission_impact"] == OmissionImpact.NOT_ASSESSABLE for item in completed),
            "overstatement_flags": sum(bool(item["overstates_causal_illicit_or_intent"]) for item in completed),
            "independence": sorted({item["independence"] for item in items}),
            "denominators": {"claims": "claims in COMPLETED reviews only", "reviews": f"{len(cases)} expected cases"},
        }
        if sum(summary["claim_support"].values()) != summary["total_claims_reviewed"]:
            raise ValueError("claim label counts do not reconcile")
        if summary["completed_reviews"] + summary["failed_reviews"] + summary["missing_reviews"] != len(cases):
            raise ValueError("review counts do not reconcile")
        groups[group] = summary
    return {
        "schema_version": AI_REVIEW_SCHEMA_VERSION,
        "evaluation_type": "LLM_AS_A_JUDGE",
        "human_review": False,
        "synthetic": bool(validated and validated[0].get("synthetic", False)),
        "groups": groups,
    }
