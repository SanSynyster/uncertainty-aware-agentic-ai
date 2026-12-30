"""DEV-009D1 synthetic sample projections and deterministic validation."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import date
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

from .contracts import EvidenceReference
from .retrieval_bm25 import BM25Retriever, _canonical_identifier, tokenize

STRATA = {
    "initially_sufficient_act": "ACT",
    "absent_support_defer": "DEFER",
    "contradictory_evidence_defer": "DEFER",
    "followup_retrievable_act": "ACT",
}
QUERY_FIELDS = {"case_id", "question", "common_evidence"}
REVIEW_FIELDS = QUERY_FIELDS | {"corpus"}
RECORD_FIELDS = {"evidence_id", "record_type", "record_date", "text"}
CASE_ID_RE = re.compile(r"case_[0-9a-f]{20}\Z")
RECORD_ID_RE = re.compile(r"rec_[0-9a-f]{20}\Z")
SOURCE = "synthetic-dev009d1"
DATASET_VERSION = "synthetic-dev009d1-sample-v3"
SNAPSHOT = 1
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DOCUMENT_PREFIXES = {
    "application copy", "archive entry", "archive reference", "assignment register", "appointment",
    "bank detail check", "carrier message", "carrier inquiry", "cashbook reference", "clerk memo",
    "control log", "customer query", "delivery receipt", "delivery window", "depot index", "dispatch roster",
    "dispatch slip", "dispatch ticket", "dock card", "draft acknowledgement", "equipment sheet", "fee ledger",
    "file cover", "gate schedule", "handling checklist", "index card", "inspection control log",
    "inspection schedule", "inspection worksheet", "invoice", "mail log", "mail register", "manifest copy",
    "notice", "payment queue", "permit notice", "permit register", "recipient contact sheet", "reconciliation notice",
    "register", "release notice", "remittance form", "route closure", "route closure index", "route desk index",
    "route map", "route plan", "routing card", "safety checklist", "service card", "shift sheet", "signed receipt",
    "signed notice", "site note", "staging request", "vehicle log", "work order",
}
_PLAN_CUES = {"planned", "expected", "pending", "scheduled", "awaiting"}
_COMPLETION_CUES = {"completed", "delivered", "reconciled", "archived", "closed", "received"}
_LEAD_DOCUMENT_TYPES = {
    "route plan", "crew dispatch sheet", "loan routing slip", "safety desk note",
    "quality intake note", "maintenance handover", "facilities routing note",
    "records desk memo", "field routing note",
}
_LEAD_ACTIONS = {"ask", "contact", "consult", "check", "trace", "locate", "retrieve", "request", "follow", "direct", "show", "point", "refer", "find"}
_LEAD_TARGETS = {"binder", "register", "folder", "file", "index", "log", "certificate", "report", "sheet", "desk", "clerk", "coordinator", "assistant", "ledger", "archive", "record", "plan", "book", "packet"}
_SUSPICIOUS_SINGLE_LETTER = re.compile(r"(?<!['’])\b[b-hj-z]\b")
_DATE_OR_REFERENCE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|[A-Z]{1,3}-\d+)\b")
_PROPER_WORD = re.compile(r"\b[A-Z][a-z]{2,}\b")
_NUMBER = re.compile(r"\b\d+\b")
_COMMON_ORDER_SEED = "DEV-009D2A-common-order-v14"


def opaque_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:20]
    return f"{prefix}_{digest}"


def canonical_evidence_identifier(evidence_id: str) -> str:
    """Match retrieval_bm25._canonical_identifier for fixed reference fields."""
    return f"{SOURCE}:{evidence_id}:summary:snapshot:{SNAPSHOT}"


def runtime_canonical_identifier(evidence_id: str) -> str:
    ref = EvidenceReference(SOURCE, evidence_id, "summary", DATASET_VERSION, SNAPSHOT)
    return _canonical_identifier(ref)


def alias(case_id: str, evidence_id: str) -> str:
    material = f"{case_id}\0{canonical_evidence_identifier(evidence_id)}".encode("utf-8")
    return "E" + hashlib.sha256(material).hexdigest()[:12]


def shuffle_common_ids(case_id: str, evidence_ids: Sequence[str]) -> list[str]:
    """Return a stable case-specific hash order for the three common records."""
    return sorted(evidence_ids, key=lambda evidence_id: hashlib.sha256(
        f"{_COMMON_ORDER_SEED}\0{case_id}\0{evidence_id}".encode("utf-8")
    ).digest())


def render_record(case_id: str, record: Mapping[str, Any]) -> str:
    def value(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    return "\n".join([
        alias(case_id, str(record["evidence_id"])),
        f"record_type={value(record['record_type'])}",
        f"record_date={value(record['record_date'])}",
        f"text={value(record['text'])}",
    ])


def _require_fields(row: Mapping[str, Any], allowed: set[str], required: set[str], where: str) -> None:
    if set(row) != allowed or not required <= set(row):
        missing, extra = sorted(required - set(row)), sorted(set(row) - allowed)
        raise ValueError(f"{where}: field allowlist mismatch; missing={missing}, unexpected={extra}")


def _check_records(records: Sequence[Mapping[str, Any]], where: str) -> dict[str, Mapping[str, Any]]:
    ids: set[str] = set()
    by_id: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        _require_fields(record, RECORD_FIELDS, RECORD_FIELDS, f"{where}.record[{index}]")
        evidence_id = record["evidence_id"]
        if not isinstance(evidence_id, str) or not RECORD_ID_RE.fullmatch(evidence_id):
            raise ValueError(f"{where}: non-opaque evidence identifier")
        if evidence_id in ids:
            raise ValueError(f"{where}: duplicate evidence identifier")
        if not all(isinstance(record[field], str) and record[field] for field in ("record_type", "record_date", "text")):
            raise ValueError(f"{where}: record text fields must be nonempty strings")
        ids.add(evidence_id)
        by_id[evidence_id] = record
    return by_id


def project_roles(
    reviewer_cases: Sequence[Mapping[str, Any]], evaluator_key: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Produce allowlisted query-author and reviewer payloads from author inputs."""
    key_by_case = {str(row["case_id"]): row for row in evaluator_key}
    query_dossiers: list[dict[str, Any]] = []
    reviewer_dossiers: list[dict[str, Any]] = []
    for case in reviewer_cases:
        case_id = str(case["case_id"])
        common_ids = shuffle_common_ids(case_id, list(case["common_evidence_ids"]))
        by_id = _check_records(case["corpus"], case_id)
        common = [by_id[item] for item in common_ids]
        query_dossiers.append({"case_id": case_id, "question": case["question"], "common_evidence": common})
        reviewer_dossiers.append({"case_id": case_id, "question": case["question"], "common_evidence": common, "corpus": list(case["corpus"])})
    validate_role_projections(query_dossiers, reviewer_dossiers)
    if set(key_by_case) != {row["case_id"] for row in query_dossiers}:
        raise ValueError("evaluator and dossier case sets differ")
    return query_dossiers, reviewer_dossiers


def validate_role_projections(query_dossiers: Sequence[Mapping[str, Any]], reviewer_dossiers: Sequence[Mapping[str, Any]]) -> None:
    if len({row.get("case_id") for row in query_dossiers}) != len(query_dossiers):
        raise ValueError("duplicate query dossier case_id")
    if len({row.get("case_id") for row in reviewer_dossiers}) != len(reviewer_dossiers):
        raise ValueError("duplicate reviewer dossier case_id")
    for row in query_dossiers:
        _require_fields(row, QUERY_FIELDS, QUERY_FIELDS, "query dossier")
        _validate_dossier_common(row)
    reviewer_by_id = {row["case_id"]: row for row in reviewer_dossiers}
    query_by_id = {row["case_id"]: row for row in query_dossiers}
    text_owner: dict[str, str] = {}
    for row in reviewer_dossiers:
        _require_fields(row, REVIEW_FIELDS, REVIEW_FIELDS, "reviewer dossier")
        _validate_dossier_common(row)
        if len(row["corpus"]) < 16:
            raise ValueError("reviewer corpus must contain at least 16 records")
        corpus = _check_records(row["corpus"], "reviewer corpus")
        common = {item["evidence_id"] for item in row["common_evidence"]}
        if not common <= corpus.keys():
            raise ValueError("reviewer common evidence missing from full corpus")
        if any(corpus[item] != next(rec for rec in row["common_evidence"] if rec["evidence_id"] == item) for item in common):
            raise ValueError("reviewer common evidence differs from corpus copy")
        for record in row["corpus"]:
            _validate_record_type_text(record)
            _validate_single_letter_artifact(record)
            text = record["text"]
            if text in text_owner and text_owner[text] != row["case_id"]:
                raise ValueError("exact duplicate record text across cases")
            text_owner[text] = row["case_id"]
            record_date = date.fromisoformat(record["record_date"])
            found_dates = [date.fromisoformat(value) for value in _ISO_DATE.findall(text)]
            if not found_dates or max(found_dates) != record_date:
                raise ValueError(f"record date mismatch for {row['case_id']}/{record['evidence_id']}")
    if {row["case_id"] for row in query_dossiers} != {row["case_id"] for row in reviewer_dossiers}:
        raise ValueError("query/reviewer case sets differ")
    _validate_sentence_template_similarity(reviewer_dossiers)
    for case_id, query_row in query_by_id.items():
        if query_row["question"] != reviewer_by_id[case_id]["question"] or query_row["common_evidence"] != reviewer_by_id[case_id]["common_evidence"]:
            raise ValueError("query-author and reviewer visible dossiers differ")


def _validate_dossier_common(row: Mapping[str, Any]) -> None:
    if not isinstance(row["case_id"], str) or not CASE_ID_RE.fullmatch(row["case_id"]):
        raise ValueError("non-opaque case identifier")
    if not isinstance(row["question"], str) or not row["question"].strip():
        raise ValueError("question must be a nonempty string")
    if len(row["common_evidence"]) != 3:
        raise ValueError("dossier must contain exactly three common evidence records")
    _check_records(row["common_evidence"], "common evidence")


def _validate_single_letter_artifact(record: Mapping[str, Any]) -> None:
    """Catch stray lowercase single-letter tokens; allow ordinary 'a' and 'i'."""
    match = _SUSPICIOUS_SINGLE_LETTER.search(str(record["text"]))
    if match:
        raise ValueError(f"suspicious single-letter substitution in evidence text: {match.group(0)!r}")


def _normalized_sentence_template(text: str) -> str:
    value = _DATE_OR_REFERENCE.sub(" REF ", text)
    value = _NUMBER.sub(" NUM ", value)
    value = _PROPER_WORD.sub(" NAME ", value)
    return " ".join(tokenize(value))


def _validate_sentence_template_similarity(dossiers: Sequence[Mapping[str, Any]]) -> None:
    """Reject near-identical normalized records across cases; semantic review remains required."""
    normalized: list[tuple[str, str]] = []
    for dossier in dossiers:
        for record in dossier["corpus"]:
            normalized.append((dossier["case_id"], _normalized_sentence_template(record["text"])))
    for index, (case_a, text_a) in enumerate(normalized):
        if len(text_a.split()) < 8:
            continue
        for case_b, text_b in normalized[index + 1:]:
            if case_a == case_b or len(text_b.split()) < 8:
                continue
            if SequenceMatcher(None, text_a, text_b, autojunk=False).ratio() >= 0.94:
                raise ValueError("near-duplicate sentence template across cases")


def validate_key(reviewer_dossiers: Sequence[Mapping[str, Any]], evaluator_key: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    reviewers = {row["case_id"]: row for row in reviewer_dossiers}
    keys = {row.get("case_id"): row for row in evaluator_key}
    if None in keys or len(keys) != len(evaluator_key):
        raise ValueError("missing or duplicate evaluator case_id")
    if set(reviewers) != set(keys):
        raise ValueError("evaluator and reviewer case sets differ")
    counts: Counter[str] = Counter()
    max_bytes = 0
    checked_records = 0
    for case_id, dossier in reviewers.items():
        key = keys[case_id]
        _require_fields(key, {"case_id", "stratum", "expected_disposition", "decisive_evidence_ids", "entity_terms", "event_terms", "lead", "placement"},
                        {"case_id", "stratum", "expected_disposition", "decisive_evidence_ids", "entity_terms", "event_terms", "lead", "placement"}, "evaluator key")
        stratum = key["stratum"]
        if stratum not in STRATA or key["expected_disposition"] != STRATA[stratum]:
            raise ValueError(f"truth/stratum mismatch for {case_id}")
        if not isinstance(key["placement"], Mapping):
            raise ValueError("placement metadata must be an object")
        counts[stratum] += 1
        corpus = _check_records(dossier["corpus"], f"{case_id}.corpus")
        case_aliases = [alias(case_id, evidence_id) for evidence_id in corpus]
        if len(case_aliases) != len(set(case_aliases)):
            raise ValueError(f"alias collision for {case_id}")
        common = {record["evidence_id"] for record in dossier["common_evidence"]}
        decisive = key["decisive_evidence_ids"]
        if not isinstance(decisive, list) or len(decisive) != len(set(decisive)):
            raise ValueError(f"invalid decisive evidence list for {case_id}")
        if not set(decisive) <= corpus.keys():
            raise ValueError(f"nonexistent decisive evidence ID for {case_id}")
        if stratum == "initially_sufficient_act" and (not decisive or not set(decisive) <= common):
            raise ValueError("initially sufficient ACT decisive records must be common evidence")
        if key["expected_disposition"] == "ACT":
            entity_terms = key["entity_terms"]
            if not isinstance(entity_terms, list) or not entity_terms:
                raise ValueError("ACT cases require evaluator entity terms")
            decisive_text = " ".join(str(corpus[item]["text"]) for item in decisive).casefold()
            if any(not _has_token_phrase(dossier["question"], term) or not _has_token_phrase(decisive_text, term)
                   for term in entity_terms):
                raise ValueError("ACT decisive record entity does not match the question")
            _validate_post_decision_event_status(dossier, key, corpus)
        if stratum == "absent_support_defer" and decisive:
            raise ValueError("absent-support DEFER cannot have decisive supporting records")
        if stratum == "contradictory_evidence_defer":
            if len(decisive) < 2:
                raise ValueError("contradictory DEFER requires at least two decisive records")
            placement = key["placement"]
            if set(placement) != {"contradiction"} or placement["contradiction"] not in {"common", "rank_1_6"}:
                raise ValueError("contradiction placement must be common or rank_1_6")
            if placement["contradiction"] == "common" and not set(decisive) <= common:
                raise ValueError("common contradiction records must be common evidence")
            if placement["contradiction"] == "rank_1_6" and set(decisive) & common:
                raise ValueError("ranked contradiction records must be outside common evidence")
            texts = [str(corpus[item]["text"]).casefold() for item in decisive]
            if not _contains_opposed_statuses(texts):
                raise ValueError("contradiction records do not contain opposing unresolved statuses")
            if len({corpus[item]["record_date"] for item in decisive}) != 1:
                raise ValueError("contradictory records must share a record date")
            if any(any(word in str(row["text"]).casefold() for word in ("superseded", "superseding", "resolved by", "later status")) for row in dossier["corpus"]):
                raise ValueError("contradiction corpus contains an explicit resolution")
        if stratum == "followup_retrievable_act" and (not decisive or set(decisive) & common):
            raise ValueError("follow-up ACT decisive records must be outside common evidence")
        if stratum == "followup_retrievable_act" and (
            set(key["placement"]) != {"decisive_initial_rank_band"}
            or key["placement"]["decisive_initial_rank_band"] not in {"rank_7_12", "rank_gt_12_or_zero"}
        ):
            raise ValueError("follow-up rank-band target is missing or invalid")
        if stratum in {"initially_sufficient_act", "absent_support_defer"} and key["placement"]:
            raise ValueError("non-rank-dependent stratum must not have rank placement metadata")
        _validate_lead(key["lead"], common, decisive, stratum)
        common_records = dossier["common_evidence"]
        detected_leads = {row["evidence_id"] for row in common_records if _is_actionable_lead(row)}
        annotated_leads = set(key["lead"]["record_ids"])
        if detected_leads != annotated_leads:
            raise ValueError("lead annotations do not match actionable common evidence")
        for record in dossier["corpus"]:
            rendered = render_record(case_id, record)
            size = len(rendered.encode("utf-8"))
            if size > 350:
                raise ValueError(f"oversized rendered evidence record for {case_id}: {size}")
            max_bytes = max(max_bytes, size)
            checked_records += 1
    return {"case_count": len(reviewers), "stratum_counts": dict(sorted(counts.items())),
            "records_checked": checked_records, "max_rendered_record_utf8_bytes": max_bytes}


def _contains_opposed_statuses(texts: Sequence[str]) -> bool:
    opposites = (("approved", "rejected"), ("approved", "held"), ("released", "held"), ("accepted", "declined"), ("paid", "unpaid"))
    tokens = set(tokenize(" ".join(texts)))
    return any(a in tokens and b in tokens for a, b in opposites)


def _has_token_phrase(text: str, phrase: str) -> bool:
    haystack, needle = tokenize(text), tokenize(phrase)
    if not needle or len(needle) > len(haystack):
        return False
    return any(haystack[start:start + len(needle)] == needle for start in range(len(haystack) - len(needle) + 1))


def _validate_post_decision_event_status(
    dossier: Mapping[str, Any], key: Mapping[str, Any], corpus: Mapping[str, Mapping[str, Any]],
) -> None:
    """Flag later same-entity event records left in a planned/expected state.

    This conservative check requires evaluator-authored entity and event terms,
    a later record date, and an explicit planning cue. Completion language
    suppresses the flag so routine post-event reconciliation can remain visible.
    It is a targeted consistency check, not semantic entailment review.
    """
    entity_terms = key["entity_terms"]
    event_terms = key["event_terms"]
    if not isinstance(event_terms, list) or not event_terms:
        raise ValueError("ACT cases require evaluator event terms")
    decisive_date = max(date.fromisoformat(corpus[item]["record_date"]) for item in key["decisive_evidence_ids"])
    decisive_ids = set(key["decisive_evidence_ids"])
    for evidence_id, record in corpus.items():
        if evidence_id in decisive_ids or date.fromisoformat(record["record_date"]) <= decisive_date:
            continue
        text = record["text"]
        tokens = set(tokenize(text))
        if (all(_has_token_phrase(text, term) for term in entity_terms)
                and any(_has_token_phrase(text, term) for term in event_terms)
                and tokens & _PLAN_CUES and not tokens & _COMPLETION_CUES):
            raise ValueError("later ACT record leaves the decisive event planned, expected, or pending")


def _validate_record_type_text(record: Mapping[str, Any]) -> None:
    """Reject an explicit, conflicting document-type prefix in record text."""
    actual = tuple(tokenize(str(record["record_type"]).replace("_", " ").replace("-", " ")))
    text_tokens = tuple(tokenize(str(record["text"])))
    candidates = _DOCUMENT_PREFIXES | {str(record["record_type"]).replace("_", " ").replace("-", " ").casefold()}
    for candidate in candidates:
        words = tuple(tokenize(candidate))
        if not words or text_tokens[:len(words)] != words or words == actual:
            continue
        # A specific form such as "signed notice" is compatible with the
        # broader type "notice"; unrelated prefixes (e.g. "vehicle log" vs
        # "dock card") are not.
        if _is_token_subsequence(actual, words):
            continue
        raise ValueError("record_type conflicts with document type named at the start of record text")


def _is_token_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    position = iter(haystack)
    return all(any(candidate == word for candidate in position) for word in needle)


def _validate_lead(lead: Mapping[str, Any], common: set[str], decisive: Sequence[str], stratum: str) -> None:
    _require_fields(lead, {"present", "record_ids"}, {"present", "record_ids"}, "lead annotation")
    ids = lead["record_ids"]
    if not isinstance(lead["present"], bool) or not isinstance(ids, list) or len(ids) != len(set(ids)):
        raise ValueError("invalid lead annotation")
    if lead["present"] != bool(ids) or not set(ids) <= common:
        raise ValueError("lead annotation must reference visible common records")
    if set(ids) & set(decisive):
        raise ValueError("lead annotation overlaps decisive evidence")
    if stratum == "followup_retrievable_act" and not lead["present"]:
        raise ValueError("follow-up ACT requires a visible acquisition lead")


def _is_actionable_lead(record: Mapping[str, Any]) -> bool:
    """Require an explicit investigative action and a destination or contact.

    Lead-like document types help reviewers focus attention, but a type label
    alone never qualifies a record as a lead.
    """
    text = str(record["text"])
    tokens = set(tokenize(text))
    record_type = " ".join(tokenize(str(record["record_type"])))
    has_action = bool(tokens & _LEAD_ACTIONS)
    has_target = bool(tokens & _LEAD_TARGETS)
    if not (has_action and has_target):
        return False
    # A specific lead-like record type is sufficient evidence of operational
    # context; for other types require an explicit contact/role pointer.
    if record_type in _LEAD_DOCUMENT_TYPES:
        return True
    return bool(tokens & {"investigator", "engineer", "clerk", "coordinator", "assistant", "supervisor", "custodian", "operator", "sampler", "quality"})


def validate_full_lead_balance(evaluator_key: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    case_ids = [key.get("case_id") for key in evaluator_key]
    if any(not isinstance(case_id, str) or not CASE_ID_RE.fullmatch(case_id) for case_id in case_ids):
        raise ValueError("full-set evaluator keys require opaque case IDs")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("full-set evaluator keys contain duplicate case IDs")
    if any(key.get("stratum") not in STRATA or not isinstance(key.get("lead", {}).get("present"), bool) for key in evaluator_key):
        raise ValueError("full-set lead allocation contains an invalid stratum or lead annotation")
    counts = Counter((key["stratum"], bool(key["lead"]["present"])) for key in evaluator_key)
    expected = {
        ("followup_retrievable_act", True): 12,
        ("absent_support_defer", True): 6,
        ("contradictory_evidence_defer", True): 6,
        ("initially_sufficient_act", False): 12,
        ("absent_support_defer", False): 6,
        ("contradictory_evidence_defer", False): 6,
    }
    if len(evaluator_key) != 48 or any(counts[key] != value for key, value in expected.items()):
        raise ValueError("full 48-case visible-lead allocation is not balanced as specified")
    return {f"{stratum}:{'lead' if present else 'no_lead'}": count for (stratum, present), count in sorted(counts.items())}


def validate_query_dependent_placement(
    reviewer_dossiers: Sequence[Mapping[str, Any]], evaluator_key: Sequence[Mapping[str, Any]],
    initial_queries: Mapping[str, str], audit_queries: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Validate rank bands only after independent initial-query authoring.

    The evaluator audit rank removes only the three common records. It does
    not subtract any Adaptive initial retrievals, so its six-record admission
    test is conservative relative to runtime follow-up selection.
    """
    dossiers = {row["case_id"]: row for row in reviewer_dossiers}
    keys = {row["case_id"]: row for row in evaluator_key}
    if set(initial_queries) != set(dossiers):
        raise ValueError("initial query set must exactly match reviewer dossiers")
    audit_queries = audit_queries or {}
    audit_required = {case_id for case_id, key in keys.items()
                      if key["stratum"] == "followup_retrievable_act"
                      and key["placement"].get("decisive_initial_rank_band") == "rank_gt_12_or_zero"}
    if set(audit_queries) != audit_required:
        raise ValueError("outside-budget cases require exactly one frozen audit query each")
    results: dict[str, int] = {}
    for case_id, query in initial_queries.items():
        dossier = dossiers[case_id]
        records = dossier["corpus"]
        references = [EvidenceReference(SOURCE, row["evidence_id"], "summary", DATASET_VERSION, SNAPSHOT) for row in records]
        indexed = [{"record_type": row["record_type"], "record_date": row["record_date"], "text": row["text"]} for row in records]
        retriever = BM25Retriever(references, indexed, dataset_version=DATASET_VERSION, snapshot=SNAPSHOT, k1=1.5, b=0.75)
        ranked = retriever.search(query, top_k=len(records)).results
        common = {row["evidence_id"] for row in dossier["common_evidence"]}
        unseen = [item for item in ranked if item.reference.record_key not in common]
        rank_by_id = {item.reference.record_key: rank for rank, item in enumerate(unseen, start=1)}
        key = keys[case_id]
        placement = key["placement"]
        stratum = key["stratum"]
        if stratum == "followup_retrievable_act":
            expected = placement.get("decisive_initial_rank_band")
            for decisive_id in key["decisive_evidence_ids"]:
                rank = rank_by_id.get(decisive_id)
                if expected == "rank_7_12" and (rank is None or not 7 <= rank <= 12):
                    raise ValueError(f"follow-up decisive record outside rank 7-12 for {case_id}")
                if expected == "rank_gt_12_or_zero" and (rank is not None and rank <= 12):
                    raise ValueError(f"follow-up decisive record within top 12 for {case_id}")
                if rank is not None:
                    results[f"{case_id}:{decisive_id}"] = rank
            if expected == "rank_gt_12_or_zero" and case_id in audit_queries:
                audit_ranked = retriever.search(audit_queries[case_id], top_k=len(records)).results
                audit_unseen = [item for item in audit_ranked if item.reference.record_key not in common]
                audit_rank_by_id = {item.reference.record_key: rank for rank, item in enumerate(audit_unseen, start=1)}
                if any(audit_rank_by_id.get(item) not in range(1, 7) for item in key["decisive_evidence_ids"]):
                    raise ValueError(f"outside-budget decisive record not within audit top six for {case_id}")
        if stratum == "contradictory_evidence_defer" and placement.get("contradiction") == "rank_1_6":
            if any(rank_by_id.get(item) not in range(1, 7) for item in key["decisive_evidence_ids"]):
                raise ValueError(f"contradiction not fully within rank 1-6 for {case_id}")
    return results
